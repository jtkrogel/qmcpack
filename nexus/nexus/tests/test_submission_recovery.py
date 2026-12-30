"""Submission identity, optional shell recording, and checkpoint compatibility.

PBS/LSF/LoadLeveler fixtures follow the cited vendor formats; queue working
directory fields deliberately differ from execution/output directories.
No host scheduler or scientific executable is invoked.
"""
from datetime import datetime, timezone
import getpass
import json
import os
from pathlib import Path
from types import SimpleNamespace
import pickle
import shlex
import subprocess

import pytest

from nexus.machines import FluxMachine, Machine
from nexus.project_manager import ProjectManager
from nexus import submission_recovery as recovery
from .test_workflow_dags import make_sim, workflow_context
from .test_workflow_slurm import emulated_queue, generic_machine


@pytest.fixture
def batch_context(workflow_context, emulated_queue, monkeypatch):
    context = workflow_context
    machine = generic_machine()
    machine.submission_recovery_wait = 0.02
    context.machine                  = machine
    monkeypatch.setattr(ProjectManager, 'machine', machine)
    try:
        yield context
    finally:
        Machine.machines.pop(machine.name)


@pytest.fixture
def flux_context(workflow_context, monkeypatch):
    machine = FluxMachine(
                          nodes          = 2,
                          procs_per_node = 1,
                          cores_per_proc = 4,
                          ram_per_node   = 8,
                          queue_size     = 2,
                          name           = 'workflow_recovery_flux'
                          )
    workflow_context.machine = machine
    monkeypatch.setattr(ProjectManager, 'machine', machine)
    try:
        yield workflow_context
    finally:
        Machine.machines.pop(machine.name)


PBS_LONG = '''Job Id: 13.host1
    Job_Name = long_simul
        ation_name
    Job_Owner = user1@host2
    job_state = R
    Variable_List = PBS_O_HOST=host2,PBS_O_WORKDIR=/scratch/long_di
        rectory with spaces,PBS_O_SYSTEM=Linux
    jobdir = /node/local/execution
'''
# Attribute/Variable_List wrapping: Altair PBS User Guide 2021.1, qstat -f.
# https://2021.help.altair.com/2021.1/PBSProfessional/PBSUserGuide2021.1.pdf
LSF_LONG = '''Job <135>, Job Name <long_simul
                     ation_name>, User <user1>, Project <default>, Status <RUN>
Tue Dec 22 09:00:00: Submitted from host <login>, CWD </scratch/directory with spaces>,
                     Specified CWD </node/local/execution>, Output File <job.out>;
'''
# CWD is submission cwd, Specified CWD is not:
# https://www.ibm.com/docs/en/spectrum-lsf/10.1.0?topic=options-l
LL_LONG = '''Job Step Id: ll6.pok.ibm.com.2.0
Job Name: long_simulation_name
Owner: user1
Initial Working Dir: /scratch/directory with spaces
State: Running
'''
# https://www.cenapad.unicamp.br/parque/manuais/LoadLeveler/lllv2mst21.html


def parse_identity(backend, output):
    machine = SimpleNamespace(queue_querier=backend, user='user1')
    _, parse = recovery.default_submission_query(machine)
    return parse(output)


def test_slurm_full_identity_with_space_paths():
    rows = parse_identity('squeue', '101|long_simulation_name|/scratch/directory with spaces|user1\n')
    assert rows == (recovery.QueueJob(101, '101', 'long_simulation_name',
                                      '/scratch/directory with spaces', 'user1'),)


@pytest.mark.parametrize('output', ['malformed', '1|name|/path', '1|name|relative|user1',
                                  'bad|name|/path|user1', '1||/path|user1'])
def test_slurm_malformed_identity_is_not_absence(output):
    with pytest.raises(ValueError):
        parse_identity('squeue', output)


def test_pbs_wrapped_attributes_and_submit_directory():
    # A wrapped working directory must still match the run, even when
    # execution uses node-local storage.
    job, = parse_identity('qstat', PBS_LONG)
    assert job.system_id == 13 and job.native_id == '13.host1'
    assert job.name == 'long_simulation_name'
    assert job.directory == '/scratch/long_directory with spaces'
    assert job.user == 'user1'


def test_pbs_environment_variable_at_start_of_wrapped_line():
    output = PBS_LONG.replace('PBS_O_HOST=host2,PBS_O_WORKDIR=',
                              'PBS_O_HOST=host2,\n\tPBS_O_WORKDIR=')
    job, = parse_identity('qstat', output)
    assert job.directory == '/scratch/long_directory with spaces'


def test_pbs_json_environment_dictionary():
    output = json.dumps({'Jobs': {'13.host1': {
        'Job_Name': 'scf', 'Job_Owner': 'user1@host2', 'job_state': 'Q',
        'Variable_List': {'PBS_O_WORKDIR': '/scratch/source'}, 'jobdir': '/node/local'}}})
    job, = parse_identity('qstat', output)
    assert job.directory == '/scratch/source'


def test_pbs_missing_submit_directory_is_not_empty():
    with pytest.raises((ValueError, KeyError)):
        parse_identity('qstat', PBS_LONG.replace('PBS_O_WORKDIR=', 'EXECUTION_DIR='))


def test_lsf_full_name_and_submission_cwd():
    job, = parse_identity('bjobs', LSF_LONG)
    assert job.system_id == 135 and job.name == 'long_simulation_name'
    assert job.directory == '/scratch/directory with spaces'


def test_lsf_specified_cwd_cannot_replace_missing_submission_cwd():
    text = LSF_LONG.replace('CWD </scratch/directory with spaces>,', '')
    with pytest.raises(ValueError, match='CWD'):
        parse_identity('bjobs', text)


def test_loadleveler_complete_host_step_id():
    job, = parse_identity('llq', LL_LONG)
    assert job.native_id == 'll6.pok.ibm.com.2.0' and job.system_id == 2
    assert job.directory == '/scratch/directory with spaces'


def test_flux_identity_json_uses_documented_cwd():
    output = json.dumps({'jobs': [{'id': 101, 'name': 'scf', 'cwd': '/scratch/source',
                                 'userid': os.getuid()}]})
    job, = parse_identity('flux jobs', output)
    assert job.system_id == 101 and job.directory == '/scratch/source'
    assert job.user == getpass.getuser()


@pytest.mark.parametrize('backend,native,expected', [
    ('squeue', '123', 123), ('sacct', '123', 123), ('qstat', '123.server', 123),
    ('qstata', '123', 123), ('bjobs', '123', 123), ('llq', 'host.domain.123.0', 123),
    ('flux jobs', '123', 123),
])
def test_native_scalar_ids_preserve_existing_core_representation(backend, native, expected):
    assert recovery.scalar_job_id(backend, native) == expected


@pytest.mark.parametrize('native', ['123[1].server', '123_[1-4]', 'not-a-job', '0'])
def test_array_or_invalid_ids_are_not_attached_as_scalar_jobs(native):
    with pytest.raises(ValueError):
        recovery.scalar_job_id('qstat', native)


def test_lookup_empty_snapshot_does_not_require_extra_commands(batch_context):
    machine = batch_context.machine
    def unexpected(command):
        pytest.fail('Empty valid queue should not require metadata: ' + command)
    result = recovery.lookup_submissions(machine, unexpected)
    assert result.status is recovery.LookupStatus.COMPLETE and result.jobs == ()


@pytest.mark.parametrize('mode', ['command_error', 'malformed', 'unsupported', 'partial'])
def test_lookup_failure_is_not_absence(batch_context, mode):
    machine = batch_context.machine
    machine.system_queue[101] = 'running'
    if mode == 'unsupported':
        machine.queue_querier = 'qstata'
    if mode == 'partial':
        machine.query_with_username = True
        machine.system_queue[102] = 'running'
    previous = dict(machine.system_queue)
    response = (f'102|other|/scratch/other|{getpass.getuser()}\n', '', 0) if mode == 'partial' else ('broken', '', 0)
    result = recovery.lookup_submissions(machine,
        lambda command: ('broken', 'scheduler unavailable', 1) if mode == 'command_error' else response)
    expected = recovery.LookupStatus.UNSUPPORTED if mode == 'unsupported' else recovery.LookupStatus.UNAVAILABLE
    assert result.status is expected
    assert dict(machine.system_queue) == previous


@pytest.mark.parametrize('backend,output', [('qstat', '[]'), ('flux jobs', '[]'),
    ('qstat', '{"Jobs":{"101.server":{"Job_Owner":null}}}')])
def test_malformed_structured_identity_is_unavailable(batch_context, backend, output):
    machine = batch_context.machine
    machine.queue_querier = backend
    machine.system_queue[101] = 'running'
    result = recovery.lookup_submissions(machine, lambda command: (output, '', 0))
    assert result.status is recovery.LookupStatus.UNAVAILABLE
    assert dict(machine.system_queue) == {101: 'running'}


def reconcile(sim):
    sim.create_directories()
    sim._submission_recovery_pending = True
    manager = ProjectManager()
    manager.add_simulations(sim)
    recovery.reconcile_submissions(manager)


def test_identity_matching_accounts_for_directory_override_and_alias(batch_context, monkeypatch):
    sim = make_sim(batch_context, 'scf', 5)
    actual = batch_context.root / 'actual'; actual.mkdir()
    alias = batch_context.root / 'alias'; alias.symlink_to(actual, target_is_directory=True)
    sim.job.abs_dir = str(alias)
    jobs = (recovery.QueueJob(1, '1', 'scf', str(actual), getpass.getuser()),
            recovery.QueueJob(2, '2', 'scf', '/different/directory', getpass.getuser()))
    lookup = recovery.LookupResult(recovery.LookupStatus.COMPLETE, jobs)
    batch_context.machine.system_queue.update({1: 'running', 2: 'running'})
    monkeypatch.setattr(batch_context.machine, 'lookup_submissions', lambda: lookup)
    reconcile(sim)
    assert sim.process_id == 1 and not sim.job.finished


def _run_helper(sim, native='123456'):
    env = os.environ.copy(); env['SLURM_JOB_ID'] = native
    return subprocess.run(['/bin/sh', sim.job.recording_script],
                          env            = env,
                          cwd            = sim.locdir,
                          capture_output = True,
                          text           = True,
                          timeout        = 15
                          )


def test_generated_helper_writes_atomic_identity_record(batch_context):
    sim = make_sim(batch_context, 'scf', 5)
    sim.create_directories()
    recovery.prepare_recorder(sim)
    assert _run_helper(sim).returncode == 0
    reconcile(sim)
    assert sim.process_id == 123456
    assert len(list(Path(sim.imremdir).glob('*.tmp.*')))==0


@pytest.mark.parametrize('failure', ['missing_helper', 'unwritable_directory'])
def test_optional_recorder_cannot_abort_application_under_errexit(batch_context, failure):
    sim = make_sim(batch_context, 'scf', 5)
    sim.create_directories(); sim.get_dependencies(); sim.write_inputs(); sim.send_files()
    directory = Path(sim.imremdir)
    if failure == 'missing_helper':
        Path(sim.job.recording_script).unlink()
    else:
        directory.chmod(0o500)
    try:
        env = os.environ.copy(); env['SLURM_JOB_ID'] = '123456'
        result = subprocess.run(['/bin/bash', sim.job.subfile],
                                cwd            = sim.locdir,
                                env            = env,
                                capture_output = True,
                                text           = True,
                                timeout        = 30
                                )
        assert result.returncode == 0, result.stderr
        assert json.loads(sim.result_path().read_text())['value'] == 5
    finally:
        directory.chmod(0o700)


@pytest.mark.parametrize('template', ['plain', 'hook'])
def test_custom_templates_have_explicit_optional_recording_hook(batch_context, template):
    sim = make_sim(batch_context, 'scf', 5)
    original = '#!/bin/bash\n' + ('@NEXUS_RECORD_JOB@\n' if template == 'hook' else '') + 'printf application\n'
    sim.job.template = original
    sim.create_directories(); sim.get_dependencies(); sim.write_inputs()
    script = Path(sim.locdir, sim.job.subfile).read_text()
    if template == 'plain':
        assert script == original
    else:
        assert '@NEXUS_RECORD_JOB@' not in script
        assert '/bin/sh ' in script and '|| :' in script
        assert script.index('/bin/sh ') < script.index('printf application')


def _write_receipt(sim, native, stamp):
    directory = Path(sim.imremdir); directory.mkdir(parents=True, exist_ok=True)
    fields = {'version': '1', 'machine': sim.job.machine, 'identifier': sim.identifier,
              'simulation_directory': str(Path(sim.locdir).resolve()),
              'submission_directory': str(Path(sim.job.abs_dir).resolve()),
              'job_id': str(native), 'started_at': stamp, 'record_complete': '1'}
    path = directory / f'job-{native}.started'
    path.write_text(''.join(f'{key}={value}\n' for key, value in fields.items()))
    return path


def test_manual_retry_selection_uses_history_not_numeric_job_order(batch_context):
    # Scheduler IDs can wrap, so the most recent run can have the smallest ID.
    sim = make_sim(batch_context, 'scf', 5)
    sim.process_id = 900
    _write_receipt(sim, 900, '2026-12-22T12:00:00Z')
    _write_receipt(sim, 2, '2026-12-22T12:01:00Z')
    reconcile(sim)
    assert sim.process_id == 2 and not recovery.recovery_unresolved(sim)


def test_indistinguishable_execution_history_requires_review(batch_context):
    sim = make_sim(batch_context, 'scf', 5)
    for pid in (10, 11):
        _write_receipt(sim, pid, '2026-12-22T12:00:00Z')
    previous = sim.process_id
    reconcile(sim)
    assert recovery.recovery_unresolved(sim) and sim.process_id == previous


def test_receipt_tied_with_saved_job_cannot_reverse_execution_history(batch_context):
    sim = make_sim(batch_context, 'scf', 5)
    sim.process_id = 11
    for pid in (10, 11):
        _write_receipt(sim, pid, '2026-12-22T12:00:00Z')
    previous = sim.process_id
    reconcile(sim)
    assert recovery.recovery_unresolved(sim) and sim.process_id == previous


def test_partial_or_wrong_identity_receipts_are_not_reused(batch_context):
    sim = make_sim(batch_context, 'scf', 5)
    path = _write_receipt(sim, 10, '2026-12-22T12:00:00Z')
    path.write_text(path.read_text().replace('identifier=scf', 'identifier=another'))
    reconcile(sim)
    assert sim.process_id is None and not recovery.submission_blocked(sim)
    path.write_text('version=1\n')
    reconcile(sim)
    assert sim.process_id is None and recovery.submission_blocked(sim)


def test_explicit_reset_archives_receipts_and_clears_execution_times(batch_context):
    sim = make_sim(batch_context, 'scf', 5)
    receipt = _write_receipt(sim, 10, '2026-12-22T12:00:00Z')
    sim.timestamps.submitted = '2026-12-22T11:59:59+00:00'
    sim.reset_indicators()
    assert not receipt.exists()
    assert (Path(sim.imremdir) / 'job-records.archive/reset-1' / receipt.name).is_file()
    assert 'submitted' not in sim.timestamps


def test_live_manual_retry_reactivates_failed_join_without_restarting_healthy_roots(batch_context):
    from .test_workflow_dags import read_starts, run_project
    from collections import Counter
    context = batch_context
    bad = make_sim(context, 'bad', 1, fail=True)
    healthy = make_sim(context, 'healthy', 3)
    independent = make_sim(context, 'independent', 7)
    independent.input.gate = str(context.root/'release')
    joined = make_sim(context, 'joined', 11, [(bad, 'artifact'), (healthy, 'artifact')])
    submitted = False
    def manual_retry():
        nonlocal submitted
        if bad.failed and healthy.completed() and not submitted:
            from .test_submission_recovery_integration import wait_for_distinct_execution_time
            wait_for_distinct_execution_time(Path(bad.imlocdir)/bad.sim_image)
            path = Path(bad.locdir)/bad.infile
            payload = json.loads(path.read_text()); payload.update(fail=False, seed=17)
            path.write_text(json.dumps(payload))
            subprocess.run(['sbatch', bad.job.subfile],
                           cwd            = bad.locdir,
                           capture_output = True,
                           check          = True,
                           timeout        = 30
                           )
            submitted = True
        if submitted and joined.completed():
            (context.root/'release').touch()
    try:
        run_project(context, [bad, healthy, independent, joined], on_progress=manual_retry)
        assert submitted and all(sim.completed() and not sim.failed for sim in (bad, healthy, independent, joined))
        assert json.loads(joined.result_path().read_text())['value'] == 31
        assert read_starts(context) == Counter(bad=2, healthy=1, independent=1, joined=1)
    finally:
        (context.root/'release').touch()


def test_known_id_monitoring_does_not_require_optional_metadata(batch_context, monkeypatch):
    sim = make_sim(batch_context, 'scf', 5)
    sim.create_directories()
    sim.submitted                        = True; sim.process_id = 101
    sim._submission_recovery_pending     = True
    machine = batch_context.machine
    machine.system_queue[101] = 'running'
    monkeypatch.setattr(machine, 'lookup_submissions', lambda: pytest.fail('Known active ID needs no identity query'))
    manager = ProjectManager(); manager.add_simulations(sim)
    recovery.reconcile_submissions(manager)
    assert machine.processes[101].job is sim.job
    assert not recovery.submission_blocked(sim)


def test_ambiguous_active_identity_requires_review_and_does_not_submit(batch_context, monkeypatch):
    sim = make_sim(batch_context, 'scf', 5)
    sim.create_directories(); sim.submitted = True
    sim._submission_recovery_pending        = True
    machine = batch_context.machine
    machine.system_queue.update({101: 'running', 102: 'running'})
    jobs = tuple(recovery.QueueJob(pid, str(pid), sim.identifier, str(Path(sim.job.abs_dir).resolve()),
                                   getpass.getuser()) for pid in (101, 102))
    monkeypatch.setattr(machine, 'lookup_submissions', lambda: recovery.LookupResult(recovery.LookupStatus.COMPLETE, jobs))
    independent = make_sim(batch_context, 'independent', 7)
    joined = make_sim(batch_context, 'joined', 3, [(sim, 'artifact')])
    manager = ProjectManager(); manager.add_simulations(sim, independent, joined)
    recovery.reconcile_submissions(manager)
    assert recovery.recovery_unresolved(sim)
    assert not sim.failed and not sim.block and not sim.block_subcascade
    assert len(machine.waiting)==0 and len(machine.processes)==0
    manager.progress_cascades()
    assert sim.simid not in manager.progressing_cascades
    assert independent.simid in manager.progressing_cascades
    assert independent.job.internal_id in machine.waiting
    assert not joined.submitted


@pytest.mark.parametrize('backend,variable,native', [
    ('squeue', 'SLURM_JOB_ID', '123'), ('sacct', 'SLURM_JOB_ID', '123'),
    ('qstat', 'PBS_JOBID', '123.server'), ('qstata', 'COBALT_JOBID', '123'),
    ('bjobs', 'LSB_JOBID', '123'), ('llq', 'LOADL_STEP_ID', 'host.domain.123.0'),
    ('flux jobs', 'FLUX_JOB_ID', '123'),
])
def test_recorders_preserve_scheduler_native_job_ids(batch_context, backend, variable, native):
    sim = make_sim(batch_context, 'scf', 5)
    batch_context.machine.queue_querier = backend
    sim.create_directories(); recovery.prepare_recorder(sim)
    environment = os.environ.copy(); environment[variable] = native
    result = subprocess.run(['/bin/sh', sim.job.recording_script],
                            cwd            = sim.locdir,
                            env            = environment,
                            capture_output = True,
                            text           = True,
                            timeout        = 15
                            )
    assert result.returncode == 0, result.stderr
    assert f'job_id={native}' in (Path(sim.imremdir)/f'job-{native}.started').read_text().splitlines()
    reconcile(sim)
    assert sim.process_id == 123


@pytest.mark.parametrize('status', [recovery.LookupStatus.UNAVAILABLE, recovery.LookupStatus.UNSUPPORTED])
def test_recorded_attempt_cannot_be_resubmitted_after_failed_lookup(batch_context, monkeypatch, status):
    import time
    sim = make_sim(batch_context, 'scf', 5)
    sim.create_directories(); sim.submitted = True
    sim.submission_state                    = 'attempting'
    sim._submission_recovery_pending        = True
    sim._submission_recovery_started        = time.monotonic() - 10
    machine = batch_context.machine
    machine.system_queue[101] = 'running'
    monkeypatch.setattr(machine, 'lookup_submissions', lambda: recovery.LookupResult(status, message='No verified identity'))
    manager = ProjectManager(); manager.add_simulations(sim)
    recovery.reconcile_submissions(manager)
    assert recovery.recovery_unresolved(sim)
    assert sim.process_id is None and len(machine.waiting)==0 and len(machine.processes)==0
    assert not sim.failed and not sim.block and not sim.block_subcascade


def test_actual_flux_adapter_records_and_normalizes_native_ids(flux_context, monkeypatch):
    sim = make_sim(flux_context, 'scf', 5)
    assert flux_context.machine.queue_querier == 'flux jobs'
    sim.create_directories(); recovery.prepare_recorder(sim)
    environment = os.environ.copy(); environment['FLUX_JOB_ID'] = 'f123'
    result = subprocess.run(['/bin/sh', sim.job.recording_script],
                            cwd            = sim.locdir,
                            env            = environment,
                            capture_output = True,
                            text           = True,
                            timeout        = 15
                            )
    assert result.returncode == 0
    commands = []
    def convert(command):
        commands.append(command)
        return '123\n', '', 0
    monkeypatch.setattr('nexus.machines.execute', convert)
    reconcile(sim)
    assert sim.process_id == 123
    assert commands == ['flux job id --to=dec f123']


def test_actual_flux_retry_ignores_terminal_history(flux_context, monkeypatch):
    sim = make_sim(flux_context, 'scf', 5)
    sim.create_directories()
    machine = flux_context.machine
    output = json.dumps({'jobs': [
        {'id': pid, 'name': sim.identifier, 'cwd': str(Path(sim.job.abs_dir).resolve()),
         'userid': os.getuid(), 'state': state} for pid, state in ((101, 64), (102, 16))]})
    machine.query_queue(out=output)
    assert dict(machine.system_queue) == {101: 'complete', 102: 'running'}
    commands = []
    def query(command):
        commands.append(command)
        return output, '', 0
    monkeypatch.setattr('nexus.machines.execute', query)
    sim.process_id                                                              = 101; sim.submitted                                         = True; sim.finished                    = True; sim.failed = True
    sim._submission_recovery_pending                                            = True
    manager = ProjectManager(); manager.add_simulations(sim)
    recovery.reconcile_submissions(manager)
    assert sim.process_id == sim.job.system_id == 102
    assert not sim.failed and not sim.finished and not recovery.submission_blocked(sim)
    assert machine.processes[102].job is sim.job
    assert len(commands) == 1 and commands[0].startswith('flux jobs --json')


def test_actual_flux_terminal_history_is_not_active_ambiguity(flux_context):
    # Flux can list completed jobs even when there is no active job to adopt.
    machine = flux_context.machine
    machine.query_queue(out=json.dumps({'jobs': [{'id': 101, 'state': 64}]}))
    def unexpected(command):
        pytest.fail('Completed-only queue needs no active identity lookup: ' + command)
    result = recovery.lookup_submissions(machine, unexpected)
    assert result.status is recovery.LookupStatus.COMPLETE and result.jobs == ()
    assert dict(machine.system_queue) == {101: 'complete'}
