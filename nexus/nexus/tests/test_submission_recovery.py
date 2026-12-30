"""Submission identity, optional shell recording, and checkpoint compatibility.

PBS/LSF/LoadLeveler fixtures follow the cited vendor formats; queue working
directory fields deliberately differ from execution/output directories.
No host scheduler or scientific executable is invoked."""

import getpass
import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from .. import submission_recovery as recovery
from ..machines import FluxMachine, Machine
from ..project_manager import ProjectManager
from . import NexusTestOrder
from .workflow_support import make_sim, wait_for_distinct_execution_time

pytestmark = pytest.mark.order(NexusTestOrder.PROJECT_MANAGER)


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
#end def flux_context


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
#end def parse_identity


def test_slurm_path_spaces():
    rows = parse_identity('squeue', '101|long_simulation_name|/scratch/directory with spaces|user1\n')
    assert rows == (recovery.QueueJob(101, '101', 'long_simulation_name',
                                      '/scratch/directory with spaces', 'user1'),)
#end def test_slurm_path_spaces


def test_invalid_slurm_identity():
    """Malformed rows cannot establish that a job has left the queue."""
    for output in ('malformed', '1|name|/path', '1|name|relative|user1',
                   'bad|name|/path|user1', '1||/path|user1'):
        with pytest.raises(ValueError):
            parse_identity('squeue', output)
#end def test_invalid_slurm_identity


def test_pbs_wrapping():
    """A wrapped working directory must still match the run, even when execution uses
    node-local storage.
    """
    job, = parse_identity('qstat', PBS_LONG)
    assert job.system_id == 13 and job.native_id == '13.host1'
    assert job.name == 'long_simulation_name'
    assert job.directory == '/scratch/long_directory with spaces'
    assert job.user == 'user1'
#end def test_pbs_wrapping


def test_pbs_variable_wrapping():
    output = PBS_LONG.replace('PBS_O_HOST=host2,PBS_O_WORKDIR=',
                              'PBS_O_HOST=host2,\n\tPBS_O_WORKDIR=')
    job, = parse_identity('qstat', output)
    assert job.directory == '/scratch/long_directory with spaces'
#end def test_pbs_variable_wrapping


def test_pbs_json():
    output = json.dumps({'Jobs': {'13.host1': {
        'Job_Name': 'scf', 'Job_Owner': 'user1@host2', 'job_state': 'Q',
        'Variable_List': {'PBS_O_WORKDIR': '/scratch/source'}, 'jobdir': '/node/local'}}})
    job, = parse_identity('qstat', output)
    assert job.directory == '/scratch/source'
#end def test_pbs_json


def test_pbs_missing_directory():
    with pytest.raises((ValueError, KeyError)):
        parse_identity('qstat', PBS_LONG.replace('PBS_O_WORKDIR=', 'EXECUTION_DIR='))
#end def test_pbs_missing_directory


def test_lsf_identity():
    job, = parse_identity('bjobs', LSF_LONG)
    assert job.system_id == 135 and job.name == 'long_simulation_name'
    assert job.directory == '/scratch/directory with spaces'
#end def test_lsf_identity


def test_lsf_missing_directory():
    """The specified working directory cannot substitute for the submission directory."""
    text = LSF_LONG.replace('CWD </scratch/directory with spaces>,', '')
    with pytest.raises(ValueError, match='CWD'):
        parse_identity('bjobs', text)
#end def test_lsf_missing_directory


def test_loadleveler_identity():
    job, = parse_identity('llq', LL_LONG)
    assert job.native_id == 'll6.pok.ibm.com.2.0' and job.system_id == 2
    assert job.directory == '/scratch/directory with spaces'
#end def test_loadleveler_identity


def test_flux_identity():
    output = json.dumps({'jobs': [{'id': 101, 'name': 'scf', 'cwd': '/scratch/source',
                                 'userid': os.getuid()}]})
    job, = parse_identity('flux jobs', output)
    assert job.system_id == 101 and job.directory == '/scratch/source'
    assert job.user == getpass.getuser()
#end def test_flux_identity


def test_scalar_job_ids():
    for backend in ('squeue', 'sacct', 'qstata', 'bjobs', 'flux jobs'):
        assert recovery.scalar_job_id(backend, '123') == 123
    assert recovery.scalar_job_id('qstat', '123.server') == 123
    assert recovery.scalar_job_id('llq', 'host.domain.123.0') == 123
#end def test_scalar_job_ids


def test_invalid_job_ids():
    for native in ('123[1].server', '123_[1-4]', 'not-a-job', '0'):
        with pytest.raises(ValueError):
            recovery.scalar_job_id('qstat', native)
#end def test_invalid_job_ids


def test_empty_snapshot(batch_context, monkeypatch):
    def no_username():
        raise OSError('local account unavailable')
    monkeypatch.setattr(getpass, 'getuser', no_username)
    machine = batch_context.machine
    machine.user = None
    def unexpected(command):
        pytest.fail('Empty valid queue should not require metadata: ' + command)
    result = recovery.lookup_submissions(machine, unexpected)
    assert result.status is recovery.LookupStatus.COMPLETE and result.jobs == ()
    machine.system_queue[101] = 'running'
    result = recovery.lookup_submissions(machine, unexpected)
    assert result.status is recovery.LookupStatus.UNAVAILABLE, \
        'Missing user information cannot rule out existing submissions'
#end def test_empty_snapshot


@pytest.mark.parametrize('mode', ['command_error', 'malformed', 'unsupported', 'partial'])
def test_lookup_failure(batch_context, mode):
    """An unavailable queue observation is different from a confirmed empty queue."""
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
    assert result.status is expected, \
        'A failed identity lookup cannot establish that resubmission is safe'
    assert dict(machine.system_queue) == previous
#end def test_lookup_failure


@pytest.mark.parametrize('backend,output', [('qstat', '[]'), ('flux jobs', '[]'),
    ('qstat', '{"Jobs":{"101.server":{"Job_Owner":null}}}')])
def test_invalid_identity(batch_context, backend, output):
    machine = batch_context.machine
    machine.queue_querier = backend
    machine.system_queue[101] = 'running'
    result = recovery.lookup_submissions(machine, lambda command: (output, '', 0))
    assert result.status is recovery.LookupStatus.UNAVAILABLE, \
        'An unreadable identity response cannot rule out a duplicate job'
    assert dict(machine.system_queue) == {101: 'running'}
#end def test_invalid_identity


def reconcile(sim):
    sim.create_directories()
    sim._submission_recovery_pending = True
    manager = ProjectManager()
    manager.add_simulations(sim)
    recovery.reconcile_submissions(manager)
#end def reconcile


def test_directory_alias(batch_context, monkeypatch):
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
    assert sim.process_id == 1 and not sim.job.finished, \
        'Equivalent directory paths must identify the same active submission'
#end def test_directory_alias


def _run_helper(sim, native='123456'):
    env = os.environ.copy(); env['SLURM_JOB_ID'] = native
    return subprocess.run(['/bin/sh', sim.job.recording_script],
                          env            = env,
                          cwd            = sim.locdir,
                          capture_output = True,
                          text           = True,
                          timeout        = 15
                          )
#end def _run_helper


def test_receipt_creation(batch_context):
    sim = make_sim(batch_context, 'scf', 5)
    sim.create_directories()
    recovery.prepare_recorder(sim)
    result = _run_helper(sim)
    assert result.returncode == 0, result.stderr
    reconcile(sim)
    assert sim.process_id == 123456, \
        'A start record must recover the job ID lost when Nexus stopped'
    assert len(list(Path(sim.imremdir).glob('*.tmp.*'))) == 0
#end def test_receipt_creation


@pytest.mark.parametrize('failure', ['missing_helper', 'unwritable_directory'])
def test_recorder_failure(batch_context, failure):
    """Optional receipt recording must not abort a script using set -e."""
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
#end def test_recorder_failure


@pytest.mark.parametrize('template', ['plain', 'hook'])
def test_template_hook(batch_context, template):
    sim = make_sim(batch_context, 'scf', 5)
    original = '#!/bin/bash\n' + ('@NEXUS_RECORD_JOB@\n' if template == 'hook' else '') + 'printf application\n'
    sim.job.template = original
    sim.create_directories(); sim.get_dependencies(); sim.write_inputs()
    script = Path(sim.locdir, sim.job.subfile).read_text()
    if template == 'plain':
        assert script == original, \
            'Leave custom submission scripts without a recording hook unchanged'
    else:
        assert '@NEXUS_RECORD_JOB@' not in script
        assert '/bin/sh ' in script and '|| :' in script
        assert script.index('/bin/sh ') < script.index('printf application'), \
            'Record the job before the application can finish while Nexus is absent'
#end def test_template_hook


def _write_receipt(sim, native, stamp):
    directory = Path(sim.imremdir); directory.mkdir(parents=True, exist_ok=True)
    fields = {'version': '1', 'machine': sim.job.machine, 'identifier': sim.identifier,
              'simulation_directory': str(Path(sim.locdir).resolve()),
              'submission_directory': str(Path(sim.job.abs_dir).resolve()),
              'job_id': str(native), 'started_at': stamp, 'record_complete': '1'}
    path = directory / f'job-{native}.started'
    path.write_text(''.join(f'{key}={value}\n' for key, value in fields.items()))
    return path
#end def _write_receipt


def test_retry_order(batch_context):
    """A manual retry can have a smaller scheduler ID than the original job."""
    sim = make_sim(batch_context, 'scf', 5)
    sim.process_id = 900
    _write_receipt(sim, 900, '2026-12-22T12:00:00Z')
    _write_receipt(sim, 2, '2026-12-22T12:01:00Z')
    reconcile(sim)
    assert sim.process_id == 2, \
        'Scheduler IDs can wrap. Adopt the latest execution by start time'
    assert not recovery.recovery_unresolved(sim), \
        'The newer start uniquely identifies the retry so monitoring can resume'
#end def test_retry_order


def test_ambiguous_history(batch_context):
    """Leave indistinguishable retries for the user to resolve."""
    sim = make_sim(batch_context, 'scf', 5)
    for pid in (10, 11):
        _write_receipt(sim, pid, '2026-12-22T12:00:00Z')
    previous = sim.process_id
    reconcile(sim)
    assert recovery.recovery_unresolved(sim), \
        'Equally recent attempts require review before another submission'
    assert sim.process_id == previous, \
        'An ambiguous retry must not replace the saved job ID'
#end def test_ambiguous_history


def test_tied_receipts(batch_context):
    """Equal timestamps cannot establish that a different job ran later."""
    sim = make_sim(batch_context, 'scf', 5)
    sim.process_id = 11
    for pid in (10, 11):
        _write_receipt(sim, pid, '2026-12-22T12:00:00Z')
    previous = sim.process_id
    reconcile(sim)
    assert recovery.recovery_unresolved(sim) and sim.process_id == previous, \
        'A tied timestamp cannot prove which run produced the current files'
#end def test_tied_receipts


def test_invalid_receipts(batch_context):
    sim = make_sim(batch_context, 'scf', 5)
    path = _write_receipt(sim, 10, '2026-12-22T12:00:00Z')
    path.write_text(path.read_text().replace('identifier=scf', 'identifier=another'))
    reconcile(sim)
    assert sim.process_id is None and not recovery.submission_blocked(sim), \
        'Ignore start records belonging to a different simulation'
    path.write_text('version=1\n')
    reconcile(sim)
    assert sim.process_id is None and recovery.submission_blocked(sim), \
        'An incomplete start record must not authorize either adoption or resubmission'
#end def test_invalid_receipts


def test_reset_receipts(batch_context):
    sim = make_sim(batch_context, 'scf', 5)
    receipt = _write_receipt(sim, 10, '2026-12-22T12:00:00Z')
    sim.timestamps.submitted = '2026-12-22T11:59:59+00:00'
    sim.exited_queue = sim.timed_out = True
    sim.reset_indicators()
    assert not sim.exited_queue and not sim.timed_out, \
        'A reset must clear the previous timeout along with its timestamp'
    assert not receipt.exists(), \
        'A reset must prevent the next run from adopting a previous execution'
    assert (Path(sim.imremdir) / 'job-records.archive/reset-1' / receipt.name).is_file(), \
        'Keep earlier execution records available for inspection after a reset'
    assert 'submitted' not in sim.timestamps
#end def test_reset_receipts


def test_live_join_retry(batch_context):
    """A manual retry should revive the join without rerunning healthy roots."""
    from collections import Counter

    from .workflow_support import read_starts, run_project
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
            wait_for_distinct_execution_time(Path(bad.imlocdir)/bad.sim_image)
            path = Path(bad.locdir)/bad.infile
            payload = json.loads(path.read_text()); payload.update(fail=False, seed=17)
            path.write_text(json.dumps(payload))
            subprocess.run(['sbatch', bad.job.subfile],
                           cwd            = bad.locdir,
                           stdout         = subprocess.PIPE,
                           check          = True,
                           timeout        = 30
                           )
            submitted = True
        if submitted and joined.completed():
            (context.root/'release').touch()
    try:
        run_project(context, [bad, healthy, independent, joined], on_progress=manual_retry)
        assert submitted, \
            'The test must submit a manual repair before checking join recovery'
        assert all(sim.completed() and not sim.failed for sim in (bad, healthy, independent, joined)), \
            'The new submission must unblock the join without disrupting independent work'
        assert json.loads(joined.result_path().read_text())['value'] == 31, \
            'The join must consume the repaired result rather than the failed attempt'
        assert read_starts(context) == Counter(bad=2, healthy=1, independent=1, joined=1), \
            'Only the failed producer should run again when a manual retry revives a join'
    finally:
        (context.root/'release').touch()
#end def test_live_join_retry


def test_known_job_id(batch_context, monkeypatch):
    """Existing scheduler IDs remain usable without optional identity queries."""
    sim = make_sim(batch_context, 'scf', 5)
    sim.create_directories()
    sim.submitted                        = True; sim.process_id = 101
    sim._submission_recovery_pending     = True
    machine = batch_context.machine
    machine.system_queue[101] = 'running'
    monkeypatch.setattr(machine, 'lookup_submissions', lambda: pytest.fail('Known active ID needs no identity query'))
    manager = ProjectManager(); manager.add_simulations(sim)
    recovery.reconcile_submissions(manager)
    assert machine.processes[101].job is sim.job, \
        'A saved job ID is enough to resume monitoring without optional metadata'
    assert not recovery.submission_blocked(sim)
#end def test_known_job_id


def test_ambiguous_jobs(batch_context, monkeypatch):
    """Avoid duplicate submission when several active jobs match."""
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
    assert recovery.recovery_unresolved(sim), \
        'Multiple matching jobs require review to avoid adopting the wrong execution'
    assert not sim.failed and not sim.block and not sim.block_subcascade, \
        'Uncertain ownership must not become a permanent failure or user block'
    assert len(machine.waiting) == 0, \
        'Do not submit another job while several executions match'
    assert len(machine.processes) == 0, 'Do not adopt an arbitrary matching job'
    manager.progress_cascades()
    assert sim.simid not in manager.progressing_cascades
    assert independent.simid in manager.progressing_cascades
    assert independent.job.internal_id in machine.waiting, \
        'Ambiguity in one branch must not stall unrelated calculations'
    assert not joined.submitted, \
        "A consumer must wait until the producer's identity is resolved"
#end def test_ambiguous_jobs


@pytest.mark.parametrize('backend,variable,native', [
    ('squeue', 'SLURM_JOB_ID', '123'), ('sacct', 'SLURM_JOB_ID', '123'),
    ('qstat', 'PBS_JOBID', '123.server'), ('qstata', 'COBALT_JOBID', '123'),
    ('bjobs', 'LSB_JOBID', '123'), ('llq', 'LOADL_STEP_ID', 'host.domain.123.0'),
    ('flux jobs', 'FLUX_JOB_ID', '123'),
])
def test_native_job_ids(batch_context, backend, variable, native):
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
#end def test_native_job_ids


@pytest.mark.parametrize('status', [recovery.LookupStatus.UNAVAILABLE, recovery.LookupStatus.UNSUPPORTED])
def test_failed_attempt_lookup(batch_context, monkeypatch, status):
    """An unresolved submission may already have reached the scheduler."""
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
    assert recovery.recovery_unresolved(sim), \
        'An inconclusive lookup must not trigger a duplicate scheduler submission'
    assert sim.process_id is None and len(machine.waiting) == 0 and len(machine.processes) == 0
    assert not sim.failed and not sim.block and not sim.block_subcascade, \
        'Losing scheduler contact must not permanently block a later recovery'
#end def test_failed_attempt_lookup


def test_flux_job_ids(flux_context, monkeypatch):
    """The identifier in a Flux start record must match the queue representation."""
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
    assert result.returncode == 0, result.stderr
    commands = []
    def convert(command):
        commands.append(command)
        return '123\n', '', 0
    monkeypatch.setattr('nexus.machines.execute', convert)
    reconcile(sim)
    assert sim.process_id == 123
    assert commands == ['flux job id --to=dec f123']
#end def test_flux_job_ids


def test_flux_retry(flux_context, monkeypatch):
    """Ignore finished jobs when locating the current Flux retry."""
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
    assert sim.process_id == sim.job.system_id == 102, \
        'Adopt the active Flux retry even when older completed jobs still match'
    assert not sim.failed and not sim.finished and not recovery.submission_blocked(sim)
    assert machine.processes[102].job is sim.job
    assert len(commands) == 1 and commands[0].startswith('flux jobs --json')
#end def test_flux_retry


def test_flux_history(flux_context):
    """Flux can list completed jobs even when there is no active job to adopt."""
    machine = flux_context.machine
    machine.query_queue(out=json.dumps({'jobs': [{'id': 101, 'state': 64}]}))
    def unexpected(command):
        pytest.fail('Completed-only queue needs no active identity lookup: ' + command)
    result = recovery.lookup_submissions(machine, unexpected)
    assert result.status is recovery.LookupStatus.COMPLETE and result.jobs == (), \
        'Completed Flux history must not make a future submission ambiguous'
    assert dict(machine.system_queue) == {101: 'complete'}
#end def test_flux_history
