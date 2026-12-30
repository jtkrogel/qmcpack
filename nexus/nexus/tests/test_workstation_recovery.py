"""Actual survivor/dead-process recovery and independently checked PID identity."""
from collections import Counter
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

from nexus import workstation_recovery as recovery
from .test_workflow_dags import make_sim, workflow_context
from .workflow_support import starts, wait_for


def identity(pid=101, **changes):
    result = dict(recovery.host_identity(),
                  pid     = pid,
                  start   = '42',
                  uid     = os.getuid(),
                  parent  = 1,
                  cwd     = '/unused',
                  command = ['unused'],
                  cores   = 4
                  )
    result.update(changes)
    return result


def test_reused_pid_cannot_be_attached(workflow_context, monkeypatch):
    # After an interruption the OS can assign the saved PID to an unrelated process.
    sim = make_sim(workflow_context, 'A', 1); sim.create_directories()
    sim.submitted                        = True; sim.process_id = 101
    sim.process_identity                 = identity()
    monkeypatch.setattr(recovery, 'observe_process', lambda pid: identity(start='99'))
    assert not recovery.restore(sim)
    assert len(workflow_context.machine.processes)==0


def test_foreign_host_is_not_treated_as_the_local_pid(workflow_context, monkeypatch):
    sim = make_sim(workflow_context, 'A', 1); sim.create_directories()
    sim.process_id                             = 101; sim.process_identity = identity(host='different-host', boot='another-boot')
    monkeypatch.setattr(recovery, 'observe_process', lambda pid: pytest.fail('Foreign-host PID inspected locally'))
    assert not recovery.restore(sim)
    assert len(workflow_context.machine.processes)==0


def test_hostname_change_does_not_reject_a_verified_local_process(workflow_context, monkeypatch):
    sim = make_sim(workflow_context, 'A', 1); sim.create_directories()
    sim.process_id                             = 101; sim.process_identity = identity(host='old-hostname')
    monkeypatch.setattr(recovery, 'observe_process', lambda pid: identity())
    assert recovery.restore(sim)
    assert workflow_context.machine.processes[101].job is sim.job


@pytest.mark.parametrize('blocked', [False, True])
@pytest.mark.parametrize('complete', [False, True])
def test_copied_workstation_state_never_requires_the_former_host(
        workflow_context, monkeypatch, blocked, complete):
    context = workflow_context
    sim = make_sim(context, 'A', 5); sim.create_directories()
    sim.get_dependencies(); sim.write_inputs(); sim.send_files()
    sim.submitted        = True
    sim.process_id       = 2**30
    sim.process_identity = identity(pid=sim.process_id, host='former-workstation', boot='different-boot')
    if complete:
        with (Path(sim.locdir)/sim.outfile).open('w') as out, (Path(sim.locdir)/sim.errfile).open('w') as err:
            subprocess.run([sys.executable, str(Path(__file__).with_name('workflow_worker.py')),
                            sim.infile, sim.result_path().name],
                           cwd     = sim.locdir,
                           stdout  = out,
                           stderr  = err,
                           check   = True,
                           timeout = 30
                           )
    sim.save_image()
    sim.block = blocked
    sim.reconstruct_cascade()
    if blocked:
        assert len(context.machine.processes)==0 and len(context.machine.waiting)==0
        assert not sim.finished and not sim.job.finished
    else:
        from .test_workflow_dags import run_project
        run_project(context, [sim])
        assert sim.completed() and not sim.failed
        assert Counter(event['label'] for event in starts(context.root)) == Counter(A=1)


def test_recovered_processes_reserve_original_cores_and_do_not_use_waitpid(workflow_context, monkeypatch):
    sim = make_sim(workflow_context, 'A', 1); sim.create_directories(); sim.submitted = True
    sim.process_id                                                                    = 101; sim.process_identity                                        = identity()
    monkeypatch.setattr(recovery, 'observe_process', lambda pid: identity())
    assert recovery.restore(sim)
    machine = workflow_context.machine
    assert sim.job.cores == 1 and machine.processes[101].cores == 4
    pending = make_sim(workflow_context, 'B', 2)
    pending.create_directories(); pending.get_dependencies(); pending.write_inputs(); pending.send_files(); pending.submit()
    monkeypatch.setattr(machine, 'submit_job', lambda job: pytest.fail('Oversubscribed original process resources'))
    machine.submit_jobs()
    assert pending.job.internal_id in machine.waiting
    monkeypatch.setattr('nexus.machines.observe_process', lambda pid: identity())
    monkeypatch.setattr(os, 'waitpid', lambda *args: pytest.fail('Tried waiting on a previous controller child'))
    machine.query_queue()
    assert not sim.job.finished
    monkeypatch.setattr('nexus.machines.observe_process', lambda pid: None)
    machine.query_queue()
    assert sim.job.finished and len(machine.processes)==0


def test_zombie_is_not_a_running_execution(tmp_path):
    if not Path('/proc/self/stat').is_file():
        pytest.skip('Linux zombie observation')
    child = subprocess.Popen([sys.executable, '-c', 'pass'])
    try:
        path = Path('/proc')/str(child.pid)/'stat'
        wait_for(lambda: path.read_text().rsplit(')', 1)[1].split()[0] == 'Z', timeout=15)
        assert recovery.observe_process(child.pid) is None
    finally:
        child.wait(timeout=15)


def test_posix_process_observation_fallback(monkeypatch):
    monkeypatch.setattr(Path, 'is_file', lambda path: False)
    monkeypatch.setattr(subprocess, 'run', lambda *args, **kwargs: SimpleNamespace(
        returncode = 0,
        stdout     = f'S Tue Dec 22 16:00:00 2026 {os.getuid()} /usr/bin/app input.in\n',
        stderr     = ''
        ))
    observed = recovery.observe_process(101)
    assert observed['pid'] == 101 and observed['command'] == ['/usr/bin/app', 'input.in']
    assert observed['start'] == 'Tue Dec 22 16:00:00 2026'


def test_unreadable_environment_does_not_erase_the_execution_tag(workflow_context, monkeypatch):
    sim = make_sim(workflow_context, 'A', 1); sim.create_directories()
    recovery.checkpoint(sim, 'attempting', directory=str(workflow_context.root))
    token = sim.process_identity['execution_id']
    monkeypatch.setattr(recovery, 'observe_process', lambda pid: identity(execution_id=None))
    recovery.checkpoint(sim, 'accepted', 101, directory=str(workflow_context.root))
    assert sim.process_identity['execution_id'] == token


def test_legacy_pid_can_identify_an_execed_mpi_launcher(workflow_context, monkeypatch):
    sim = make_sim(workflow_context, 'A', 1)
    sim.job.app_props = {'serial', 'mpi'}
    sim.job.serial    = False
    launcher = '/usr/bin/test-mpi'
    monkeypatch.setattr(shutil, 'which', lambda name, **kwargs: launcher if name == 'mpirun' else name)
    command = shlex.split(sim.job.run_command('mpirun', serial=False))
    assert command[0] == 'mpirun'
    command[0] = launcher
    observed = identity(cwd=os.path.realpath(sim.job.abs_dir), command=command)
    assert recovery.matches_job(sim.job, observed)


def test_unknown_legacy_core_request_is_reserved_conservatively(workflow_context, monkeypatch):
    sim = make_sim(workflow_context, 'A', 1); sim.create_directories()
    sim.process_id                                                   = 101; sim.process_identity                       = None; sim.submitted = True
    observed = identity(cwd=os.path.realpath(sim.job.abs_dir), command=shlex.split(sim.job.app_command))
    observed.pop('cores')
    monkeypatch.setattr(recovery, 'observe_process', lambda pid: observed)
    assert recovery.restore(sim)
    assert workflow_context.machine.processes[101].cores == workflow_context.machine.cores


def test_foreign_uid_does_not_require_reading_private_process_data(monkeypatch):
    original_stat, original_read = Path.stat, Path.read_text
    monkeypatch.setattr(Path, 'stat', lambda path, *args, **kwargs:
        SimpleNamespace(st_uid=os.getuid()+1) if str(path) == '/proc/101'
        else original_stat(path, *args, **kwargs))
    monkeypatch.setattr(Path, 'read_text', lambda path, *args, **kwargs:
        '101 (other-user) '+ ' '.join(['S', '1']+['0']*17+['42'])
        if str(path) == '/proc/101/stat' else original_read(path, *args, **kwargs))
    monkeypatch.setattr(Path, 'read_bytes', lambda path: pytest.fail('Read foreign private process data'))
    if not Path('/proc/self/stat').is_file():
        pytest.skip('Linux proc identity')
    observed = recovery.observe_process(101)
    assert observed['uid'] == os.getuid()+1
    assert not recovery.matches_job(SimpleNamespace(), observed)


def test_posix_fallback_observes_a_real_process(monkeypatch):
    original = Path.is_file
    monkeypatch.setattr(Path, 'is_file', lambda path:
        False if str(path) == '/proc/self/stat' else original(path))
    observed = recovery.observe_process(os.getpid())
    assert observed['pid'] == os.getpid() and observed['uid'] == os.getuid()
    assert len(observed['start'])>0 and len(observed['command'])>0


def test_process_replacement_during_observation_is_not_a_candidate(monkeypatch):
    if not Path('/proc/self/stat').is_file():
        pytest.skip('Linux proc identity')
    original = Path.read_text
    target = Path('/proc')/str(os.getpid())/'stat'
    reads = 0
    def read(path, *args, **kwargs):
        nonlocal reads
        value = original(path, *args, **kwargs)
        if path == target:
            reads += 1
            if reads == 2:
                prefix, suffix = value.rsplit(')', 1)
                fields = suffix.split()
                fields[19] = str(int(fields[19])+1)
                return prefix+') '+' '.join(fields)
        return value
    monkeypatch.setattr(Path, 'read_text', read)
    assert recovery.observe_process(os.getpid()) is None


def test_departure_alone_is_not_success_evidence(workflow_context, monkeypatch):
    sim = make_sim(workflow_context, 'A', 1); sim.create_directories()
    (Path(sim.locdir)/sim.outfile).write_text('partial application output\n')
    # Bind the normal subclass contract to each checking instance.
    def check_sim_status(self):
        self.finished = self.job.finished
        self.failed   = False
    monkeypatch.setattr(type(sim), 'check_sim_status', check_sim_status)
    assert not recovery.outputs_complete(sim)
    assert not sim.finished and not sim.job.finished


def test_completion_probe_cannot_restart_or_move_a_real_pwscf_attempt(workflow_context):
    # Some status checks move files for an automatic restart. Merely
    # inspecting old output must leave it intact.
    from nexus.developer import obj
    from nexus.machines import job
    from nexus.pwscf import Pwscf
    from nexus.pwscf_input import PwscfInput
    input = PwscfInput(); input.control = obj(restart_mode='from_scratch')
    sim = Pwscf(
                identifier  = 'pw',
                path        = 'pw',
                input       = input,
                restartable = True,
                job         = job(machine=workflow_context.machine.name, cores=1, serial=True)
                )
    sim.create_directories(); sim.setup = sim.sent_files = sim.submitted = True
    stdout, stderr = Path(sim.locdir)/sim.outfile, Path(sim.locdir)/sim.errfile
    stdout.write_text('Maximum CPU time exceeded\nJOB DONE\n'); stderr.write_text('')
    before = stdout.read_bytes(), stderr.read_bytes()
    assert not recovery.outputs_complete(sim)
    assert stdout.is_file() and stderr.is_file()
    assert (stdout.read_bytes(), stderr.read_bytes()) == before
    assert sim.input.control.restart_mode == 'from_scratch'
    assert sim.setup and sim.sent_files and sim.submitted and not sim.finished
    assert not list(Path(sim.locdir).glob('pw_attempt*'))


def test_dead_workstation_attempt_restarts_and_feeds_its_consumer(workflow_context, monkeypatch):
    from nexus.simulation import Simulation
    from .test_workflow_dags import run_project
    context = workflow_context
    old = make_sim(context, 'A', 5)
    old.create_directories(); old.get_dependencies(); old.write_inputs(); old.send_files()
    old.submitted                                                      = True; old.process_id                               = 2**30; old.submission_state = 'accepted'
    old.process_identity = identity(
                                    pid          = old.process_id,
                                    execution_id = 'stopped-worker',
                                    cwd          = old.locdir,
                                    command      = shlex.split(old.job.app_command)
                                    )
    old.save_image()
    Simulation.clear_all_sims()
    a = make_sim(context, 'A', 5)
    b = make_sim(context, 'B', 3, [(a, 'value', 'artifact')])
    monkeypatch.setattr(recovery, 'observe_process', lambda pid: None)
    run_project(context, [a, b])
    assert a.completed() and b.completed() and not a.failed and not b.failed
    assert a.process_id != old.process_id
    assert Counter(e['label'] for e in starts(context.root)) == Counter(A=1, B=1)
    assert json.loads(b.result_path().read_text())['value'] == 13
