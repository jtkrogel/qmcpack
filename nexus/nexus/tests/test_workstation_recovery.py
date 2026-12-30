"""Actual survivor/dead-process recovery and independently checked PID identity."""

import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

from .. import workstation_recovery as recovery
from . import NexusTestOrder
from .workflow_support import (
    make_sim,
    read_simulation_state,
    start_driver,
    starts,
    stop_owned_processes,
    wait_for,
)

pytestmark = pytest.mark.order(NexusTestOrder.PROJECT_MANAGER)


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
#end def identity


def test_reused_pid(workflow_context, monkeypatch):
    """After an interruption the OS can assign the saved PID to an unrelated process."""
    sim = make_sim(workflow_context, 'A', 1); sim.create_directories()
    sim.submitted                        = True; sim.process_id = 101
    sim.process_identity                 = identity()
    monkeypatch.setattr(recovery, 'observe_process', lambda pid: identity(start='99'))
    assert not recovery.restore(sim), \
        'A recycled PID must not make Nexus wait for an unrelated process'
    assert len(workflow_context.machine.processes) == 0
#end def test_reused_pid


def test_foreign_host(workflow_context, monkeypatch):
    """The same PID on another workstation can belong to unrelated work."""
    sim = make_sim(workflow_context, 'A', 1); sim.create_directories()
    sim.process_id                             = 101; sim.process_identity = identity(host='different-host', boot='another-boot')
    monkeypatch.setattr(recovery, 'observe_process', lambda pid: pytest.fail('Foreign-host PID inspected locally'))
    assert not recovery.restore(sim), \
        'A PID copied from another host cannot identify a local calculation by itself'
    assert len(workflow_context.machine.processes) == 0
#end def test_foreign_host


def test_hostname_change(workflow_context, monkeypatch):
    """A changed hostname alone cannot disqualify a verified live process."""
    sim = make_sim(workflow_context, 'A', 1); sim.create_directories()
    sim.process_id       = 101
    sim.process_identity = identity(host='old-hostname')
    monkeypatch.setattr(recovery, 'observe_process', lambda pid: identity())
    assert recovery.restore(sim), \
        'A hostname change must not cause a verified surviving job to run twice'
    assert workflow_context.machine.processes[101].job is sim.job
#end def test_hostname_change


@pytest.mark.parametrize('blocked', [False, True])
@pytest.mark.parametrize('complete', [False, True])
def test_copied_state(workflow_context, monkeypatch, blocked, complete):
    """A new workstation can reuse complete output or rerun interrupted work."""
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
        assert len(context.machine.processes) == 0 and len(context.machine.waiting) == 0, \
            'A blocked stage copied from another workstation must stay inactive'
        assert not sim.finished and not sim.job.finished
    else:
        from .workflow_support import run_project
        run_project(context, [sim])
        assert sim.completed() and not sim.failed, \
            'Resume incomplete work locally or reuse its completed output after transfer'
        assert Counter(event['label'] for event in starts(context.root)) == Counter(A=1), (
            'A workstation transfer must neither duplicate completed work nor '
            'skip lost work'
            )
#end def test_copied_state


def test_reserved_cores(workflow_context, monkeypatch):
    """A surviving job still uses the resources of its original launch."""
    sim = make_sim(workflow_context, 'A', 1); sim.create_directories(); sim.submitted = True
    sim.process_id                                                                    = 101; sim.process_identity                                        = identity()
    monkeypatch.setattr(recovery, 'observe_process', lambda pid: identity())
    assert recovery.restore(sim)
    machine = workflow_context.machine
    assert sim.job.cores == 1, 'Adoption must preserve the current core request'
    assert machine.processes[101].cores == 4, \
        'Reserve all four cores still in use by the original process'
    pending = make_sim(workflow_context, 'B', 2)
    pending.create_directories(); pending.get_dependencies(); pending.write_inputs(); pending.send_files(); pending.submit()
    monkeypatch.setattr(machine, 'submit_job', lambda job: pytest.fail('Oversubscribed original process resources'))
    machine.submit_jobs()
    assert pending.job.internal_id in machine.waiting
    monkeypatch.setattr('nexus.machines.observe_process', lambda pid: identity())
    monkeypatch.setattr(os, 'waitpid', lambda *args: pytest.fail('Tried waiting on a previous controller child'))
    machine.query_queue()
    assert not sim.job.finished, \
        'A process started by a previous controller may still be running'
    monkeypatch.setattr('nexus.machines.observe_process', lambda pid: None)
    machine.query_queue()
    assert sim.job.finished and len(machine.processes) == 0
#end def test_reserved_cores


def test_zombie_process(tmp_path):
    if not Path('/proc/self/stat').is_file():
        pytest.skip('Linux zombie observation')
    child = subprocess.Popen([sys.executable, '-c', 'pass'])
    try:
        path = Path('/proc')/str(child.pid)/'stat'
        wait_for(lambda: path.read_text().rsplit(')', 1)[1].split()[0] == 'Z',
                 f'child {child.pid} to exit and become a zombie', timeout=15)
        assert recovery.observe_process(child.pid) is None, \
            'A zombie must not keep Nexus waiting for a calculation that has exited'
    finally:
        child.wait(timeout=15)
#end def test_zombie_process


def test_posix_fallback(monkeypatch):
    monkeypatch.setattr(Path, 'is_file', lambda path: False)
    monkeypatch.setattr(subprocess, 'run', lambda *args, **kwargs: SimpleNamespace(
        returncode = 0,
        stdout     = f'S Tue Dec 22 16:00:00 2026 {os.getuid()} /usr/bin/app input.in\n',
        stderr     = ''
        ))
    observed = recovery.observe_process(101)
    assert observed['pid'] == 101 and observed['command'] == ['/usr/bin/app', 'input.in']
    assert observed['start'] == 'Tue Dec 22 16:00:00 2026'
#end def test_posix_fallback


def test_failed_process_query(monkeypatch):
    """A failed query cannot establish that a surviving process exited."""
    monkeypatch.setattr(Path, 'is_file', lambda path: False)
    monkeypatch.setattr('time.sleep', lambda seconds: None)
    reply = SimpleNamespace(returncode=2, stdout='', stderr='ps failed')
    monkeypatch.setattr(subprocess, 'run', lambda *args, **kwargs: reply)
    with pytest.raises(RuntimeError, match='ps failed'):
        recovery.observe_process(101)
    reply.returncode = 1
    reply.stderr = ''
    assert recovery.observe_process(101) is None
#end def test_failed_process_query


def test_unreadable_environment(workflow_context, monkeypatch):
    sim = make_sim(workflow_context, 'A', 1); sim.create_directories()
    original = Path.read_text
    def read(path, *args, **kwargs):
        if path.name == 'boot_id':
            raise PermissionError('restricted boot ID')
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, 'read_text', read)
    recovery.checkpoint(sim, 'attempting', directory=str(workflow_context.root))
    token = sim.process_identity['execution_id']
    monkeypatch.setattr(recovery, 'observe_process', lambda pid: identity(execution_id=None))
    recovery.checkpoint(sim, 'accepted', 101, directory=str(workflow_context.root))
    assert sim.process_identity['execution_id'] == token, \
        'Keep the execution tag for later identification when process data is restricted'
    assert recovery.same_execution(sim.process_identity, identity(boot='visible')), \
        'Changing access to boot metadata must not restart a surviving job'
#end def test_unreadable_environment


def test_legacy_launcher(workflow_context, monkeypatch):
    """Older images may identify an MPI launcher after it replaced the shell."""
    sim = make_sim(workflow_context, 'A', 1)
    sim.job.app_props = {'serial', 'mpi'}
    sim.job.serial    = False
    launcher = '/usr/bin/test-mpi'
    monkeypatch.setattr(shutil, 'which', lambda name, **kwargs: launcher if name == 'mpirun' else name)
    command = shlex.split(sim.job.run_command('mpirun', serial=False))
    assert command[0] == 'mpirun'
    command[0] = launcher
    observed = identity(cwd=os.path.realpath(sim.job.abs_dir), command=command)
    assert recovery.matches_job(sim.job, observed), \
        'Recognize an older run after the launcher replaces the original process'
#end def test_legacy_launcher


def test_unknown_cores(workflow_context, monkeypatch):
    """Avoid oversubscription when a legacy image lacks the original core count."""
    sim = make_sim(workflow_context, 'A', 1); sim.create_directories()
    sim.process_id                                                   = 101; sim.process_identity                       = None; sim.submitted = True
    observed = identity(cwd=os.path.realpath(sim.job.abs_dir), command=shlex.split(sim.job.app_command))
    observed.pop('cores')
    monkeypatch.setattr(recovery, 'observe_process', lambda pid: observed)
    assert recovery.restore(sim)
    assert workflow_context.machine.processes[101].cores == workflow_context.machine.cores, \
        "Reserve capacity conservatively when a surviving job's core count is unknown"
#end def test_unknown_cores


def test_foreign_user(monkeypatch):
    """Reject a different owner before reading private process data."""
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
#end def test_foreign_user


def test_posix_process(monkeypatch):
    original = Path.is_file
    monkeypatch.setattr(Path, 'is_file', lambda path:
        False if str(path) == '/proc/self/stat' else original(path))
    observed = recovery.observe_process(os.getpid())
    assert observed['pid'] == os.getpid() and observed['uid'] == os.getuid()
    assert len(observed['start']) > 0 and len(observed['command']) > 0
#end def test_posix_process


def test_replaced_process(monkeypatch):
    """Do not attach if the PID changes hands during inspection."""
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
    assert recovery.observe_process(os.getpid()) is None, \
        'A PID that changed owners during inspection cannot identify a surviving job'
#end def test_replaced_process


def test_probe_history(workflow_context):
    """Inspecting a previous run must not publish a completion event."""
    sim = make_sim(workflow_context, 'A', 1)
    sim.create_directories()
    sim.result_path().write_text('{"value": 1}')
    before = dict(sim.timestamps)
    assert recovery.outputs_complete(sim)
    assert not sim.finished and dict(sim.timestamps) == before, \
        'Only the controller may commit the result of a recovery check'
#end def test_probe_history


def test_process_departure(workflow_context, monkeypatch):
    sim = make_sim(workflow_context, 'A', 1); sim.create_directories()
    (Path(sim.locdir)/sim.outfile).write_text('partial application output\n')
    # Bind the normal subclass contract to each checking instance.
    def check_sim_status(self):
        self.finished = self.job.finished
        self.failed   = False
    monkeypatch.setattr(type(sim), 'check_sim_status', check_sim_status)
    assert not recovery.outputs_complete(sim), \
        'A vanished process alone does not establish that usable output exists'
    assert not sim.finished and not sim.job.finished
#end def test_process_departure


def test_pwscf_probe(workflow_context):
    """Some status checks move files for an automatic restart. Merely inspecting old
    output must leave it intact.
    """
    from ..machines import job
    from ..pwscf import Pwscf
    from ..pwscf_input import PwscfInput
    input = PwscfInput()
    input.control.restart_mode = 'from_scratch'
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
    assert sim.input.control.restart_mode == 'from_scratch', \
        'A recovery check must not put the next calculation into restart mode'
    assert sim.setup and sim.sent_files and sim.submitted and not sim.finished
    assert not list(Path(sim.locdir).glob('pw_attempt*')), \
        'Inspecting output must not move the old run into a new attempt directory'
#end def test_pwscf_probe


def test_workstation_restart(workflow_context, monkeypatch):
    """Restart a dead producer before its dependent calculation can run."""
    from ..simulation import Simulation
    from .workflow_support import run_project
    context = workflow_context
    old = make_sim(context, 'A', 5)
    old.create_directories(); old.get_dependencies(); old.write_inputs(); old.send_files()
    old.submitted        = True
    old.process_id       = 2**30
    old.submission_state = 'accepted'
    old.exited_queue     = True

    old.timestamps.exited_queue = '2000-01-01T00:00:00+00:00'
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
    for sim in (a, b):
        assert sim.completed() and not sim.failed, \
            f'Restarting the interrupted producer must allow {sim.identifier} to finish'
    assert a.process_id != old.process_id
    assert a.timestamps.exited_queue != old.timestamps.exited_queue, \
        'The restarted application must have its own output deadline'
    assert Counter(e['label'] for e in starts(context.root)) == Counter(A=1, B=1), \
        'Restart the lost application once before releasing its consumer'
    assert json.loads(b.result_path().read_text())['value'] == 13, \
        'The consumer must receive the result of the restarted calculation'
#end def test_workstation_restart


def test_surviving_process(tmp_path):
    """Adopt A across controller restarts while independent C remains runnable."""
    spec = dict(
        monitor         = False,
        expect_complete = False,
        nodes           = [
        dict(label='A', seed=5, gate=str(tmp_path/'release'))]
        )
    manifest = tmp_path/'manifest.json'; manifest.write_text(json.dumps(spec))
    drivers = []
    try:
        original_id = None
        for phase in ['first-controller', 'second-controller']:
            spec['monitor'] = phase == 'second-controller'
            manifest.write_text(json.dumps(spec))
            controller = start_driver(tmp_path, manifest, phase); drivers.append(controller)
            if phase == 'first-controller':
                assert controller.wait(timeout=120) == 0, \
                    (tmp_path/(phase+'.log')).read_text()
            else:
                marker = tmp_path/'driver_reconstructed'
                wait_for(lambda: marker.read_text() == str(controller.pid),
                         'the second controller to reconstruct the running job', timeout=60)
                controller.kill()
                assert controller.wait(timeout=10) == -signal.SIGKILL
            wait_for(lambda: len(starts(tmp_path)) > 0,
                     f'calculation A to start under {phase}', timeout=60)
            layout = json.loads((tmp_path/'layout.json').read_text())
            saved = read_simulation_state(layout['A']['image'])
            if original_id is None:
                original_id = saved.process_id
            assert saved.process_id == original_id, \
                f'{phase} must adopt the live process instead of starting another copy'
            assert Counter(row['label'] for row in starts(tmp_path)) == Counter(A=1), \
                f'{phase} must leave the surviving calculation running exactly once'
        spec.pop('monitor'); spec.pop('expect_complete')
        spec['nodes'] += [dict(
            label        = 'B',
            seed         = 3,
            dependencies = [
            dict(producer='A', results=['value', 'artifact'])]
            ), dict(label='C', seed=7)]
        manifest.write_text(json.dumps(spec))
        final = start_driver(tmp_path, manifest, 'extended-controller'); drivers.append(final)
        wait_for(lambda: (tmp_path/'runs/C/C.result.json').is_file(),
                 'independent C to finish while A is still running', timeout=60)
        assert Counter(row['label'] for row in starts(tmp_path)) == Counter(A=1, C=1), \
            'Independent C must progress while B waits for the original A'
        (tmp_path/'release').touch()
        assert final.wait(timeout=120) == 0, \
            (tmp_path/'extended-controller.log').read_text()
        assert Counter(row['label'] for row in starts(tmp_path)) == Counter(A=1, B=1, C=1), \
            'Extending the graph must not repeat A or skip its new consumer B'
        layout = json.loads((tmp_path/'layout.json').read_text())
        assert json.loads(Path(layout['B']['result']).read_text())['value'] == 13
        assert read_simulation_state(layout['A']['image']).process_id == original_id
    finally:
        stop_owned_processes(tmp_path, drivers)
#end def test_surviving_process
