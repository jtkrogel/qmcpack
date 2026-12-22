"""Persistent submission boundaries and #6485 compatibility, without a live queue."""
from collections import Counter
import json
import os
from pathlib import Path
import pickle
import signal
import stat
import subprocess
import sys
from types import SimpleNamespace

import pytest

from nexus import simulation as simulation_module
from nexus import submission_recovery as recovery
from nexus.project_manager import ProjectManager
from .test_submission_recovery import batch_context
from .test_workflow_dags import make_sim, workflow_context
from .test_workflow_recovery import SOURCE_ROOT, start_driver, starts, stop_owned_processes, wait_for
from .test_workflow_slurm import emulated_queue
from .workflow_support import read_simulation_state


@pytest.mark.parametrize('image_kind', ['current', 'legacy_dict', 'legacy_object'])
@pytest.mark.parametrize('status', list(recovery.LookupStatus))
def test_queue_limited_work_remains_eligible_when_metadata_is_optional(
        batch_context, monkeypatch, image_kind, status):
    machine = batch_context.machine
    sims = [make_sim(batch_context, label, i) for i, label in enumerate('ABCD', 1)]
    for i, sim in enumerate(sims):
        sim.create_directories()
        sim.setup = sim.sent_files = sim.submitted = True
        sim.process_id = 101 + i if i < 3 else None
        sim.submission_state = 'accepted' if i < 3 else 'waiting'
        sim.save_image()
        if image_kind != 'current':
            image = Path(sim.imlocdir) / sim.sim_image
            fields = pickle.loads(image.read_bytes())
            fields.pop('submission_state', None)
            image.write_bytes(pickle.dumps(fields if image_kind == 'legacy_dict'
                                          else SimpleNamespace(**fields)))
    machine.system_queue.update({101: 'running', 102: 'running', 103: 'running'})
    monkeypatch.setattr(machine, 'lookup_submissions',
                        lambda: recovery.LookupResult(status, message='optional metadata test'))
    manager = ProjectManager(); manager.add_simulations(sims); manager.init_cascades()
    recovery.reconcile_submissions(manager)
    waiting = sims[-1]
    assert waiting.job.internal_id in machine.waiting
    assert not recovery.submission_blocked(waiting)
    assert len(machine.running) == 3
    assert {sim.process_id for sim in sims[:3]} == {101, 102, 103}
    # This same controller must continue after capacity returns, rather than
    # requiring a second resume after the queue has emptied.
    machine.system_queue.clear(); machine.update_processes()
    recovery.reconcile_submissions(manager)
    assert waiting.job.internal_id in machine.waiting
    assert not recovery.submission_blocked(waiting)
    assert not batch_context.event_log.exists()


@pytest.mark.parametrize('backend', ['squeue', 'sacct', 'qstat', 'qstata', 'bjobs', 'llq', 'flux jobs'])
def test_waiting_and_attempted_checkpoints_have_distinct_recovery(batch_context, monkeypatch, backend):
    machine = batch_context.machine
    machine.queue_querier = backend
    machine.system_queue[101] = 'running'
    monkeypatch.setattr(machine, 'lookup_submissions', lambda: recovery.LookupResult(
        recovery.LookupStatus.UNSUPPORTED, message='no optional metadata'))
    waiting = make_sim(batch_context, 'waiting', 1)
    attempted = make_sim(batch_context, 'attempted', 2)
    for sim, state in ((waiting, 'waiting'), (attempted, 'attempting')):
        sim.create_directories(); sim.submitted = True
        sim.submission_state = state
        sim._submission_recovery_pending = True
    manager = ProjectManager(); manager.add_simulations(waiting, attempted)
    recovery.reconcile_submissions(manager)
    assert waiting.job.internal_id in machine.waiting
    assert not recovery.submission_blocked(waiting)
    assert recovery.recovery_unresolved(attempted)
    assert attempted.job.internal_id not in machine.waiting


@pytest.mark.parametrize('previous_id', [None, 87])
@pytest.mark.parametrize('relative_paths', [False, True])
def test_scheduler_call_is_bracketed_by_persistent_checkpoints(batch_context, monkeypatch, previous_id, relative_paths):
    if relative_paths:
        from nexus.nexus_base import nexus_config
        monkeypatch.chdir(batch_context.root)
        nexus_config.local_directory = nexus_config.remote_directory = '.'
    sim = make_sim(batch_context, 'scf', 5)
    # Explicitly starting a new attempt must not persist the previous ID next
    # to a waiting/attempting marker, even when the Python object is reused.
    sim.process_id = sim.job.system_id = previous_id
    sim.create_directories(); sim.get_dependencies(); sim.write_inputs(); sim.send_files(); sim.submit()
    image = (Path(sim.imlocdir) / sim.sim_image).resolve()
    waiting = read_simulation_state(image)
    assert waiting.submitted and waiting.submission_state == 'waiting' and waiting.process_id is None
    seen = []
    def submit(command):
        assert Path.cwd() == Path(sim.job.abs_dir)
        state = read_simulation_state(image)
        seen.append((state.submission_state, state.process_id))
        return 'Submitted batch job 104\n'
    monkeypatch.setattr(batch_context.machine, 'execute_submission', submit)
    batch_context.machine.submit_jobs()
    if relative_paths:
        assert Path.cwd() == batch_context.root
    assert seen == [('attempting', None)]
    saved = read_simulation_state(image)
    assert saved.submission_state == 'accepted' and saved.process_id == sim.job.system_id == 104
    assert not list(Path(sim.imlocdir).glob('.nexus-image-*'))
    assert not (Path(sim.imlocdir) / 'submission-attempt').exists()


def test_failed_attempt_checkpoint_prevents_external_submission(batch_context, monkeypatch):
    sim = make_sim(batch_context, 'scf', 5)
    sim.create_directories(); sim.get_dependencies(); sim.write_inputs(); sim.send_files(); sim.submit()
    monkeypatch.setattr(sim, 'save_image', lambda: (_ for _ in ()).throw(OSError('checkpoint denied')))
    monkeypatch.setattr(batch_context.machine, 'execute_submission',
                        lambda command: pytest.fail('Scheduler called without the attempt checkpoint'))
    with pytest.raises(OSError, match='checkpoint denied'):
        batch_context.machine.submit_jobs()


@pytest.mark.parametrize('reset', ['method', 'cli_reset', 'cli_unset'])
def test_reset_clears_submission_checkpoint(batch_context, reset):
    sim = make_sim(batch_context, 'scf', 5)
    sim.create_directories(); sim.submitted = True; sim.process_id = 104
    sim.submission_state = 'accepted'; sim.save_image()
    if reset == 'method':
        sim.reset_indicators()
        assert sim.submission_state is None
    else:
        command = ['reset'] if reset == 'cli_reset' else ['unset', 'submitted']
        image = Path(sim.imlocdir) / sim.sim_image
        subprocess.run([sys.executable, str(Path(simulation_module.__file__).parent/'bin/nxs-sim'),
                        *command, str(image)], check=True, capture_output=True, timeout=30)
        state = read_simulation_state(image)
        assert state.submission_state is None and state.process_id is None and not state.submitted


@pytest.mark.parametrize('existing', [False, True])
@pytest.mark.parametrize('failure', ['serialize', 'replace'])
def test_atomic_image_errors_preserve_previous_checkpoint(workflow_context, monkeypatch, existing, failure):
    sim = make_sim(workflow_context, 'save', 1); sim.create_directories()
    image = Path(sim.imlocdir) / sim.sim_image
    if existing:
        sim.submission_state = 'waiting'; sim.save_image()
    before = image.read_bytes() if existing else None
    if failure == 'serialize':
        def failed_dump(obj, stream, *args, **kwargs):
            stream.write(b'partial pickle'); stream.flush()
            raise OSError('serialization interrupted')
        monkeypatch.setattr(pickle, 'dump', failed_dump)
    else:
        monkeypatch.setattr(os, 'replace', lambda *args: (_ for _ in ()).throw(OSError('replace denied')))
    sim.submission_state = 'attempting'
    with pytest.raises(OSError):
        sim.save_image()
    assert (image.read_bytes() if image.exists() else None) == before
    assert not list(image.parent.glob('.nexus-image-*'))


def test_atomic_image_keeps_symlink_and_existing_permissions(workflow_context):
    sim = make_sim(workflow_context, 'save', 1); sim.create_directories()
    image = Path(sim.imlocdir) / sim.sim_image
    referent = image.parent/'actual.p'; image.symlink_to(referent.name)
    sim.save_image(); referent.chmod(0o640)
    sim.submission_state = 'waiting'; sim.save_image()
    assert image.is_symlink() and image.readlink() == Path('actual.p')
    assert stat.S_IMODE(referent.stat().st_mode) == 0o640
    assert read_simulation_state(image).submission_state == 'waiting'


@pytest.mark.parametrize('existing', [False, True])
@pytest.mark.parametrize('boundary', ['serialize', 'before_replace', 'after_replace'])
def test_sigkill_at_atomic_image_boundaries(workflow_context, existing, boundary):
    sim = make_sim(workflow_context, 'save', 1); sim.create_directories()
    image = Path(sim.imlocdir) / sim.sim_image
    if existing:
        sim.submission_state = 'waiting'; sim.save_image()
    before = image.read_bytes() if existing else None
    script = '''import os,pickle,signal,sys
from pathlib import Path
from nexus.simulation import save_simulation_image
image,boundary=Path(sys.argv[1]),sys.argv[2]
if boundary == 'serialize':
    def dump(obj,stream,*args,**kwargs):
        stream.write(b'partial');stream.flush();os.kill(os.getpid(),signal.SIGKILL)
    pickle.dump=dump
else:
    replace=os.replace
    def barrier(src,dst):
        if boundary == 'before_replace':os.kill(os.getpid(),signal.SIGKILL)
        replace(src,dst)
        os.kill(os.getpid(),signal.SIGKILL)
    os.replace=barrier
save_simulation_image({'submission_state':'attempting','process_id':None},image)
'''
    env = os.environ.copy(); env['PYTHONPATH'] = str(SOURCE_ROOT)
    child = subprocess.run([sys.executable, '-B', '-c', script, str(image), boundary],
                           env=env, cwd=workflow_context.root, capture_output=True, timeout=30)
    assert child.returncode == -signal.SIGKILL, child.stderr.decode()
    if boundary == 'after_replace':
        assert pickle.loads(image.read_bytes()) == {'submission_state': 'attempting', 'process_id': None}
    else:
        assert (image.read_bytes() if image.exists() else None) == before
    # A fresh save ignores orphan temporary files and publishes a complete image.
    sim.submission_state = 'waiting'; sim.save_image()
    assert read_simulation_state(image).submission_state == 'waiting'


@pytest.mark.parametrize('legacy', [False, True])
@pytest.mark.parametrize('identity_status', ['complete', 'unavailable', 'unsupported'])
def test_saturated_queue_resumes_in_one_controller(tmp_path, emulated_queue, legacy, identity_status):
    manifest = tmp_path/'manifest.json'
    spec = {'backend': 'generic_slurm', 'nodes': [
        {'label': label, 'seed': i} for i, label in enumerate('ABCD', 1)]}
    manifest.write_text(json.dumps(spec)); emulated_queue('configure', {'hold': True})
    drivers = []
    try:
        initial = start_driver(tmp_path, manifest, 'initial'); drivers.append(initial)
        def saturated():
            layout = json.loads((tmp_path/'layout.json').read_text())
            states = {label: read_simulation_state(item['image']) for label, item in layout.items()}
            if (len(emulated_queue('inspect')['jobs']) == 3 and all(s.submitted for s in states.values())
                    and sum(s.process_id is not None for s in states.values()) == 3):
                return states
        states = wait_for(saturated, timeout=60)
        assert not starts(tmp_path)
        initial.kill(); assert initial.wait(timeout=10) == -signal.SIGKILL
        known = {name: state.process_id for name, state in states.items() if state.process_id is not None}
        waiting, = [name for name in states if name not in known]
        layout = json.loads((tmp_path/'layout.json').read_text())
        if legacy:
            for item in layout.values():
                image = Path(item['image']); fields = pickle.loads(image.read_bytes())
                fields.pop('submission_state', None); image.write_bytes(pickle.dumps(fields))
        else:
            assert states[waiting].submission_state == 'waiting'
        spec['identity_status'] = identity_status; manifest.write_text(json.dumps(spec))
        resumed = start_driver(tmp_path, manifest, 'resumed'); drivers.append(resumed)
        wait_for(lambda: (tmp_path/'driver_reconstructed').read_text() == str(resumed.pid), timeout=60)
        assert len(emulated_queue('inspect')['jobs']) == 3
        assert read_simulation_state(layout[waiting]['image']).process_id is None
        assert all(read_simulation_state(layout[name]['image']).process_id == pid for name, pid in known.items())
        # Capacity returns while this same resumed controller is still alive.
        emulated_queue('configure', {'hold': False})
        assert resumed.wait(timeout=120) == 0, (tmp_path/'resumed.log').read_text()
        assert Counter(event['label'] for event in starts(tmp_path)) == Counter(A=1, B=1, C=1, D=1)
        assert len(emulated_queue('inspect')['jobs']) == 4
        assert {name: json.loads(Path(item['result']).read_text())['value']
                for name, item in layout.items()} == dict(A=1, B=2, C=3, D=4)
    finally:
        stop_owned_processes(tmp_path, drivers)
