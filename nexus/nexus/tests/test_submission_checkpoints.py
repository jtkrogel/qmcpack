"""Persistent submission boundaries and #6485 compatibility, without a live queue."""
import os
from pathlib import Path
import pickle
import signal
import stat
import subprocess
import sys
from types import SimpleNamespace

import pytest

from nexus import submission_recovery as recovery
from nexus.project_manager import ProjectManager
from .test_submission_recovery import batch_context
from .test_workflow_dags import make_sim, workflow_context
from .workflow_support import SOURCE_ROOT, read_simulation_state
from .test_workflow_slurm import emulated_queue


@pytest.mark.parametrize('image_kind', ['current', 'legacy_dict', 'legacy_object'])
@pytest.mark.parametrize('status', list(recovery.LookupStatus))
def test_queue_limited_work_remains_eligible_when_metadata_is_optional(
        batch_context, monkeypatch, image_kind, status):
    machine = batch_context.machine
    sims = [make_sim(batch_context, label, i) for i, label in enumerate('ABCD', 1)]
    for i, sim in enumerate(sims):
        sim.create_directories()
        sim.setup = sim.sent_files = sim.submitted = True
        sim.process_id       = 101 + i if i < 3 else None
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
    submitted = []
    monkeypatch.setattr(machine, 'execute_submission', lambda command:
                        (submitted.append(command) or 'Submitted batch job 104\n'))
    machine.submit_jobs()
    assert len(submitted) == 1 and waiting.process_id == 104
    assert waiting.job.internal_id not in machine.waiting
    assert not batch_context.event_log.exists()


def test_waiting_and_attempted_checkpoints_have_distinct_recovery(batch_context, monkeypatch):
    # Both images lack a job ID. Retrying both risks a duplicate,
    # while blocking both strands queued work.
    machine = batch_context.machine
    machine.system_queue[101] = 'running'
    monkeypatch.setattr(machine, 'lookup_submissions', lambda: recovery.LookupResult(
        recovery.LookupStatus.UNSUPPORTED, message='no optional metadata'))
    waiting = make_sim(batch_context, 'waiting', 1)
    attempted = make_sim(batch_context, 'attempted', 2)
    for sim, state in ((waiting, 'waiting'), (attempted, 'attempting')):
        sim.create_directories(); sim.submitted = True
        sim.submission_state                    = state
        sim._submission_recovery_pending        = True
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


@pytest.mark.parametrize('existing', [True])
@pytest.mark.parametrize('boundary', ['serialize'])
def test_sigkill_at_atomic_image_boundaries(workflow_context, existing, boundary):
    # A truncated sim.p can make a restart lose track of an accepted job.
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
                           env            = env,
                           cwd            = workflow_context.root,
                           capture_output = True,
                           timeout        = 30
                           )
    assert child.returncode == -signal.SIGKILL, child.stderr.decode()
    if boundary == 'after_replace':
        assert pickle.loads(image.read_bytes()) == {'submission_state': 'attempting', 'process_id': None}
    else:
        assert (image.read_bytes() if image.exists() else None) == before
    # A fresh save ignores orphan temporary files and publishes a complete image.
    sim.submission_state = 'waiting'; sim.save_image()
    assert read_simulation_state(image).submission_state == 'waiting'
