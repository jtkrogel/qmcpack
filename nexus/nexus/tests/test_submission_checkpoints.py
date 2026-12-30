"""Protect saved simulation images and required files during interruption."""

import os
import pickle
import shutil
import signal
import stat
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from .. import submission_recovery as recovery
from ..project_manager import ProjectManager
from . import NexusTestOrder
from .workflow_support import SOURCE_ROOT, make_sim, read_simulation_state

pytestmark = pytest.mark.order(NexusTestOrder.SIMULATION)


@pytest.mark.parametrize('image_kind', ['current', 'legacy_dict', 'legacy_object'])
@pytest.mark.parametrize('status', list(recovery.LookupStatus))
def test_queue_limit(batch_context, monkeypatch, image_kind, status):
    """Resume a full queue without losing work that has yet to reach the scheduler."""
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
    assert waiting.job.internal_id in machine.waiting, \
        'D was waiting inside Nexus. Resume must keep it eligible when a slot opens'
    assert not recovery.submission_blocked(waiting), \
        'Missing optional scheduler metadata must not strand an unsubmitted job'
    assert len(machine.running) == 3
    assert {sim.process_id for sim in sims[:3]} == {101, 102, 103}
    # This same controller must continue after capacity returns, rather than
    # requiring a second resume after the queue has emptied.
    machine.system_queue.clear(); machine.update_processes()
    recovery.reconcile_submissions(manager)
    assert waiting.job.internal_id in machine.waiting, \
        'Freeing a queue slot must not lose D or require another restart'
    assert not recovery.submission_blocked(waiting)
    submitted = []
    monkeypatch.setattr(machine, 'execute_submission', lambda command:
                        (submitted.append(command) or 'Submitted batch job 104\n'))
    machine.submit_jobs()
    assert len(submitted) == 1, \
        'Submit the delayed job exactly once when capacity returns'
    assert waiting.process_id == 104, \
        'Retain the new job ID so another restart cannot duplicate D'
    assert waiting.job.internal_id not in machine.waiting
    assert not batch_context.event_log.exists()
#end def test_queue_limit


def test_submission_states(batch_context, monkeypatch):
    """A missing job ID can mean either an internal wait or a lost scheduler reply."""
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
    assert waiting.job.internal_id in machine.waiting, \
        'A job waiting only inside Nexus must return to the internal queue'
    assert not recovery.submission_blocked(waiting)
    assert recovery.recovery_unresolved(attempted), \
        'The scheduler may have accepted this attempt. Resolve it before resubmitting'
    assert attempted.job.internal_id not in machine.waiting, \
        'Requeuing an unconfirmed attempt could launch the same calculation twice'
#end def test_submission_states


@pytest.mark.parametrize('previous_id', [None, 87])
@pytest.mark.parametrize('relative_paths', [False, True])
def test_submission_checkpoints(batch_context, monkeypatch, previous_id, relative_paths):
    """A restart must distinguish waiting, attempted and accepted submissions."""
    if relative_paths:
        from ..nexus_base import nexus_config
        monkeypatch.chdir(batch_context.root)
        nexus_config.local_directory = nexus_config.remote_directory = '.'
    sim = make_sim(batch_context, 'scf', 5)
    # Explicitly starting a new attempt must not persist the previous ID next
    # to a waiting/attempting marker, even when the Python object is reused.
    sim.process_id = sim.job.system_id = previous_id
    sim.create_directories(); sim.get_dependencies(); sim.write_inputs(); sim.send_files(); sim.submit()
    image = (Path(sim.imlocdir) / sim.sim_image).resolve()
    waiting = read_simulation_state(image)
    assert waiting.submitted, 'Internal queue registration must survive a restart'
    assert waiting.submission_state == 'waiting', \
        'Record that the job has not yet reached the scheduler'
    assert waiting.process_id is None, \
        'A new attempt must not inherit the previous scheduler ID'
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
    assert seen == [('attempting', None)], (
        'Save the attempt before contacting the scheduler so a lost reply '
        'cannot cause a duplicate'
        )
    saved = read_simulation_state(image)
    assert saved.submission_state == 'accepted', \
        'Record successful submission for the next controller'
    assert saved.process_id == sim.job.system_id == 104, \
        'Save the accepted ID together with its state so resume can find the job'
    assert not list(Path(sim.imlocdir).glob('.nexus-image-*'))
    assert not (Path(sim.imlocdir) / 'submission-attempt').exists()
#end def test_submission_checkpoints


def test_checkpoint_failure(batch_context, monkeypatch):
    """If Nexus cannot record the attempt, the scheduler must not receive it."""
    sim = make_sim(batch_context, 'scf', 5)
    sim.create_directories(); sim.get_dependencies(); sim.write_inputs(); sim.send_files(); sim.submit()
    monkeypatch.setattr(sim, 'save_image', lambda: (_ for _ in ()).throw(OSError('checkpoint denied')))
    monkeypatch.setattr(batch_context.machine, 'execute_submission',
                        lambda command: pytest.fail('Scheduler called without the attempt checkpoint'))
    with pytest.raises(OSError, match='checkpoint denied'):
        batch_context.machine.submit_jobs()
#end def test_checkpoint_failure


@pytest.mark.parametrize('existing', [False, True])
@pytest.mark.parametrize('failure', ['serialize', 'replace'])
def test_image_save_failure(workflow_context, monkeypatch, existing, failure):
    sim = make_sim(workflow_context, 'save', 1); sim.create_directories()
    image = Path(sim.imlocdir) / sim.sim_image
    if existing:
        sim.submission_state = 'waiting'; sim.save_image()
    before = image.read_bytes() if existing else None
    if failure == 'serialize':
        def failed_dump(value, stream, *args, **kwargs):
            stream.write(b'partial pickle'); stream.flush()
            raise OSError('serialization interrupted')
        monkeypatch.setattr(pickle, 'dump', failed_dump)
    else:
        monkeypatch.setattr(os, 'replace', lambda *args: (_ for _ in ()).throw(OSError('replace denied')))
    sim.submission_state = 'attempting'
    with pytest.raises(OSError):
        sim.save_image()
    assert (image.read_bytes() if image.exists() else None) == before, \
        'A failed save must leave the last complete checkpoint available for restart'
    assert not list(image.parent.glob('.nexus-image-*'))
#end def test_image_save_failure


def test_analyzer_save(workflow_context, monkeypatch):
    """A partial reanalysis must leave the previous scientific results usable."""
    sim = make_sim(workflow_context, 'A', 1)
    sim.create_directories()
    sim.finished = True
    sim.result_path().write_text('{"value": 7}')
    sim.analyze()
    sim.analyzed = False
    sim.save_image()
    def interrupt(analyzer, path):
        Path(path).write_bytes(b'partial')
        raise OSError('interrupted save')
    with monkeypatch.context() as patch:
        patch.setattr(sim.analyzer_type, 'save', interrupt)
        with pytest.raises(OSError, match='interrupted save'):
            sim.analyze()
    assert sim.load_analyzer_image().result['value'] == 7
    assert not read_simulation_state(Path(sim.imlocdir)/sim.sim_image).analyzed, \
        'Only a fully saved analysis may release downstream calculations'
#end def test_analyzer_save


def test_image_symlink(workflow_context):
    sim = make_sim(workflow_context, 'save', 1); sim.create_directories()
    image = Path(sim.imlocdir) / sim.sim_image
    referent = image.parent/'actual.p'; image.symlink_to(referent.name)
    sim.save_image(); referent.chmod(0o640)
    sim.submission_state = 'waiting'; sim.save_image()
    assert image.is_symlink() and image.readlink() == Path('actual.p')
    assert stat.S_IMODE(referent.stat().st_mode) == 0o640
    assert read_simulation_state(image).submission_state == 'waiting'
#end def test_image_symlink


def test_interrupted_save(workflow_context):
    """A truncated sim.p can make a restart lose track of an accepted job."""
    sim = make_sim(workflow_context, 'save', 1); sim.create_directories()
    image = Path(sim.imlocdir) / sim.sim_image
    sim.submission_state = 'waiting'
    sim.save_image()
    before = image.read_bytes()
    script = '''import os,pickle,signal,sys
from pathlib import Path
from nexus.simulation import save_simulation_image
image = Path(sys.argv[1])

def dump(value, stream, *args, **kwargs):
    stream.write(b'partial')
    stream.flush()
    os.kill(os.getpid(), signal.SIGKILL)

pickle.dump = dump
save_simulation_image({'submission_state':'attempting','process_id':None},image)
'''
    env = os.environ.copy(); env['PYTHONPATH'] = str(SOURCE_ROOT)
    child = subprocess.run([sys.executable, '-B', '-c', script, str(image)],
                           env            = env,
                           cwd            = workflow_context.root,
                           capture_output = True,
                           timeout        = 30
                           )
    assert child.returncode == -signal.SIGKILL, child.stderr.decode()
    assert image.read_bytes() == before, \
        'Killing Nexus during a save must not destroy the last usable checkpoint'
    # A fresh save ignores orphan temporary files and publishes a complete image.
    sim.submission_state = 'waiting'; sim.save_image()
    assert read_simulation_state(image).submission_state == 'waiting'
#end def test_interrupted_save


def prepare_copy(context, label='stage'):
    sim = make_sim(context, label, 1)
    root = context.root
    source_directory = root/'source'
    destination = root/'destination'
    source_directory.mkdir()
    destination.mkdir()
    source = source_directory/'C pseudo.UPF'
    source.write_bytes(bytes(range(256))*4097)
    source.chmod(0o640)
    os.utime(source, ns=(1660000000123456789, 1660000000123456789))
    return sim, source, destination
#end def prepare_copy


@pytest.mark.parametrize('existing', [False, True])
@pytest.mark.parametrize('destination_kind', ['directory', 'filename'])
def test_copy_visibility(workflow_context, monkeypatch, existing, destination_kind):
    """Concurrent readers must see either the previous file or the complete copy."""
    sim, source, directory = prepare_copy(workflow_context)
    target = directory/(source.name if destination_kind == 'directory' else 'renamed pseudo.bin')
    old = b'previous complete file'
    if existing:
        target.write_bytes(old)
    payload = source.read_bytes()
    original_copy = shutil.copy2
    observations = []
    def copy_with_observer(src, dst):
        Path(dst).write_bytes(payload[:128])
        observations.append(target.read_bytes() if target.exists() else None)
        return original_copy(src, dst)
    monkeypatch.setattr(shutil, 'copy2', copy_with_observer)
    sim.copy_file(source, directory if destination_kind == 'directory' else target)
    assert observations == [old if existing else None], \
        'A partial copy must never appear at the path used as input on resume'
    assert target.read_bytes() == payload == source.read_bytes()
    assert stat.S_IMODE(target.stat().st_mode) == stat.S_IMODE(source.stat().st_mode)
    assert target.stat().st_mtime_ns == source.stat().st_mtime_ns
    assert not list(directory.glob('.nexus-copy-*'))
#end def test_copy_visibility


@pytest.mark.parametrize('existing', [False, True])
def test_copy_failure(workflow_context, monkeypatch, existing):
    sim, source, directory = prepare_copy(workflow_context)
    target = directory/source.name
    old = b'previous complete file'
    if existing:
        target.write_bytes(old)
    def interrupted(src, dst):
        Path(dst).write_bytes(b'partial')
        raise OSError('copy failed')
    monkeypatch.setattr(shutil, 'copy2', interrupted)
    with pytest.raises(OSError, match='copy failed'):
        sim.copy_file(source, directory)
    assert (target.read_bytes() if target.exists() else None) == (old if existing else None), \
        'A copy failure must not expose partial input to the next run'
    assert not list(directory.glob('.nexus-copy-*'))
#end def test_copy_failure


def test_publication_failure(workflow_context, monkeypatch):
    sim, source, directory = prepare_copy(workflow_context)
    target = directory/source.name
    target.write_bytes(b'previous complete file')
    def failed_replace(src, dst):
        raise OSError('publication denied')
    monkeypatch.setattr(os, 'replace', failed_replace)
    with pytest.raises(OSError, match='publication denied'):
        sim.copy_file(source, directory)
    assert target.read_bytes() == b'previous complete file'
    assert not list(directory.glob('.nexus-copy-*'))
#end def test_publication_failure


@pytest.mark.parametrize('alias', [False, True])
def test_same_file(workflow_context, alias):
    sim, source, directory = prepare_copy(workflow_context)
    inode = source.stat().st_ino
    if alias:
        directory.rmdir(); directory.symlink_to(source.parent, target_is_directory=True)
        with pytest.raises(shutil.SameFileError):
            sim.copy_file(source, directory)
    else:
        sim.copy_file(source, source.parent)
    assert source.stat().st_ino == inode
    assert source.read_bytes() == bytes(range(256))*4097
#end def test_same_file


@pytest.mark.parametrize('existing', [False, True])
def test_destination_symlink(workflow_context, monkeypatch, existing):
    """Publish to the referent without replacing the link."""
    sim, source, directory = prepare_copy(workflow_context)
    referent_directory = workflow_context.root/'referent'
    referent_directory.mkdir()
    referent = referent_directory/'stored pseudopotential'
    if existing:
        referent.write_bytes(b'previous complete file')
    target = directory/source.name
    target.symlink_to(referent)
    link = target.readlink()
    payload = source.read_bytes()
    original_copy = shutil.copy2
    def observed_copy(src, dst):
        Path(dst).write_bytes(payload[:128])
        assert (referent.read_bytes() if referent.exists() else None) == (b'previous complete file' if existing else None)
        assert Path(dst).parent == referent_directory
        return original_copy(src, dst)
    monkeypatch.setattr(shutil, 'copy2', observed_copy)
    sim.copy_file(source, directory)
    assert target.is_symlink() and target.readlink() == link, \
        'Updating a linked input must preserve the link for future transfers'
    assert referent.read_bytes() == target.read_bytes() == payload
    assert not list(referent_directory.glob('.nexus-copy-*'))
#end def test_destination_symlink


def test_source_symlink(workflow_context):
    sim, source, directory = prepare_copy(workflow_context)
    alias = source.parent/'alternate.UPF'; alias.symlink_to(source.name)
    sim.copy_file(alias, directory)
    target = directory/alias.name
    assert alias.is_symlink() and not target.is_symlink()
    assert target.read_bytes() == source.read_bytes()
#end def test_source_symlink


def test_local_file_override(workflow_context):
    """Prefer a local edit over the original source of a staged file."""
    from ..nexus_base import nexus_config
    sim, source, _ = prepare_copy(workflow_context, 'local_override')
    sim.files.add(source.name)
    nexus_config.file_locations.append(str(source.parent))
    sim.create_directories(); sim.get_dependencies(); sim.write_inputs()
    local = Path(sim.locdir)/source.name
    local.write_bytes(b'intentional local pseudopotential')
    sim.send_files()
    assert local.read_bytes() == b'intentional local pseudopotential', \
        'Staging must not overwrite a local pseudopotential with the default copy'
    assert sim.sent_files and not sim.submitted
#end def test_local_file_override


KILL_COPY = r'''
import os, signal, sys
from pathlib import Path
import nexus.simulation as module
from nexus.machines import job
from nexus.simulation import Simulation
source, directory = map(Path, sys.argv[1:])
sim = Simulation(identifier='stage', job=job(machine='ws1', app_command='test.x'))

def interrupted(src, dst):
    with open(src, 'rb') as inp, open(dst, 'wb') as out:
        out.write(inp.read(128))
        out.flush()
    os.kill(os.getpid(), signal.SIGKILL)

module.shutil.copy2 = interrupted
sim.copy_file(source,directory)
'''


def test_interrupted_copy(workflow_context):
    """A partially staged file can be mistaken for a local override on resume."""
    sim, source, directory = prepare_copy(workflow_context)
    payload = source.read_bytes()
    target = directory/source.name
    old = b'previous complete file'
    target.write_bytes(old)
    environment = os.environ.copy(); environment['PYTHONPATH'] = str(SOURCE_ROOT)
    killed = subprocess.run([sys.executable, '-B', '-c', KILL_COPY, str(source),
                             str(directory)],
                            cwd            = workflow_context.root,
                            env            = environment,
                            capture_output = True,
                            text           = True,
                            timeout        = 60
                            )
    assert killed.returncode == -signal.SIGKILL, killed.stdout + killed.stderr
    assert target.read_bytes() == old, \
        'An interrupted transfer must leave the previous complete input available'
    assert source.read_bytes() == payload
    sim.copy_file(source, directory)
    assert target.read_bytes() == payload == source.read_bytes(), \
        'A retry must copy the full source rather than reuse the partial transfer'
#end def test_interrupted_copy
