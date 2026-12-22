"""Required-file copies publish complete files across errors and SIGKILL."""
import json
import os
from pathlib import Path
import shutil
import signal
import stat
import subprocess
import sys

import pytest

from .test_workflow_dags import make_sim, workflow_context
from .test_workflow_recovery import SOURCE_ROOT


@pytest.fixture
def stage_sim(workflow_context):
    return make_sim(workflow_context, 'stage', 1)


def sources(root):
    source_directory = root/'source'; source_directory.mkdir()
    destination = root/'destination'; destination.mkdir()
    source = source_directory/'C pseudo.UPF'
    source.write_bytes(bytes(range(256))*4097)
    source.chmod(0o640)
    os.utime(source, ns=(1660000000123456789, 1660000000123456789))
    return source, destination


@pytest.mark.parametrize('existing', [False, True])
@pytest.mark.parametrize('destination_kind', ['directory', 'filename'])
def test_only_complete_copy_is_visible_and_metadata_is_preserved(stage_sim, tmp_path, monkeypatch, existing, destination_kind):
    source, directory = sources(tmp_path)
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
    stage_sim.copy_file(source, directory if destination_kind == 'directory' else target)
    assert observations == [old if existing else None]
    assert target.read_bytes() == payload == source.read_bytes()
    assert stat.S_IMODE(target.stat().st_mode) == stat.S_IMODE(source.stat().st_mode)
    assert target.stat().st_mtime_ns == source.stat().st_mtime_ns
    assert not list(directory.glob('.nexus-copy-*'))


@pytest.mark.parametrize('existing', [False, True])
def test_copy_error_preserves_destination_and_removes_temporary(stage_sim, tmp_path, monkeypatch, existing):
    source, directory = sources(tmp_path)
    target = directory/source.name
    old = b'previous complete file'
    if existing:
        target.write_bytes(old)
    def interrupted(src, dst):
        Path(dst).write_bytes(b'partial')
        raise OSError('copy failed')
    monkeypatch.setattr(shutil, 'copy2', interrupted)
    with pytest.raises(OSError, match='copy failed'):
        stage_sim.copy_file(source, directory)
    assert (target.read_bytes() if target.exists() else None) == (old if existing else None)
    assert not list(directory.glob('.nexus-copy-*'))


def test_publication_error_preserves_previous_file(stage_sim, tmp_path, monkeypatch):
    source, directory = sources(tmp_path)
    target = directory/source.name
    target.write_bytes(b'previous complete file')
    def failed_replace(src, dst):
        raise OSError('publication denied')
    monkeypatch.setattr(os, 'replace', failed_replace)
    with pytest.raises(OSError, match='publication denied'):
        stage_sim.copy_file(source, directory)
    assert target.read_bytes() == b'previous complete file'
    assert not list(directory.glob('.nexus-copy-*'))


@pytest.mark.parametrize('alias', [False, True])
def test_same_file_never_replaces_the_source(stage_sim, tmp_path, alias):
    source, directory = sources(tmp_path)
    inode = source.stat().st_ino
    if alias:
        directory.rmdir(); directory.symlink_to(source.parent, target_is_directory=True)
        with pytest.raises(shutil.SameFileError):
            stage_sim.copy_file(source, directory)
    else:
        stage_sim.copy_file(source, source.parent)
    assert source.stat().st_ino == inode
    assert source.read_bytes() == bytes(range(256))*4097


@pytest.mark.parametrize('existing', [False, True])
def test_destination_symlink_is_preserved_and_referent_is_published_atomically(stage_sim, tmp_path, monkeypatch, existing):
    source, directory = sources(tmp_path)
    referent_directory = tmp_path/'referent'; referent_directory.mkdir()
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
    stage_sim.copy_file(source, directory)
    assert target.is_symlink() and target.readlink() == link
    assert referent.read_bytes() == target.read_bytes() == payload
    assert not list(referent_directory.glob('.nexus-copy-*'))


def test_source_symlink_keeps_its_name_and_copies_referent_contents(stage_sim, tmp_path):
    source, directory = sources(tmp_path)
    alias = source.parent/'alternate.UPF'; alias.symlink_to(source.name)
    stage_sim.copy_file(alias, directory)
    target = directory/alias.name
    assert alias.is_symlink() and not target.is_symlink()
    assert target.read_bytes() == source.read_bytes()


def test_reader_of_previous_file_keeps_complete_contents(stage_sim, tmp_path):
    source, directory = sources(tmp_path)
    target = directory/source.name
    target.write_bytes(b'previous complete file')
    with target.open('rb') as reader:
        stage_sim.copy_file(source, directory)
        assert reader.read() == b'previous complete file'
    assert target.read_bytes() == source.read_bytes()


def test_valid_long_filename_does_not_overflow_temporary_filename(stage_sim, tmp_path):
    source, directory = sources(tmp_path)
    long_source = source.with_name('a'*os.pathconf(source.parent, 'PC_NAME_MAX'))
    source.rename(long_source)
    stage_sim.copy_file(long_source, directory)
    assert (directory/long_source.name).read_bytes() == long_source.read_bytes()


def test_simulation_local_override_keeps_file_location_precedence(workflow_context):
    from nexus.nexus_base import nexus_config
    context = workflow_context
    source, directory = sources(context.root)
    sim = make_sim(context, 'local_override', 1)
    sim.files.add(source.name)
    nexus_config.file_locations.append(str(source.parent))
    sim.create_directories(); sim.get_dependencies(); sim.write_inputs()
    local = Path(sim.locdir)/source.name
    local.write_bytes(b'intentional local pseudopotential')
    sim.send_files()
    assert local.read_bytes() == b'intentional local pseudopotential'
    assert sim.sent_files and not sim.submitted


KILL_COPY = r'''
import json,os,signal,sys
from pathlib import Path
import nexus.simulation as module
from nexus.machines import job
from nexus.simulation import Simulation
source,directory,marker=map(Path,sys.argv[1:4])
boundary=sys.argv[4]
sim=Simulation(identifier='stage',job=job(machine='ws1',app_command='test.x'))
def die(copy_target):
    marker.write_text(json.dumps({'pid':os.getpid(),'boundary':boundary,'copy_target':str(copy_target)}))
    os.kill(os.getpid(),signal.SIGKILL)
if boundary=='partial_copy':
    def interrupted(src,dst):
        with open(src,'rb') as inp,open(dst,'wb') as out:
            out.write(inp.read(128));out.flush()
        die(dst)
    module.shutil.copy2=interrupted
else:
    replace=module.os.replace
    def interrupted(src,dst):
        if boundary=='after_publication':replace(src,dst)
        die(src)
    module.os.replace=interrupted
sim.copy_file(source,directory)
'''


@pytest.mark.parametrize('existing', [False, True])
@pytest.mark.parametrize('boundary', ['partial_copy', 'before_publication', 'after_publication'])
def test_sigkill_and_fresh_retry_keep_only_complete_destination(stage_sim, tmp_path, existing, boundary):
    source, directory = sources(tmp_path)
    payload = source.read_bytes()
    target = directory/source.name
    old = b'previous complete file'
    if existing:
        target.write_bytes(old)
    marker = tmp_path/'kill.json'
    environment = os.environ.copy(); environment['PYTHONPATH'] = str(SOURCE_ROOT)
    killed = subprocess.run([sys.executable, '-B', '-c', KILL_COPY, str(source),
                             str(directory), str(marker), boundary], cwd=tmp_path,
                            env=environment, capture_output=True, text=True, timeout=60)
    assert killed.returncode == -signal.SIGKILL, killed.stdout + killed.stderr
    assert json.loads(marker.read_text())['boundary'] == boundary
    if boundary == 'after_publication':
        assert target.read_bytes() == payload
    else:
        assert (target.read_bytes() if target.exists() else None) == (old if existing else None)
    assert source.read_bytes() == payload
    stage_sim.copy_file(source, directory)
    assert target.read_bytes() == payload == source.read_bytes()
