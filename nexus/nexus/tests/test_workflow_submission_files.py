"""Submission-file generation baselines never override user-edited content."""
import hashlib
import os
from pathlib import Path
import pickle
import shutil
import signal
import subprocess
import sys
from types import SimpleNamespace

import pytest

from .test_submission_recovery import batch_context
from .test_workflow_dags import make_sim, workflow_context
from .test_workflow_slurm import emulated_queue
from .test_workflow_recovery import SOURCE_ROOT
from .workflow_support import read_simulation_state
from .test_workflow_retries import set_flags


def prepare(context):
    sim = make_sim(context, 'A', 3)
    sim.create_directories(); sim.get_dependencies(); sim.write_inputs(); sim.send_files()
    return sim, Path(sim.job.directory)/sim.job.subfile


@pytest.mark.parametrize('kind', ['generated', 'manual', 'legacy', 'missing'])
@pytest.mark.parametrize('edit_when_waiting', [False, True])
def test_job_file_refresh_preserves_input_and_manual_overrides(
        batch_context, monkeypatch, kind, edit_when_waiting):
    sim, script = prepare(batch_context)
    source_input = Path(sim.locdir)/sim.infile
    payload = source_input.read_bytes().replace(b'"seed": 3', b'"seed": 30')
    source_input.write_bytes(payload)
    old = script.read_bytes()
    if kind == 'legacy':
        sim.submission_script_hash = None
    if not edit_when_waiting:
        if kind == 'manual': script.write_bytes(old+b'\n# user override\n')
        if kind == 'missing': script.unlink()
    sim.job.postsub = 'printf updated_job > changed_job.marker'
    sim.submit()
    if edit_when_waiting:
        if kind == 'manual': script.write_bytes(old+b'\n# user override\n')
        if kind == 'missing': script.unlink()
    preserved = script.read_bytes() if script.exists() else None
    submitted = []
    def submit(command):
        submitted.append(script.read_bytes())
        return 'Submitted batch job 104\n'
    monkeypatch.setattr(batch_context.machine, 'execute_submission', submit)
    batch_context.machine.submit_jobs()
    assert len(submitted) == 1
    if kind in ('manual', 'legacy'):
        assert submitted[0] == preserved
    else:
        assert b'updated_job' in submitted[0]
    assert source_input.read_bytes() == payload
    assert sim.setup and sim.sent_files


def test_checksum_contains_exact_bytes_only_and_survives_ordinary_save(batch_context):
    sim, script = prepare(batch_context)
    expected = 'sha256:'+hashlib.sha256(script.read_bytes()).hexdigest()
    saved = read_simulation_state(Path(sim.imlocdir)/sim.sim_image)
    assert getattr(saved, 'submission_script_hash', None) == expected
    script.chmod(0o640)
    os.utime(script, ns=(1_000_000_000, 2_000_000_000))
    sim.save_image()
    assert read_simulation_state(Path(sim.imlocdir)/sim.sim_image).submission_script_hash == expected
    script.write_bytes(script.read_bytes()+b'\n# manual\n')
    sim.save_image()
    assert read_simulation_state(Path(sim.imlocdir)/sim.sim_image).submission_script_hash == expected


def test_partial_job_publication_cannot_replace_existing_script(batch_context, monkeypatch):
    sim, script = prepare(batch_context)
    previous = script.read_bytes()
    sim.job.postsub = 'printf new > marker'
    sim.submit()
    actual = os.replace
    def denied(source, destination):
        if Path(destination) == script:
            raise OSError('job publication denied')
        return actual(source, destination)
    monkeypatch.setattr(os, 'replace', denied)
    monkeypatch.setattr(batch_context.machine, 'execute_submission',
                        lambda command: pytest.fail('Submitted without publishing complete script'))
    with pytest.raises(OSError, match='job publication denied'):
        batch_context.machine.submit_jobs()
    assert script.read_bytes() == previous
    assert not list(script.parent.glob('.nexus-job-*'))


def test_refresh_keeps_an_existing_submission_symlink(batch_context):
    sim, script = prepare(batch_context)
    referent = script.with_name('shared-script.in')
    script.rename(referent)
    script.symlink_to(referent.name)
    sim.job.postsub = 'printf changed > marker'
    assert sim.write_job()
    assert script.is_symlink() and b'printf changed' in referent.read_bytes()


@pytest.mark.parametrize('boundary', ['before_replace', 'after_replace', 'image_committed'])
def test_sigkill_during_job_file_refresh_leaves_a_complete_resumable_script(
        batch_context, monkeypatch, boundary):
    sim, script = prepare(batch_context)
    previous = script.read_bytes()
    program = '''import os,signal,sys
from pathlib import Path
from types import SimpleNamespace
from nexus.nexus_base import nexus_config
from nexus.tests.test_workflow_dags import make_sim
from nexus.tests.test_workflow_slurm import generic_machine
root,boundary=Path(sys.argv[1]),sys.argv[2]
nexus_config.local_directory=nexus_config.remote_directory=str(root)
context=SimpleNamespace(root=root,machine=generic_machine(),event_log=root/'events.jsonl')
sim=make_sim(context,'A',3);sim.load_image()
sim.job.postsub='printf fresh_job > marker'
target=Path(sim.job.directory)/sim.job.subfile
replace=os.replace
def kill():os.kill(os.getpid(),signal.SIGKILL)
def barrier(source,destination):
    if Path(destination)==target and boundary=='before_replace':kill()
    replace(source,destination)
    if Path(destination)==target and boundary=='after_replace':kill()
os.replace=barrier
save=sim.save_image
def committed():
    save()
    if boundary=='image_committed':kill()
sim.save_image=committed
sim.prepare_submission(directory=os.getcwd())
raise AssertionError('kill boundary was not reached')
'''
    environment = dict(os.environ, PYTHONPATH=str(SOURCE_ROOT))
    child = subprocess.run([sys.executable, '-c', program, str(batch_context.root), boundary],
                           cwd=batch_context.root, env=environment, capture_output=True, timeout=60)
    assert child.returncode == -signal.SIGKILL, child.stderr.decode()
    contents = script.read_bytes()
    assert contents == previous if boundary == 'before_replace' else b'fresh_job' in contents
    assert contents.startswith(b'#!/bin/bash') and contents.endswith(b'\n')
    sim.load_image(); sim.job.postsub = 'printf fresh_job > marker'
    sim.submit()
    submitted = []
    monkeypatch.setattr(batch_context.machine, 'execute_submission', lambda command:
                        (submitted.append(script.read_bytes()) or 'Submitted batch job 104\n'))
    batch_context.machine.submit_jobs()
    assert len(submitted) == 1 and b'fresh_job' in submitted[0]


@pytest.mark.parametrize('name', ['riker', 'eos', 'theta', 'summit', 'supermuc', 'flux'])
def test_generated_file_refresh_uses_each_scheduler_adapter(workflow_context, name):
    from nexus.machines import FluxMachine, Machine, job
    from .workflow_support import WorkflowInput, WorkflowSimulation
    context = workflow_context
    machine = (FluxMachine(nodes=2, procs_per_node=1, cores_per_proc=4,
                           ram_per_node=8, queue_size=2, name='checksum_flux')
               if name == 'flux' else Machine.get(name))
    try:
        sim = WorkflowSimulation(identifier='A', path='A',
            job=job(machine=machine.name, nodes=2, account='ABC123', hours=1),
            input=WorkflowInput('A', 3, context.event_log))
        sim.create_directories(); sim.get_dependencies(); sim.write_inputs()
        script = Path(sim.job.directory)/sim.job.subfile
        assert script.is_file() and sim.submission_script_hash
        original_input = (Path(sim.locdir)/sim.infile).read_bytes()
        sim.job.postsub = 'printf adapter_refresh > marker'
        assert sim.write_job() and b'adapter_refresh' in script.read_bytes()
        script.write_bytes(script.read_bytes()+b'\n# manual adapter override\n')
        manual = script.read_bytes()
        sim.job.postsub = 'printf another_change > marker'
        assert not sim.write_job() and script.read_bytes() == manual
        assert (Path(sim.locdir)/sim.infile).read_bytes() == original_input
    finally:
        if name == 'flux': Machine.machines.pop(machine.name)


@pytest.mark.parametrize('object_image', [False, True])
def test_missing_legacy_checksum_preserves_existing_file(batch_context, object_image):
    sim, script = prepare(batch_context)
    image = Path(sim.imlocdir)/sim.sim_image
    fields = pickle.loads(image.read_bytes())
    fields.pop('submission_script_hash'); fields.pop('_dependencies_deferred')
    image.write_bytes(pickle.dumps(SimpleNamespace(**fields) if object_image else fields))
    sim.load_image()
    assert sim.submission_script_hash is None and not sim._dependencies_deferred
    original = script.read_bytes()
    sim.job.postsub = 'printf script_change > marker'
    assert not sim.write_job() and script.read_bytes() == original


@pytest.mark.parametrize('command,flags', [('reset', ()), ('unset', ('submitted',)),
                                        ('unset', ('got_output', 'analyzed'))])
def test_cli_state_changes_do_not_rebaseline_manual_job_files(batch_context, command, flags):
    sim, script = prepare(batch_context)
    checksum = sim.submission_script_hash
    script.write_bytes(script.read_bytes()+b'\n# manual contents\n')
    image = Path(sim.imlocdir)/sim.sim_image
    set_flags(image, command, *flags)
    assert read_simulation_state(image).submission_script_hash == checksum
    assert checksum != 'sha256:'+hashlib.sha256(script.read_bytes()).hexdigest()


def test_cli_reset_of_copied_work_preserves_original_receipts(batch_context):
    sim, script = prepare(batch_context)
    original = Path(sim.imlocdir)/'job-123.started'
    original.write_text('original execution provenance\n')
    copied = batch_context.root/'copied_run'
    shutil.copytree(sim.locdir, copied)
    image = copied/Path(sim.imlocdir).name/sim.sim_image
    copied_receipt = image.parent/original.name
    set_flags(image, 'unset', 'submitted')
    assert original.read_text() == 'original execution provenance\n'
    assert not copied_receipt.exists()
    assert (image.parent/'job-records.archive/reset-1'/original.name).read_text() == original.read_text()


def test_template_refresh_replaces_only_untouched_generated_job_text(batch_context):
    sim, script = prepare(batch_context)
    sim.job.template = '#!/bin/sh\n@NEXUS_RECORD_JOB@\nprintf template_body\n'
    assert sim.write_job()
    assert b'@NEXUS_RECORD_JOB@' not in script.read_bytes()
    assert b'template_body' in script.read_bytes()
    script.write_bytes(script.read_bytes()+b'# retained user text\n')
    manual = script.read_bytes()
    sim.job.template = '#!/bin/sh\nprintf different_template\n'
    assert not sim.write_job() and script.read_bytes() == manual


def test_block_after_registration_prevents_dispatch_until_unblocked(batch_context, monkeypatch):
    sim, script = prepare(batch_context)
    sim.submit(); sim.block = True
    monkeypatch.setattr(batch_context.machine, 'execute_submission',
                        lambda command: pytest.fail('Blocked waiting job was dispatched'))
    batch_context.machine.submit_jobs()
    assert sim.job.internal_id in batch_context.machine.waiting
    sim.block = False
    monkeypatch.setattr(batch_context.machine, 'execute_submission',
                        lambda command: 'Submitted batch job 104\n')
    batch_context.machine.submit_jobs()
    assert sim.job.internal_id not in batch_context.machine.waiting
