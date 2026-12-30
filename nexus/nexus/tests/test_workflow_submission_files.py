"""Submission-file generation baselines never override user-edited content."""

import os
import pickle
import shutil
import signal
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from . import NexusTestOrder
from .workflow_support import SOURCE_ROOT, make_sim, set_flags

pytestmark = pytest.mark.order(NexusTestOrder.PROJECT_MANAGER)


def prepare(context):
    sim = make_sim(context, 'A', 3)
    sim.create_directories(); sim.get_dependencies(); sim.write_inputs(); sim.send_files()
    return sim, Path(sim.job.directory)/sim.job.subfile
#end def prepare


@pytest.mark.parametrize('kind', ['generated', 'manual', 'legacy', 'missing'])
@pytest.mark.parametrize('edit_when_waiting', [False, True])
def test_job_file_refresh(batch_context, monkeypatch, kind, edit_when_waiting):
    """A user can edit a job script after setup, while Nexus waits for a queue slot."""
    sim, script = prepare(batch_context)
    source_input = Path(sim.locdir)/sim.infile
    payload = source_input.read_bytes().replace(b'"seed": 3', b'"seed": 30')
    source_input.write_bytes(payload)
    old = script.read_bytes()
    if kind == 'generated':
        script.chmod(0o640)
        os.utime(script, ns=(1_000_000_000, 2_000_000_000))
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
    if kind == 'legacy':
        assert submitted[0] == preserved, \
            'Without a saved checksum, regenerating the script risks losing user edits'
    elif kind == 'manual':
        when = 'while waiting for a queue slot' if edit_when_waiting else 'before submission'
        assert submitted[0] == preserved, \
            f'The scheduler must receive the script the user edited {when}'
    else:
        assert b'updated_job' in submitted[0], \
            f'Submit the current job settings when the script is {kind}'
    assert source_input.read_bytes() == payload, \
        'Refreshing scheduler settings must not overwrite the edited simulation input'
    assert sim.setup and sim.sent_files
#end def test_job_file_refresh


def test_job_file_failure(batch_context, monkeypatch):
    """A publication error must leave the previous submission script intact."""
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
#end def test_job_file_failure


def test_job_file_symlink(batch_context):
    """A site may keep its batch script outside the run directory via a symlink."""
    sim, script = prepare(batch_context)
    referent = script.with_name('shared-script.in')
    script.rename(referent)
    script.symlink_to(referent.name)
    sim.job.postsub = 'printf changed > marker'
    assert sim.write_job()
    assert script.is_symlink(), "Keep the user's submission link"
    assert b'printf changed' in referent.read_bytes(), \
        'Write the new job settings to the link target'
#end def test_job_file_symlink


def test_interrupted_refresh(batch_context, monkeypatch):
    """Kill Nexus after publishing the script and before saving its new checksum."""
    sim, script = prepare(batch_context)
    program = '''import os,signal,sys
from pathlib import Path
from types import SimpleNamespace
from nexus.nexus_base import nexus_config
from nexus.tests.workflow_support import generic_machine, make_sim
root = Path(sys.argv[1])
nexus_config.local_directory=nexus_config.remote_directory=str(root)
context=SimpleNamespace(root=root,machine=generic_machine(),event_log=root/'events.jsonl')
sim=make_sim(context,'A',3);sim.load_image()
sim.job.postsub='printf fresh_job > marker'
target=Path(sim.job.directory)/sim.job.subfile
replace=os.replace
def barrier(source, destination):
    replace(source, destination)
    if Path(destination) == target:
        os.kill(os.getpid(), signal.SIGKILL)

os.replace = barrier
sim.prepare_submission(directory=os.getcwd())
raise AssertionError('kill boundary was not reached')
'''
    environment = dict(os.environ, PYTHONPATH=str(SOURCE_ROOT))
    child = subprocess.run([sys.executable, '-c', program, str(batch_context.root)],
                           cwd            = batch_context.root,
                           env            = environment,
                           capture_output = True,
                           timeout        = 60
                           )
    assert child.returncode == -signal.SIGKILL, child.stderr.decode()
    contents = script.read_bytes()
    assert b'fresh_job' in contents
    assert contents.startswith(b'#!/bin/bash') and contents.endswith(b'\n')
    sim.load_image(); sim.job.postsub = 'printf fresh_job > marker'
    sim.submit()
    submitted = []
    monkeypatch.setattr(batch_context.machine, 'execute_submission', lambda command:
                        (submitted.append(script.read_bytes()) or 'Submitted batch job 104\n'))
    batch_context.machine.submit_jobs()
    assert len(submitted) == 1, 'Resume must submit exactly once'
    assert b'fresh_job' in submitted[0], \
        'The recovered job must use the fully published script'
#end def test_interrupted_refresh


@pytest.mark.parametrize('name', [
    'workflow_andes', 'eos', 'theta', 'summit', 'supermuc', 'flux',
    ])
def test_scheduler_scripts(workflow_context, name):
    from ..machines import FluxMachine, Machine, job
    from .workflow_support import WorkflowAndes, WorkflowInput, WorkflowSimulation
    context = workflow_context
    if name == 'workflow_andes':
        machine = WorkflowAndes()
    elif name == 'flux':
        machine = FluxMachine(
                        nodes          = 2,
                        procs_per_node = 1,
                        cores_per_proc = 4,
                        ram_per_node   = 8,
                        queue_size     = 2,
                        name           = 'checksum_flux',
                        )
    else:
        machine = Machine.get(name)
    try:
        sim = WorkflowSimulation(
            identifier = 'A',
            path       = 'A',
            job        = job(machine=machine.name, nodes=2, account='ABC123', hours=1),
            input      = WorkflowInput('A', 3, context.event_log)
            )
        sim.create_directories(); sim.get_dependencies(); sim.write_inputs()
        script = Path(sim.job.directory)/sim.job.subfile
        assert script.is_file() and (sim.submission_script_hash is not None and len(sim.submission_script_hash) > 0)
        original_input = (Path(sim.locdir)/sim.infile).read_bytes()
        sim.job.postsub = 'printf adapter_refresh > marker'
        assert sim.write_job(), \
            f'Refresh an untouched {name} script when job settings change'
        assert b'adapter_refresh' in script.read_bytes(), \
            f'The new {name} script must include the updated post-run command'
        script.write_bytes(script.read_bytes()+b'\n# manual adapter override\n')
        manual = script.read_bytes()
        sim.job.postsub = 'printf another_change > marker'
        assert not sim.write_job(), f'Do not regenerate a manually edited {name} script'
        assert script.read_bytes() == manual, \
            f'The submitted {name} script must retain manual edits'
        assert (Path(sim.locdir)/sim.infile).read_bytes() == original_input
    finally:
        if name in ('workflow_andes', 'flux'):
            Machine.machines.pop(machine.name)
#end def test_scheduler_scripts


def test_machine_output_names(batch_context):
    """A new scheduler header must write the very files Nexus will check."""
    from ..machines import Machine
    from ..simulation import Simulation
    from .workflow_support import WorkflowAndes

    old, script = prepare(batch_context)
    Simulation.clear_all_sims()
    machine = WorkflowAndes()
    try:
        machine.account = 'ABC123'
        batch_context.machine = machine
        sim = make_sim(batch_context, 'A', 3)
        assert sim.outfile != old.outfile
        sim.reconstruct_cascade()
        assert sim.write_job()
        header = script.read_text().splitlines()
        assert f'#SBATCH -o {sim.outfile}' in header, \
            'After a machine change Nexus could wait forever for the wrong output'
        assert f'#SBATCH -e {sim.errfile}' in header
    finally:
        Machine.machines.pop(machine.name)
#end def test_machine_output_names


@pytest.mark.parametrize('object_image', [False, True])
def test_legacy_checksum(batch_context, object_image):
    """Without a saved checksum the current script may contain manual edits."""
    sim, script = prepare(batch_context)
    image = Path(sim.imlocdir)/sim.sim_image
    fields = pickle.loads(image.read_bytes())
    fields.pop('submission_script_hash'); fields.pop('_dependencies_deferred')
    image.write_bytes(pickle.dumps(SimpleNamespace(**fields) if object_image else fields))
    sim.load_image()
    assert sim.submission_script_hash is None and not sim._dependencies_deferred
    original = script.read_bytes()
    sim.job.postsub = 'printf script_change > marker'
    assert not sim.write_job(), \
        'Without an old checksum Nexus cannot distinguish user edits from generated text'
    assert script.read_bytes() == original, \
        'Keep the legacy script intact for resubmission'
#end def test_legacy_checksum


def test_copied_reset(batch_context):
    """Saved paths can still point to the original tree. Resetting the copy must leave
    that run recoverable.
    """
    sim, script = prepare(batch_context)
    original = Path(sim.imlocdir)/'job-123.started'
    original.write_text('original execution provenance\n')
    copied = batch_context.root/'copied_run'
    shutil.copytree(sim.locdir, copied)
    image = copied/Path(sim.imlocdir).name/sim.sim_image
    copied_receipt = image.parent/original.name
    set_flags(image, 'unset', 'submitted')
    assert original.read_text() == 'original execution provenance\n', \
        "Resetting a copied workflow must not alter the original run's job records"
    assert not copied_receipt.exists(), \
        'A reset must disassociate the copy from the earlier execution'
    assert (image.parent/'job-records.archive/reset-1'/original.name).read_text() == original.read_text()
#end def test_copied_reset


def test_template_refresh(batch_context):
    """Refresh generated templates without overriding local edits."""
    sim, script = prepare(batch_context)
    sim.job.template = '#!/bin/sh\n@NEXUS_RECORD_JOB@\nprintf template_body\n'
    assert sim.write_job()
    assert b'@NEXUS_RECORD_JOB@' not in script.read_bytes()
    assert b'template_body' in script.read_bytes()
    script.write_bytes(script.read_bytes()+b'# retained user text\n')
    manual = script.read_bytes()
    sim.job.template = '#!/bin/sh\nprintf different_template\n'
    assert not sim.write_job() and script.read_bytes() == manual
#end def test_template_refresh
