"""Editing, extending and transferring a workflow between machines."""

import json
import os
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from .. import submission_recovery as recovery
from ..machines import job
from ..nexus_base import nexus_config
from ..project_manager import ProjectManager
from . import NexusTestOrder
from .workflow_support import (
    SOURCE_ROOT,
    WorkflowInput,
    WorkflowSimulation,
    make_sim,
    read_simulation_state,
    read_starts,
    run_project,
    run_script,
    set_flags,
    starts,
    wait_for,
)

pytestmark = pytest.mark.order(NexusTestOrder.PROJECT_MANAGER)


@pytest.mark.parametrize('backend', ['workstation', 'generic_slurm'])
@pytest.mark.parametrize('initial', ['failed', 'prepared'])
def test_manual_input(tmp_path, emulated_queue, backend, initial):
    """Retry from the edited input even when restoring upstream dependencies."""
    manifest = tmp_path/'manifest.json'
    nodes = [{'label': 'A', 'seed': 2},
             {'label': 'B', 'seed': 3, 'fail': True, 'dependencies': [
                 {'producer': 'A', 'results': ['value', 'artifact']}]},
             {'label': 'C', 'seed': 7}]
    spec = {'backend': backend, 'expect_complete': False, 'nodes': nodes}
    if initial == 'prepared':
        spec.update(generate_only=True, stages=['setup'])
    manifest.write_text(json.dumps(spec))
    layout = run_script(tmp_path, manifest, 'failed')
    image = Path(layout['B']['image'])
    assert read_simulation_state(image).failed == (initial == 'failed')
    path = Path(layout['B']['input'])
    payload = json.loads(path.read_text())
    assert payload['scalar_inputs'] == ({'A': 2} if initial == 'failed' else {})
    payload.update(seed=30, fail=False)
    payload['scalar_inputs'] = {'A': 2}
    payload['artifact_inputs'] = {'A': layout['A']['result']}
    path.write_text(json.dumps(payload)+'\n')
    edited = path.read_bytes()
    set_flags(image, 'unset', 'submitted', 'finished', 'failed', 'got_output', 'analyzed')
    state = read_simulation_state(image)
    assert state.setup and state.sent_files and not state.submitted
    assert not state.exited_queue and not state.timed_out, \
        'The retry needs its own queue departure and output deadline'
    nodes.append({'label': 'D', 'seed': 1, 'dependencies': [
        {'producer': 'B', 'results': ['value', 'artifact']}]})
    spec['expect_complete'] = True
    spec.pop('generate_only', None); spec.pop('stages', None)
    manifest.write_text(json.dumps(spec))
    layout = run_script(tmp_path, manifest, 'retry')
    assert path.read_bytes() == edited, \
        "Retrying B from submission must preserve the user's corrected input"
    assert json.loads(Path(layout['B']['result']).read_text())['value'] == 34
    assert json.loads(Path(layout['D']['result']).read_text())['value'] == 69, \
        'New consumer D must receive the repaired result from B'
    assert Counter(event['label'] for event in starts(tmp_path)) == Counter(A=1, B=2 if initial == 'failed' else 1, C=1, D=1), \
        'Only the repaired calculation may repeat when the workflow is extended'
#end def test_manual_input


@pytest.mark.parametrize('reset', ['reset', 'remove'])
def test_generator_reset(tmp_path, reset):
    """After a reset, regenerate the input from the edited script."""
    manifest = tmp_path/'manifest.json'
    spec = {'nodes': [{'label': 'A', 'seed': 2}]}
    manifest.write_text(json.dumps(spec))
    layout = run_script(tmp_path, manifest, 'first')
    image = Path(layout['A']['image'])
    if reset == 'reset':
        set_flags(image, 'reset')
    else:
        image.unlink()
    spec['nodes'][0]['seed'] = 23
    manifest.write_text(json.dumps(spec))
    layout = run_script(tmp_path, manifest, 'regenerated')
    assert json.loads(Path(layout['A']['input']).read_text())['seed'] == 23, \
        'A full reset must regenerate inputs from the revised script'
    assert json.loads(Path(layout['A']['result']).read_text())['value'] == 23
    assert Counter(event['label'] for event in starts(tmp_path)) == Counter(A=2)
#end def test_generator_reset


@pytest.mark.parametrize('blocked', [False, True])
def test_pending_batch_analysis(batch_context, monkeypatch, blocked):
    """Reanalysis of completed batch work must never consume a new queue slot."""
    sim = make_sim(batch_context, 'finished', 5)
    sim.create_directories()
    sim.setup = sim.sent_files = sim.submitted = sim.finished = sim.got_output = True
    sim.analyzed         = False
    sim.process_id       = None
    sim.submission_state = None
    sim.save_image()
    sim.block = blocked
    sim.reconstruct_cascade()
    manager = ProjectManager(); manager.add_simulations(sim)
    monkeypatch.setattr(batch_context.machine, 'lookup_submissions', lambda:
                        recovery.LookupResult(recovery.LookupStatus.UNAVAILABLE))
    recovery.reconcile_submissions(manager)
    assert sim.job.internal_id not in batch_context.machine.waiting, \
        'A finished calculation awaiting analysis must not be queued for execution'
    assert not recovery.recovery_pending(sim)
    assert sim.finished and not sim.analyzed
#end def test_pending_batch_analysis


def test_manual_retry(tmp_path, emulated_queue):
    """Collect and analyze a hand-submitted retry before running a new consumer."""
    manifest = tmp_path/'manifest.json'
    spec = {'backend': 'generic_slurm', 'nodes': [{'label': 'A', 'seed': 2}]}
    manifest.write_text(json.dumps(spec))
    layout = run_script(tmp_path, manifest, 'first')
    path = Path(layout['A']['input'])
    payload = json.loads(path.read_text()); payload['seed'] = 31
    path.write_text(json.dumps(payload)+'\n')
    script = path.parent/'A.sbatch.in'
    script.write_text(script.read_text()+'\n# deliberate manual retry\n')
    preserved = path.read_bytes(), script.read_bytes()
    response = subprocess.run(['sbatch', script.name],
                              cwd            = script.parent,
                              stdout         = subprocess.PIPE,
                              text           = True,
                              check          = True,
                              timeout        = 30
                              )
    pid = response.stdout.split()[-1]
    wait_for(lambda: emulated_queue('inspect')['jobs'][pid]['state'] == 'CD',
             f'manually submitted retry {pid} to finish', timeout=60)
    set_flags(layout['A']['image'], 'unset', 'got_output', 'analyzed', 'failed')
    spec['nodes'].append({'label': 'B', 'seed': 3, 'dependencies': [
        {'producer': 'A', 'results': ['value', 'artifact']}]})
    manifest.write_text(json.dumps(spec))
    layout = run_script(tmp_path, manifest, 'reanalyze')
    assert (path.read_bytes(), script.read_bytes()) == preserved, \
        'Reanalysis must leave the hand-edited input and submission script intact'
    assert json.loads(Path(layout['B']['result']).read_text())['value'] == 65, \
        'B must receive the result from the manual retry even if an older cache exists'
    assert Counter(event['label'] for event in starts(tmp_path)) == Counter(A=2, B=1), \
        'Collecting a manual retry must not run the producer a third time'
    assert len(emulated_queue('inspect')['jobs']) == 3
#end def test_manual_retry


def test_output_flags(workflow_context):
    """Collecting output must not restore stale flags from the remote image."""
    context = workflow_context
    nexus_config.remote_directory = str(context.root/'remote')
    nexus_config.results          = 'results'
    sim = make_sim(context, 'A', 31)
    sim.create_directories(); sim.get_dependencies(); sim.write_inputs(); sim.send_files()
    sim.submitted = sim.finished = sim.failed = sim.got_output = sim.analyzed = True
    sim.save_image()
    sim.copy_file(str(Path(sim.imlocdir)/sim.sim_image), sim.imremdir)
    subprocess.run([sys.executable, str(Path(__file__).with_name('workflow_worker.py')),
                    sim.infile, sim.result_path().name],
        cwd     = sim.locdir,
        check   = True,
        timeout = 30
        )
    for name in [sim.infile, sim.outfile, sim.errfile, sim.result_path().name]:
        path = Path(sim.locdir)/name
        if not path.exists(): path.write_text('')
        sim.copy_file(str(path), sim.remdir)
    sim.failed = sim.got_output = sim.analyzed = False
    sim.save_image()
    sim.get_output()
    assert sim.finished and sim.got_output and not sim.failed and not sim.analyzed, \
        'Collecting output must not restore stale failure or analysis flags'
    sim.analyze()
    assert sim.load_analyzer_image().result['value'] == 31
#end def test_output_flags


def edge(producer, *results):
    return {'producer': producer, 'results': list(results)}
#end def edge


def initial_nodes(blocked=False):
    return [
        {'label': 'A', 'seed': 2},
        {'label': 'B', 'seed': 3, 'block': blocked,
         'dependencies': [edge('A', 'value', 'artifact')]},
    ]
#end def initial_nodes


def final_nodes():
    # Construct the new join before its ancestors. Existing logical paths and
    # labels remain stable while all numerical simulation IDs change.
    return [
        {'label': 'D', 'seed': 11, 'dependencies': [
            edge('B', 'value', 'artifact'), edge('C', 'artifact')]},
        initial_nodes()[1],
        {'label': 'C', 'seed': 5},
        initial_nodes()[0],
        {'label': 'E', 'seed': 13},
    ]
#end def final_nodes


@pytest.mark.parametrize('first_phase', ['completed', 'blocked'])
def test_script_extension(tmp_path, first_phase):
    """Adding work can renumber existing simulations. Reusing a numeric ID must not
    reuse another run's results.
    """
    first_manifest = {'nodes': initial_nodes(blocked=first_phase == 'blocked')}
    if first_phase != 'completed':
        first_manifest['expect_complete'] = False
    manifest = tmp_path/'manifest.json'
    manifest.write_text(json.dumps(first_manifest))
    run_script(tmp_path, manifest, 'first-'+first_phase)
    expected_starts = Counter(A=1, B=1) if first_phase == 'completed' else Counter(A=1)
    assert Counter(event['label'] for event in starts(tmp_path)) == expected_starts
    manifest.write_text(json.dumps({'nodes': final_nodes()}))
    run_script(tmp_path, manifest, 'extended')
    assert Counter(event['label'] for event in starts(tmp_path)) == Counter(A=1, B=1, C=1, D=1, E=1), \
        'Reordering and extending a script must run only the outstanding work'
    layout = json.loads((tmp_path/'layout.json').read_text())
    expected = {'A': 2, 'B': 7, 'C': 5, 'D': 30, 'E': 13}
    for label, value in expected.items():
        result = json.loads(Path(layout[label]['result']).read_text())
        assert result['value'] == value, label
    join_input = json.loads(Path(layout['D']['input']).read_text())
    assert join_input['scalar_inputs'] == {'B': 7}, \
        'An added join must receive the result of its original producer'
    assert join_input['artifact_inputs'] == {
        'B': layout['B']['result'], 'C': layout['C']['result'],
    }
    assert Counter(event['label'] for event in starts(tmp_path)) == Counter(A=1, B=1, C=1, D=1, E=1)
#end def test_script_extension


@pytest.mark.parametrize('results', ['', 'results'])
def test_copied_producer(tmp_path, results):
    """Resolve completed work relative to the copied tree after a machine transfer."""
    source, target = tmp_path/'original', tmp_path/'copied'
    source.mkdir()
    manifest = source/'manifest.json'
    manifest.write_text(json.dumps({'results': results, 'nodes': [{'label': 'A', 'seed': 2}]}))
    run_script(source, manifest, 'original')
    shutil.copytree(source, target)
    shutil.rmtree(source)
    manifest = target/'manifest.json'
    manifest.write_text(json.dumps({'nodes': [
        {'label': 'B', 'seed': 3, 'dependencies': [
            {'producer': 'A', 'results': ['value', 'artifact']}]},
        {'label': 'A', 'seed': 2}]}))
    layout = run_script(target, manifest, 'continued')
    result = json.loads(Path(layout['B']['result']).read_text())
    assert result['value'] == 7
    assert result['artifact_inputs']['A']['path'] == layout['A']['result'], \
        'A copied workflow must read its producer files from the new run tree'
    assert Counter(event['label'] for event in starts(target)) == Counter(A=1, B=1), \
        'Moving the run tree must not repeat a completed calculation'
    assert not source.exists()
#end def test_copied_producer


@pytest.mark.parametrize('backend', ['workstation', 'generic_slurm'])
def test_changed_path(tmp_path, emulated_queue, backend):
    """A new run directory starts fresh even if the identifier is unchanged."""
    manifest = tmp_path/'manifest.json'
    spec = {'backend': backend, 'nodes': [{'label': 'A', 'seed': 2}, {'label': 'C', 'seed': 7}]}
    manifest.write_text(json.dumps(spec))
    layout = run_script(tmp_path, manifest, 'old-path')
    old_result = Path(layout['A']['result'])
    old_bytes = old_result.read_bytes()
    spec['nodes'][0].update(path='new_A', seed=31)
    manifest.write_text(json.dumps(spec))
    layout = run_script(tmp_path, manifest, 'new-path')
    assert Path(layout['A']['result']) != old_result
    assert json.loads(Path(layout['A']['result']).read_text())['value'] == 31, \
        'A new run path must not inherit a result just because the identifier matches'
    assert old_result.read_bytes() == old_bytes
    assert Counter(event['label'] for event in starts(tmp_path)) == Counter(A=2, C=1)
#end def test_changed_path


def test_inactive_batch(batch_context, monkeypatch):
    """Leave jobs assigned to another machine out of local recovery."""
    sim = make_sim(batch_context, 'inactive', 5)
    sim.create_directories()
    sim.setup = sim.sent_files = sim.submitted = True
    sim.process_id = 101
    sim.save_image()
    sim.block = True
    sim.reconstruct_cascade()
    manager = ProjectManager(); manager.add_simulations(sim)
    monkeypatch.setattr(batch_context.machine, 'lookup_submissions', lambda:
                        pytest.fail('Inactive stage requested per-simulation recovery'))
    recovery.reconcile_submissions(manager)
    assert sim not in recovery.submission_owners(manager), \
        'A blocked stage for another machine must stay out of local job recovery'
    assert len(batch_context.machine.waiting) == 0 and len(batch_context.machine.processes) == 0
#end def test_inactive_batch


@pytest.mark.parametrize('serial', [False, True])
def test_workstation_to_cluster(tmp_path, emulated_queue, serial):
    """Extend copied workstation results with a cluster bundle and a consumer."""
    source, target = tmp_path/'desktop', tmp_path/'cluster'
    source.mkdir()
    nodes = [
        {'label': 'A', 'seed': 2},
        {'label': 'B', 'seed': 3, 'dependencies': [
            {'producer': 'A', 'results': ['value', 'artifact']}]},
        {'label': 'Q1', 'seed': 11, 'block': True, 'dependencies': [
            {'producer': 'B', 'results': ['value', 'artifact']}]},
        {'label': 'Q2', 'seed': 13, 'block': True, 'dependencies': [
            {'producer': 'B', 'results': ['artifact']}]},
        {'label': 'R', 'seed': 5},
        {'label': 'S', 'seed': 1, 'dependencies': [
            {'producer': 'R', 'results': ['value', 'artifact']}]},
    ]
    manifest = source/'manifest.json'
    manifest.write_text(json.dumps({'nodes': nodes, 'expect_complete': False}))
    run_script(source, manifest, 'desktop')
    assert Counter(event['label'] for event in starts(source)) == Counter(A=1, B=1, R=1, S=1)
    shutil.copytree(source, target)
    shutil.rmtree(source)
    for node in nodes: node['block'] = False
    nodes.insert(0, {'label': 'D', 'seed': 17, 'dependencies': [
        {'producer': 'Q1', 'results': ['value']},
        {'producer': 'Q2', 'results': ['artifact']}]})
    manifest = target/'manifest.json'
    manifest.write_text(json.dumps({'backend': 'generic_slurm', 'nodes': nodes,
        'bundles': [{'label': 'bundle', 'members': ['Q1', 'Q2'], 'serial': serial}]}))
    layout = run_script(target, manifest, 'cluster')
    assert json.loads(Path(layout['D']['result']).read_text())['value'] == 62, \
        'The new cluster consumer must receive the results of the extended bundle'
    assert Counter(event['label'] for event in starts(target)) == Counter(A=1, B=1, R=1, S=1, Q1=1, Q2=1, D=1), \
        'Cluster continuation must reuse completed workstation results'
    jobs = emulated_queue('inspect')['jobs']
    assert len(jobs) == 2 and {row['name'] for row in jobs.values()} == {'bundle', 'D'}
    assert len(emulated_queue('inspect')['jobs']) == 2
#end def test_workstation_to_cluster


def test_missing_file(workflow_context):
    """Allow a missing file to be restored before submission."""
    context = workflow_context
    nexus_config.local_directory  = str(context.root/'local')
    nexus_config.remote_directory = str(context.root/'remote')
    nexus_config.results          = 'collected'
    assets = context.root/'assets'; assets.mkdir()
    nexus_config.file_locations.append(str(assets))
    sim = make_sim(context, 'A', 5)
    sim.files.add('required payload.dat')
    sim.create_directories(); sim.get_dependencies(); sim.write_inputs()
    with pytest.raises(FileNotFoundError, match='required payload.dat'):
        sim.send_files()
    assert not sim.sent_files and not sim.submitted
    assert len(context.machine.processes) == 0
    expected = b'input data\x00with binary contents\xff\n'
    (assets/'required payload.dat').write_bytes(expected)
    sim.send_files()
    assert sim.sent_files
    assert (Path(sim.remdir)/'required payload.dat').read_bytes() == expected
    assert (Path(sim.remdir)/sim.infile).read_bytes() == (Path(sim.locdir)/sim.infile).read_bytes()
    assert Path(sim.imremdir, sim.sim_image).exists()
    assert not context.event_log.exists()
#end def test_missing_file


def test_shared_directory(workflow_context):
    """Sharing a directory is safe when the simulations use disjoint files."""
    context = workflow_context
    a = WorkflowSimulation(
        identifier = 'A',
        path       = 'shared',
        job        = job(machine=context.machine.name, cores=1, serial=True),
        input      = WorkflowInput('A', 5, context.event_log)
        )
    b = WorkflowSimulation(
        identifier   = 'B',
        path         = 'shared',
        job          = job(machine=context.machine.name, cores=1, serial=True),
        input        = WorkflowInput('B', 3, context.event_log),
        dependencies = [(a, 'value', 'artifact')]
        )
    run_project(context, [a, b])
    assert a.locdir == b.locdir and a.imlocdir != b.imlocdir
    assert a.completed() and b.completed()
    assert json.loads(b.result_path().read_text())['value'] == 13
    assert read_starts(context) == Counter(A=1, B=1)
#end def test_shared_directory


@pytest.mark.parametrize('field', ['infile', 'outfile', 'errfile'])
def test_file_collision(workflow_context, field):
    """Reject conflicting filenames before either application starts."""
    context = workflow_context
    sims = []
    for label in ['A', 'B']:
        sims.append(WorkflowSimulation(
            identifier = label,
            path       = 'shared',
            job        = job(machine=context.machine.name, cores=1, serial=True),
            input      = WorkflowInput(label, 1, context.event_log),
            **{field: 'collision.txt'}
            ))
    manager = ProjectManager(); manager.add_simulations(sims)
    with pytest.raises((FileExistsError, ValueError), match='overlap|collis|same file'):
        manager.run_project()
    assert len(context.machine.processes) == 0 and not context.event_log.exists(), \
        'Reject file collisions before either application can overwrite the other'
#end def test_file_collision


def test_path_spaces(tmp_path):
    # Every shell token produced by the existing unsafe rm remains confined
    # to this test directory. The deliberately exposed sibling is test-owned.
    root = tmp_path/'project space'; root.mkdir()
    sibling = tmp_path/'project'; sibling.write_text('unrelated sibling must remain\n')
    manifest = root/'manifest.json'
    manifest.write_text(json.dumps({'nodes': [
        {'label': 'A', 'seed': 5}, {'label': 'B', 'seed': 3, 'dependencies': [
            {'producer': 'A', 'results': ['value', 'artifact']}]}]}))
    environment = os.environ.copy(); environment['PYTHONPATH'] = str(SOURCE_ROOT)
    with (root/'driver.log').open('w') as log:
        result = subprocess.run([sys.executable, '-B', '-m', 'nexus.tests.workflow_driver',
            '--root', str(root), '--manifest', str(manifest)],
            cwd     = tmp_path,
            env     = environment,
            stdout  = log,
            stderr  = subprocess.STDOUT,
            timeout = 120
            )
    if result.returncode != 0:
        raise RuntimeError('Space-path workflow did not establish a completed reference: '+(root/'driver.log').read_text())
    if Counter(event['label'] for event in starts(root)) != Counter(A=1, B=1):
        raise RuntimeError('Space-path reference did not execute the intended applications once')
    layout = json.loads((root/'layout.json').read_text())
    assert json.loads(Path(layout['B']['result']).read_text())['value'] == 13
    assert sibling.is_file(), 'Saving a simulation image removed an unrelated sibling file'
    assert sibling.read_text() == 'unrelated sibling must remain\n'
#end def test_path_spaces
