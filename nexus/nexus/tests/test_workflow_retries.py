"""User-directed regeneration, preserved-file retries, and postprocessing."""
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys

import pytest

from nexus import submission_recovery as recovery
from nexus.project_manager import ProjectManager
from nexus.nexus_base import nexus_config
from .test_submission_recovery import batch_context
from .test_workflow_dags import make_sim, workflow_context
from .test_workflow_recovery import start_driver, starts, stop_owned_processes, wait_for
from .test_workflow_slurm import emulated_queue
from .workflow_support import read_simulation_state


def set_flags(image, command, *flags):
    tool = Path(__file__).parents[1]/'bin/nxs-sim'
    subprocess.run([sys.executable, str(tool), command, *flags, str(image)],
                   check=True, capture_output=True, timeout=30)


def run_script(root, manifest, phase, drivers):
    driver = start_driver(root, manifest, phase)
    drivers.append(driver)
    assert driver.wait(timeout=120) == 0, (root/(phase+'.log')).read_text()
    return json.loads((root/'layout.json').read_text())


@pytest.mark.parametrize('backend', ['workstation', 'generic_slurm'])
@pytest.mark.parametrize('initial', ['failed', 'prepared'])
def test_retained_setup_preserves_manual_input_on_named_dependency_retry(
        tmp_path, emulated_queue, backend, initial):
    manifest = tmp_path/'manifest.json'
    nodes = [{'label': 'A', 'seed': 2},
             {'label': 'B', 'seed': 3, 'fail': True, 'dependencies': [
                 {'producer': 'A', 'results': ['value', 'artifact']}]},
             {'label': 'C', 'seed': 7}]
    spec = {'backend': backend, 'expect_complete': False, 'nodes': nodes}
    if initial == 'prepared':
        spec.update(generate_only=True, stages=['setup'])
    manifest.write_text(json.dumps(spec))
    drivers = []
    try:
        layout = run_script(tmp_path, manifest, 'failed', drivers)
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
        nodes.append({'label': 'D', 'seed': 1, 'dependencies': [
            {'producer': 'B', 'results': ['value', 'artifact']}]})
        spec['expect_complete'] = True
        spec.pop('generate_only', None); spec.pop('stages', None)
        manifest.write_text(json.dumps(spec))
        layout = run_script(tmp_path, manifest, 'retry', drivers)
        assert path.read_bytes() == edited
        assert json.loads(Path(layout['B']['result']).read_text())['value'] == 34
        assert json.loads(Path(layout['D']['result']).read_text())['value'] == 69
        assert Counter(event['label'] for event in starts(tmp_path)) == Counter(A=1, B=2 if initial == 'failed' else 1, C=1, D=1)
    finally:
        stop_owned_processes(tmp_path, drivers)


@pytest.mark.parametrize('reset', ['reset', 'remove'])
def test_generator_edit_and_reset_regenerate_input(tmp_path, reset):
    manifest = tmp_path/'manifest.json'
    spec = {'nodes': [{'label': 'A', 'seed': 2}]}
    manifest.write_text(json.dumps(spec))
    drivers = []
    try:
        layout = run_script(tmp_path, manifest, 'first', drivers)
        image = Path(layout['A']['image'])
        if reset == 'reset':
            set_flags(image, 'reset')
        else:
            image.unlink()
        spec['nodes'][0]['seed'] = 23
        manifest.write_text(json.dumps(spec))
        layout = run_script(tmp_path, manifest, 'regenerated', drivers)
        assert json.loads(Path(layout['A']['input']).read_text())['seed'] == 23
        assert json.loads(Path(layout['A']['result']).read_text())['value'] == 23
        assert Counter(event['label'] for event in starts(tmp_path)) == Counter(A=2)
    finally:
        stop_owned_processes(tmp_path, drivers)


@pytest.mark.parametrize('blocked', [False, True])
def test_finished_unanalyzed_batch_work_is_not_registered_for_execution(
        batch_context, monkeypatch, blocked):
    sim = make_sim(batch_context, 'finished', 5)
    sim.create_directories()
    sim.setup = sim.sent_files = sim.submitted = sim.finished = sim.got_output = True
    sim.analyzed = False
    sim.process_id = None
    sim.submission_state = None
    sim.save_image()
    sim.block = blocked
    sim.reconstruct_cascade()
    manager = ProjectManager(); manager.add_simulations(sim)
    monkeypatch.setattr(batch_context.machine, 'lookup_submissions', lambda:
                        recovery.LookupResult(recovery.LookupStatus.UNAVAILABLE))
    recovery.reconcile_submissions(manager)
    assert sim.job.internal_id not in batch_context.machine.waiting
    assert not recovery.recovery_pending(sim)
    assert sim.finished and not sim.analyzed


def test_finished_manual_retry_recollects_and_reanalyzes_without_submission(
        tmp_path, emulated_queue):
    manifest = tmp_path/'manifest.json'
    spec = {'backend': 'generic_slurm', 'nodes': [{'label': 'A', 'seed': 2}]}
    manifest.write_text(json.dumps(spec))
    drivers = []
    try:
        layout = run_script(tmp_path, manifest, 'first', drivers)
        path = Path(layout['A']['input'])
        payload = json.loads(path.read_text()); payload['seed'] = 31
        path.write_text(json.dumps(payload)+'\n')
        script = path.parent/'A.sbatch.in'
        script.write_text(script.read_text()+'\n# deliberate manual retry\n')
        preserved = path.read_bytes(), script.read_bytes()
        response = subprocess.run(['sbatch', script.name], cwd=script.parent,
                                  capture_output=True, text=True, check=True, timeout=30)
        pid = response.stdout.split()[-1]
        wait_for(lambda: emulated_queue('inspect')['jobs'][pid]['state'] == 'CD', timeout=60)
        set_flags(layout['A']['image'], 'unset', 'got_output', 'analyzed', 'failed')
        spec['nodes'].append({'label': 'B', 'seed': 3, 'dependencies': [
            {'producer': 'A', 'results': ['value', 'artifact']}]})
        manifest.write_text(json.dumps(spec))
        layout = run_script(tmp_path, manifest, 'reanalyze', drivers)
        assert (path.read_bytes(), script.read_bytes()) == preserved
        assert json.loads(Path(layout['B']['result']).read_text())['value'] == 65
        assert Counter(event['label'] for event in starts(tmp_path)) == Counter(A=2, B=1)
        assert len(emulated_queue('inspect')['jobs']) == 3
    finally:
        stop_owned_processes(tmp_path, drivers)


def test_output_collection_does_not_restore_stale_remote_flags(workflow_context):
    context = workflow_context
    nexus_config.remote_directory = str(context.root/'remote')
    nexus_config.results = 'results'
    sim = make_sim(context, 'A', 31)
    sim.create_directories(); sim.get_dependencies(); sim.write_inputs(); sim.send_files()
    sim.submitted = sim.finished = sim.failed = sim.got_output = sim.analyzed = True
    sim.save_image()
    sim.copy_file(str(Path(sim.imlocdir)/sim.sim_image), sim.imremdir)
    subprocess.run([sys.executable, str(Path(__file__).with_name('workflow_worker.py')),
                    sim.infile, sim.result_path().name], cwd=sim.locdir, check=True, timeout=30)
    for name in [sim.infile, sim.outfile, sim.errfile, sim.result_path().name]:
        path = Path(sim.locdir)/name
        if not path.exists(): path.write_text('')
        sim.copy_file(str(path), sim.remdir)
    sim.failed = sim.got_output = sim.analyzed = False
    sim.save_image()
    sim.get_output()
    assert sim.finished and sim.got_output and not sim.failed and not sim.analyzed
    sim.analyze()
    assert sim.load_analyzer_image().result['value'] == 31
