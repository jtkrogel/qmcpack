"""Preparation cannot publish fictional execution or replace real execution state."""
from collections import Counter
import json
from pathlib import Path

import pytest

from nexus.nexus_base import nexus_config
from nexus.nexus_base import SimStage
from .test_workflow_dags import make_sim, workflow_context
from .test_workflow_recovery import start_driver, starts, stop_owned_processes
from .test_workflow_slurm import emulated_queue
from .workflow_support import read_simulation_state


def nodes():
    return [{'label': 'A', 'seed': 2}, {'label': 'B', 'seed': 3},
            {'label': 'C', 'seed': 11, 'dependencies': [
                {'producer': 'A', 'results': ['value', 'artifact']},
                {'producer': 'B', 'results': ['artifact']}]}]


@pytest.mark.parametrize('backend,bundle_mode', [
    ('workstation', 'none'), ('generic_slurm', 'none'),
    ('generic_slurm', 'concurrent'), ('generic_slurm', 'serial'),
])
@pytest.mark.parametrize('preparation', ['generate_all', 'setup_only'])
def test_preparation_does_not_publish_fictional_completion(tmp_path, emulated_queue, backend, bundle_mode, preparation):
    spec = dict(backend=backend, nodes=nodes(), expect_complete=False)
    if preparation == 'generate_all':
        spec['generate_only'] = True
    else:
        spec['stages'] = ['setup']
    if bundle_mode != 'none':
        spec['bundles'] = [dict(label='group', members=['A', 'B'], serial=bundle_mode == 'serial')]
    manifest = tmp_path/'manifest.json'; manifest.write_text(json.dumps(spec))
    drivers = []
    try:
        for phase in ['generate', 'generate-again']:
            process = start_driver(tmp_path, manifest, phase); drivers.append(process)
            assert process.wait(timeout=120) == 0, (tmp_path/(phase+'.log')).read_text()
            assert not starts(tmp_path) and not emulated_queue('inspect')['jobs']
            layout = json.loads((tmp_path/'layout.json').read_text())
            for name, row in layout.items():
                state = read_simulation_state(row['image'])
                assert state.setup and state.sent_files
                assert not any([state.submitted, state.finished, state.failed, state.got_output, state.analyzed])
                assert state.process_id is None and state.submission_state is None and state.process_identity is None
                # Durable preparation state is needed across interpreters;
                # only the named-result consumer awaits real dependency data.
                assert state._dependencies_deferred is (name == 'C')
        spec.pop('generate_only', None); spec.pop('stages', None); spec.pop('expect_complete')
        manifest.write_text(json.dumps(spec))
        for phase in ['execute', 'unchanged']:
            process = start_driver(tmp_path, manifest, phase); drivers.append(process)
            assert process.wait(timeout=120) == 0, (tmp_path/(phase+'.log')).read_text()
            assert Counter(row['label'] for row in starts(tmp_path)) == Counter(A=1, B=1, C=1)
            assert json.loads(Path(layout['C']['result']).read_text())['value'] == 18
            assert not read_simulation_state(layout['C']['image'])._dependencies_deferred
        if backend == 'generic_slurm':
            assert len(emulated_queue('inspect')['jobs']) == (3 if bundle_mode == 'none' else 2)
    finally:
        stop_owned_processes(tmp_path, drivers)


@pytest.mark.parametrize('method', ['submit', 'execute', 'update_process_id', 'check_status', 'get_output', 'analyze'])
def test_direct_execution_methods_cannot_publish_generation_as_execution(workflow_context, method):
    sim = make_sim(workflow_context, 'A', 2)
    nexus_config.generate_only = True
    sim.progress()
    image = Path(sim.imlocdir)/sim.sim_image
    before = image.read_bytes()
    # A fake Machine job must not become persisted Simulation execution state.
    sim.job.finished = True; sim.job.system_id = 999
    getattr(sim, method)()
    assert not any([sim.submitted, sim.finished, sim.got_output, sim.analyzed])
    assert sim.process_id is None
    assert image.read_bytes() == before
    assert not workflow_context.machine.waiting and not workflow_context.machine.processes


@pytest.mark.parametrize('backend', ['workstation', 'generic_slurm'])
def test_generation_preserves_genuinely_completed_work(tmp_path, emulated_queue, backend):
    spec = dict(backend=backend, nodes=nodes())
    manifest = tmp_path/'manifest.json'; manifest.write_text(json.dumps(spec))
    drivers = []
    try:
        first = start_driver(tmp_path, manifest, 'execute'); drivers.append(first)
        assert first.wait(timeout=120) == 0
        layout = json.loads((tmp_path/'layout.json').read_text())
        paths = [Path(row['input']) for row in layout.values()]
        paths += [Path(row['image']).parent/'analyzer.p' for row in layout.values()]
        before = [(path.read_bytes(), path.stat().st_mtime_ns) for path in paths]
        old_ids = {name:read_simulation_state(row['image']).process_id for name,row in layout.items()}
        spec['generate_only'] = True; manifest.write_text(json.dumps(spec))
        generated = start_driver(tmp_path, manifest, 'generate'); drivers.append(generated)
        assert generated.wait(timeout=120) == 0
        assert [(path.read_bytes(), path.stat().st_mtime_ns) for path in paths] == before
        assert Counter(row['label'] for row in starts(tmp_path)) == Counter(A=1, B=1, C=1)
        for name, row in layout.items():
            state = read_simulation_state(row['image'])
            assert state.submitted and state.finished and state.analyzed and not state.failed
            assert state.process_id == old_ids[name]
    finally:
        stop_owned_processes(tmp_path, drivers)


@pytest.mark.parametrize('preparation', ['generate_all', 'setup_only'])
def test_preparation_preserves_a_real_pending_submission(tmp_path, emulated_queue, preparation):
    emulated_queue('configure', {'hold': True})
    spec = dict(backend='generic_slurm', nodes=[dict(label='A', seed=5)],
                monitor=False, expect_complete=False)
    manifest = tmp_path/'manifest.json'; manifest.write_text(json.dumps(spec))
    drivers = []
    try:
        first = start_driver(tmp_path, manifest, 'submit'); drivers.append(first)
        assert first.wait(timeout=120) == 0
        layout = json.loads((tmp_path/'layout.json').read_text())
        image = layout['A']['image']; before = read_simulation_state(image)
        assert before.submitted and not before.finished
        if preparation == 'generate_all':
            spec['generate_only'] = True
        else:
            spec['stages'] = ['setup']
        manifest.write_text(json.dumps(spec))
        generated = start_driver(tmp_path, manifest, 'generate'); drivers.append(generated)
        assert generated.wait(timeout=120) == 0
        after = read_simulation_state(image)
        assert after.process_id == before.process_id and after.timestamps == before.timestamps
        assert after.submitted and not after.finished and not after.analyzed
        assert len(emulated_queue('inspect')['jobs']) == 1 and not starts(tmp_path)
        spec.pop('generate_only', None); spec.pop('stages', None)
        spec.pop('monitor'); spec.pop('expect_complete')
        manifest.write_text(json.dumps(spec)); emulated_queue('configure', {'hold': False})
        resumed = start_driver(tmp_path, manifest, 'resume'); drivers.append(resumed)
        assert resumed.wait(timeout=120) == 0
        assert Counter(row['label'] for row in starts(tmp_path)) == Counter(A=1)
    finally:
        stop_owned_processes(tmp_path, drivers)


@pytest.mark.parametrize('preparation', ['generate_all', 'setup_only'])
def test_preparation_reconstruction_does_not_control_a_saved_process(workflow_context, monkeypatch, preparation):
    sim = make_sim(workflow_context, 'A', 2); sim.create_directories()
    sim.submitted = True; sim.process_id = 123
    sim.save_image()
    if preparation == 'generate_all':
        nexus_config.generate_only = True
    else:
        nexus_config.stages = SimStage.setup
    monkeypatch.setattr(sim.job, 'reenter_queue', lambda: pytest.fail('Reentered a job during preparation'))
    monkeypatch.setattr('nexus.workstation_recovery.restore', lambda sim: pytest.fail('Adopted a process during preparation'))
    sim.reconstruct_cascade()
    assert sim.submitted and sim.process_id == 123 and not sim.finished
    assert not workflow_context.machine.processes and not workflow_context.machine.waiting
