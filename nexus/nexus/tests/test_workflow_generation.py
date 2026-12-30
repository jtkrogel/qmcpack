"""Preparation cannot publish fictional execution or replace real execution state."""
from collections import Counter
import json
from pathlib import Path

import pytest

from .workflow_support import run_script, starts, read_simulation_state

from .test_workflow_slurm import emulated_queue


def nodes():
    return [{'label': 'A', 'seed': 2}, {'label': 'B', 'seed': 3},
            {'label': 'C', 'seed': 11, 'dependencies': [
                {'producer': 'A', 'results': ['value', 'artifact']},
                {'producer': 'B', 'results': ['artifact']}]}]


@pytest.mark.parametrize('backend,bundle_mode,preparation', [
    ('workstation', 'none', 'generate_all'),
    ('workstation', 'none', 'setup_only'),
    ('generic_slurm', 'none', 'setup_only'),
    ('generic_slurm', 'concurrent', 'generate_all'),
    ('generic_slurm', 'serial', 'setup_only'),
])
def test_preparation_does_not_publish_fictional_completion(tmp_path, emulated_queue, backend, bundle_mode, preparation):
    spec = dict(backend=backend, nodes=nodes(), expect_complete=False)
    if preparation == 'generate_all':
        spec['generate_only'] = True
    else:
        spec['stages'] = ['setup']
    if bundle_mode != 'none':
        spec['bundles'] = [dict(label='group', members=['A', 'B'], serial=bundle_mode == 'serial')]
    manifest = tmp_path/'manifest.json'; manifest.write_text(json.dumps(spec))
    phase = 'generate'
    run_script(tmp_path, manifest, phase)
    assert not starts(tmp_path) and len(emulated_queue('inspect')['jobs'])==0
    layout = json.loads((tmp_path/'layout.json').read_text())
    for name, row in layout.items():
        state = read_simulation_state(row['image'])
        assert state.setup and state.sent_files
        assert not any([state.submitted, state.finished, state.failed, state.got_output, state.analyzed])
        assert state.process_id is None
    spec.pop('generate_only', None); spec.pop('stages', None); spec.pop('expect_complete')
    manifest.write_text(json.dumps(spec))
    phase = 'execute'
    run_script(tmp_path, manifest, phase)
    assert Counter(row['label'] for row in starts(tmp_path)) == Counter(A=1, B=1, C=1)
    assert json.loads(Path(layout['C']['result']).read_text())['value'] == 18
    if backend == 'generic_slurm':
        assert len(emulated_queue('inspect')['jobs']) == (3 if bundle_mode == 'none' else 2)


@pytest.mark.parametrize('backend', ['workstation', 'generic_slurm'])
def test_generation_preserves_genuinely_completed_work(tmp_path, emulated_queue, backend):
    spec = dict(backend=backend, nodes=nodes())
    manifest = tmp_path/'manifest.json'; manifest.write_text(json.dumps(spec))
    run_script(tmp_path, manifest, 'execute')
    layout = json.loads((tmp_path/'layout.json').read_text())
    paths = [Path(row['input']) for row in layout.values()]
    paths += [Path(row['image']).parent/'analyzer.p' for row in layout.values()]
    before = [(path.read_bytes(), path.stat().st_mtime_ns) for path in paths]
    old_ids = {name:read_simulation_state(row['image']).process_id for name,row in layout.items()}
    spec['generate_only'] = True; manifest.write_text(json.dumps(spec))
    run_script(tmp_path, manifest, 'generate')
    assert [(path.read_bytes(), path.stat().st_mtime_ns) for path in paths] == before
    assert Counter(row['label'] for row in starts(tmp_path)) == Counter(A=1, B=1, C=1)
    for name, row in layout.items():
        state = read_simulation_state(row['image'])
        assert state.submitted and state.finished and state.analyzed and not state.failed
        assert state.process_id == old_ids[name]


@pytest.mark.parametrize('preparation', ['generate_all', 'setup_only'])
def test_preparation_preserves_a_real_pending_submission(tmp_path, emulated_queue, preparation):
    # Losing the pending ID during a preparation pass could cause a
    # second submission on resume.
    emulated_queue('configure', {'hold': True})
    spec = dict(
                backend         = 'generic_slurm',
                nodes           = [dict(label='A', seed=5)],
                monitor         = False,
                expect_complete = False
                )
    manifest = tmp_path/'manifest.json'; manifest.write_text(json.dumps(spec))
    run_script(tmp_path, manifest, 'submit')
    layout = json.loads((tmp_path/'layout.json').read_text())
    image = layout['A']['image']; before = read_simulation_state(image)
    assert before.submitted and not before.finished
    if preparation == 'generate_all':
        spec['generate_only'] = True
    else:
        spec['stages'] = ['setup']
    manifest.write_text(json.dumps(spec))
    run_script(tmp_path, manifest, 'generate')
    after = read_simulation_state(image)
    assert after.process_id == before.process_id and after.timestamps == before.timestamps
    assert after.submitted and not after.finished and not after.analyzed
    assert len(emulated_queue('inspect')['jobs']) == 1 and not starts(tmp_path)
    spec.pop('generate_only', None); spec.pop('stages', None)
    spec.pop('monitor'); spec.pop('expect_complete')
    manifest.write_text(json.dumps(spec)); emulated_queue('configure', {'hold': False})
    run_script(tmp_path, manifest, 'resume')
    assert Counter(row['label'] for row in starts(tmp_path)) == Counter(A=1)
