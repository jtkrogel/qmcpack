"""Current script controls must survive loading earlier preparation state."""
from collections import Counter
import json

import pytest

from .workflow_support import run_script, require_precondition, starts

from .test_workflow_dags import workflow_context


def test_blocking_prepared_simulation_prevents_submission(tmp_path):
    # Restoring yesterday's unblocked state could launch work the
    # current script reserves for another machine.
    manifest = tmp_path/'manifest.json'
    node = {'label': 'A', 'seed': 5}
    manifest.write_text(json.dumps({'nodes': [node], 'stages': ['setup'],
                                    'expect_complete': False}))
    run_script(tmp_path, manifest, 'prepared')
    require_precondition(starts(tmp_path) == [], 'setup must not execute the application')
    node['block'] = True
    manifest.write_text(json.dumps({'nodes': [node], 'expect_complete': False}))
    run_script(tmp_path, manifest, 'blocked')
    assert starts(tmp_path) == [], 'Restoring old state ignored the new block request'
    assert not json.loads((tmp_path/'driver_result.json').read_text())['A']['submitted']
    node['block'] = False
    manifest.write_text(json.dumps({'nodes': [node]}))
    run_script(tmp_path, manifest, 'unblocked')
    assert Counter(e['label'] for e in starts(tmp_path)) == Counter(A=1)


@pytest.mark.parametrize('field', ['block', 'block_subcascade'])
@pytest.mark.parametrize('saved,current', [(False, True), (True, False)])
@pytest.mark.parametrize('image_format', ['dictionary', 'legacy_object'])
def test_current_controls_override_saved_controls(workflow_context, field, saved, current, image_format):
    import pickle
    from pathlib import Path
    from types import SimpleNamespace
    from .test_workflow_dags import make_sim
    simulation = make_sim(workflow_context, 'A', 5)
    simulation.create_directories()
    simulation[field] = saved
    simulation.save_image()
    image = Path(simulation.imlocdir) / simulation.sim_image
    if image_format == 'legacy_object':
        with image.open('rb') as stream:
            fields = pickle.load(stream)
        with image.open('wb') as stream:
            pickle.dump(SimpleNamespace(**fields), stream)
    simulation[field] = current
    simulation.finished = True
    simulation.load_image()
    assert simulation[field] is current
    assert simulation.finished is False, 'Execution state must still load normally'
