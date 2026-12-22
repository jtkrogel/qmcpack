"""Current script controls must survive loading earlier preparation state."""
from collections import Counter
import json

import pytest

from .test_workflow_recovery import require_precondition, start_driver, starts, stop_owned_processes
from .test_workflow_dags import workflow_context


def test_blocking_prepared_simulation_prevents_submission(tmp_path):
    manifest = tmp_path/'manifest.json'
    node = {'label': 'A', 'seed': 5}
    manifest.write_text(json.dumps({'nodes': [node], 'stages': ['setup'],
                                    'expect_complete': False}))
    drivers = []
    try:
        prepared = start_driver(tmp_path, manifest, 'prepared')
        drivers.append(prepared)
        require_precondition(prepared.wait(timeout=60) == 0, 'single-node preparation')
        require_precondition(starts(tmp_path) == [], 'setup must not execute the application')
        node['block'] = True
        manifest.write_text(json.dumps({'nodes': [node], 'expect_complete': False}))
        blocked = start_driver(tmp_path, manifest, 'blocked')
        drivers.append(blocked)
        assert blocked.wait(timeout=60) == 0, (tmp_path/'blocked.log').read_text()
        assert starts(tmp_path) == [], 'Restoring old state ignored the new block request'
        assert not json.loads((tmp_path/'driver_result.json').read_text())['A']['submitted']
        node['block'] = False
        manifest.write_text(json.dumps({'nodes': [node]}))
        unblocked = start_driver(tmp_path, manifest, 'unblocked')
        drivers.append(unblocked)
        assert unblocked.wait(timeout=60) == 0
        assert Counter(e['label'] for e in starts(tmp_path)) == Counter(A=1)
    finally:
        stop_owned_processes(tmp_path, drivers)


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
