"""Fresh-script partial/full execution, extension, and construction reordering."""

from collections import Counter
import json
from pathlib import Path

import pytest

from .workflow_support import run_script, starts


def edge(producer, *results):
    return {'producer': producer, 'results': list(results)}


def initial_nodes(blocked=False):
    return [
        {'label': 'A', 'seed': 2},
        {'label': 'B', 'seed': 3, 'block': blocked,
         'dependencies': [edge('A', 'value', 'artifact')]},
    ]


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


@pytest.mark.parametrize('first_phase', ['completed', 'blocked'])
def test_extend_and_reorder_static_script(tmp_path, first_phase):
    # Adding work can renumber existing simulations. Reusing a
    # numeric ID must not reuse another run's results.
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
    assert Counter(event['label'] for event in starts(tmp_path)) == Counter(A=1, B=1, C=1, D=1, E=1)
    layout = json.loads((tmp_path/'layout.json').read_text())
    expected = {'A': 2, 'B': 7, 'C': 5, 'D': 30, 'E': 13}
    for label, value in expected.items():
        result = json.loads(Path(layout[label]['result']).read_text())
        assert result['value'] == value, label
    join_input = json.loads(Path(layout['D']['input']).read_text())
    assert join_input['scalar_inputs'] == {'B': 7}
    assert join_input['artifact_inputs'] == {
        'B': layout['B']['result'], 'C': layout['C']['result'],
    }
    assert Counter(event['label'] for event in starts(tmp_path)) == Counter(A=1, B=1, C=1, D=1, E=1)
