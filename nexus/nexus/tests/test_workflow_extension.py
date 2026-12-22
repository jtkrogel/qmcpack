"""Fresh-script partial/full execution, extension, and construction reordering."""

from collections import Counter
import json
from pathlib import Path

import pytest

from .test_workflow_recovery import require_precondition, start_driver, starts, stop_owned_processes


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


@pytest.mark.parametrize('first_phase', [
    'completed', 'blocked',
    pytest.param('generate_setup', marks=pytest.mark.xfail(
        strict=True, raises=AssertionError, reason='WF-BUG-004: prepared consumer input is not rewritten with actual results')),
    'status_only',
])
def test_extend_and_reorder_static_script(tmp_path, first_phase):
    first_manifest = {'nodes': initial_nodes(blocked=first_phase == 'blocked')}
    if first_phase != 'completed':
        first_manifest['expect_complete'] = False
    if first_phase.startswith('generate_'):
        first_manifest['generate_only'] = True
        if first_phase == 'generate_setup':
            first_manifest['stages'] = ['setup']
    if first_phase == 'status_only':
        first_manifest['status_only'] = True
    manifest = tmp_path/'manifest.json'
    manifest.write_text(json.dumps(first_manifest))
    drivers = []
    try:
        first = start_driver(tmp_path, manifest, 'first-'+first_phase)
        drivers.append(first)
        require_precondition(first.wait(timeout=90) == 0, 'initial script did not complete its requested stages')
        if first_phase == 'completed':
            assert Counter(event['label'] for event in starts(tmp_path)) == Counter(A=1, B=1)
        elif first_phase == 'blocked':
            assert Counter(event['label'] for event in starts(tmp_path)) == Counter(A=1)
        else:
            require_precondition(starts(tmp_path) == [], 'preparation/status unexpectedly executed applications')
        manifest.write_text(json.dumps({'nodes': final_nodes()}))
        extended = start_driver(tmp_path, manifest, 'extended')
        drivers.append(extended)
        assert extended.wait(timeout=90) == 0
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
        unchanged = start_driver(tmp_path, manifest, 'unchanged')
        drivers.append(unchanged)
        assert unchanged.wait(timeout=90) == 0
        assert Counter(event['label'] for event in starts(tmp_path)) == Counter(A=1, B=1, C=1, D=1, E=1)
    finally:
        stop_owned_processes(tmp_path, drivers)


@pytest.mark.skip(reason='WF-BUG-005 excluded by user from this effort')
def test_generate_only_then_execute_unchanged_script(tmp_path):
    manifest = tmp_path/'manifest.json'
    manifest.write_text(json.dumps({'generate_only': True, 'nodes': initial_nodes()}))
    drivers = []
    try:
        generated = start_driver(tmp_path, manifest, 'generated')
        drivers.append(generated)
        require_precondition(generated.wait(timeout=90) == 0, 'generate-only script did not complete')
        require_precondition(starts(tmp_path) == [], 'generate-only executed an application')
        manifest.write_text(json.dumps({'nodes': initial_nodes()}))
        actual = start_driver(tmp_path, manifest, 'actual')
        drivers.append(actual)
        assert actual.wait(timeout=90) == 0
        assert Counter(event['label'] for event in starts(tmp_path)) == Counter(A=1, B=1)
        layout = json.loads((tmp_path/'layout.json').read_text())
        assert json.loads(Path(layout['B']['result']).read_text())['value'] == 7
    finally:
        stop_owned_processes(tmp_path, drivers)
