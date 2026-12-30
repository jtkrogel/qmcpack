"""A bundle's scheduler identity survives controller death and script extension."""
from collections import Counter
import json
from pathlib import Path

import pytest

from .workflow_support import run_script, read_simulation_state, require_precondition, starts, wait_for


from .test_workflow_slurm import emulated_queue
from .test_submission_recovery import batch_context
from .test_workflow_dags import make_sim, workflow_context


@pytest.mark.parametrize('with_parent', [False, True])
def test_member_selection_keeps_the_bundle_as_execution_owner(batch_context, with_parent):
    from nexus.bundle import bundle
    from nexus.project_manager import ProjectManager
    context = batch_context
    parent = make_sim(context, 'X', 17) if with_parent else None
    deps = [(parent, 'other')] if parent is not None else []
    a = make_sim(context, 'A', 5, deps)
    b = make_sim(context, 'B', 7, deps)
    group = bundle(a, b, identifier='group', path='group')
    c = make_sim(context, 'C', 3, [(a, 'value'), (a, 'artifact'), (b, 'artifact')])
    manager = ProjectManager()
    selected = [a, b, c] + ([parent] if parent is not None else [])
    manager.add_simulations(selected)
    manager.run_project()
    assert all(sim.completed() and not sim.failed for sim in selected + [group])
    expected = Counter(A=1, B=1, C=1)
    if with_parent:
        expected['X'] = 1
    events = [json.loads(line) for line in context.event_log.read_text().splitlines()]
    assert Counter(e['label'] for e in events) == expected
    assert json.loads(c.result_path().read_text())['value'] == 20


@pytest.mark.parametrize('serial,with_parent', [(False, False), (True, True)])
def test_completed_bundle_extension_with_shared_consumer(tmp_path, emulated_queue, serial, with_parent):
    # Advancing both bundle and members can deliver the same dependency twice.
    nodes = [
        {'label': 'A', 'seed': 5},
        {'label': 'B', 'seed': 7},
        {'label': 'C', 'seed': 3, 'dependencies': [
            {'producer': 'A', 'results': ['value', 'artifact']},
            {'producer': 'B', 'results': ['artifact']}]},
    ]
    expected_starts = Counter(A=1, B=1, C=1)
    if with_parent:
        nodes[0]['dependencies'] = [{'producer': 'X', 'results': ['other']}]
        nodes.append({'label': 'X', 'seed': 17})
        expected_starts['X'] = 1
    specification = {'backend': 'generic_slurm', 'nodes': nodes,
                     'bundles': [{'label': 'group', 'members': ['A', 'B'], 'serial': serial}]}
    manifest = tmp_path/'manifest.json'
    manifest.write_text(json.dumps(specification))
    run_script(tmp_path, manifest, 'reference')
    layout = json.loads((tmp_path/'layout.json').read_text())
    require_precondition(json.loads(Path(layout['C']['result']).read_text())['value'] == 20,
                         'bundle reference join result')
    require_precondition(Counter(e['label'] for e in starts(tmp_path)) == expected_starts,
                         'bundle reference application counts')
    specification['nodes'] = [
        {'label': 'D', 'seed': 11, 'dependencies': [
            {'producer': 'C', 'results': ['value', 'artifact']}]},
        {'label': 'E', 'seed': 2},
    ] + list(reversed(nodes))
    expected_starts.update(D=1, E=1)
    manifest.write_text(json.dumps(specification))
    for phase in ('extended', 'unchanged'):
        run_script(tmp_path, manifest, phase)
        report = json.loads((tmp_path/'driver_result.json').read_text())
        assert all(r['completed'] and not r['failed'] for r in report.values())
        assert Counter(e['label'] for e in starts(tmp_path)) == expected_starts
        records = emulated_queue('inspect')['jobs']
        assert len(records) == 4 + int(with_parent) and all(r['state'] == 'CD' for r in records.values())
        layout = json.loads((tmp_path/'layout.json').read_text())
        assert json.loads(Path(layout['D']['result']).read_text())['value'] == 51
        assert json.loads(Path(layout['E']['result']).read_text())['value'] == 2


def test_pending_bundle_resumes_with_completed_member_results(tmp_path, emulated_queue):
    manifest = tmp_path/'manifest.json'
    spec = {'backend': 'generic_slurm', 'monitor': False, 'expect_complete': False,
            'nodes': [{'label': 'A', 'seed': 5},
                      {'label': 'B', 'seed': 7, 'gate': str(tmp_path/'release')},
                      {'label': 'C', 'seed': 3, 'dependencies': [
                          {'producer': 'A', 'results': ['value', 'artifact']},
                          {'producer': 'B', 'results': ['artifact']}]}],
            'bundles': [{'label': 'group', 'members': ['A', 'B'], 'serial': False}]}
    emulated_queue('configure', {'hold': True})
    manifest.write_text(json.dumps(spec))
    layout = run_script(tmp_path, manifest, 'pending-bundle')
    identity = read_simulation_state(layout['group']['image']).process_id
    assert identity is not None and len(emulated_queue('inspect')['jobs']) == 1
    emulated_queue('configure', {'hold': False})
    wait_for(lambda: Path(layout['A']['result']).exists(), timeout=30)
    assert not Path(layout['B']['result']).exists()
    (tmp_path/'release').touch()
    spec.pop('monitor'); spec.pop('expect_complete')
    manifest.write_text(json.dumps(spec))
    run_script(tmp_path, manifest, 'partial-member-resume')
    assert read_simulation_state(layout['group']['image']).process_id == identity
    assert Counter(e['label'] for e in starts(tmp_path)) == Counter(A=1, B=1, C=1)
    assert json.loads(Path(layout['C']['result']).read_text())['value'] == 20
    assert len(emulated_queue('inspect')['jobs']) == 2
