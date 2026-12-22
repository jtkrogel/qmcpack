"""A bundle's scheduler identity survives controller death and script extension."""
from collections import Counter
import json
from pathlib import Path
import pickle
import signal

import pytest

from .workflow_support import read_simulation_state

from .test_workflow_recovery import (require_precondition, start_driver, starts,
                                     stop_owned_processes, wait_for)
from .test_workflow_slurm import emulated_queue
from .test_submission_recovery import batch_context
from .test_workflow_dags import make_sim, workflow_context


@pytest.mark.parametrize('boundary', ['pending', 'running', 'partial_member'])
def test_bundle_resume_reuses_scheduler_identity(tmp_path, emulated_queue, boundary):
    _exercise_bundle_recovery(tmp_path, emulated_queue, boundary, serial=False)


@pytest.mark.parametrize('boundary', ['pending', 'running', 'partial_member'])
def test_serial_bundle_resume_reuses_scheduler_identity(tmp_path, emulated_queue, boundary):
    _exercise_bundle_recovery(tmp_path, emulated_queue, boundary, serial=True)


def _exercise_bundle_recovery(tmp_path, emulated_queue, boundary, serial):
    nodes = [
        {'label': 'A', 'seed': 5},
        {'label': 'B', 'seed': 7, 'gate': str(tmp_path/'release')},
        {'label': 'C', 'seed': 3, 'dependencies': [
            {'producer': 'A', 'results': ['value', 'artifact']},
            {'producer': 'B', 'results': ['artifact']}]},
    ]
    if boundary == 'running':
        nodes[0]['gate'] = str(tmp_path/'release')
    manifest = tmp_path/'manifest.json'
    specification = {'backend': 'generic_slurm', 'nodes': nodes,
                     'bundles': [{'label': 'group', 'members': ['A', 'B'], 'serial': serial}]}
    manifest.write_text(json.dumps(specification))
    if boundary == 'pending':
        emulated_queue('configure', {'hold': True})
    drivers = []
    try:
        first = start_driver(tmp_path, manifest, 'first')
        drivers.append(first)
        def initial_jobs():
            require_precondition(first.poll() is None, (tmp_path/'first.log').read_text())
            return emulated_queue('inspect')['jobs']
        wait_for(initial_jobs, timeout=30)
        layout = wait_for(lambda: json.loads((tmp_path/'layout.json').read_text()), timeout=30)
        image = Path(layout['group']['image'])
        def saved_identity():
            state = read_simulation_state(image)
            return state.process_id if state.submitted else None
        identity = wait_for(saved_identity, timeout=30)
        if boundary != 'pending':
            expected = Counter(A=1) if serial and boundary == 'running' else Counter(A=1, B=1)
            wait_for(lambda: Counter(e['label'] for e in starts(tmp_path)) == expected,
                     timeout=30)
        if boundary == 'partial_member':
            wait_for(lambda: Path(layout['A']['result']).is_file(), timeout=30)
            require_precondition(not Path(layout['B']['result']).exists(),
                                 'gated bundle member unexpectedly completed')
        first.kill()
        require_precondition(first.wait(timeout=10) == -signal.SIGKILL, 'bundle controller kill')
        records = emulated_queue('inspect')['jobs']
        require_precondition(len(records) == 1, 'only bundle should have been submitted')
        require_precondition(records[str(identity)]['state'] == ('PD' if boundary == 'pending' else 'R'),
                             'persistent bundle queue state')
        resumed = start_driver(tmp_path, manifest, 'resumed')
        drivers.append(resumed)
        wait_for(lambda: (tmp_path/'driver_reconstructed').read_text() == str(resumed.pid), timeout=30)
        emulated_queue('configure', {'hold': False})
        (tmp_path/'release').touch()
        assert resumed.wait(timeout=60) == 0, (tmp_path/'resumed.log').read_text()
        report = json.loads((tmp_path/'driver_result.json').read_text())
        assert report['group']['process_id'] == identity
        assert all(item['completed'] and not item['failed'] for item in report.values())
        assert Counter(e['label'] for e in starts(tmp_path)) == Counter(A=1, B=1, C=1)
        assert len(emulated_queue('inspect')['jobs']) == 2
        assert json.loads(Path(layout['C']['result']).read_text())['value'] == 20

    finally:
        stop_owned_processes(tmp_path, drivers)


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


@pytest.mark.parametrize('notice', ['duplicate', 'unknown'])
def test_invalid_dependency_notifications_remain_errors(workflow_context, notice):
    a = make_sim(workflow_context, 'A', 1)
    b = make_sim(workflow_context, 'B', 2, [(a, 'artifact')])
    b.block = True
    b.wait_ids = {a.simid}
    b.progress(a.simid)
    with pytest.raises(KeyError):
        b.progress(a.simid if notice == 'duplicate' else -1)


@pytest.mark.parametrize('serial', [False, True])
@pytest.mark.parametrize('with_parent', [False, True])
def test_completed_bundle_extension_with_shared_consumer(tmp_path, emulated_queue, serial, with_parent):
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
    drivers = []
    try:
        reference = start_driver(tmp_path, manifest, 'reference')
        drivers.append(reference)
        require_precondition(reference.wait(timeout=60) == 0, 'completed bundle reference')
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
            driver = start_driver(tmp_path, manifest, phase)
            drivers.append(driver)
            assert driver.wait(timeout=60) == 0, (tmp_path/(phase+'.log')).read_text()
            report = json.loads((tmp_path/'driver_result.json').read_text())
            assert all(r['completed'] and not r['failed'] for r in report.values())
            assert Counter(e['label'] for e in starts(tmp_path)) == expected_starts
            records = emulated_queue('inspect')['jobs']
            assert len(records) == 4 + int(with_parent) and all(r['state'] == 'CD' for r in records.values())
            layout = json.loads((tmp_path/'layout.json').read_text())
            assert json.loads(Path(layout['D']['result']).read_text())['value'] == 51
            assert json.loads(Path(layout['E']['result']).read_text())['value'] == 2
    finally:
        stop_owned_processes(tmp_path, drivers)
