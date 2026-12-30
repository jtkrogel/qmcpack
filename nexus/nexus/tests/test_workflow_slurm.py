"""Run complete workflows on the private Slurm emulator."""

import json
import signal
import subprocess
from collections import Counter
from pathlib import Path

import pytest

from ..bundle import bundle
from ..project_manager import ProjectManager
from . import NexusTestOrder
from .workflow_support import (
    exercise_graph,
    make_sim,
    read_simulation_state,
    read_starts,
    require_precondition,
    run_project,
    run_script,
    start_driver,
    starts,
    stop_owned_processes,
    wait_for,
    wait_for_distinct_execution_time,
)

pytestmark = pytest.mark.order(NexusTestOrder.PROJECT_MANAGER)


def test_slurm_dag(batch_context, emulated_queue):
    """Independent branches may overlap, but must respect the two available slots."""
    graph = {'A': [], 'B': [], 'C': ['A'], 'D': ['A', 'B'],
             'E': ['C', 'D'], 'F': [], 'G': ['F']}
    exercise_graph(batch_context, graph)
    records = emulated_queue('inspect')['jobs']
    assert len(records) == len(graph)
    assert all(record['state'] == 'CD' and record['starts'] == 1
               for record in records.values())
    # Independent scheduler records prove that actual capacity was obeyed.
    for record in records.values():
        overlapping = [other for other in records.values()
                       if other['started_at'] <= record['started_at'] < other['finished_at']]
        assert len(overlapping) <= 2, \
            'Independent branches must respect the two available execution slots'
#end def test_slurm_dag


def test_rejected_submission(tmp_path, emulated_queue):
    """A rejected request has no running job to wait for. The next controller must be
    able to submit it.
    """
    manifest = tmp_path/'manifest.json'
    manifest.write_text(json.dumps({'backend': 'generic_slurm', 'nodes': [{'label': 'A', 'seed': 5}]}))
    emulated_queue('configure', {'reject_submit': True})
    with pytest.raises((RuntimeError, SystemExit)):
        run_script(tmp_path, manifest, 'rejected')
    assert len(emulated_queue('inspect')['jobs']) == 0 and len(starts(tmp_path)) == 0
    emulated_queue('configure', {'reject_submit': False})
    run_script(tmp_path, manifest, 'queue-recovered')
    assert Counter(e['label'] for e in starts(tmp_path)) == Counter(A=1)
    assert len(emulated_queue('inspect')['jobs']) == 1
#end def test_rejected_submission


@pytest.mark.parametrize('serial', [False, True])
def test_bundle_results(batch_context, emulated_queue, serial):
    """Bundling must preserve which member supplies each downstream result."""
    a = make_sim(batch_context, 'A', 2)
    b = make_sim(batch_context, 'B', 11)
    left = make_sim(batch_context, 'left', 3, [(a, 'value', 'artifact')])
    right = make_sim(batch_context, 'right', 5, [(b, 'artifact')])
    group = bundle(left, right, identifier='group', path='bundle', serial=serial)
    joined = make_sim(batch_context, 'joined', 13, [(left, 'value', 'artifact'), (right, 'artifact')])
    simulations = [a, b, left, right, group, joined]
    run_project(batch_context, simulations)
    for sim in simulations:
        assert sim.completed() and not sim.failed, \
            f'Bundling left and right must still allow {sim.identifier} to finish'
    for sim, value in [(left, 7), (right, 16), (joined, 43)]:
        assert json.loads(sim.result_path().read_text())['value'] == value, \
            f'Bundling changed the upstream results used by {sim.identifier}'
    assert read_starts(batch_context) == Counter(A=1, B=1, left=1, right=1, joined=1)
    records = emulated_queue('inspect')['jobs']
    assert len(records) == 4, \
        'Only the two roots, the bundle and the consumer should enter the queue'
    assert sum('group.sbatch.in' in r['script'] for r in records.values()) == 1, \
        'The scheduler should receive exactly one submission for the bundle'
    assert all(r['state'] == 'CD' and r['starts'] == 1 for r in records.values())
    run_project(batch_context, simulations)
    assert len(emulated_queue('inspect')['jobs']) == 4
    assert read_starts(batch_context) == Counter(A=1, B=1, left=1, right=1, joined=1)
#end def test_bundle_results


def test_bundle_analysis(batch_context, emulated_queue, monkeypatch):
    """One failed analysis must not strand the next member or its consumers."""
    from unittest.mock import Mock

    a = make_sim(batch_context, 'A', 5)
    b = make_sim(batch_context, 'B', 7)
    group = bundle(a, b, identifier='group', path='group')
    child = make_sim(batch_context, 'child', 3, [(b, 'value')])
    join = make_sim(batch_context, 'join', 1, [(a, 'value'), (b, 'value')])
    after = make_sim(batch_context, 'after', 1, [(group, 'other')])
    analyze = Mock(side_effect=RuntimeError('analysis failed'))
    monkeypatch.setattr(a, 'post_analyze', analyze)

    def check_progress():
        assert not group.failed, 'An analysis exception belongs to its bundle member'
        assert analyze.call_count <= 1, 'Do not repeat a failed analysis on each poll'

    run_project(batch_context, [a, b, group, child, join, after], check_progress)
    analyze.assert_called_once()
    assert a.failed and not a.analyzed
    assert not join.submitted and not after.submitted, \
        'Consumers of the failed member or the whole bundle need successful analysis'
    assert b.completed() and child.completed()
    assert json.loads(child.result_path().read_text())['value'] == 10
    assert len(emulated_queue('inspect')['jobs']) == 2, \
        'Only the original bundle and the healthy consumer should be submitted'
#end def test_bundle_analysis


@pytest.mark.parametrize('with_parent', [False, True])
def test_bundle_ownership(batch_context, with_parent):
    """Selecting a member must never submit it outside its bundle."""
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
    for sim in selected + [group]:
        assert sim.completed() and not sim.failed, \
            f'Selecting bundle members must still allow {sim.identifier} to finish'
    expected = Counter(A=1, B=1, C=1)
    if with_parent:
        expected['X'] = 1
    events = [json.loads(line) for line in context.event_log.read_text().splitlines()]
    assert Counter(e['label'] for e in events) == expected
    assert json.loads(c.result_path().read_text())['value'] == 20
#end def test_bundle_ownership


@pytest.mark.parametrize('serial,with_parent', [(False, False), (True, True)])
def test_bundle_extension(tmp_path, emulated_queue, serial, with_parent):
    """Advancing both bundle and members can deliver the same dependency twice."""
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
        for label, item in report.items():
            assert item['completed'] and not item['failed'], \
                f'{label} did not complete in the {phase} bundle workflow'
        assert Counter(e['label'] for e in starts(tmp_path)) == expected_starts, \
            'Adding a shared consumer must not rerun completed bundle members'
        records = emulated_queue('inspect')['jobs']
        assert len(records) == 4 + int(with_parent) and all(r['state'] == 'CD' for r in records.values())
        layout = json.loads((tmp_path/'layout.json').read_text())
        assert json.loads(Path(layout['D']['result']).read_text())['value'] == 51
        assert json.loads(Path(layout['E']['result']).read_text())['value'] == 2
#end def test_bundle_extension


def test_pending_bundle(tmp_path, emulated_queue):
    """Resume the pending bundle without repeating completed member work."""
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
    assert identity is not None, \
        'Recovery needs a saved scheduler ID for the pending bundle'
    assert len(emulated_queue('inspect')['jobs']) == 1, \
        'Pending members must share one scheduler submission'
    emulated_queue('configure', {'hold': False})
    wait_for(lambda: Path(layout['A']['result']).exists(),
             'bundle member A to finish while B is held', timeout=30)
    assert not Path(layout['B']['result']).exists()
    (tmp_path/'release').touch()
    spec.pop('monitor'); spec.pop('expect_complete')
    manifest.write_text(json.dumps(spec))
    run_script(tmp_path, manifest, 'partial-member-resume')
    assert read_simulation_state(layout['group']['image']).process_id == identity, \
        'Resumption must keep the original bundle job even after one member finishes'
    assert Counter(e['label'] for e in starts(tmp_path)) == Counter(A=1, B=1, C=1), \
        'Rejoining a partially completed bundle must not restart its finished member'
    assert json.loads(Path(layout['C']['result']).read_text())['value'] == 20
    assert len(emulated_queue('inspect')['jobs']) == 2, \
        'Only the original bundle and its downstream consumer should be submitted'
#end def test_pending_bundle


def edit_and_submit(root, layout, phase='finished'):
    input_path = Path(layout['A']['input'])
    payload = json.loads(input_path.read_text())
    payload.update(seed=13, fail=False, gate=str(root/'release') if phase == 'running' else '')
    input_path.write_text(json.dumps(payload))
    script = input_path.parent/'A.sbatch.in'
    script.write_text(script.read_text() + '\n# user changed batch resources\n')
    wait_for_distinct_execution_time(layout['A']['image'])
    response = subprocess.run(['sbatch', script.name],
                              cwd            = script.parent,
                              stdout         = subprocess.PIPE,
                              text           = True,
                              check          = True,
                              timeout        = 30
                              )
    return int(response.stdout.split()[-1]), input_path.read_bytes(), script.read_bytes()
#end def edit_and_submit


def test_lost_response(tmp_path, emulated_queue, monkeypatch):
    """Kill Nexus after acceptance but before it can save the pending job ID."""
    response_gate = tmp_path/'response-release'
    gate_variable = 'NEXUS_TEST_SUBMIT_GATE'
    monkeypatch.setenv(gate_variable, str(response_gate))
    emulated_queue('configure', {'hold': True})
    manifest = tmp_path/'manifest.json'
    manifest.write_text(json.dumps({'backend': 'generic_slurm', 'nodes': [{'label': 'A', 'seed': 5}]}))
    drivers = []
    try:
        initial = start_driver(tmp_path, manifest, 'lost-response')
        drivers.append(initial)
        wait_for(lambda: len(emulated_queue('inspect')['jobs']) > 0,
                 'the scheduler to accept A before Nexus receives its ID', timeout=30)
        layout = json.loads((tmp_path/'layout.json').read_text())
        assert read_simulation_state(layout['A']['image']).process_id is None, \
            'The interruption must occur before Nexus saves the scheduler ID'
        initial.kill()
        assert initial.wait(timeout=10) == -signal.SIGKILL
        monkeypatch.delenv(gate_variable)
        resumed = start_driver(tmp_path, manifest, 'recovered-response')
        drivers.append(resumed)
        marker = tmp_path/'driver_reconstructed'
        wait_for(lambda: marker.read_text() == str(resumed.pid),
                 'the restarted controller to reconstruct the pending job', timeout=30)
        response_gate.touch()
        wait_for(lambda: len(emulated_queue('inspect')['jobs']) > 0,
                 'the accepted job to appear in the queue after resume', timeout=30)
        jobs = emulated_queue('inspect')['jobs']
        identity = next(iter(jobs.values()))['id']
        emulated_queue('configure', {'hold': False})
        assert resumed.wait(timeout=60) == 0, (tmp_path/'recovered-response.log').read_text()
        assert len(emulated_queue('inspect')['jobs']) == 1, \
            'Losing the scheduler reply must not trigger a second submission on resume'
        assert json.loads((tmp_path/'driver_result.json').read_text())['A']['process_id'] == identity, \
            'Nexus must adopt the accepted job when its submission response was lost'
        assert Counter(event['label'] for event in starts(tmp_path)) == Counter(A=1), \
            'Recovery must execute the application exactly once across both controllers'
    finally:
        response_gate.touch()
        stop_owned_processes(tmp_path, drivers)
#end def test_lost_response


def test_manual_bundle_retry(tmp_path, emulated_queue):
    """After a manual bundle retry, resume from its results as a single submission."""
    manifest = tmp_path/'manifest.json'
    spec = {'backend': 'generic_slurm', 'expect_complete': False,
            'nodes': [{'label': 'A', 'seed': 1, 'fail': True}, {'label': 'B', 'seed': 7},
                      {'label': 'C', 'seed': 3, 'dependencies': [
                          {'producer': 'A', 'results': ['value', 'artifact']},
                          {'producer': 'B', 'results': ['artifact']}]}],
            'bundles': [{'label': 'group', 'members': ['A', 'B'], 'serial': False}]}
    manifest.write_text(json.dumps(spec))
    layout = run_script(tmp_path, manifest, 'failed-bundle')
    path = Path(layout['A']['input']); payload = json.loads(path.read_text())
    payload.update(seed=13, fail=False); path.write_text(json.dumps(payload))
    script = Path(layout['group']['image']).parents[1]/'group.sbatch.in'
    script.write_text(script.read_text()+'\n# manual bundle retry\n')
    preserved = path.read_bytes(), script.read_bytes()
    wait_for_distinct_execution_time(layout['group']['image'])
    response = subprocess.run(['sbatch', script.name],
                              cwd            = script.parent,
                              stdout         = subprocess.PIPE,
                              text           = True,
                              check          = True,
                              timeout        = 30
                              )
    identity = int(response.stdout.split()[-1])
    job_id = str(identity)
    wait_for(lambda: emulated_queue('inspect')['jobs'][job_id]['state'] == 'CD',
             f'manually resubmitted bundle {identity} to finish', timeout=30)
    spec['expect_complete'] = True; manifest.write_text(json.dumps(spec))
    run_script(tmp_path, manifest, 'adopt-manual-bundle')
    report = json.loads((tmp_path/'driver_result.json').read_text())
    for label in ('group', 'A', 'B'):
        state = read_simulation_state(layout[label]['image'])
        assert state.exited_queue and 'exited_queue' in state.timestamps, \
            f'{label} must record queue departure for the replacement bundle'
    assert report['group']['process_id'] == identity, \
        'Recovery must adopt the manually resubmitted bundle as a single job'
    assert (path.read_bytes(), script.read_bytes()) == preserved, \
        'Adopting the manual retry must preserve the edited input and bundle script'
    assert Counter(e['label'] for e in starts(tmp_path)) == Counter(A=2, B=2, C=1), \
        'Resume must not rerun individual members after a manual bundle retry'
    assert json.loads(Path(layout['C']['result']).read_text())['value'] == 36, \
        'The consumer must use results from the manually rerun bundle'
    assert len(emulated_queue('inspect')['jobs']) == 3
#end def test_manual_bundle_retry
