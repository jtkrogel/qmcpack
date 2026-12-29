"""Copied trees and explicit path changes retain their distinct semantics."""
from collections import Counter
import json
from pathlib import Path
import shutil

import pytest

from nexus import submission_recovery as recovery
from nexus.project_manager import ProjectManager
from .test_submission_recovery import batch_context
from .test_workflow_dags import make_sim, workflow_context
from .test_workflow_recovery import starts, stop_owned_processes
from .test_workflow_retries import run_script
from .test_workflow_slurm import emulated_queue


@pytest.mark.parametrize('results', ['', 'results'])
def test_copied_completed_producer_uses_the_new_root_for_new_consumers(tmp_path, results):
    source, target = tmp_path/'original', tmp_path/'copied'
    source.mkdir()
    manifest = source/'manifest.json'
    manifest.write_text(json.dumps({'results': results, 'nodes': [{'label': 'A', 'seed': 2}]}))
    drivers = []
    try:
        run_script(source, manifest, 'original', drivers)
        shutil.copytree(source, target)
        shutil.rmtree(source)
        manifest = target/'manifest.json'
        manifest.write_text(json.dumps({'nodes': [
            {'label': 'B', 'seed': 3, 'dependencies': [
                {'producer': 'A', 'results': ['value', 'artifact']}]},
            {'label': 'A', 'seed': 2}]}))
        layout = run_script(target, manifest, 'continued', drivers)
        result = json.loads(Path(layout['B']['result']).read_text())
        assert result['value'] == 7
        assert result['artifact_inputs']['A']['path'] == layout['A']['result']
        assert Counter(event['label'] for event in starts(target)) == Counter(A=1, B=1)
        assert not source.exists()
    finally:
        stop_owned_processes(target if target.exists() else source, drivers)


@pytest.mark.parametrize('backend', ['workstation', 'generic_slurm'])
def test_changed_script_path_is_fresh_even_with_the_same_identifier(
        tmp_path, emulated_queue, backend):
    manifest = tmp_path/'manifest.json'
    spec = {'backend': backend, 'nodes': [{'label': 'A', 'seed': 2}, {'label': 'C', 'seed': 7}]}
    manifest.write_text(json.dumps(spec))
    drivers = []
    try:
        layout = run_script(tmp_path, manifest, 'old-path', drivers)
        old_result = Path(layout['A']['result'])
        old_bytes = old_result.read_bytes()
        spec['nodes'][0].update(path='new_A', seed=31)
        manifest.write_text(json.dumps(spec))
        layout = run_script(tmp_path, manifest, 'new-path', drivers)
        assert Path(layout['A']['result']) != old_result
        assert json.loads(Path(layout['A']['result']).read_text())['value'] == 31
        assert old_result.read_bytes() == old_bytes
        assert Counter(event['label'] for event in starts(tmp_path)) == Counter(A=2, C=1)
    finally:
        stop_owned_processes(tmp_path, drivers)


def test_inactive_batch_state_never_enters_reconciliation(batch_context, monkeypatch):
    sim = make_sim(batch_context, 'inactive', 5)
    sim.create_directories()
    sim.setup = sim.sent_files = sim.submitted = True
    sim.process_id = 101
    sim.save_image()
    sim.block = True
    sim.reconstruct_cascade()
    manager = ProjectManager(); manager.add_simulations(sim)
    monkeypatch.setattr(batch_context.machine, 'lookup_submissions', lambda:
                        pytest.fail('Inactive stage requested per-simulation recovery'))
    recovery.reconcile_submissions(manager)
    assert sim not in recovery.submission_owners(manager)
    assert not batch_context.machine.waiting and not batch_context.machine.processes


@pytest.mark.parametrize('serial', [False, True])
def test_workstation_to_cluster_switch_can_add_a_bundle_and_consumer(
        tmp_path, emulated_queue, serial):
    source, target = tmp_path/'desktop', tmp_path/'cluster'
    source.mkdir()
    nodes = [
        {'label': 'A', 'seed': 2},
        {'label': 'B', 'seed': 3, 'dependencies': [
            {'producer': 'A', 'results': ['value', 'artifact']}]},
        {'label': 'Q1', 'seed': 11, 'block': True, 'dependencies': [
            {'producer': 'B', 'results': ['value', 'artifact']}]},
        {'label': 'Q2', 'seed': 13, 'block': True, 'dependencies': [
            {'producer': 'B', 'results': ['artifact']}]},
        {'label': 'R', 'seed': 5},
        {'label': 'S', 'seed': 1, 'dependencies': [
            {'producer': 'R', 'results': ['value', 'artifact']}]},
    ]
    manifest = source/'manifest.json'
    manifest.write_text(json.dumps({'nodes': nodes, 'expect_complete': False}))
    drivers = []
    try:
        run_script(source, manifest, 'desktop', drivers)
        assert Counter(event['label'] for event in starts(source)) == Counter(A=1, B=1, R=1, S=1)
        shutil.copytree(source, target)
        shutil.rmtree(source)
        for node in nodes: node['block'] = False
        nodes.insert(0, {'label': 'D', 'seed': 17, 'dependencies': [
            {'producer': 'Q1', 'results': ['value']},
            {'producer': 'Q2', 'results': ['artifact']}]})
        manifest = target/'manifest.json'
        manifest.write_text(json.dumps({'backend': 'generic_slurm', 'nodes': nodes,
            'bundles': [{'label': 'bundle', 'members': ['Q1', 'Q2'], 'serial': serial}]}))
        layout = run_script(target, manifest, 'cluster', drivers)
        assert json.loads(Path(layout['D']['result']).read_text())['value'] == 62
        assert Counter(event['label'] for event in starts(target)) == Counter(A=1, B=1, R=1, S=1, Q1=1, Q2=1, D=1)
        jobs = emulated_queue('inspect')['jobs']
        assert len(jobs) == 2 and {row['name'] for row in jobs.values()} == {'bundle', 'D'}
        run_script(target, manifest, 'unchanged', drivers)
        assert len(emulated_queue('inspect')['jobs']) == 2
    finally:
        stop_owned_processes(target if target.exists() else source, drivers)
