"""Unrecoverable joins must not keep healthy roots polling forever."""
from collections import Counter
import time

import pytest

from nexus.bundle import bundle
from nexus.developer import NexusError
from nexus.machines import Machine
from nexus.project_manager import ProjectManager
from .test_workflow_dags import make_sim,read_starts,workflow_context
from .test_workflow_slurm import emulated_queue,generic_machine


@pytest.mark.parametrize('bundled',[False,True])
def test_failed_join_quiesces_after_independent_work_finishes(workflow_context,emulated_queue,monkeypatch,bundled):
    context=workflow_context
    generic=None
    if bundled:
        generic=generic_machine()
        context.machine=generic
        monkeypatch.setattr(ProjectManager,'machine',generic)
    try:
        bad=make_sim(context,'bad',1,fail=True)
        healthy=make_sim(context,'healthy',3)
        independent=make_sim(context,'independent',7)
        joined=make_sim(context,'joined',11,[(bad,'artifact'),(healthy,'artifact')])
        simulations=[bad,healthy,independent,joined]
        if bundled:
            group=bundle(bad,healthy,identifier='group',path='bundle')
            simulations.append(group)
        manager=ProjectManager();manager.add_simulations(simulations)
        original=manager.progress_cascades
        overall_deadline=time.monotonic()+45
        idle_deadline=None
        def bounded_progress():
            nonlocal idle_deadline
            original()
            if bad.failed and healthy.completed() and independent.completed() and not context.machine.processes and not context.machine.waiting:
                if idle_deadline is None:idle_deadline=time.monotonic()+5
                if time.monotonic()>idle_deadline:
                    assert not manager.progressing_cascades,'Unrecoverable join keeps a healthy completed root polling with no active jobs'
            if time.monotonic()>overall_deadline:
                raise TimeoutError('Failure/join probe did not reach its required observable state')
        manager.progress_cascades=bounded_progress
        try:
            manager.run_project()
        except (NexusError,RuntimeError) as error:
            if not any(word in str(error).lower() for word in ['fail','depend','join']):raise
        assert bad.failed
        assert not manager.progressing_cascades
        assert all(not sim.block and not sim.block_subcascade for sim in simulations)
        assert healthy.completed() and independent.completed()
        assert not joined.submitted
        assert read_starts(context)==Counter(bad=1,healthy=1,independent=1)
    finally:
        if generic is not None:Machine.machines.pop(generic.name)


def test_initially_blocked_side_of_join_does_not_strand_healthy_root(workflow_context):
    context=workflow_context
    blocked=make_sim(context,'blocked',1);blocked.block=True
    healthy=make_sim(context,'healthy',3)
    joined=make_sim(context,'joined',11,[(blocked,'artifact'),(healthy,'artifact')])
    manager=ProjectManager();manager.add_simulations(blocked,healthy,joined)
    manager.run_project()
    assert healthy.completed()
    assert not blocked.submitted and not joined.submitted
    assert not manager.progressing_cascades
    assert read_starts(context)==Counter(healthy=1)


@pytest.mark.parametrize('backend', ['workstation', 'generic_slurm'])
def test_failed_join_repairs_and_resumes_in_fresh_scripts(tmp_path, emulated_queue, backend):
    import hashlib
    import json
    from pathlib import Path
    import subprocess
    import sys
    from .test_workflow_recovery import SOURCE_ROOT, start_driver, starts, stop_owned_processes
    from .workflow_support import read_simulation_state

    manifest = tmp_path / 'manifest.json'
    nodes = [
        {'label': 'bad', 'seed': 1, 'fail': True},
        {'label': 'healthy', 'seed': 3},
        {'label': 'independent', 'seed': 7},
        {'label': 'joined', 'seed': 11, 'dependencies': [
            {'producer': 'bad', 'results': ['artifact']},
            {'producer': 'healthy', 'results': ['artifact']}]},
    ]
    spec = {'backend': backend, 'nodes': nodes, 'expect_complete': False, 'driver_timeout': 45}
    manifest.write_text(json.dumps(spec))
    drivers = []
    try:
        first = start_driver(tmp_path, manifest, 'failed-attempt')
        drivers.append(first)
        assert first.wait(timeout=60) == 0, (tmp_path / 'failed-attempt.log').read_text()
        report = json.loads((tmp_path / 'driver_result.json').read_text())
        assert report['bad']['failed'] and not report['joined']['submitted']
        assert report['healthy']['completed'] and report['independent']['completed']
        expected_starts = Counter(bad=1, healthy=1, independent=1)
        assert Counter(event['label'] for event in starts(tmp_path)) == expected_starts
        layout = json.loads((tmp_path / 'layout.json').read_text())
        bad_image = Path(layout['bad']['image'])
        state = read_simulation_state(bad_image)
        assert not state.block and not state.block_subcascade
        good_artifacts = {}
        for label in ('healthy', 'independent'):
            for kind in ('input', 'result'):
                path = Path(layout[label][kind])
                good_artifacts[str(path)] = (hashlib.sha256(path.read_bytes()).hexdigest(), path.stat().st_mtime_ns)

        unchanged = start_driver(tmp_path, manifest, 'unchanged-failed-attempt')
        drivers.append(unchanged)
        assert unchanged.wait(timeout=60) == 0
        assert Counter(event['label'] for event in starts(tmp_path)) == expected_starts

        # Use the supported reset command, which also clears process_id.
        nodes[0]['fail'] = False
        reset = subprocess.run([sys.executable, str(SOURCE_ROOT / 'nexus/bin/nxs-sim'),
                                'reset', str(bad_image)], capture_output=True, text=True, timeout=60)
        assert reset.returncode == 0, reset.stdout + reset.stderr
        spec['expect_complete'] = True
        manifest.write_text(json.dumps(spec))
        resumed = start_driver(tmp_path, manifest, 'repaired-attempt')
        drivers.append(resumed)
        assert resumed.wait(timeout=60) == 0, (tmp_path / 'repaired-attempt.log').read_text()
        report = json.loads((tmp_path / 'driver_result.json').read_text())
        assert all(item['completed'] and not item['failed'] for item in report.values())
        assert Counter(event['label'] for event in starts(tmp_path)) == Counter(bad=2, healthy=1, independent=1, joined=1)
        result = json.loads(Path(layout['joined']['result']).read_text())
        assert result['value'] == 15
        assert {key: value['value'] for key, value in result['artifact_inputs'].items()} == {'bad': 1, 'healthy': 3}
        for name, expected in good_artifacts.items():
            path = Path(name)
            assert (hashlib.sha256(path.read_bytes()).hexdigest(), path.stat().st_mtime_ns) == expected
        if backend == 'generic_slurm':
            records = emulated_queue('inspect')['jobs']
            assert len(records) == 5
            assert Counter(record['state'] for record in records.values()) == Counter(F=1, CD=4)
            assert all(record['starts'] == 1 for record in records.values())
        rerun = start_driver(tmp_path, manifest, 'unchanged-success')
        drivers.append(rerun)
        assert rerun.wait(timeout=60) == 0
        assert Counter(event['label'] for event in starts(tmp_path)) == Counter(bad=2, healthy=1, independent=1, joined=1)
    finally:
        stop_owned_processes(tmp_path, drivers)
