"""Fresh controllers adopt accepted jobs and preserve manually edited files."""
from collections import Counter
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import pytest

from .test_workflow_recovery import start_driver, starts, stop_owned_processes, wait_for
from .test_workflow_slurm import emulated_queue
from .workflow_support import read_simulation_state


def wait_for_distinct_execution_time(image):
    # Human resubmission follows recognition of failure. Model that ordering
    # explicitly; receipts intentionally use portable whole-second UTC time.
    records = list(Path(image).parent.glob('job-*.started'))
    if records:
        starts = [datetime.fromisoformat(next(line.split('=', 1)[1] for line in path.read_text().splitlines()
                   if line.startswith('started_at=')).replace('Z', '+00:00')).timestamp() for path in records]
        wait_for(lambda: time.time() >= max(starts) + 1, timeout=5)


def edit_and_submit(root, layout, phase='finished'):
    input_path = Path(layout['A']['input'])
    payload = json.loads(input_path.read_text())
    payload.update(seed=13, fail=False, gate=str(root/'release') if phase == 'running' else '')
    input_path.write_text(json.dumps(payload))
    script = input_path.parent/'A.sbatch.in'
    script.write_text(script.read_text() + '\n# user changed batch resources\n')
    wait_for_distinct_execution_time(layout['A']['image'])
    response = subprocess.run(['sbatch', script.name], cwd=script.parent,
                              capture_output=True, text=True, check=True, timeout=30)
    return int(response.stdout.split()[-1]), input_path.read_bytes(), script.read_bytes()


@pytest.mark.parametrize('phase', ['pending', 'running', 'finished'])
@pytest.mark.parametrize('reset', [False, True])
def test_manual_retry_is_adopted_without_rewriting_files(tmp_path, emulated_queue, phase, reset):
    manifest = tmp_path/'manifest.json'
    spec = {'backend': 'generic_slurm', 'expect_complete': False, 'nodes': [
        {'label': 'A', 'seed': 1, 'fail': True},
        {'label': 'B', 'seed': 3, 'dependencies': [
            {'producer': 'A', 'results': ['value', 'artifact']}]},
        {'label': 'C', 'seed': 7}]}
    manifest.write_text(json.dumps(spec))
    drivers = []
    try:
        initial = start_driver(tmp_path, manifest, 'failed')
        drivers.append(initial)
        assert initial.wait(timeout=60) == 0, (tmp_path/'failed.log').read_text()
        layout = json.loads((tmp_path/'layout.json').read_text())
        image = Path(layout['A']['image'])
        old = read_simulation_state(image)
        assert old.failed and old.process_id is not None
        independent = Path(layout['C']['result'])
        independent_before = independent.read_bytes(), independent.stat().st_mtime_ns
        if reset:
            subprocess.run([sys.executable, str(Path(__file__).parents[1]/'bin/nxs-sim'),
                            'reset', str(image)], check=True, capture_output=True, timeout=30)
        if phase == 'pending':
            emulated_queue('configure', {'hold': True})
        identity, input_bytes, script_bytes = edit_and_submit(tmp_path, layout, phase)
        assert identity != old.process_id
        if phase != 'pending':
            wait_for(lambda: Counter(event['label'] for event in starts(tmp_path))['A'] == 2, timeout=30)
        if phase == 'finished':
            wait_for(lambda: emulated_queue('inspect')['jobs'][str(identity)]['state'] == 'CD', timeout=30)
        spec['expect_complete'] = True
        manifest.write_text(json.dumps(spec))
        resumed = start_driver(tmp_path, manifest, 'manual-resume')
        drivers.append(resumed)
        wait_for(lambda: (tmp_path/'driver_reconstructed').read_text() == str(resumed.pid), timeout=30)
        emulated_queue('configure', {'hold': False})
        (tmp_path/'release').touch()
        assert resumed.wait(timeout=60) == 0, (tmp_path/'manual-resume.log').read_text()
        report = json.loads((tmp_path/'driver_result.json').read_text())
        assert report['A']['process_id'] == identity
        assert all(item['completed'] and not item['failed'] for item in report.values())
        assert Path(layout['A']['input']).read_bytes() == input_bytes
        assert (Path(layout['A']['input']).parent/'A.sbatch.in').read_bytes() == script_bytes
        assert json.loads(Path(layout['B']['result']).read_text())['value'] == 29
        assert (independent.read_bytes(), independent.stat().st_mtime_ns) == independent_before
        assert Counter(event['label'] for event in starts(tmp_path)) == Counter(A=2, B=1, C=1)
        assert len(emulated_queue('inspect')['jobs']) == 4
        unchanged = start_driver(tmp_path, manifest, 'unchanged')
        drivers.append(unchanged)
        assert unchanged.wait(timeout=60) == 0, (tmp_path/'unchanged.log').read_text()
        assert len(emulated_queue('inspect')['jobs']) == 4
    finally:
        stop_owned_processes(tmp_path, drivers)


@pytest.mark.parametrize('window', ['before_acceptance', 'after_acceptance'])
def test_lost_submission_response_does_not_duplicate_accepted_job(tmp_path, emulated_queue, monkeypatch, window):
    response_gate = tmp_path/'response-release'
    gate_variable = 'NEXUS_TEST_ACCEPT_GATE' if window == 'before_acceptance' else 'NEXUS_TEST_SUBMIT_GATE'
    monkeypatch.setenv(gate_variable, str(response_gate))
    emulated_queue('configure', {'hold': True})
    manifest = tmp_path/'manifest.json'
    manifest.write_text(json.dumps({'backend': 'generic_slurm', 'nodes': [{'label': 'A', 'seed': 5}]}))
    drivers = []
    try:
        initial = start_driver(tmp_path, manifest, 'lost-response')
        drivers.append(initial)
        if window == 'before_acceptance':
            wait_for(lambda: Path(str(response_gate) + '.entered').exists(), timeout=30)
            assert emulated_queue('inspect')['jobs'] == {}
        else:
            wait_for(lambda: emulated_queue('inspect')['jobs'], timeout=30)
        layout = json.loads((tmp_path/'layout.json').read_text())
        assert read_simulation_state(layout['A']['image']).process_id is None
        initial.kill()
        assert initial.wait(timeout=10) == -signal.SIGKILL
        monkeypatch.delenv(gate_variable)
        resumed = start_driver(tmp_path, manifest, 'recovered-response')
        drivers.append(resumed)
        wait_for(lambda: (tmp_path/'driver_reconstructed').read_text() == str(resumed.pid), timeout=30)
        response_gate.touch()
        jobs = wait_for(lambda: emulated_queue('inspect')['jobs'], timeout=30)
        identity = next(iter(jobs.values()))['id']
        emulated_queue('configure', {'hold': False})
        assert resumed.wait(timeout=60) == 0, (tmp_path/'recovered-response.log').read_text()
        assert len(emulated_queue('inspect')['jobs']) == 1
        assert json.loads((tmp_path/'driver_result.json').read_text())['A']['process_id'] == identity
        assert Counter(event['label'] for event in starts(tmp_path)) == Counter(A=1)
    finally:
        response_gate.touch()
        stop_owned_processes(tmp_path, drivers)


@pytest.mark.parametrize('serial', [False, True])
@pytest.mark.parametrize('interrupt_adoption', [False, True])
@pytest.mark.parametrize('with_parent', [False, True])
def test_completed_manual_bundle_retry_reuses_only_bundle_submission(tmp_path, emulated_queue, serial, interrupt_adoption, with_parent):
    manifest = tmp_path/'manifest.json'
    spec = {'backend': 'generic_slurm', 'expect_complete': False, 'application_timeout': 0.2, 'nodes': [
        {'label': 'A', 'seed': 1, 'fail': True}, {'label': 'B', 'seed': 7},
        {'label': 'C', 'seed': 3, 'dependencies': [
            {'producer': 'A', 'results': ['value', 'artifact']},
            {'producer': 'B', 'results': ['artifact']}]}],
        'bundles': [{'label': 'group', 'members': ['A', 'B'], 'serial': serial}]}
    if with_parent:
        for entry in spec['nodes'][:2]:
            entry['dependencies'] = [{'producer': 'X', 'results': ['other']}]
        spec['nodes'].append({'label': 'X', 'seed': 17})
    manifest.write_text(json.dumps(spec))
    drivers = []
    try:
        failed = start_driver(tmp_path, manifest, 'failed-bundle')
        drivers.append(failed)
        assert failed.wait(timeout=60) == 0, (tmp_path/'failed-bundle.log').read_text()
        layout = json.loads((tmp_path/'layout.json').read_text())
        assert read_simulation_state(layout['A']['image']).failed
        old_identity = read_simulation_state(layout['group']['image']).process_id
        input_path = Path(layout['A']['input'])
        payload = json.loads(input_path.read_text()); payload.update(seed=13, fail=False)
        input_path.write_text(json.dumps(payload))
        script = Path(layout['group']['image']).parent.parent/'group.sbatch.in'
        script.write_text(script.read_text() + '\n# manually resubmitted bundle\n')
        prepared = input_path.read_bytes(), script.read_bytes()
        wait_for_distinct_execution_time(layout['group']['image'])
        response = subprocess.run(['sbatch', script.name], cwd=script.parent,
                                  capture_output=True, text=True, check=True, timeout=30)
        identity = int(response.stdout.split()[-1])
        wait_for(lambda: emulated_queue('inspect')['jobs'][str(identity)]['state'] == 'CD', timeout=30)
        spec['expect_complete'] = True
        manifest.write_text(json.dumps(spec))
        if interrupt_adoption:
            interrupted = start_driver(tmp_path, manifest, 'interrupted-adoption', boundary='adoption_member')
            drivers.append(interrupted)
            assert interrupted.wait(timeout=60) == -signal.SIGKILL, (tmp_path/'interrupted-adoption.log').read_text()
            assert read_simulation_state(layout['group']['image']).process_id == old_identity
        resumed = start_driver(tmp_path, manifest, 'manual-bundle-resume')
        drivers.append(resumed)
        assert resumed.wait(timeout=60) == 0, (tmp_path/'manual-bundle-resume.log').read_text()
        report = json.loads((tmp_path/'driver_result.json').read_text())
        assert report['group']['process_id'] == identity
        assert report['A']['process_id'] is None and report['B']['process_id'] is None
        assert all(item['completed'] and not item['failed'] for item in report.values())
        assert (input_path.read_bytes(), script.read_bytes()) == prepared
        expected = Counter(A=2, B=1 if serial else 2, C=1)
        if with_parent:
            expected['X'] = 1
        assert Counter(event['label'] for event in starts(tmp_path)) == expected
        assert len(emulated_queue('inspect')['jobs']) == 3 + int(with_parent)
        assert json.loads(Path(layout['C']['result']).read_text())['value'] == 36
    finally:
        stop_owned_processes(tmp_path, drivers)
