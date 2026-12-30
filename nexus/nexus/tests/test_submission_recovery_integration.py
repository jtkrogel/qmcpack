"""Fresh controllers adopt accepted jobs and preserve manually edited files."""
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import signal
import subprocess
import time


from .workflow_support import (
    start_driver, starts, stop_owned_processes, wait_for, read_simulation_state, run_script,
)
from .test_workflow_slurm import emulated_queue


def wait_for_distinct_execution_time(image):
    # Human resubmission follows recognition of failure. Model that ordering
    # explicitly; receipts intentionally use portable whole-second UTC time.
    records = list(Path(image).parent.glob('job-*.started'))
    if len(records)>0:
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
    response = subprocess.run(['sbatch', script.name],
                              cwd            = script.parent,
                              capture_output = True,
                              text           = True,
                              check          = True,
                              timeout        = 30
                              )
    return int(response.stdout.split()[-1]), input_path.read_bytes(), script.read_bytes()


def test_lost_submission_response_does_not_duplicate_accepted_job(tmp_path, emulated_queue, monkeypatch):
    # Hold the job pending so no start record can rescue a missed queue match.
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
        wait_for(lambda: len(emulated_queue('inspect')['jobs'])>0, timeout=30)
        layout = json.loads((tmp_path/'layout.json').read_text())
        assert read_simulation_state(layout['A']['image']).process_id is None
        initial.kill()
        assert initial.wait(timeout=10) == -signal.SIGKILL
        monkeypatch.delenv(gate_variable)
        resumed = start_driver(tmp_path, manifest, 'recovered-response')
        drivers.append(resumed)
        wait_for(lambda: (tmp_path/'driver_reconstructed').read_text() == str(resumed.pid), timeout=30)
        response_gate.touch()
        wait_for(lambda: len(emulated_queue('inspect')['jobs'])>0, timeout=30)
        jobs = emulated_queue('inspect')['jobs']
        identity = next(iter(jobs.values()))['id']
        emulated_queue('configure', {'hold': False})
        assert resumed.wait(timeout=60) == 0, (tmp_path/'recovered-response.log').read_text()
        assert len(emulated_queue('inspect')['jobs']) == 1
        assert json.loads((tmp_path/'driver_result.json').read_text())['A']['process_id'] == identity
        assert Counter(event['label'] for event in starts(tmp_path)) == Counter(A=1)
    finally:
        response_gate.touch()
        stop_owned_processes(tmp_path, drivers)


def test_completed_manual_bundle_retry_reuses_only_bundle_submission(tmp_path, emulated_queue):
    # The user already reran the whole bundle. Retrying its failed
    # member separately would run it twice.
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
                              capture_output = True,
                              text           = True,
                              check          = True,
                              timeout        = 30
                              )
    identity = int(response.stdout.split()[-1])
    wait_for(lambda: emulated_queue('inspect')['jobs'][str(identity)]['state'] == 'CD', timeout=30)
    spec['expect_complete'] = True; manifest.write_text(json.dumps(spec))
    run_script(tmp_path, manifest, 'adopt-manual-bundle')
    report = json.loads((tmp_path/'driver_result.json').read_text())
    assert report['group']['process_id'] == identity
    assert (path.read_bytes(), script.read_bytes()) == preserved
    assert Counter(e['label'] for e in starts(tmp_path)) == Counter(A=2, B=2, C=1)
    assert json.loads(Path(layout['C']['result']).read_text())['value'] == 36
    assert len(emulated_queue('inspect')['jobs']) == 3
