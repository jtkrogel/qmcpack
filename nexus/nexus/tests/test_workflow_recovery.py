"""Expected-correct regressions for abrupt controller death and resumption."""

from collections import Counter
import json
import os
from pathlib import Path
import pickle
import signal
import subprocess
import sys
import time

import pytest

from .workflow_support import read_simulation_state


SOURCE_ROOT = Path(__file__).resolve().parents[2]


def require_precondition(condition, message):
    if not condition:
        raise RuntimeError('Workflow test precondition failed: ' + message)


def start_driver(root, manifest, phase, kill_image=False, boundary=None):
    command = [sys.executable, '-m', 'nexus.tests.workflow_driver',
               '--root', str(root), '--manifest', str(manifest)]
    if kill_image:
        command.append('--kill-during-image-save')
    if boundary is not None:
        command.extend(['--kill-at-boundary', boundary])
    environment = os.environ.copy()
    environment['PYTHONPATH'] = str(SOURCE_ROOT)
    with (root/(phase+'.log')).open('w') as log:
        return subprocess.Popen(command, cwd=SOURCE_ROOT, env=environment,
                                stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True)


def wait_for(predicate, timeout=10):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            value = predicate()
        except (FileNotFoundError, json.JSONDecodeError, EOFError, pickle.UnpicklingError):
            value = False
        if value:
            return value
        time.sleep(0.01)
    raise TimeoutError('Expected driver/application state was not reached')


def starts(root):
    path = root/'events.jsonl'
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines()]


def stop_owned_processes(root, drivers):
    # Release applications before stopping drivers. A SIGKILL test must not
    # leave applications waiting forever if an assertion or timeout fails.
    (root/'release').touch()
    for driver in drivers:
        if driver.poll() is None:
            try:
                driver.wait(timeout=5)
            except subprocess.TimeoutExpired:
                driver.kill()
                driver.wait(timeout=5)
    for event in starts(root):
        process_path = Path('/proc')/str(event['pid'])/'cmdline'
        try:
            command = process_path.read_bytes()
            working_directory = (process_path.parent/'cwd').resolve()
            if b'workflow_worker.py' in command and working_directory.is_relative_to(root.resolve()):
                os.kill(event['pid'], signal.SIGKILL)
        except (FileNotFoundError, ProcessLookupError):
            pass


def make_manifest(root, gated=False):
    root.mkdir(exist_ok=True)
    manifest = root/'manifest.json'
    node = {'label': 'A', 'seed': 5}
    if gated:
        node['gate'] = str(root/'release')
    manifest.write_text(json.dumps({'nodes': [node]}))
    return manifest


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason='WF-BUG-001: interrupted image replacement loses reusable completed state')
def test_completed_work_survives_kill_during_state_replacement(tmp_path):
    manifest = make_manifest(tmp_path)
    drivers = []
    try:
        first = start_driver(tmp_path, manifest, 'reference')
        drivers.append(first)
        require_precondition(first.wait(timeout=15) == 0, 'uninterrupted reference did not complete')
        require_precondition(Counter(event['label'] for event in starts(tmp_path)) == Counter(A=1), 'reference application count')
        killer = start_driver(tmp_path, manifest, 'interrupted-save', kill_image=True)
        drivers.append(killer)
        require_precondition(killer.wait(timeout=10) == -signal.SIGKILL, 'image-save SIGKILL did not occur')
        resumed = start_driver(tmp_path, manifest, 'resumed')
        drivers.append(resumed)
        assert resumed.wait(timeout=15) == 0
        assert json.loads((tmp_path/'driver_result.json').read_text())['A']['completed']
        # Intentionally assert the desired post-fix behavior, not two starts.
        assert Counter(event['label'] for event in starts(tmp_path)) == Counter(A=1)
    finally:
        stop_owned_processes(tmp_path, drivers)


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason='WF-BUG-002: workstation resume resubmits a surviving application')
def test_resume_reuses_surviving_workstation_application(tmp_path):
    manifest = make_manifest(tmp_path, gated=True)
    drivers = []
    try:
        first = start_driver(tmp_path, manifest, 'first-controller')
        drivers.append(first)
        event = wait_for(lambda: starts(tmp_path))
        image_file = Path(json.loads((tmp_path/'layout.json').read_text())['A']['image'])
        def has_saved_process_id():
            image = read_simulation_state(image_file)
            return image.process_id is not None and image.submitted
        wait_for(has_saved_process_id)
        first.kill()
        require_precondition(first.wait(timeout=5) == -signal.SIGKILL, 'controller SIGKILL did not occur')
        worker_pid = event[0]['pid']
        worker = Path('/proc', str(worker_pid))
        require_precondition(worker.exists(), 'original application did not survive')
        require_precondition((worker/'stat').read_text().split()[2] != 'Z', 'original application became a zombie')
        require_precondition(b'workflow_worker.py' in (worker/'cmdline').read_bytes(), 'worker identity changed')
        resumed = start_driver(tmp_path, manifest, 'resumed-controller')
        drivers.append(resumed)
        # The gate independently holds the original application while the
        # new controller reads the persisted identity; no network/SSH kill.
        try:
            wait_for(lambda: len(starts(tmp_path)) > 1 or resumed.poll() is not None, timeout=2)
        except TimeoutError:
            # Only this observation can time out normally: a reattached
            # controller waits on the original application and its gate.
            pass
    finally:
        (tmp_path/'release').touch()
        try:
            for driver in drivers:
                if driver.poll() is None:
                    driver.wait(timeout=15)
        finally:
            stop_owned_processes(tmp_path, drivers)
    assert drivers[-1].returncode == 0
    assert Counter(event['label'] for event in starts(tmp_path)) == Counter(A=1)
