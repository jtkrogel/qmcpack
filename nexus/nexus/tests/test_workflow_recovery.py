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
