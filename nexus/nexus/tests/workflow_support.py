"""Observable non-scientific simulations for static workflow regression tests."""

import json
import os
import signal
import subprocess
import time
import pickle
from types import SimpleNamespace
import shlex
import sys
from pathlib import Path

from nexus.developer import obj
from nexus.simulation import Simulation, SimulationAnalyzer, SimulationInput


class WorkflowInput(SimulationInput):
    def __init__(self, label='', seed=0, event_log='', fail=False, gate=''):
        self.label = label
        self.seed = seed
        self.event_log = str(event_log)
        self.fail = fail
        self.gate = str(gate)
        self.scalar_inputs = {}
        self.artifact_inputs = {}

    def is_valid(self):
        return isinstance(self.seed, int)

    def write_text(self, filepath=None):
        fields = ('label', 'seed', 'event_log', 'fail', 'scalar_inputs', 'artifact_inputs', 'gate')
        return json.dumps({key: self[key] for key in fields}, sort_keys=True) + '\n'

    def read_text(self, text, filepath=None):
        for key, value in json.loads(text).items():
            self[key] = value


class WorkflowAnalyzer(SimulationAnalyzer):
    def __init__(self, sim):
        self.result_file = str(sim.result_path())
        self.application_failed = sim.failed

    def analyze(self):
        # A failed application is a supported analyzer input, not an injected
        # analyzer exception that would obscure failure-isolation tests.
        self.result = None if self.application_failed else json.loads(Path(self.result_file).read_text())


class WorkflowSimulation(Simulation):
    input_type = WorkflowInput
    analyzer_type = WorkflowAnalyzer
    generic_identifier = 'workflow'
    application = sys.executable
    application_properties = frozenset({'serial'})
    application_results = frozenset({'value', 'artifact'})

    def result_path(self):
        return Path(self.locdir).resolve() / (self.identifier + '.result.json')

    def app_command(self):
        worker = Path(__file__).with_name('workflow_worker.py')
        return shlex.join([self.app_name, str(worker), self.infile, self.identifier + '.result.json'])

    def check_result(self, result_name, sim):
        return result_name in self.application_results

    def get_result(self, result_name, sim):
        if result_name == 'value':
            return obj(value=self.load_analyzer_image().result['value'])
        if result_name == 'artifact':
            return obj(path=str(self.result_path()))
        raise ValueError(result_name)

    def incorporate_result(self, result_name, result, sim):
        if result_name == 'value':
            self.input.scalar_inputs[sim.identifier] = result.value
        elif result_name == 'artifact':
            self.input.artifact_inputs[sim.identifier] = result.path
        else:
            raise ValueError(result_name)

    def check_sim_status(self):
        # The complete JSON result is independent application-completion
        # evidence, including when its controller was absent at process exit.
        try:
            result = json.loads(self.result_path().read_text())
            complete = isinstance(result, dict) and 'value' in result
        except (FileNotFoundError, json.JSONDecodeError):
            complete = False
        self.finished = self.job.finished or complete
        self.failed = self.finished and not complete

    def get_output_files(self):
        return [self.result_path().name] if self.result_path().exists() else []


def read_simulation_state(path):
    """Read legacy objects/current dictionaries for test observations only."""
    with Path(path).open("rb") as stream:
        saved = pickle.load(stream)
    fields = saved if isinstance(saved, dict) else vars(saved)
    return SimpleNamespace(**fields)


SOURCE_ROOT = Path(__file__).resolve().parents[2]


def require_precondition(condition, message):
    if not condition:
        raise RuntimeError('Workflow test precondition failed: ' + message)


def start_driver(root, manifest, phase, boundary=None):
    command = [sys.executable, '-m', 'nexus.tests.workflow_driver',
               '--root', str(root), '--manifest', str(manifest)]
    if boundary is not None:
        command.extend(['--kill-at-boundary', boundary])
    environment = os.environ.copy()
    environment['PYTHONPATH'] = str(SOURCE_ROOT)
    with (root/(phase+'.log')).open('w') as log:
        return subprocess.Popen(command, cwd=root, env=environment,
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
