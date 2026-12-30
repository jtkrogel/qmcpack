"""Stable test types loadable by historical and current Nexus for fixture provenance."""

import json
import os
import shlex
import sys
from pathlib import Path

if os.environ.get('NEXUS_WORKFLOW_OLD_LAYOUT') == 'legacy':
    from generic import obj
    from simulation import Simulation, SimulationAnalyzer, SimulationInput
else:
    from nexus.simulation import Simulation, SimulationAnalyzer, SimulationInput
    try:
        from nexus.developer import obj
    except ImportError:
        from nexus.generic import obj


class WorkflowInput(SimulationInput):
    def __init__(self, label='', seed=0, event_log='', fail=False, gate=''):
        self.label           = label
        self.seed            = seed
        self.event_log       = str(event_log)
        self.fail            = fail
        self.gate            = str(gate)
        self.scalar_inputs   = {}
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
        self.result_file        = str(sim.result_path())
        self.application_failed = sim.failed

    def analyze(self):
        # A failed application is a supported analyzer input, not an injected
        # analyzer exception that would obscure failure-isolation tests.
        self.result = None if self.application_failed else json.loads(Path(self.result_file).read_text())


class WorkflowSimulation(Simulation):
    input_type             = WorkflowInput
    analyzer_type          = WorkflowAnalyzer
    generic_identifier     = 'workflow'
    application            = sys.executable
    application_properties = frozenset({'serial'})
    application_results    = frozenset({'value', 'artifact'})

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
        self.finished = self.job.finished
        self.failed   = self.finished and not self.result_path().is_file()

    def get_output_files(self):
        return [self.result_path().name] if self.result_path().exists() else []
