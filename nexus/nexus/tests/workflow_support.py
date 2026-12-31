"""Observable non-scientific simulations for static workflow regression tests."""

import hashlib
import json
import os
import pickle
import shlex
import shutil
import signal
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

from ..machines import Supercomputer, job
from ..project_manager import ProjectManager
from ..simulation import Simulation, SimulationAnalyzer, SimulationInput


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
            return SimpleNamespace(value=self.load_analyzer_image().result['value'])
        if result_name == 'artifact':
            return SimpleNamespace(path=str(self.result_path()))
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
        self.failed   = self.finished and not complete

    def get_output_files(self):
        return [self.result_path().name] if self.result_path().exists() else []


def read_simulation_state(path):
    """Read legacy objects/current dictionaries for test observations only."""
    with Path(path).open("rb") as stream:
        saved = pickle.load(stream)
    fields = saved if isinstance(saved, dict) else vars(saved)
    return SimpleNamespace(**fields)
#end def read_simulation_state


SOURCE_ROOT = Path(__file__).resolve().parents[2]


def stage_historical(case, destination):
    tests = Path(__file__).parent
    original = tests/'historical_workflow_files'/case
    provenance = json.loads((original/'provenance.json').read_text())
    assert provenance['state_files_rewritten'] is False
    for name, digest in provenance['files'].items():
        source = original/name
        # Both old analyzer versions used the same recorded QE relaxation.
        if name.startswith('relax/'):
            source = tests/'test_pwscf_analyzer_files/relax_output'/source.name
        assert hashlib.sha256(source.read_bytes()).hexdigest() == digest, \
            f'Historical fixture {case}/{name} changed before the resume test ran'
        target = destination/name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    return provenance
#end def stage_historical


def require_precondition(condition, message):
    if not condition:
        raise RuntimeError('Workflow test precondition failed: ' + message)
#end def require_precondition


def start_driver(root, manifest, phase):
    command = [sys.executable, '-m', 'nexus.tests.workflow_driver',
               '--root', str(root), '--manifest', str(manifest)]
    environment = os.environ.copy()
    environment['PYTHONPATH'] = str(SOURCE_ROOT)
    with (root/(phase+'.log')).open('w') as log:
        return subprocess.Popen(command,
                                cwd               = root,
                                env               = environment,
                                stdout            = log,
                                stderr            = subprocess.STDOUT,
                                start_new_session = True
                                )
#end def start_driver


def wait_for(predicate, description, timeout=10):
    """Wait until a boolean predicate succeeds."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            value = predicate()
        except (FileNotFoundError, json.JSONDecodeError, EOFError, pickle.UnpicklingError):
            value = False
        if value:
            return value
        time.sleep(0.01)
    raise TimeoutError(f'Timed out after {timeout}s waiting for {description}')
#end def wait_for


def starts(root):
    path = root/'events.jsonl'
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines()]
#end def starts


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
#end def stop_owned_processes


def run_script(root, manifest, phase):
    """Run a completed phase with fresh Nexus state, without a Python startup.

    start_driver remains the separate-process route for live/kill tests.
    """
    from contextlib import redirect_stderr, redirect_stdout
    from copy import deepcopy
    from io import StringIO
    from unittest.mock import patch

    from .. import machines as machines_module
    from ..machines import Job, Machine
    from ..nexus_base import nexus_config
    from . import fake_slurm
    from .workflow_driver import run
    config = {key: (nexus_config.main_log_handler if key == 'main_log_handler'
                   else deepcopy(getattr(nexus_config, key)))
              for key in type(nexus_config).__slots__}
    machines = dict(Machine.machines.items())
    sims, directories, count = Simulation.all_sims, deepcopy(Simulation.sim_directories), Simulation.sim_count
    job_count, job_machine, manager_machine = Job.job_count, Job.machine, ProjectManager.machine
    execute = machines_module.execute
    def query(command, *args, **kwargs):
        arguments = shlex.split(command)
        if len(arguments) > 0 and arguments[0] == 'squeue':
            output, error = StringIO(), StringIO()
            with redirect_stdout(output), redirect_stderr(error):
                code = fake_slurm.main(arguments)
            return output.getvalue(), error.getvalue(), code
        return execute(command, *args, **kwargs)
    cwd = Path.cwd()
    root = Path(root).resolve(); root.mkdir(parents=True, exist_ok=True)
    log_path = root/(phase+'.log')
    try:
        os.chdir(root)
        Simulation.clear_all_sims(); Job.job_count = 0
        nexus_config.restore_defaults()
        for name in ('workflow_generic_slurm', 'workflow_script_ws2'):
            Machine.machines.pop(name, None)
        with log_path.open('w') as log, redirect_stdout(log), redirect_stderr(log), \
             patch('gc.collect', lambda: 0), \
             patch.object(machines_module, 'execute', query):
            run(root, manifest)
        return json.loads((root/'layout.json').read_text())
    except (Exception, SystemExit) as error:
        error.add_note(f'Workflow phase {phase!r} failed. See {log_path}')
        raise
    finally:
        for machine in list(Machine.machines.values()):
            if machine is machines.get(machine.name):
                continue
            for process in list(machine.processes.values()):
                child = process.popen if 'popen' in process else None
                if child is not None and child.poll() is None:
                    child.kill(); child.wait(timeout=10)
        nexus_config.main_log_handler.close()
        for key, value in config.items(): setattr(nexus_config, key, value)
        Machine.machines.clear(); Machine.machines.update(machines)
        Simulation.clear_all_sims(); Simulation.all_sims = sims
        Simulation.sim_directories.update(directories); Simulation.sim_count = count
        Job.job_count, Job.machine, ProjectManager.machine = job_count, job_machine, manager_machine
        os.chdir(cwd)
#end def run_script


def make_sim(context, label, seed, dependencies=(), fail=False):
    return WorkflowSimulation(
        identifier   = label,
        path         = label,
        job          = job(machine=context.machine.name, cores=1, serial=True),
        input        = WorkflowInput(label, seed, context.event_log, fail=fail),
        dependencies = list(dependencies),
        )
#end def make_sim


def unfinished_work(simulations):
    names = {sim.simid: sim.identifier for sim in simulations}
    pending = []
    for sim in simulations:
        if not sim.completed():
            waiting = [names.get(i, i) for i in sorted(sim.wait_ids)]
            pending.append(f'{sim.identifier} waiting for {waiting}, '
                           f'setup={sim.setup}, sent_files={sim.sent_files}, '
                           f'submitted={sim.submitted}, process_id={sim.process_id}, '
                           f'finished={sim.finished}, failed={sim.failed}, '
                           f'got_output={sim.got_output}, analyzed={sim.analyzed}')
    return '\n'.join(pending) or 'All simulations report completion'
#end def unfinished_work


def run_project(context, simulations, on_progress=None):
    manager = ProjectManager()
    manager.add_simulations(simulations)
    original = manager.progress_cascades
    deadline = time.monotonic() + 30

    def bounded_progress():
        if time.monotonic() > deadline:
            raise TimeoutError(f'Workflow timed out\n{unfinished_work(simulations)}')
        original()
        if on_progress is not None:
            on_progress()

    manager.progress_cascades = bounded_progress
    manager.run_project()
    return manager
#end def run_project


def read_starts(context):
    return Counter(json.loads(line)['label'] for line in context.event_log.read_text().splitlines())
#end def read_starts


class WorkflowAndes(Supercomputer):
    """Exercise Andes-style script generation independently of live site policies."""

    name              = 'workflow_andes'
    batch_capable     = True
    requires_account  = True
    prefixed_output   = True
    outfile_extension = '.output'
    errfile_extension = '.error'

    def __init__(self):
        super().__init__(
            nodes          = 2,
            procs_per_node = 2,
            cores_per_proc = 16,
            ram_per_node   = 256,
            queue_size     = 2,
            app_launcher   = 'srun',
            sub_launcher   = 'sbatch',
            queue_querier  = 'squeue',
            job_remover    = 'scancel',
            )
    #end def __init__

    def post_process_job(self, job):
        job.run_options.add(N=f'-N {job.nodes}', n=f'-n {job.processes}')
        if job.threads > 1:
            job.run_options.add(c=f'-c {job.threads}')
    #end def post_process_job

    def write_job_header(self, job):
        return ('#!/bin/bash\n'
                f'#SBATCH --job-name={job.name}\n'
                f'#SBATCH --account={job.account}\n'
                f'#SBATCH -N {job.nodes}\n'
                f'#SBATCH -t {job.sbatch_walltime()}\n'
                f'#SBATCH -o {job.outfile}\n'
                f'#SBATCH -e {job.errfile}\n'
                'cd "$SLURM_SUBMIT_DIR"\n')
    #end def write_job_header


class GenericSlurm(Supercomputer):
    batch_capable   = True
    redirect_output = True

    def write_job_header(self, request):
        return ('#!/bin/bash\n#SBATCH --job-name=' + shlex.quote(request.name) +
                '\n#SBATCH --output=' + shlex.quote(request.outfile) +
                '\n#SBATCH --error=' + shlex.quote(request.errfile) + '\nset -e\n')


def generic_machine():
    machine = GenericSlurm(
                        nodes          = 2,
                        procs_per_node = 1,
                        cores_per_proc = 2,
                        ram_per_node   = 4,
                        queue_size     = 3,
                        app_launcher   = 'srun',
                        sub_launcher   = 'sbatch',
                        queue_querier  = 'squeue',
                        job_remover    = 'scancel',
                        name           = 'workflow_generic_slurm'
                        )
    machine.submission_recovery_wait = 0.02
    return machine
#end def generic_machine


def wait_for_distinct_execution_time(image):
    # Receipts record whole seconds. Keep manual retries distinguishable
    # from the original run, as they would be after a user notices failure.
    records = list(Path(image).parent.glob('job-*.started'))
    if len(records) > 0:
        starts = []
        for path in records:
            for line in path.read_text().splitlines():
                if line.startswith('started_at='):
                    stamp = line.split('=', 1)[1].replace('Z', '+00:00')
                    starts.append(datetime.fromisoformat(stamp).timestamp())
                    break
        assert len(starts) == len(records), \
            'Each launch needs a start time to distinguish a manual retry'
        wait_for(lambda: time.time() >= max(starts) + 1,
                 'a distinct timestamp for the manual retry', timeout=5)
#end def wait_for_distinct_execution_time


def set_flags(image, command, *flags):
    import runpy
    from unittest.mock import patch
    tool = Path(__file__).parents[1]/'bin/nxs-sim'
    with patch.object(sys, 'argv', [str(tool), command, *flags, str(image)]), \
         patch.object(sys, 'path', list(sys.path)):
        try:
            runpy.run_path(str(tool), run_name='__main__')
        except SystemExit as error:
            assert error.code in (None, 0), \
                f'nxs-sim failed to apply {command} {flags} to {image} before resume'
#end def set_flags


def exercise_graph(context, graph, mixed_control=False, root_gate=None, on_progress=None):
    simulations = {}
    expected = {}
    edge_types = {}
    for index, (label, parents) in enumerate(graph.items(), 1):
        dependencies = []
        expected[label] = index
        for parent_index, parent in enumerate(parents):
            # Includes analyzer-backed scalars, actual JSON artifacts, and two
            # distinct results from one producer; expectations use the spec.
            results = ('value', 'artifact') if parent_index == 0 else ('artifact',)
            dependencies.append((simulations[parent], *results))
            expected[label] += len(results) * expected[parent]
            edge_types[parent, label] = results
        if mixed_control and label in ('A7_0', 'C7_0'):
            control = label[0] + '1_0'
            dependencies.append((simulations[control], 'other'))
        simulations[label] = make_sim(context, label, index, dependencies)
        if len(parents) == 0 and root_gate is not None:
            simulations[label].input.gate = str(root_gate)

    manager = run_project(context, list(simulations.values()), on_progress=on_progress)
    assert len(manager.progressing_cascades) == 0, \
        'The manager returned with active workflow branches'
    for label, sim in simulations.items():
        assert sim.completed(), unfinished_work(simulations.values())
        result = json.loads(sim.result_path().read_text())
        written_input = json.loads((Path(sim.locdir)/sim.infile).read_text())
        # Identify the broken dependency before checking the combined result.
        expected_scalars = {p: expected[p] for p in graph[label]
                            if 'value' in edge_types[p, label]}
        expected_artifacts = {p: str(simulations[p].result_path()) for p in graph[label]
                              if 'artifact' in edge_types[p, label]}
        assert written_input['scalar_inputs'] == expected_scalars, \
            f'{label} needs scalar results from {list(expected_scalars)} before launch'
        assert result['scalar_inputs'] == written_input['scalar_inputs'], \
            f'{label} ran with different scalar inputs than Nexus wrote'
        assert written_input['artifact_inputs'] == expected_artifacts, \
            f'{label} needs files from {list(expected_artifacts)} before launch'
        artifacts = result['artifact_inputs']
        paths = {p: item['path'] for p, item in artifacts.items()}
        values = {p: item['value'] for p, item in artifacts.items()}
        assert paths == expected_artifacts, \
            f'{label} read different result files than Nexus supplied'
        assert values == {p: expected[p] for p in expected_artifacts}, \
            f'{label} read incorrect upstream values from its input files'
        assert result['value'] == expected[label], \
            f'Incorrect result for {label} with upstream inputs from {graph[label]}'
    expected_starts = Counter({label: 1 for label in graph})
    assert read_starts(context) == expected_starts, \
        'Each calculation must run once even when several branches depend on it'
    run_project(context, list(simulations.values()))
    assert read_starts(context) == expected_starts, \
        'Reopening a completed graph must not repeat any calculations'
    return simulations, expected
#end def exercise_graph
