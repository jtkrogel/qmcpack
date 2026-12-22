"""End-to-end static DAG tests with named values and real file products."""

from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import time
from types import SimpleNamespace

import pytest

from nexus.machines import Job, Machine, Workstation, job
from nexus.nexus_base import nexus_config
from nexus.project_manager import ProjectManager
from nexus.simulation import Simulation
from .workflow_support import WorkflowInput, WorkflowSimulation


@pytest.fixture
def workflow_context(tmp_path, monkeypatch):
    # Logging handlers own locks/streams and must be restored by identity.
    config = {name: (getattr(nexus_config, name) if name == 'main_log_handler'
                     else deepcopy(getattr(nexus_config, name)))
              for name in type(nexus_config).__slots__}
    old_sims = Simulation.all_sims
    old_directories = deepcopy(Simulation.sim_directories)
    old_count = Simulation.sim_count
    old_job_count = Job.job_count
    Simulation.clear_all_sims()
    machine = Workstation('workflow_test_ws4', 4, 'mpirun')
    monkeypatch.setattr(ProjectManager, 'machine', machine)
    monkeypatch.setattr(Job, 'machine', machine.name)
    nexus_config.restore_defaults()
    nexus_config.local_directory = str(tmp_path)
    nexus_config.remote_directory = str(tmp_path)
    nexus_config.sleep = 0.005
    nexus_config.quiet = True
    context = SimpleNamespace(root=tmp_path, machine=machine, event_log=tmp_path/'events.jsonl')
    try:
        yield context
    finally:
        for process in list(machine.processes.values()):
            child = getattr(process, 'popen', None)
            if child is not None and child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait(timeout=2)
        Machine.machines.pop(machine.name)
        for name, value in config.items():
            setattr(nexus_config, name, value)
        Simulation.clear_all_sims()
        Simulation.all_sims = old_sims
        Simulation.sim_directories.update(old_directories)
        Simulation.sim_count = old_count
        Job.job_count = old_job_count


def make_sim(context, label, seed, dependencies=(), fail=False):
    return WorkflowSimulation(
        identifier=label, path=label,
        job=job(machine=context.machine.name, cores=1, serial=True),
        input=WorkflowInput(label, seed, context.event_log, fail=fail),
        dependencies=list(dependencies),
    )


def run_project(context, simulations, on_progress=None):
    manager = ProjectManager()
    manager.add_simulations(simulations)
    original = manager.progress_cascades
    deadline = time.monotonic() + 30

    def bounded_progress():
        if time.monotonic() > deadline:
            pending = {sim.identifier: sorted(sim.wait_ids) for sim in simulations if not sim.completed()}
            pytest.fail('Workflow exceeded its deadline; pending=' + repr(pending))
        original()
        if on_progress is not None:
            on_progress()

    manager.progress_cascades = bounded_progress
    manager.run_project()
    return manager


def read_starts(context):
    return Counter(json.loads(line)['label'] for line in context.event_log.read_text().splitlines())


SHAPES = {
    'independent': {'A': [], 'B': [], 'C': []},
    'chain': {'A': [], 'B': ['A'], 'C': ['B'], 'D': ['C']},
    'fan_out': {'A': [], 'B': ['A'], 'C': ['A'], 'D': ['A']},
    'fan_in': {'A': [], 'B': [], 'C': [], 'D': ['A', 'B', 'C']},
    'diamond': {'A': [], 'B': ['A'], 'C': ['A'], 'D': ['B', 'C']},
    'unequal_shortcut': {'A': [], 'B': ['A'], 'C': ['A'], 'E': ['C'], 'D': ['A', 'B', 'E']},
    'overlapping_roots': {'A': [], 'B': [], 'C': ['A'], 'D': ['A', 'B'], 'E': ['B'], 'F': ['C', 'D', 'E']},
    'disconnected': {'A': [], 'B': ['A'], 'C': [], 'D': ['C'], 'E': ['C'], 'F': ['D', 'E']},
}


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
        if not parents and root_gate is not None:
            simulations[label].input.gate = str(root_gate)

    manager = run_project(context, list(simulations.values()), on_progress=on_progress)
    assert not manager.progressing_cascades
    for label, sim in simulations.items():
        assert sim.completed(), label
        result = json.loads(sim.result_path().read_text())
        written_input = json.loads((Path(sim.locdir)/sim.infile).read_text())
        assert result['value'] == expected[label]
        expected_scalars = {parent: expected[parent] for parent in graph[label] if 'value' in edge_types[parent, label]}
        assert result['scalar_inputs'] == written_input['scalar_inputs'] == expected_scalars
        expected_artifacts = {parent: str(simulations[parent].result_path()) for parent in graph[label] if 'artifact' in edge_types[parent, label]}
        assert written_input['artifact_inputs'] == expected_artifacts
        assert {parent: item['value'] for parent, item in result['artifact_inputs'].items()} == {parent: expected[parent] for parent in expected_artifacts}
        assert {parent: item['path'] for parent, item in result['artifact_inputs'].items()} == expected_artifacts
    assert read_starts(context) == Counter({label: 1 for label in graph})
    run_project(context, list(simulations.values()))
    assert read_starts(context) == Counter({label: 1 for label in graph})
    return simulations, expected


@pytest.mark.parametrize('shape', SHAPES)
def test_named_result_dag(workflow_context, shape):
    exercise_graph(workflow_context, SHAPES[shape])


def combined_graph():
    graph = {}
    profiles = {'A': [2, 4, 4, 4, 4, 4, 4, 1],
                'B': [1, 4, 4, 4, 4, 4, 4, 1],
                'C': [1, 3, 4, 3, 4, 3, 4, 1]}
    # Interleave construction across components, rather than creating three
    # separate projects and mistaking that for simultaneous graph coverage.
    for level in range(8):
        for component, widths in profiles.items():
            for offset in range(widths[level]):
                label = f'{component}{level}_{offset}'
                if level == 0:
                    parents = []
                elif level == 7:
                    parents = [f'{component}{level-1}_{j}' for j in range(widths[level-1])]
                else:
                    indices = sorted({offset % widths[level-1], (offset+1) % widths[level-1]})
                    parents = [f'{component}{level-1}_{j}' for j in indices]
                graph[label] = parents
    return graph


@pytest.mark.parametrize('mixed_control', [False, True], ids=['named-results', 'selected-other-edges'])
def test_depth_seven_four_roots_independent_graphs(workflow_context, mixed_control):
    graph = combined_graph()
    assert len(graph) == 76
    assert sum(not parents for parents in graph.values()) == 4
    depths = {}
    for label, parents in graph.items():
        assert all(parent[0] == label[0] for parent in parents)
        depths[label] = 0 if not parents else 1 + max(depths[parent] for parent in parents)
    assert {component: max(depth for label, depth in depths.items() if label[0] == component) for component in 'ABC'} == dict.fromkeys('ABC', 7)
    assert Counter(label[0] for label in graph) == {'A': 27, 'B': 26, 'C': 23}
    exercise_graph(workflow_context, graph, mixed_control)


def test_completed_project_can_add_consumers(workflow_context):
    context = workflow_context
    first = make_sim(context, 'A', 2)
    second = make_sim(context, 'B', 3, [(first, 'value')])
    run_project(context, [first, second])
    third = make_sim(context, 'C', 7, [(first, 'value'), (second, 'artifact')])
    run_project(context, [first, second, third])
    assert json.loads(third.result_path().read_text())['value'] == 14
    assert read_starts(context) == Counter(A=1, B=1, C=1)


def test_failed_component_does_not_run_consumers_or_stop_independent_graph(workflow_context):
    context = workflow_context
    bad = make_sim(context, 'bad', 1, fail=True)
    blocked = make_sim(context, 'blocked', 2, [(bad, 'value')])
    good = make_sim(context, 'good', 3)
    consumer = make_sim(context, 'consumer', 4, [(good, 'artifact')])
    run_project(context, [bad, blocked, good, consumer])
    assert bad.failed and bad.finished
    assert not blocked.submitted and not blocked.setup
    assert good.completed() and consumer.completed()
    assert json.loads(consumer.result_path().read_text())['value'] == 7
    assert read_starts(context) == Counter(bad=1, good=1, consumer=1)


def test_large_independent_components_actually_overlap(workflow_context):
    context = workflow_context
    graph = combined_graph()
    roots = {label for label, parents in graph.items() if not parents}
    release = context.root/'release_roots'
    observed = []
    def release_after_all_roots_start():
        if observed or not context.event_log.exists():
            return
        events = [json.loads(line) for line in context.event_log.read_text().splitlines()]
        by_label = {event['label']: event for event in events}
        if roots <= by_label.keys():
            for label in roots:
                process = Path('/proc')/str(by_label[label]['pid'])
                assert process.exists() and (process/'stat').read_text().split()[2] != 'Z'
                assert b'workflow_worker.py' in (process/'cmdline').read_bytes()
            assert {label[0] for label in roots} == set('ABC')
            assert not release.exists()
            observed.append(sorted(roots))
            release.touch()
    try:
        exercise_graph(context, graph, root_gate=release,
                       on_progress=release_after_all_roots_start)
        assert observed == [sorted(roots)]
    finally:
        release.touch()


def test_other_edge_orders_without_passing_data(workflow_context):
    context = workflow_context
    a = make_sim(context, 'A', 2)
    release = context.root/'release_A'
    a.input.gate = str(release)
    b = make_sim(context, 'B', 3, [(a, 'other')])
    named = make_sim(context, 'named', 5, [(a, 'value')])
    joined = make_sim(context, 'joined', 13, [(b, 'value', 'artifact'), (named, 'artifact')])
    independent = make_sim(context, 'independent', 11)
    observed = []
    def release_after_independent_finishes():
        if not observed and independent.completed():
            assert not a.finished
            assert not b.setup and not b.submitted
            assert read_starts(context) == Counter(A=1, independent=1)
            observed.append(True)
            release.touch()
    try:
        run_project(context, [a, b, named, joined, independent],
                    on_progress=release_after_independent_finishes)
        assert observed
        assert json.loads(b.result_path().read_text())['value'] == 3
        assert json.loads(joined.result_path().read_text())['value'] == 26
        written = json.loads((Path(b.locdir)/b.infile).read_text())
        assert written['scalar_inputs'] == written['artifact_inputs'] == {}
    finally:
        release.touch()


class CommandWorkflowSimulation(WorkflowSimulation):
    renew_app_command = True

    def app_command(self):
        received = sum(self.input.scalar_inputs.values())
        return 'env NEXUS_COMMAND_PAYLOAD=' + str(received) + ' ' + super().app_command()


def test_dependency_incorporation_renews_actual_application_command(workflow_context):
    context = workflow_context
    producer = make_sim(context, 'A', 17)
    consumer = CommandWorkflowSimulation(identifier='B', path='B',
        job=job(machine=context.machine.name, cores=1, serial=True),
        input=WorkflowInput('B', 3, context.event_log),
        dependencies=[(producer, 'value')])
    assert 'NEXUS_COMMAND_PAYLOAD=0 ' in consumer.job.app_command
    run_project(context, [producer, consumer])
    actual = json.loads(consumer.result_path().read_text())
    assert actual['value'] == 20
    assert actual['command_value'] == '17'
    assert read_starts(context) == Counter(A=1, B=1)


def test_public_default_selection_extends_completed_workflow(workflow_context):
    from nexus import run_project as public_run_project
    context = workflow_context
    a = make_sim(context, 'A', 2)
    b = make_sim(context, 'B', 3, [(a, 'value')])
    public_run_project()
    assert a.completed() and b.completed()
    c = make_sim(context, 'C', 7, [(a, 'value'), (b, 'artifact')])
    public_run_project()
    public_run_project()
    assert c.completed()
    assert json.loads(c.result_path().read_text())['value'] == 14
    assert read_starts(context) == Counter(A=1, B=1, C=1)


def test_reused_manager_extends_completed_workflow(workflow_context):
    context = workflow_context
    a = make_sim(context, 'A', 2)
    b = make_sim(context, 'B', 3, [(a, 'value')])
    manager = run_project(context, [a, b])
    c = make_sim(context, 'C', 7, [(a, 'value'), (b, 'artifact')])
    manager.add_simulations(c)
    manager.run_project()
    assert c.completed()
    assert json.loads(c.result_path().read_text())['value'] == 14
    assert read_starts(context) == Counter(A=1, B=1, C=1)
