"""Real command-backed generic Slurm workflow tests; no host Slurm access."""

from collections import Counter
import json
import os
from pathlib import Path
import pickle
import shlex
import shutil
import signal
import subprocess
import sys

import pytest

from .workflow_support import read_simulation_state

from nexus.machines import Supercomputer
from .test_workflow_dags import exercise_graph, workflow_context
from .test_workflow_recovery import start_driver, starts, stop_owned_processes, wait_for


class GenericSlurm(Supercomputer):
    batch_capable = True
    redirect_output = True

    def write_job_header(self, request):
        return ('#!/bin/bash\n#SBATCH --job-name=' + shlex.quote(request.name) +
                '\n#SBATCH --output=' + shlex.quote(request.outfile) +
                '\n#SBATCH --error=' + shlex.quote(request.errfile) + '\nset -e\n')


@pytest.fixture
def emulated_queue(tmp_path, monkeypatch):
    root = tmp_path / 'generic_queue'
    root.mkdir()
    (root / 'test_queue_owner').write_text('Nexus workflow test queue\n')
    (root / 'registry.json').write_text(json.dumps({
        'next_id': 1001, 'jobs': {}, 'config': {'slots': 2},
    }))
    binary = root / 'bin'
    binary.mkdir()
    emulator = Path(__file__).with_name('fake_slurm.py')
    for command in ('sbatch', 'squeue', 'scancel'):
        wrapper = binary / command
        wrapper.write_text('#!/bin/sh\nexec ' + shlex.join([
            sys.executable, str(emulator), command]) + ' "$@"\n')
        wrapper.chmod(0o700)
    monkeypatch.setenv('NEXUS_TEST_QUEUE', str(root))
    monkeypatch.setenv('PATH', str(binary) + os.pathsep + os.environ['PATH'])
    for command in ('sbatch', 'squeue', 'scancel'):
        assert Path(shutil.which(command)) == binary / command

    def control(command, payload=None):
        arguments = [sys.executable, str(emulator), command]
        if payload is not None:
            arguments.append(json.dumps(payload))
        response = subprocess.run(arguments, capture_output=True, text=True,
                                  check=True, timeout=30)
        return json.loads(response.stdout) if command == 'inspect' else None
    try:
        yield control
    finally:
        control('shutdown')
        # Supervisors record completion only after their owned child exits.
        wait_for(lambda: all('worker_pid' not in record or 'returncode' in record
                             for record in control('inspect')['jobs'].values()), timeout=30)


def generic_machine():
    return GenericSlurm(nodes=2, procs_per_node=1, cores_per_proc=2,
                        ram_per_node=4, queue_size=3, app_launcher='srun',
                        sub_launcher='sbatch', queue_querier='squeue',
                        job_remover='scancel', name='workflow_generic_slurm')


def test_generic_slurm_named_result_dag(workflow_context, emulated_queue, monkeypatch):
    from nexus.machines import Machine
    from nexus.project_manager import ProjectManager
    machine = generic_machine()
    monkeypatch.setattr(ProjectManager, 'machine', machine)
    workflow_context.machine = machine
    try:
        graph = {'A': [], 'B': [], 'C': ['A'], 'D': ['A', 'B'],
                 'E': ['C', 'D'], 'F': [], 'G': ['F']}
        exercise_graph(workflow_context, graph)
        records = emulated_queue('inspect')['jobs']
        assert len(records) == len(graph)
        assert all(record['state'] == 'CD' and record['starts'] == 1
                   for record in records.values())
        # Independent scheduler records prove that actual capacity was obeyed.
        for record in records.values():
            overlapping = [other for other in records.values()
                           if other['started_at'] <= record['started_at'] < other['finished_at']]
            assert len(overlapping) <= 2
    finally:
        Machine.machines.pop(machine.name)
        # The shared fixture owns/cleans its original workstation.


@pytest.mark.parametrize('interrupted_state', ['pending', 'running', 'finished_while_absent'])
def test_generic_slurm_resume_reuses_running_job(tmp_path, emulated_queue, interrupted_state):
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps({'backend': 'generic_slurm', 'nodes': [
        {'label': 'A', 'seed': 7, 'gate': str(tmp_path/'release')},
        {'label': 'B', 'seed': 3, 'dependencies': [
            {'producer': 'A', 'results': ['value', 'artifact']}]},
    ]}))
    if interrupted_state == 'pending':
        emulated_queue('configure', {'hold': True})
    drivers = []
    try:
        first = start_driver(tmp_path, manifest, 'first')
        drivers.append(first)
        if interrupted_state == 'pending':
            wait_for(lambda: emulated_queue('inspect')['jobs'], timeout=30)
        else:
            wait_for(lambda: starts(tmp_path), timeout=30)
        image = Path(json.loads((tmp_path/'layout.json').read_text())['A']['image'])
        def saved_identity():
            state = read_simulation_state(image)
            return state.submitted and state.process_id is not None
        wait_for(saved_identity, timeout=30)
        first.kill()
        assert first.wait(timeout=10) == -signal.SIGKILL
        live = emulated_queue('inspect')['jobs']
        assert len(live) == 1
        expected_state = 'PD' if interrupted_state == 'pending' else 'R'
        assert next(iter(live.values()))['state'] == expected_state
        if interrupted_state == 'finished_while_absent':
            (tmp_path/'release').touch()
            wait_for(lambda: next(iter(emulated_queue('inspect')['jobs'].values()))['state'] == 'CD', timeout=30)
        resumed = start_driver(tmp_path, manifest, 'resumed')
        drivers.append(resumed)
        # A successful reattachment needs time to read the image and query.
        # The gate remains closed until that query is independently observed.
        wait_for(lambda: (tmp_path/'driver_reconstructed').read_text() == str(resumed.pid), timeout=30)
        if interrupted_state == 'pending':
            emulated_queue('configure', {'hold': False})
        (tmp_path/'release').touch()
        assert resumed.wait(timeout=60) == 0
        assert Counter(event['label'] for event in starts(tmp_path)) == Counter(A=1, B=1)
        records = emulated_queue('inspect')['jobs']
        assert len(records) == 2 and all(record['state'] == 'CD' for record in records.values())
        layout = json.loads((tmp_path/'layout.json').read_text())
        result = json.loads(Path(layout['B']['result']).read_text())
        assert result['value'] == 17
        assert result['scalar_inputs'] == {'A': 7}
        assert result['artifact_inputs']['A']['value'] == 7
    finally:
        stop_owned_processes(tmp_path, drivers)
