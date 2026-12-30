"""Real command-backed generic Slurm workflow tests; no host Slurm access."""

import json
import os
from pathlib import Path
import shlex
import shutil
import sys

import pytest
from contextlib import redirect_stdout
from io import StringIO
from . import fake_slurm

from .workflow_support import wait_for

from nexus.machines import Supercomputer
from .test_workflow_dags import exercise_graph, workflow_context


class GenericSlurm(Supercomputer):
    batch_capable   = True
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
        arguments = [command]
        if payload is not None:
            arguments.append(json.dumps(payload))
        with redirect_stdout(StringIO()) as output:
            assert fake_slurm.main(arguments) == 0
        return json.loads(output.getvalue()) if command == 'inspect' else None
    try:
        yield control
    finally:
        control('shutdown')
        # Supervisors record completion only after their owned child exits.
        wait_for(lambda: all('worker_pid' not in record or 'returncode' in record
                             for record in control('inspect')['jobs'].values()), timeout=30)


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
