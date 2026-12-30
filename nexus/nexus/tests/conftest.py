"""Shared workflow fixtures that restore global state and stop owned processes."""

import json
import os
import shlex
import shutil
import subprocess
import sys
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

import pytest

from ..machines import FluxMachine, Job, Machine, Supercomputer, Workstation
from ..nexus_base import nexus_config
from ..project_manager import ProjectManager
from ..simulation import Simulation

# Show missing and incorrect dependency values in shared DAG checks.
pytest.register_assert_rewrite(f'{__package__}.workflow_support')


@pytest.fixture
def workflow_context(tmp_path, monkeypatch):
    # Polling behavior is independent of forced whole-interpreter collection.
    monkeypatch.setattr('gc.collect', lambda: 0)
    # Logging handlers own locks/streams and must be restored by identity.
    config = {name: (nexus_config.main_log_handler if name == 'main_log_handler'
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
    nexus_config.local_directory  = str(tmp_path)
    nexus_config.remote_directory = str(tmp_path)
    nexus_config.sleep            = 0.005
    nexus_config.quiet            = True
    context = SimpleNamespace(root=tmp_path, machine=machine, event_log=tmp_path/'events.jsonl')
    try:
        yield context
    finally:
        for process in list(machine.processes.values()):
            child = process.popen if 'popen' in process else None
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
        Job.job_count        = old_job_count
#end def workflow_context


@pytest.fixture
def emulated_queue(tmp_path, monkeypatch):
    from . import fake_slurm
    from .workflow_support import wait_for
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
                             for record in control('inspect')['jobs'].values()),
                 'emulated queue workers to exit during cleanup', timeout=30)
#end def emulated_queue


@pytest.fixture
def batch_context(workflow_context, emulated_queue, monkeypatch):
    from .workflow_support import generic_machine
    machine = generic_machine()
    workflow_context.machine = machine
    monkeypatch.setattr(ProjectManager, 'machine', machine)
    try:
        yield workflow_context
    finally:
        Machine.machines.pop(machine.name)
#end def batch_context


@pytest.fixture
def queue_job(monkeypatch, request):
    """Register one running job on an isolated scheduler for each query test."""
    monkeypatch.setattr(nexus_config, 'dynamic', False)
    monkeypatch.setattr(Job, 'job_count', Job.job_count)

    def create(backend):
        arguments = dict(
                         nodes          = 2,
                         procs_per_node = 1,
                         cores_per_proc = 4,
                         ram_per_node   = 8,
                         queue_size     = 2,
                         name           = 'workflow_observation_'+backend
                         )
        if backend == 'flux':
            machine = FluxMachine(**arguments)
        else:
            machine = Supercomputer(
                                    app_launcher  = 'srun',
                                    sub_launcher  = 'sbatch',
                                    queue_querier = backend,
                                    job_remover   = 'scancel',
                                    **arguments
                                    )
        request.addfinalizer(lambda: Machine.machines.pop(machine.name))
        job = Job(machine=machine.name, cores=1)
        job.set_id()
        job.system_id = 101
        job.submitted = True
        job.status    = job.states.running
        job.reenter_queue()
        return machine, job

    return create
#end def queue_job
