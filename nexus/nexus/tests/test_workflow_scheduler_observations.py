"""Command-failure observations across current non-Slurm/Flux query adapters.

No scheduler executable is invoked. A previously valid tracked job and queue
observation are independent preconditions; failures must not erase them.
"""
import pytest

from nexus.machines import FluxMachine, Job, Machine, Supercomputer
from nexus.nexus_base import nexus_config


@pytest.fixture
def observed_job(request, monkeypatch):
    backend = request.param
    monkeypatch.setattr(nexus_config, 'dynamic', False)
    monkeypatch.setattr(Job, 'job_count', Job.job_count)
    arguments = dict(nodes=2, procs_per_node=1, cores_per_proc=4,
                     ram_per_node=8, queue_size=2, name='workflow_observation_'+backend)
    if backend == 'flux':
        machine = FluxMachine(**arguments)
    else:
        machine = Supercomputer(app_launcher='srun', sub_launcher='sbatch',
                                queue_querier=backend, job_remover='scancel', **arguments)
    job = Job(machine=machine.name, cores=1)
    job.set_id()
    job.system_id = 101
    job.submitted = True
    job.status = job.states.running
    job.reenter_queue()
    machine.system_queue[101] = 'running'
    try:
        yield backend, machine, job
    finally:
        Machine.machines.pop(machine.name)


@pytest.mark.parametrize('observed_job', [
    *[pytest.param(backend, marks=pytest.mark.xfail(strict=True, raises=AssertionError,
        reason='WF-BUG-003: failed queue observations erase active jobs in classic scheduler adapters'))
      for backend in ('qstat', 'qstata', 'llq', 'bjobs', 'sacct')],
    'flux',
], indirect=True)
@pytest.mark.parametrize('returncode', [1, 127])
def test_query_failure_preserves_active_job_across_adapters(observed_job, monkeypatch, returncode):
    backend, machine, job = observed_job
    previous = dict(machine.system_queue)
    monkeypatch.setattr('nexus.machines.execute',
                        lambda *args, **kwargs: ('', 'connection to scheduler unavailable', returncode))
    try:
        machine.query_queue()
    except (RuntimeError, OSError):
        pass
    assert dict(machine.system_queue) == previous, backend
    assert not job.finished
    assert job.internal_id in machine.running and job.system_id in machine.processes


@pytest.mark.parametrize('observed_job', ['qstat', 'qstata', 'llq', 'bjobs', 'sacct', 'flux'], indirect=True)
def test_successful_empty_observation_allows_departure_across_adapters(observed_job, monkeypatch):
    backend, machine, job = observed_job
    output = '{"jobs":[]}' if backend == 'flux' else ''
    monkeypatch.setattr('nexus.machines.execute', lambda *args, **kwargs: (output, '', 0))
    machine.query_queue()
    assert job.finished
    assert job.system_id not in machine.processes
    assert job.internal_id in machine.finished
