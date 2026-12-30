"""Generic Slurm query contracts; no Riker policy or live queue required."""

import pytest

from nexus.developer import NexusError
from nexus.machines import Job, Machine, Supercomputer
from nexus.nexus_base import nexus_config


@pytest.fixture
def tracked_generic_job(monkeypatch, request):
    querier = getattr(request, 'param', 'squeue')
    monkeypatch.setattr(nexus_config, 'dynamic', False)
    monkeypatch.setattr(Job, 'job_count', Job.job_count)
    machine = Supercomputer(
                            nodes          = 2,
                            procs_per_node = 1,
                            cores_per_proc = 4,
                            ram_per_node   = 8,
                            queue_size     = 2,
                            app_launcher   = 'srun',
                            sub_launcher   = 'sbatch',
                            queue_querier  = querier,
                            job_remover    = 'scancel',
                            name           = 'generic_slurm_query_test'
                            )
    request = Job(machine=machine.name, cores=1)
    request.set_id()
    request.system_id = 101
    request.submitted = True
    request.status    = request.states.running
    request.reenter_queue()
    try:
        yield machine, request
    finally:
        Machine.machines.pop(machine.name)


def test_successful_query_retains_running_job(tracked_generic_job, monkeypatch):
    machine, request = tracked_generic_job
    response = '101 generic job testuser R 0:01 1 generic001\n'
    monkeypatch.setattr('nexus.machines.execute', lambda command: (response, '', 0))
    machine.query_queue()
    assert not request.finished
    assert request.internal_id in machine.running
    assert request.system_id in machine.processes


def test_successful_empty_query_can_report_departed_job(tracked_generic_job, monkeypatch):
    machine, request = tracked_generic_job
    monkeypatch.setattr('nexus.machines.execute', lambda command: ('', '', 0))
    machine.query_queue()
    assert request.finished
    assert request.internal_id in machine.finished


@pytest.mark.parametrize('returncode', [1, 127])
def test_failed_query_does_not_finish_running_jobs(tracked_generic_job, monkeypatch, returncode):
    machine, request = tracked_generic_job
    monkeypatch.setattr('nexus.machines.execute',
                        lambda command: ('', 'scheduler temporarily unavailable', returncode))
    try:
        machine.query_queue()
    except (NexusError, RuntimeError, OSError):
        # Either a diagnostic exception or a retry strategy is acceptable;
        # loss of the running-job record on an invalid observation is not.
        pass
    assert not request.finished
    assert request.internal_id in machine.running
    assert request.system_id in machine.processes
