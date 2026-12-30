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
    job = Job(machine=machine.name, cores=1)
    job.set_id()
    job.system_id = 101
    job.submitted = True
    job.status    = job.states.running
    job.reenter_queue()
    machine.system_queue[101] = 'running'
    try:
        yield backend, machine, job
    finally:
        Machine.machines.pop(machine.name)


@pytest.mark.parametrize('observed_job', [
    'qstat', 'qstata', 'llq', 'bjobs', 'sacct', 'flux',
], indirect=True)
@pytest.mark.parametrize('returncode', [1, 127, 255])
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
    # Accounting absence alone is incomplete; confirm departure in a configured
    # live view. Other adapters already provide that view as their primary query.
    if backend == 'sacct':
        machine.queue_fallback_command = 'site-live-queue'
    output = '{"jobs":[]}' if backend == 'flux' else ''
    monkeypatch.setattr('nexus.machines.execute', lambda *args, **kwargs: (output, '', 0))
    machine.query_queue()
    assert job.finished
    assert job.system_id not in machine.processes
    assert job.internal_id in machine.finished


QUEUE_ROWS = {
    'qstat': '101.server user generic task 1 1 1 1mb 00:01 R 00:00\n',
    'qstata': '101 user 00:01 1 running node1\n',
    'squeue': '101 generic task user R 0:01 1 node1\n',
    'sacct': '101 task generic user 1 RUNNING 0:0\n',
    'llq': 'submit.101.0 user 12/22 09:00 R 50 generic node1\n',
    'bjobs': '101 user RUN generic login node1 task Dec 22 09:00\n',
}
QUEUE_HEADERS = {
    'qstat': "server:\n  Req'd Req'd Elap\nJob ID Username Queue Jobname SessID NDS TSK Memory Time S Time\n-------------------\n",
    'qstata': 'JobID User WallTime Nodes State Location\n========================\n',
    'squeue': 'JOBID PARTITION NAME USER ST TIME NODES NODELIST(REASON)\n',
    'sacct': 'JobID JobName Partition User AllocCPUS State ExitCode\n-------------------\n',
    'llq': 'Id Owner Submitted ST PRI Class Running On\n-------------------\n',
    'bjobs': 'JOBID USER STAT QUEUE FROM_HOST EXEC_HOST JOB_NAME SUBMIT_TIME\n',
}


@pytest.mark.parametrize('observed_job', list(QUEUE_ROWS), indirect=True)
def test_valid_scheduler_rows_preserve_running_job(observed_job):
    backend, machine, job = observed_job
    machine.query_queue(out=QUEUE_HEADERS[backend] + QUEUE_ROWS[backend])
    assert machine.system_queue[job.system_id] == 'running'
    assert not job.finished and job.system_id in machine.processes


@pytest.mark.parametrize('observed_job', list(QUEUE_ROWS), indirect=True)
@pytest.mark.parametrize('invalid', ['truncated', 'diagnostic', 'partial'])
def test_invalid_response_preserves_observation_and_can_recover(observed_job, invalid):
    backend, machine, job = observed_job
    machine.system_queue[999] = 'queued'
    previous = dict(machine.system_queue)
    output = {'truncated': QUEUE_ROWS[backend].split()[0] + ' broken row\n',
              'diagnostic': 'scheduler response unavailable\n',
              'partial': QUEUE_ROWS[backend] + '202 malformed\n'}[invalid]
    with pytest.raises((ValueError, RuntimeError)):
        machine.query_queue(out=output)
    assert dict(machine.system_queue) == previous
    assert not job.finished and job.system_id in machine.processes
    machine.query_queue(out=QUEUE_ROWS[backend])
    assert dict(machine.system_queue) == {job.system_id: 'running'}
    assert not job.finished


@pytest.mark.parametrize('observed_job', list(QUEUE_ROWS), indirect=True)
def test_valid_header_only_response_allows_departure(observed_job, monkeypatch):
    backend, machine, job = observed_job
    if backend == 'sacct':
        # Header-only accounting, unlike a live queue, cannot prove departure.
        machine.queue_fallback_command = 'site-live-queue'
        monkeypatch.setattr('nexus.machines.execute', lambda command: ('', '', 0))
    machine.query_queue(out=QUEUE_HEADERS[backend])
    assert job.finished and job.system_id not in machine.processes


@pytest.mark.parametrize('observed_job', ['bjobs'], indirect=True)
@pytest.mark.parametrize('returncode', [0, 255])
@pytest.mark.parametrize('stream', ['stdout', 'stderr'])
def test_lsf_documented_empty_response_allows_departure(observed_job, monkeypatch, returncode, stream):
    backend, machine, job = observed_job
    output, error = ('No unfinished job found.\n', '') if stream == 'stdout' else ('', 'No unfinished job found.\n')
    monkeypatch.setattr('nexus.machines.execute', lambda command: (output, error, returncode))
    machine.query_queue()
    assert job.finished and job.system_id not in machine.processes


@pytest.mark.parametrize('observed_job', ['llq'], indirect=True)
def test_loadleveler_queries_its_own_command(observed_job, monkeypatch):
    backend, machine, job = observed_job
    commands = []
    def response(command):
        commands.append(command)
        return QUEUE_ROWS['llq'], '', 0
    monkeypatch.setattr('nexus.machines.execute', response)
    machine.query_queue()
    assert commands == ['llq']
    assert not job.finished


@pytest.mark.parametrize('observed_job', ['bjobs'], indirect=True)
def test_lsf_empty_responses_tolerate_presentation_and_require_complete_success(observed_job, monkeypatch):
    from nexus import submission_recovery as recovery
    backend, machine, job = observed_job
    variants = ('No unfinished job found.\n', '  NO  UNFINISHED\tJOBS FOUND \n')
    for text in variants:
        for returncode in (0, 255):
            for output, error in ((text, ''), ('', text), (QUEUE_HEADERS[backend], text)):
                # Observe without retiring the fixture's running job between variants.
                monkeypatch.setattr('nexus.machines.execute',
                                    lambda command, response=(output, error, returncode): response)
                assert machine._run_queue_query('bjobs') == ''
                assert recovery.parse_lsf_identity(text) == ()
    for response in (('', 'Job <101> is not found', 255),
                     ('No unfinished job found', 'scheduler unavailable', 0),
                     ('', 'scheduler unavailable', 0)):
        monkeypatch.setattr('nexus.machines.execute', lambda command, response=response: response)
        with pytest.raises((RuntimeError, ValueError)):
            machine.query_queue()
        assert machine.system_queue[job.system_id] == 'running'
        assert job.system_id in machine.processes and not job.finished
    # Detail absence must not contradict an ordinary queue snapshot still containing jobs.
    result = recovery.lookup_submissions(machine, lambda command: ('', variants[0], 255))
    assert result.status is recovery.LookupStatus.UNAVAILABLE
    assert machine.system_queue[job.system_id] == 'running'


@pytest.mark.parametrize('observed_job', ['qstat', 'qstata', 'llq', 'squeue', 'sacct', 'flux'], indirect=True)
def test_status_zero_diagnostics_do_not_retire_owned_jobs(observed_job, monkeypatch):
    # A site wrapper can report a connection failure on stderr while
    # returning a successful exit code.
    backend, machine, job = observed_job
    monkeypatch.setattr('nexus.machines.execute',
                        lambda *args, **kwargs: ('{"jobs":[]}' if backend=='flux' else '',
                                                'scheduler connection unavailable', 0))
    with pytest.raises((RuntimeError, ValueError)):
        machine.query_queue()
    assert machine.system_queue[job.system_id] == 'running'
    assert job.system_id in machine.processes and not job.finished


@pytest.mark.parametrize('observed_job', ['llq'], indirect=True)
def test_loadleveler_summary_cannot_hide_missing_rows_or_diagnostics(observed_job):
    from nexus import submission_recovery as recovery
    backend, machine, job = observed_job
    for output in ('2 job step(s) in queue, 1 waiting, 0 pending, 1 running',
                   '0 job step(s) in queue\nscheduler connection unavailable'):
        with pytest.raises((RuntimeError, ValueError)):
            machine.query_queue(out=output)
        assert machine.system_queue[job.system_id] == 'running'
        assert not job.finished and job.system_id in machine.processes
    with pytest.raises(ValueError):
        recovery.parse_loadleveler_identity('0 job step(s) in queue\nscheduler connection unavailable')
    assert recovery.parse_loadleveler_identity(' 0 JOB STEPS IN QUEUE, 0 waiting, 0 running.\n') == ()


@pytest.mark.parametrize('observed_job', ['squeue'], indirect=True)
def test_site_can_adapt_documented_warnings_with_one_response_hook(observed_job, monkeypatch):
    backend, machine, job = observed_job
    original = machine.process_queue_response
    def site_response(output, error, returncode):
        if returncode==0 and error.strip()=='site: compatibility mode':
            error = ''
        return original(output, error, returncode)
    monkeypatch.setattr(machine, 'process_queue_response', site_response)
    monkeypatch.setattr('nexus.machines.execute', lambda command:
                        (QUEUE_ROWS[backend], 'site: compatibility mode', 0))
    machine.query_queue()
    assert machine.system_queue[job.system_id]=='running'
    assert not job.finished and job.system_id in machine.processes
