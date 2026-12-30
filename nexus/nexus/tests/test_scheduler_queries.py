"""Queue queries, scheduler diagnostics and transitions across adapters.

Slurm state names follow https://slurm.schedmd.com/squeue.html and
https://slurm.schedmd.com/job_state_codes.html.
"""

import json
from pathlib import Path

import pytest

from ..developer import NexusError
from ..project_manager import ProjectManager
from . import NexusTestOrder
from .workflow_support import WorkflowInput, WorkflowSimulation

pytestmark = pytest.mark.order(NexusTestOrder.MACHINES)


def test_running_job(queue_job, monkeypatch):
    machine, request = queue_job('squeue')
    response = '101 generic job testuser R 0:01 1 generic001\n'
    monkeypatch.setattr('nexus.machines.execute', lambda command: (response, '', 0))
    machine.query_queue()
    assert not request.finished
    assert request.internal_id in machine.running
    assert request.system_id in machine.processes
#end def test_running_job


def test_empty_queue(queue_job, monkeypatch):
    machine, request = queue_job('squeue')
    monkeypatch.setattr('nexus.machines.execute', lambda command: ('', '', 0))
    machine.query_queue()
    assert request.finished
    assert request.internal_id in machine.finished
#end def test_empty_queue


@pytest.mark.parametrize('returncode', [1, 127])
def test_query_failure(queue_job, monkeypatch, returncode):
    machine, request = queue_job('squeue')
    monkeypatch.setattr('nexus.machines.execute',
                        lambda command: ('', 'scheduler temporarily unavailable', returncode))
    try:
        machine.query_queue()
    except (NexusError, RuntimeError, OSError):
        # Either a diagnostic exception or a retry strategy is acceptable;
        # loss of the running-job record on an invalid observation is not.
        pass
    assert not request.finished, \
        'A failed queue query must not release consumers of a still-running job'
    assert request.internal_id in machine.running
    assert request.system_id in machine.processes
#end def test_query_failure


def test_poll_retry(queue_job, monkeypatch):
    """Keep the queue slot occupied through an outage until a good poll arrives."""
    manager = ProjectManager()
    machine, job = queue_job('squeue')
    manager.machine = machine
    replies = iter([('', 'busy', 1), ('101 generic task user R 0:01 1 node1\n', '', 0)])
    def query(command):
        assert not job.finished and 101 in machine.processes
        return next(replies)
    monkeypatch.setattr('time.sleep', lambda seconds: None)
    monkeypatch.setattr('nexus.machines.execute', query)
    manager.query_queue()
    assert machine.system_queue[101] == 'running'
    monkeypatch.setattr('nexus.machines.execute', lambda command: ('', 'offline', 1))
    with pytest.raises(RuntimeError, match='offline'):
        manager.query_queue()
    assert not job.finished and 101 in machine.processes, \
        'An extended outage must not be interpreted as job completion'
#end def test_poll_retry


@pytest.mark.parametrize('state,meaning', [
    ('PD', 'waiting'), ('R', 'running'), ('CG', 'exiting'), ('RQ', 'requeued'),
])
def test_active_states(queue_job, state, meaning):
    """A scheduler transition must not release a job that still has work to do."""
    machine, request = queue_job('squeue')
    machine.query_queue(out=f'101 generic task testuser {state} 0:01 1 generic001\n')
    assert machine.system_queue[101] == meaning
    assert not request.finished, \
        f'A job in state {state} still needs monitoring, even when it is not executing'
    assert request.system_id in machine.processes
#end def test_active_states


@pytest.mark.parametrize('invalid', [
    '101 generic task\n',
    '101 generic task testuser UNKNOWN 0:01 1 generic001\n',
])
def test_invalid_query(queue_job, invalid):
    machine, request = queue_job('squeue')
    machine.query_queue(out='101 generic task testuser R 0:01 1 generic001\n')
    previous = dict(machine.system_queue)
    with pytest.raises((ValueError, RuntimeError)):
        machine.query_queue(out=invalid)
    assert dict(machine.system_queue) == previous, \
        'Invalid queue data must leave the last trustworthy observation intact'
    assert not request.finished and request.system_id in machine.processes
#end def test_invalid_query


@pytest.mark.parametrize('state', ['F', 'CA', 'TO', 'NF', 'OOM'])
@pytest.mark.parametrize('valid_result', [True, False])
def test_terminal_state(queue_job, workflow_context, state, valid_result):
    """A scheduler's final state can disappear on the next poll. Application output
    must decide success.
    """
    machine, request = queue_job('squeue')
    context = workflow_context
    sim = WorkflowSimulation(
                             identifier = 'observed',
                             path       = 'observed',
                             job        = request,
                             input      = WorkflowInput('observed', 5, context.event_log)
                             )
    # Bind the independently tracked fixture request to the simulation;
    # this test exercises observations/status/analysis and submits no job.
    sim.job = request
    sim.create_directories()
    (Path(sim.locdir)/sim.outfile).touch()
    (Path(sim.locdir)/sim.errfile).touch()
    if valid_result:
        sim.result_path().write_text(json.dumps({'value': 5}))
    machine.query_queue(out=f'101 generic task testuser {state} 0:01 1 generic001\n')
    assert machine.system_queue[101] == machine.job_states[state]
    assert request.system_id == 101
    # Temporary presence need not retire a record immediately. A later
    # valid departure must permit the subclass to determine the outcome.
    machine.query_queue(out='')
    assert request.finished and request.system_id not in machine.processes, \
        'Once the job leaves the queue, stop tracking it so output checks can proceed'
    sim.check_status()
    assert sim.finished, \
        'The simulation must finish checking the output after queue departure'
    assert sim.failed == (not valid_result), \
        f'Output validity must decide success even when the scheduler reported {state}'
    sim.analyze()
    analyzer = sim.load_analyzer_image()
    if valid_result:
        assert analyzer.result['value'] == 5
    else:
        assert analyzer.result is None
    assert not context.event_log.exists()
#end def test_terminal_state


@pytest.mark.parametrize('backend', [
    'qstat', 'qstata', 'llq', 'bjobs', 'sacct', 'flux',
])
@pytest.mark.parametrize('returncode', [1, 127, 255])
def test_adapter_failure(queue_job, backend, monkeypatch, returncode):
    machine, job = queue_job(backend)
    machine.system_queue[101] = 'running'
    previous = dict(machine.system_queue)
    monkeypatch.setattr('nexus.machines.execute',
                        lambda *args, **kwargs: ('', 'connection to scheduler unavailable', returncode))
    try:
        machine.query_queue()
    except (RuntimeError, OSError):
        pass
    assert dict(machine.system_queue) == previous, backend
    assert not job.finished, \
        f'A failed {backend} query must not make running jobs look finished'
    assert job.internal_id in machine.running and job.system_id in machine.processes
#end def test_adapter_failure


@pytest.mark.parametrize('backend', ['qstat', 'qstata', 'llq', 'bjobs', 'sacct', 'flux'])
def test_empty_response(queue_job, backend, monkeypatch):
    machine, job = queue_job(backend)
    machine.system_queue[101] = 'running'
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
#end def test_empty_response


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


@pytest.mark.parametrize('backend', list(QUEUE_ROWS))
def test_running_rows(queue_job, backend):
    machine, job = queue_job(backend)
    machine.system_queue[101] = 'running'
    machine.query_queue(out=QUEUE_HEADERS[backend] + QUEUE_ROWS[backend])
    assert machine.system_queue[job.system_id] == 'running'
    assert not job.finished and job.system_id in machine.processes
#end def test_running_rows


@pytest.mark.parametrize('backend', list(QUEUE_ROWS))
@pytest.mark.parametrize('invalid', ['truncated', 'diagnostic', 'partial'])
def test_invalid_response(queue_job, backend, invalid):
    """A bad snapshot must preserve running jobs until a valid query succeeds."""
    machine, job = queue_job(backend)
    machine.system_queue[101] = 'running'
    machine.system_queue[999] = 'queued'
    previous = dict(machine.system_queue)
    output = {'truncated': QUEUE_ROWS[backend].split()[0] + ' broken row\n',
              'diagnostic': 'scheduler response unavailable\n',
              'partial': QUEUE_ROWS[backend] + '202 malformed\n'}[invalid]
    with pytest.raises((ValueError, RuntimeError)):
        machine.query_queue(out=output)
    assert dict(machine.system_queue) == previous, \
        f'Reject the entire {backend} response so a missing row cannot retire a job'
    assert not job.finished and job.system_id in machine.processes
    machine.query_queue(out=QUEUE_ROWS[backend])
    assert dict(machine.system_queue) == {job.system_id: 'running'}, \
        f'Tracking must recover on the next valid {backend} query'
    assert not job.finished
#end def test_invalid_response


@pytest.mark.parametrize('backend', list(QUEUE_ROWS))
def test_header_only(queue_job, backend, monkeypatch):
    machine, job = queue_job(backend)
    machine.system_queue[101] = 'running'
    if backend == 'sacct':
        # Header-only accounting, unlike a live queue, cannot prove departure.
        machine.queue_fallback_command = 'site-live-queue'
        monkeypatch.setattr('nexus.machines.execute', lambda command: ('', '', 0))
    machine.query_queue(out=QUEUE_HEADERS[backend])
    assert job.finished and job.system_id not in machine.processes
#end def test_header_only


@pytest.mark.parametrize('returncode', [0, 255])
@pytest.mark.parametrize('stream', ['stdout', 'stderr'])
def test_lsf_empty_queue(queue_job, monkeypatch, returncode, stream):
    backend = 'bjobs'
    machine, job = queue_job(backend)
    machine.system_queue[101] = 'running'
    output, error = ('No unfinished job found.\n', '') if stream == 'stdout' else ('', 'No unfinished job found.\n')
    monkeypatch.setattr('nexus.machines.execute', lambda command: (output, error, returncode))
    machine.query_queue()
    assert job.finished and job.system_id not in machine.processes
#end def test_lsf_empty_queue


def test_loadleveler_command(queue_job, monkeypatch):
    backend = 'llq'
    machine, job = queue_job(backend)
    machine.system_queue[101] = 'running'
    commands = []
    def response(command):
        commands.append(command)
        return QUEUE_ROWS['llq'], '', 0
    monkeypatch.setattr('nexus.machines.execute', response)
    machine.query_queue()
    assert commands == ['llq']
    assert not job.finished
#end def test_loadleveler_command


def test_lsf_diagnostics(queue_job, monkeypatch):
    """Accept harmless formatting differences only when the whole response is valid."""
    backend = 'bjobs'
    from .. import submission_recovery as recovery
    machine, job = queue_job(backend)
    machine.system_queue[101] = 'running'
    _, parse = machine.submission_query()
    variants = ('No unfinished job found.\n', '  NO  UNFINISHED\tJOBS FOUND \n')
    for text in variants:
        for returncode in (0, 255):
            for output, error in ((text, ''), ('', text), (QUEUE_HEADERS[backend], text)):
                # Observe without retiring the fixture's running job between variants.
                monkeypatch.setattr('nexus.machines.execute',
                                    lambda command, response=(output, error, returncode): response)
                assert machine._run_queue_query('bjobs') == ''
                assert parse(text) == ()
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
    assert result.status is recovery.LookupStatus.UNAVAILABLE, \
        'Inconsistent LSF queries cannot rule out an existing submission'
    assert machine.system_queue[job.system_id] == 'running'
#end def test_lsf_diagnostics


@pytest.mark.parametrize('backend', ['qstat', 'qstata', 'llq', 'squeue', 'sacct', 'flux'])
def test_zero_exit_diagnostic(queue_job, backend, monkeypatch):
    """A site wrapper can report a connection failure on stderr while returning a
    successful exit code.
    """
    machine, job = queue_job(backend)
    machine.system_queue[101] = 'running'
    monkeypatch.setattr('nexus.machines.execute',
                        lambda *args, **kwargs: ('{"jobs":[]}' if backend == 'flux' else '',
                                                'scheduler connection unavailable', 0))
    with pytest.raises((RuntimeError, ValueError)):
        machine.query_queue()
    assert machine.system_queue[job.system_id] == 'running', \
        'A zero exit code with a scheduler error cannot establish job departure'
    assert job.system_id in machine.processes and not job.finished
#end def test_zero_exit_diagnostic


def test_loadleveler_summary(queue_job):
    """A summary must not hide omitted job rows or scheduler errors."""
    backend = 'llq'
    machine, job = queue_job(backend)
    machine.system_queue[101] = 'running'
    _, parse = machine.submission_query()
    for output in ('2 job step(s) in queue, 1 waiting, 0 pending, 1 running',
                   '0 job step(s) in queue\nscheduler connection unavailable'):
        with pytest.raises((RuntimeError, ValueError)):
            machine.query_queue(out=output)
        assert machine.system_queue[job.system_id] == 'running'
        assert not job.finished and job.system_id in machine.processes
    with pytest.raises(ValueError):
        parse('0 job step(s) in queue\nscheduler connection unavailable')
    assert parse(' 0 JOB STEPS IN QUEUE, 0 waiting, 0 running.\n') == ()
#end def test_loadleveler_summary


def test_site_warnings(queue_job, monkeypatch):
    backend = 'squeue'
    machine, job = queue_job(backend)
    machine.system_queue[101] = 'running'
    original = machine.process_queue_response
    def site_response(output, error, returncode):
        if returncode == 0 and error.strip() == 'site: compatibility mode':
            error = ''
        return original(output, error, returncode)
    monkeypatch.setattr(machine, 'process_queue_response', site_response)
    monkeypatch.setattr('nexus.machines.execute', lambda command:
                        (QUEUE_ROWS[backend], 'site: compatibility mode', 0))
    machine.query_queue()
    assert machine.system_queue[job.system_id] == 'running'
    assert not job.finished and job.system_id in machine.processes
#end def test_site_warnings
