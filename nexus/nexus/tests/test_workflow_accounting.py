"""Allocation liveness and restricted site queue commands (WF-BUG-020).

Fixtures model Slurm's distinct allocation/step records, including its documented
running-parent/completed-step example: https://slurm.schedmd.com/sacct.html.
No real scheduler or scientific executable is called."""

import getpass
import json
from pathlib import Path

import pytest

from .. import submission_recovery as recovery
from ..machines import Job
from ..project_manager import ProjectManager
from . import NexusTestOrder
from .workflow_support import WorkflowInput, WorkflowSimulation, make_sim

pytestmark = pytest.mark.order(NexusTestOrder.MACHINES)


@pytest.fixture
def accounting_job(queue_job):
    return queue_job('sacct')
#end def accounting_job


def accounting_row(identifier, state, style='explicit'):
    if style == 'explicit':
        return f'{identifier}|{state}\n'
    account = 'testaccount ' if style == 'legacy7' else ''
    return f'{identifier} workflow generic {account}1 {state} 0:0\n'
#end def accounting_row


@pytest.mark.parametrize('style,suffix,parent_first', [
    ('explicit', '0', True), ('explicit', '0', False),
    ('legacy6', '0', True), ('legacy6', '0', False),
    ('legacy7', 'batch', True), ('legacy7', 'extern', False),
    ('explicit', 'interactive', True),
])
def test_completed_step(accounting_job, style, suffix, parent_first):
    """One Slurm allocation can contain several steps that end at different times."""
    machine, request = accounting_job
    parent = accounting_row('101', 'RUNNING', style)
    step = accounting_row('101.' + suffix, 'COMPLETED', style)
    machine.query_queue(out=parent + step if parent_first else step + parent)
    assert not request.finished, \
        'A finished step must not release consumers while allocation 101 is still running'
    assert machine.processes[101].job is request
    assert machine.system_queue[101] == 'running'
    assert type(request.system_id) is int
#end def test_completed_step


@pytest.mark.parametrize('state', ['PENDING', 'RUNNING', 'COMPLETING', 'CONFIGURING',
    'SUSPENDED', 'RESIZING', 'REQUEUED', 'REQUEUE_HOLD', 'SPECIAL_EXIT'])
def test_allocation_priority(accounting_job, state):
    """Individual steps can fail or finish while their allocation is still active."""
    machine, request = accounting_job
    machine.query_queue(out=(accounting_row('101.0', 'FAILED') +
        accounting_row('101', state) + accounting_row('101.1', 'COMPLETED') +
        accounting_row('101.batch', 'COMPLETED')))
    assert not request.finished, \
        f'Step outcomes cannot end an allocation in state {state} or free its queue slot'
    assert request.internal_id in machine.running
    assert 101 in machine.processes
#end def test_allocation_priority


@pytest.mark.parametrize('state', ['COMPLETED', 'FAILED', 'CANCELLED', 'NODE_FAIL',
    'TIMEOUT', 'OUT_OF_MEMORY', 'BOOT_FAIL', 'DEADLINE', 'PREEMPTED'])
def test_terminal_allocation(accounting_job, state):
    machine, request = accounting_job
    machine.query_queue(out=accounting_row('101', state) + accounting_row('101.0', 'RUNNING'))
    assert request.finished, \
        'Stop tracking a finished allocation even if a step still appears active'
    assert 101 not in machine.processes, 'The retired allocation must release its slot'
    assert request.internal_id not in machine.running
    assert request.internal_id in machine.finished
    # Persistent accounting history must not look like an active replacement.
    result = recovery.lookup_submissions(machine, lambda command: ('', '', 0))
    assert result.status is recovery.LookupStatus.COMPLETE and result.jobs == (), \
        'Finished jobs in accounting history must not be adopted as active retries'
#end def test_terminal_allocation


@pytest.mark.parametrize('valid_result', [True, False])
def test_failed_allocation(accounting_job, workflow_context, valid_result):
    """The simulation must check its output even when accounting reports failure."""
    machine, request = accounting_job
    context = workflow_context
    sim = WorkflowSimulation(
                             identifier = 'observed',
                             path       = 'observed',
                             job        = request,
                             input      = WorkflowInput('observed', 5, context.event_log)
                             )
    sim.job = request
    sim.create_directories()
    (Path(sim.locdir)/sim.outfile).touch()
    (Path(sim.locdir)/sim.errfile).touch()
    if valid_result:
        sim.result_path().write_text(json.dumps({'value': 5}))
    machine.query_queue(out=accounting_row('101', 'FAILED'))
    sim.check_status()
    assert sim.finished, 'The simulation must inspect output after a failed allocation'
    assert sim.failed == (not valid_result), \
        'A scheduler failure alone cannot determine whether the result is usable'
    sim.analyze()
    assert sim.load_analyzer_image().result == ({'value': 5} if valid_result else None)
    assert not context.event_log.exists()
#end def test_failed_allocation


@pytest.mark.parametrize('output', ['', '101.batch|COMPLETED\n', '101.0|FAILED\n'])
def test_missing_allocation(accounting_job, output):
    """An incomplete accounting snapshot does not establish job departure."""
    machine, request = accounting_job
    machine.query_queue(out=accounting_row('101', 'RUNNING'))
    for _ in range(3):
        machine.query_queue(out=output)
        assert not request.finished and 101 in machine.processes, \
            'Missing accounting data does not prove departure. Keep monitoring job 101'
    machine.query_queue(out=accounting_row('101', 'COMPLETED'))
    assert request.finished
#end def test_missing_allocation


def test_unowned_step(accounting_job):
    machine, request = accounting_job
    machine.query_queue(out='101|RUNNING\n202.batch|COMPLETED\n')
    commands = []
    def query(command):
        commands.append(command)
        user = getpass.getuser()
        return f'202|uncheckpointed|/scratch/accepted|{user}\n', '', 0
    lookup = recovery.lookup_submissions(machine, query)
    assert lookup.status is recovery.LookupStatus.COMPLETE
    assert [job.system_id for job in lookup.jobs] == [202]
    assert len(commands) > 0 and not request.finished
#end def test_unowned_step


@pytest.mark.parametrize('output', ['101|BOGUS\n', '101|RUNNIN+\n', '101|\n',
    '101 RUNNING\n', 'not101|RUNNING\n', '0|RUNNING\n', '101|RUNNING|extra\n'])
def test_invalid_snapshot(accounting_job, output):
    """One malformed row invalidates the snapshot, including its valid prefix."""
    machine, request = accounting_job
    machine.query_queue(out='101|RUNNING\n202|PENDING\n')
    previous = dict(machine.system_queue)
    with pytest.raises((ValueError, RuntimeError)):
        machine.query_queue(out=output)
    assert dict(machine.system_queue) == previous, \
        'A bad row must not replace the last valid snapshot with partial job data'
    assert not request.finished and 101 in machine.processes
#end def test_invalid_snapshot


@pytest.mark.parametrize('reverse', [False, True])
def test_conflicting_allocations(accounting_job, reverse):
    """Conflicting allocation records cannot be resolved by row order."""
    machine, request = accounting_job
    machine.query_queue(out='101|RUNNING\n')
    rows = ['101|RUNNING\n', '101|COMPLETED\n']
    if reverse:
        rows.reverse()
    with pytest.raises((ValueError, RuntimeError)):
        machine.query_queue(out=''.join(rows))
    assert dict(machine.system_queue) == {101: 'running'}, \
        'Conflicting records must not make job completion depend on row order'
    assert not request.finished
#end def test_conflicting_allocations


def test_duplicate_allocations(accounting_job):
    machine, request = accounting_job
    machine.query_queue(out='101|RUNNING\n101|RUNNING\n')
    assert dict(machine.system_queue) == {101: 'running'}
    assert not request.finished
#end def test_duplicate_allocations


def test_job_discovery(accounting_job, monkeypatch):
    """A controller can lose the scheduler reply before saving the job ID."""
    machine, request = accounting_job
    commands = []
    def query(command):
        commands.append(command)
        return '101|RUNNING\n202|PENDING\n', '', 0
    monkeypatch.setattr('nexus.machines.execute', query)
    machine.query_queue()
    assert len(commands) == 1
    assert commands[0].startswith('sacct ')
    assert '--allocations' in commands[0] and '--parsable2' in commands[0]
    assert '--format=' in commands[0]
    assert '--jobs' not in commands[0], 'Saved-ID-only queries hide accepted unsaved submissions'
    assert machine.system_queue[202] == 'waiting'
    assert not request.finished
#end def test_job_discovery


def test_restricted_accounting(accounting_job, monkeypatch):
    machine, request = accounting_job
    machine.queue_query_command = 'site-accounting'
    def query(command):
        assert command == 'site-accounting', 'Wrapper does not accept native Slurm options'
        return accounting_row('101', 'RUNNING', 'legacy6'), '', 0
    monkeypatch.setattr('nexus.machines.execute', query)
    machine.query_queue()
    assert not request.finished and machine.system_queue[101] == 'running'
#end def test_restricted_accounting


def test_restricted_queue(accounting_job, monkeypatch):
    machine, request = accounting_job
    machine.queue_querier = 'squeue'
    machine.initialize_job_states()
    machine.queue_query_command = 'squeuea'
    commands = []
    def query(command):
        commands.append(command)
        assert command == 'squeuea', 'Restricted site exposes no other queue commands/options'
        return '101 generic task testuser R 0:01 1 generic001\n', '', 0
    monkeypatch.setattr('nexus.machines.execute', query)
    machine.query_queue()
    result = recovery.lookup_submissions(machine, query)
    assert result.status is recovery.LookupStatus.UNSUPPORTED
    machine.query_queue()
    assert commands == ['squeuea', 'squeuea'], \
        'Site wrappers must not require extra accounting or identity commands'
    assert not request.finished
#end def test_restricted_queue


def test_site_parser(accounting_job, monkeypatch):
    machine, request = accounting_job
    machine.queue_query_command = 'site-status'
    def parse(output):
        identifier, state = output.strip().split(':')
        assert state == 'executing'
        return {int(identifier): 'running'}
    monkeypatch.setattr(machine, 'parse_queue_output', parse)
    monkeypatch.setattr('nexus.machines.execute', lambda command: ('101:executing\n', '', 0))
    machine.query_queue()
    assert machine.processes[101].job is request and not request.finished
#end def test_site_parser


def test_site_identity(accounting_job, monkeypatch):
    machine, request = accounting_job
    machine.queue_query_command = 'site-status'
    machine.query_queue(out='101|RUNNING\n')
    user = getpass.getuser()
    monkeypatch.setattr(machine, 'submission_query', lambda: (
        'site-details', lambda output: (recovery.QueueJob(101, '101', 'observed', '/scratch/task', user),)))
    def query(command):
        assert command == 'site-details'
        return 'site-specific response', '', 0
    result = recovery.lookup_submissions(machine, query)
    assert result.status is recovery.LookupStatus.COMPLETE
    assert len(result.jobs) == 1 and result.jobs[0].system_id == 101
    assert not request.finished
#end def test_site_identity


@pytest.mark.parametrize('present', [True, False])
def test_live_fallback(accounting_job, monkeypatch, present):
    machine, request = accounting_job
    machine.queue_fallback_command = 'site-live-queue'
    commands = []
    def query(command):
        commands.append(command)
        assert command == 'site-live-queue'
        return ('101 generic task testuser R 0:01 1 generic001\n' if present else ''), '', 0
    monkeypatch.setattr('nexus.machines.execute', query)
    machine.query_queue(out='101.0|COMPLETED\n')
    assert commands == ['site-live-queue']
    assert request.finished == (not present), \
        'When accounting is incomplete, use the live queue to confirm departure'
    assert (101 in machine.processes) == present
#end def test_live_fallback


@pytest.mark.parametrize('error', ['exit', 'malformed'])
def test_invalid_fallback(accounting_job, monkeypatch, error):
    """Keep the old queue intact if the live fallback also fails."""
    machine, request = accounting_job
    machine.query_queue(out='101|RUNNING\n202|PENDING\n')
    previous = dict(machine.system_queue)
    machine.queue_fallback_command = 'site-live-queue'
    monkeypatch.setattr('nexus.machines.execute', lambda command:
        ('', 'unavailable', 127) if error == 'exit' else ('broken', '', 0))
    with pytest.raises((ValueError, RuntimeError)):
        machine.query_queue(out='202|COMPLETED\n')
    assert dict(machine.system_queue) == previous, \
        'A failed fallback must preserve the previous queue'
    assert not request.finished, 'Do not retire a job on inconclusive observations'
#end def test_invalid_fallback


@pytest.mark.parametrize('suffix', ['server', 'server.example.org', 'server-42.domain'])
def test_pbs_server_suffix(accounting_job, suffix):
    machine, request = accounting_job
    machine.queue_querier = 'qstat'
    machine.initialize_job_states()
    machine.query_queue(out=f'101.{suffix} testuser generic task -- 1 1 -- 00:01 R 00:00\n')
    assert not request.finished and machine.system_queue[101] == 'running'
    assert type(request.system_id) is int
#end def test_pbs_server_suffix


def test_step_dependency(accounting_job, workflow_context):
    """A completed step cannot release a consumer while the allocation is running."""
    machine, request = accounting_job
    context = workflow_context
    producer = WorkflowSimulation(
        identifier = 'producer',
        path       = 'producer',
        job        = request,
        input      = WorkflowInput('producer', 5, context.event_log)
        )
    producer.job = request
    consumer = make_sim(context, 'consumer', 3, [(producer, 'value', 'artifact')])
    producer.create_directories()
    (Path(producer.locdir)/producer.outfile).touch()
    (Path(producer.locdir)/producer.errfile).touch()
    # Even an early valid-looking result cannot end a still-running allocation.
    producer.result_path().write_text(json.dumps({'value': 5}))
    machine.query_queue(out='101|RUNNING\n101.0|COMPLETED\n101.1|RUNNING\n')
    producer.check_status()
    assert not producer.finished, 'A finished step does not mean the producer has exited'
    assert not producer.timeout_started, \
        'Do not start the output timeout while the allocation is active'
    assert not consumer.submitted, \
        'The consumer must wait until the entire allocation ends'
    assert consumer.wait_ids == {producer.simid}, \
        'The unfinished producer must remain a dependency'
    assert consumer.input.scalar_inputs == consumer.input.artifact_inputs == {}
    machine.query_queue(out='101|COMPLETED\n101.0|COMPLETED\n101.1|COMPLETED\n')
    producer.check_status()
    producer.get_output()
    producer.analyze()
    consumer.get_dependencies()
    assert producer.finished and not producer.failed
    assert consumer.input.scalar_inputs == {'producer': 5}
    assert consumer.input.artifact_inputs == {'producer': str(producer.result_path())}
    assert not context.event_log.exists()
#end def test_step_dependency


@pytest.mark.parametrize('parent_state', ['RUNNING', 'COMPLETED', 'FAILED'])
@pytest.mark.parametrize('resize_first', [True, False])
def test_resize_history(accounting_job, parent_state, resize_first):
    machine, request = accounting_job
    # sacct explicitly retains historical RESIZING records even without -D.
    old = '101|RESIZING\n'
    current = accounting_row('101', parent_state)
    machine.query_queue(out=old + current if resize_first else current + old)
    assert request.finished == (parent_state in ('COMPLETED', 'FAILED')), \
        f'Resize history must not override the current allocation state {parent_state}'
    assert machine.system_queue[101] == machine.job_states[parent_state]
#end def test_resize_history


def test_step_queue_limit(accounting_job, monkeypatch):
    """A job step can end while the allocation still occupies the last queue slot."""
    machine, request = accounting_job
    machine.queue_size = 1
    waiting = Job(machine=machine.name, cores=1, template='#!/bin/sh\ntrue\n')
    waiting.submit()
    submitted = []
    monkeypatch.setattr(machine, 'submit_job', submitted.append)
    machine.query_queue(out='101|RUNNING\n101.0|COMPLETED\n')
    machine.submit_jobs()
    assert submitted == [], \
        'A completed step must not free a slot while its allocation is running'
    assert waiting.internal_id in machine.waiting, \
        'Keep the delayed job eligible for later submission'
    machine.query_queue(out='101|COMPLETED\n101.0|COMPLETED\n')
    machine.submit_jobs()
    assert submitted == [waiting], 'Release the queue slot once the allocation ends'
    assert waiting.internal_id not in machine.waiting, \
        'Do not leave the new submission eligible to run twice'
#end def test_step_queue_limit


def test_older_jobs(accounting_job, monkeypatch):
    """An older job may fall outside the default accounting window."""
    machine, request = accounting_job
    commands = []
    def query(command):
        commands.append(command)
        assert command.startswith('sacct '), 'No other scheduler command is required'
        return ('101|COMPLETED\n' if '--jobs=101' in command else ''), '', 0
    monkeypatch.setattr('nexus.machines.execute', query)
    machine.query_queue()
    assert request.finished
    assert len(commands) == 2 and '--jobs=101' in commands[1], \
        'Look up saved IDs outside the default accounting window before assuming exit'
#end def test_older_jobs


@pytest.mark.parametrize('state', ['COMPLETED', 'PENDING', None])
def test_controller_adoption(accounting_job, workflow_context, monkeypatch, state):
    """An old submission can fall outside the default accounting time window."""
    machine, request = accounting_job
    sim = WorkflowSimulation(
        identifier = 'restored',
        path       = 'restored',
        job        = request,
        input      = WorkflowInput('restored', 5, workflow_context.event_log)
        )
    sim.create_directories()
    sim.process_id                   = 101
    sim.submission_state             = 'accepted'
    sim.submitted                    = True
    sim._submission_recovery_pending = True
    # Reconstructing a batch owner does not register its job before reconciliation.
    machine.processes.clear()
    machine.running.clear()
    machine.system_queue.clear()
    monkeypatch.setattr(ProjectManager, 'machine', machine)
    commands = []
    def query(command):
        commands.append(command)
        if command.startswith('squeue '):
            assert state == 'COMPLETED'
            return '', '', 0
        assert command.startswith('sacct ') and '--jobs=101' in command
        return (accounting_row('101', state) if state is not None else ''), '', 0
    monkeypatch.setattr('nexus.machines.execute', query)
    manager = ProjectManager()
    manager.add_simulations(sim)
    recovery.reconcile_submissions(manager)
    assert sum(command.startswith('sacct ') for command in commands) == 1
    assert sim.process_id == sim.job.system_id == 101
    assert sim.job.finished == (state == 'COMPLETED')
    assert not sim.finished and not sim.failed, \
        'Scheduler adoption alone must not determine scientific success or failure'
    assert not recovery.recovery_pending(sim)
#end def test_controller_adoption


@pytest.mark.parametrize('state', ['CANCELLED by 12345', 'CANCELLED+'])
def test_cancellation_owner(accounting_job, state):
    machine, request = accounting_job
    machine.query_queue(out=accounting_row('101', state))
    assert request.finished
#end def test_cancellation_owner


def test_foreign_jobs(accounting_job):
    machine, request = accounting_job
    machine.query_queue(out='101|RUNNING\n101_7|COMPLETED\n101+1|COMPLETED\n')
    assert dict(machine.system_queue) == {101: 'running'}, \
        'Unrelated array or heterogeneous jobs must not change scalar job tracking'
    assert not request.finished
#end def test_foreign_jobs


@pytest.mark.parametrize('problem', ['exit', 'malformed'])
def test_targeted_query_failure(accounting_job, monkeypatch, problem):
    """Do not publish partial results when the targeted query fails."""
    machine, request = accounting_job
    machine.query_queue(out='101|RUNNING\n202|PENDING\n')
    previous = dict(machine.system_queue)
    def query(command):
        if '--jobs=101' not in command:
            return '202|COMPLETED\n', '', 0
        return ('', 'unavailable', 127) if problem == 'exit' else ('malformed', '', 0)
    monkeypatch.setattr('nexus.machines.execute', query)
    with pytest.raises((ValueError, RuntimeError)):
        machine.query_queue()
    assert dict(machine.system_queue) == previous, \
        'A failed lookup for older jobs must not discard the last reliable snapshot'
    assert not request.finished and 101 in machine.processes
#end def test_targeted_query_failure


def test_site_fallback(accounting_job, monkeypatch):
    machine, request = accounting_job
    machine.queue_fallback_command = 'site-fallback'
    monkeypatch.setattr(machine, 'parse_queue_fallback_output',
                        lambda output: {int(output.strip()): 'waiting'})
    def query(command):
        assert command == 'site-fallback'
        return '101\n', '', 0
    monkeypatch.setattr('nexus.machines.execute', query)
    machine.query_queue(out='')
    assert not request.finished and machine.system_queue[101] == 'waiting'
#end def test_site_fallback


@pytest.mark.parametrize('accounting', ['', '101|COMPLETED\n'])
def test_missing_job_recovery(accounting_job, workflow_context, monkeypatch, accounting):
    machine, request = accounting_job
    sim = WorkflowSimulation(
        identifier = 'accepted',
        path       = 'accepted',
        job        = request,
        input      = WorkflowInput('accepted', 5, workflow_context.event_log)
        )
    sim.create_directories()
    sim.process_id = sim.job.system_id = None
    sim.submission_state             = 'attempting'
    sim.submitted                    = True
    sim._submission_recovery_pending = True
    machine.processes.clear()
    machine.running.clear()
    machine.system_queue.clear()
    machine.query_queue(out=accounting)
    commands = []
    def query(command):
        commands.append(command)
        assert command.startswith('squeue '), 'No new submission is permitted'
        user = getpass.getuser()
        return f'202|accepted|{sim.job.abs_dir}|{user}\n', '', 0
    monkeypatch.setattr('nexus.machines.execute', query)
    monkeypatch.setattr(ProjectManager, 'machine', machine)
    manager = ProjectManager()
    manager.add_simulations(sim)
    recovery.reconcile_submissions(manager)
    assert len(commands) == 1
    assert sim.process_id == sim.job.system_id == 202, \
        'Recover the accepted job from the live queue even when accounting omits it'
    assert not sim.job.finished and not sim.finished and not sim.failed
    assert 202 in machine.processes, 'Resume monitoring the accepted job'
    assert len(machine.waiting) == 0, \
        'Do not queue a duplicate of the recovered submission'
    # Identity metadata supplements, rather than rewrites, the accounting view.
    assert 202 not in machine.system_queue, \
        'A recovery lookup must not silently change the regular accounting snapshot'
    assert not workflow_context.event_log.exists()
#end def test_missing_job_recovery


def test_restricted_metadata(accounting_job):
    """A restricted site command must not trigger unsupported metadata queries."""
    machine, request = accounting_job
    machine.queue_query_command = 'restricted-accounting'
    machine.processes.clear()
    machine.running.clear()
    machine.system_queue.clear()
    result = recovery.lookup_submissions(machine, lambda command: pytest.fail(command))
    assert result.status is recovery.LookupStatus.UNSUPPORTED
    assert not request.finished
#end def test_restricted_metadata


@pytest.mark.parametrize('header,style', [
    ('JOBID JOBNAME PARTITION ACCOUNT ALLOCCPUS STATE EXITCODE\n', 'legacy7'),
    ('jobid jobname partition account alloccpus state exitcode\n', 'legacy7'),
    ('ID NAME PARTITION ACCOUNT CPUS STATE EXITCODE\n', 'legacy7'),
    ('job_id name partition account cpus state exitcode\n', 'legacy7'),
    ('JOBIDRAW|STATE\n', 'explicit'),
    ('jobidraw|state\n', 'explicit'),
])
def test_accounting_headers(accounting_job, header, style):
    machine, request = accounting_job
    machine.query_queue(out=header + accounting_row('101', 'RUNNING', style))
    assert machine.system_queue[101] == 'running'
    assert machine.processes[101].job is request and not request.finished
#end def test_accounting_headers
