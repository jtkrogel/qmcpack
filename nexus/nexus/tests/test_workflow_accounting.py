"""Allocation liveness and restricted site queue commands (WF-BUG-020).

Fixtures model Slurm's distinct allocation/step records, including its documented
running-parent/completed-step example: https://slurm.schedmd.com/sacct.html.
No real scheduler or scientific executable is called.
"""
import json
from pathlib import Path

import pytest

from nexus import submission_recovery as recovery
from nexus.machines import Job
from nexus.project_manager import ProjectManager
from .test_slurm_query_failures import tracked_generic_job
from .test_workflow_dags import make_sim, workflow_context
from .workflow_support import WorkflowInput, WorkflowSimulation


pytestmark = pytest.mark.parametrize('tracked_generic_job', ['sacct'], indirect=True)


def accounting_row(identifier, state, style='explicit'):
    if style == 'explicit':
        return f'{identifier}|{state}\n'
    account = 'testaccount ' if style == 'legacy7' else ''
    return f'{identifier} workflow generic {account}1 {state} 0:0\n'


@pytest.mark.parametrize('style,suffix,parent_first', [
    ('explicit', '0', True), ('explicit', '0', False),
    ('legacy6', '0', True), ('legacy6', '0', False),
    ('legacy7', 'batch', True), ('legacy7', 'extern', False),
    ('explicit', 'interactive', True),
])
def test_completed_step_never_retires_running_allocation(
        tracked_generic_job, style, suffix, parent_first):
    # One step can finish while the rest of the allocation is still running.
    machine, request = tracked_generic_job
    parent = accounting_row('101', 'RUNNING', style)
    step = accounting_row('101.' + suffix, 'COMPLETED', style)
    machine.query_queue(out=parent + step if parent_first else step + parent)
    assert not request.finished
    assert machine.processes[101].job is request
    assert machine.system_queue[101] == 'running'
    assert type(request.system_id) is int


@pytest.mark.parametrize('state', ['PENDING', 'RUNNING', 'COMPLETING', 'CONFIGURING',
    'SUSPENDED', 'RESIZING', 'REQUEUED', 'REQUEUE_HOLD', 'SPECIAL_EXIT'])
def test_allocation_state_outvotes_multiple_failed_and_completed_steps(tracked_generic_job, state):
    machine, request = tracked_generic_job
    machine.query_queue(out=(accounting_row('101.0', 'FAILED') +
        accounting_row('101', state) + accounting_row('101.1', 'COMPLETED') +
        accounting_row('101.batch', 'COMPLETED')))
    assert not request.finished
    assert request.internal_id in machine.running
    assert 101 in machine.processes


@pytest.mark.parametrize('state', ['COMPLETED', 'FAILED', 'CANCELLED', 'NODE_FAIL',
    'TIMEOUT', 'OUT_OF_MEMORY', 'BOOT_FAIL', 'DEADLINE', 'PREEMPTED'])
def test_terminal_allocation_history_retires_scheduler_tracking(tracked_generic_job, state):
    machine, request = tracked_generic_job
    machine.query_queue(out=accounting_row('101', state) + accounting_row('101.0', 'RUNNING'))
    assert request.finished and 101 not in machine.processes
    assert request.internal_id not in machine.running
    assert request.internal_id in machine.finished
    # Persistent accounting history must not look like an active replacement.
    result = recovery.lookup_submissions(machine, lambda command: ('', '', 0))
    assert result.status is recovery.LookupStatus.COMPLETE and result.jobs == ()


@pytest.mark.parametrize('valid_result', [True, False])
def test_failed_allocation_defers_scientific_outcome_to_simulation(
        tracked_generic_job, workflow_context, valid_result):
    machine, request = tracked_generic_job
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
    assert sim.finished and sim.failed == (not valid_result)
    sim.analyze()
    assert sim.load_analyzer_image().result == ({'value': 5} if valid_result else None)
    assert not context.event_log.exists()


@pytest.mark.parametrize('output', ['', '101.batch|COMPLETED\n', '101.0|FAILED\n'])
def test_missing_allocation_is_not_a_departed_job(tracked_generic_job, output):
    machine, request = tracked_generic_job
    machine.query_queue(out=accounting_row('101', 'RUNNING'))
    for _ in range(3):
        machine.query_queue(out=output)
        assert not request.finished and 101 in machine.processes
    machine.query_queue(out=accounting_row('101', 'COMPLETED'))
    assert request.finished


def test_unowned_step_only_identity_remains_available_for_recovery(tracked_generic_job):
    machine, request = tracked_generic_job
    machine.query_queue(out='101|RUNNING\n202.batch|COMPLETED\n')
    commands = []
    def query(command):
        commands.append(command)
        user = recovery.recovery_user(machine)
        return f'202|uncheckpointed|/scratch/accepted|{user}\n', '', 0
    lookup = recovery.lookup_submissions(machine, query)
    assert lookup.status is recovery.LookupStatus.COMPLETE
    assert [job.system_id for job in lookup.jobs] == [202]
    assert len(commands)>0 and not request.finished


@pytest.mark.parametrize('output', ['101|BOGUS\n', '101|RUNNIN+\n', '101|\n',
    '101 RUNNING\n', 'not101|RUNNING\n', '0|RUNNING\n', '101|RUNNING|extra\n'])
def test_invalid_accounting_response_preserves_entire_previous_snapshot(tracked_generic_job, output):
    machine, request = tracked_generic_job
    machine.query_queue(out='101|RUNNING\n202|PENDING\n')
    previous = dict(machine.system_queue)
    with pytest.raises((ValueError, RuntimeError)):
        machine.query_queue(out=output)
    assert dict(machine.system_queue) == previous
    assert not request.finished and 101 in machine.processes


@pytest.mark.parametrize('reverse', [False, True])
def test_conflicting_duplicate_allocations_are_not_last_row_wins(tracked_generic_job, reverse):
    machine, request = tracked_generic_job
    machine.query_queue(out='101|RUNNING\n')
    rows = ['101|RUNNING\n', '101|COMPLETED\n']
    if reverse:
        rows.reverse()
    with pytest.raises((ValueError, RuntimeError)):
        machine.query_queue(out=''.join(rows))
    assert dict(machine.system_queue) == {101: 'running'}
    assert not request.finished


def test_identical_allocation_duplicates_can_collapse(tracked_generic_job):
    machine, request = tracked_generic_job
    machine.query_queue(out='101|RUNNING\n101|RUNNING\n')
    assert dict(machine.system_queue) == {101: 'running'}
    assert not request.finished


def test_native_accounting_query_preserves_uncheckpointed_job_discovery(
        tracked_generic_job, monkeypatch):
    machine, request = tracked_generic_job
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


def test_restricted_accounting_command_is_executed_exactly(tracked_generic_job, monkeypatch):
    machine, request = tracked_generic_job
    machine.queue_query_command = 'site-accounting'
    def query(command):
        assert command == 'site-accounting', 'Wrapper does not accept native Slurm options'
        return accounting_row('101', 'RUNNING', 'legacy6'), '', 0
    monkeypatch.setattr('nexus.machines.execute', query)
    machine.query_queue()
    assert not request.finished and machine.system_queue[101] == 'running'


def test_restricted_live_queue_needs_no_accounting_or_metadata(tracked_generic_job, monkeypatch):
    machine, request = tracked_generic_job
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
    assert commands == ['squeuea', 'squeuea']
    assert not request.finished


def test_site_can_override_parser_without_replacing_tracking(tracked_generic_job, monkeypatch):
    machine, request = tracked_generic_job
    machine.queue_query_command = 'site-status'
    def parse(output):
        identifier, state = output.strip().split(':')
        assert state == 'executing'
        return {int(identifier): 'running'}
    monkeypatch.setattr(machine, 'parse_queue_output', parse)
    monkeypatch.setattr('nexus.machines.execute', lambda command: ('101:executing\n', '', 0))
    machine.query_queue()
    assert machine.processes[101].job is request and not request.finished


def test_site_can_supply_optional_identity_query(tracked_generic_job, monkeypatch):
    machine, request = tracked_generic_job
    machine.queue_query_command = 'site-status'
    machine.query_queue(out='101|RUNNING\n')
    user = recovery.recovery_user(machine)
    monkeypatch.setattr(machine, 'submission_query', lambda: (
        'site-details', lambda output: (recovery.QueueJob(101, '101', 'observed', '/scratch/task', user),)))
    def query(command):
        assert command == 'site-details'
        return 'site-specific response', '', 0
    result = recovery.lookup_submissions(machine, query)
    assert result.status is recovery.LookupStatus.COMPLETE
    assert len(result.jobs) == 1 and result.jobs[0].system_id == 101
    assert not request.finished


@pytest.mark.parametrize('present', [True, False])
def test_configured_live_fallback_resolves_missing_accounting_parent(
        tracked_generic_job, monkeypatch, present):
    machine, request = tracked_generic_job
    machine.queue_fallback_command = 'site-live-queue'
    commands = []
    def query(command):
        commands.append(command)
        assert command == 'site-live-queue'
        return ('101 generic task testuser R 0:01 1 generic001\n' if present else ''), '', 0
    monkeypatch.setattr('nexus.machines.execute', query)
    machine.query_queue(out='101.0|COMPLETED\n')
    assert commands == ['site-live-queue']
    assert request.finished == (not present)
    assert (101 in machine.processes) == present


@pytest.mark.parametrize('error', ['exit', 'malformed'])
def test_invalid_fallback_does_not_publish_partial_accounting_results(
        tracked_generic_job, monkeypatch, error):
    machine, request = tracked_generic_job
    machine.query_queue(out='101|RUNNING\n202|PENDING\n')
    previous = dict(machine.system_queue)
    machine.queue_fallback_command = 'site-live-queue'
    monkeypatch.setattr('nexus.machines.execute', lambda command:
        ('', 'unavailable', 127) if error == 'exit' else ('broken', '', 0))
    with pytest.raises((ValueError, RuntimeError)):
        machine.query_queue(out='202|COMPLETED\n')
    assert dict(machine.system_queue) == previous and not request.finished


@pytest.mark.parametrize('suffix', ['server', 'server.example.org', 'server-42.domain'])
def test_pbs_textual_server_suffix_still_tracks_integer_id(tracked_generic_job, suffix):
    machine, request = tracked_generic_job
    machine.queue_querier = 'qstat'
    machine.initialize_job_states()
    machine.query_queue(out=f'101.{suffix} testuser generic task -- 1 1 -- 00:01 R 00:00\n')
    assert not request.finished and machine.system_queue[101] == 'running'
    assert type(request.system_id) is int


def test_step_completion_cannot_release_prepared_named_result_dag(
        tracked_generic_job, workflow_context):
    machine, request = tracked_generic_job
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
    assert not producer.finished and not producer.timeout_started
    assert not consumer.submitted and consumer.wait_ids == {producer.simid}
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


@pytest.mark.parametrize('parent_state', ['RUNNING', 'COMPLETED', 'FAILED'])
@pytest.mark.parametrize('resize_first', [True, False])
def test_historical_resize_record_cannot_override_current_allocation(
        tracked_generic_job, parent_state, resize_first):
    machine, request = tracked_generic_job
    # sacct explicitly retains historical RESIZING records even without -D.
    old = '101|RESIZING\n'
    current = accounting_row('101', parent_state)
    machine.query_queue(out=old + current if resize_first else current + old)
    assert request.finished == (parent_state in ('COMPLETED', 'FAILED'))
    assert machine.system_queue[101] == machine.job_states[parent_state]


def test_step_completion_does_not_free_internal_queue_slot(tracked_generic_job, monkeypatch):
    machine, request = tracked_generic_job
    machine.queue_size = 1
    waiting = Job(machine=machine.name, cores=1, template='#!/bin/sh\ntrue\n')
    waiting.submit()
    submitted = []
    monkeypatch.setattr(machine, 'submit_job', submitted.append)
    machine.query_queue(out='101|RUNNING\n101.0|COMPLETED\n')
    machine.submit_jobs()
    assert submitted == [] and waiting.internal_id in machine.waiting
    machine.query_queue(out='101|COMPLETED\n101.0|COMPLETED\n')
    machine.submit_jobs()
    assert submitted == [waiting] and waiting.internal_id not in machine.waiting


def test_native_accounting_checks_missing_saved_ids_beyond_default_time_window(
        tracked_generic_job, monkeypatch):
    # An older job may fall outside the default accounting window.
    machine, request = tracked_generic_job
    commands = []
    def query(command):
        commands.append(command)
        assert command.startswith('sacct '), 'No other scheduler command is required'
        return ('101|COMPLETED\n' if '--jobs=101' in command else ''), '', 0
    monkeypatch.setattr('nexus.machines.execute', query)
    machine.query_queue()
    assert request.finished
    assert len(commands) == 2 and '--jobs=101' in commands[1]


@pytest.mark.parametrize('state', ['COMPLETED', 'PENDING', None])
def test_fresh_controller_checks_known_accounting_id_before_adoption(
        tracked_generic_job, workflow_context, monkeypatch, state):
    machine, request = tracked_generic_job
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
    assert not sim.finished and not sim.failed
    assert not recovery.recovery_pending(sim)


@pytest.mark.parametrize('state', ['CANCELLED by 12345', 'CANCELLED+'])
def test_cancellation_owner_annotation_does_not_change_allocation_liveness(tracked_generic_job, state):
    machine, request = tracked_generic_job
    machine.query_queue(out=accounting_row('101', state))
    assert request.finished


def test_foreign_array_and_heterogeneous_records_do_not_become_owned_scalars(tracked_generic_job):
    machine, request = tracked_generic_job
    machine.query_queue(out='101|RUNNING\n101_7|COMPLETED\n101+1|COMPLETED\n')
    assert dict(machine.system_queue) == {101: 'running'}
    assert not request.finished


@pytest.mark.parametrize('problem', ['exit', 'malformed'])
def test_invalid_targeted_accounting_query_preserves_prior_snapshot(
        tracked_generic_job, monkeypatch, problem):
    machine, request = tracked_generic_job
    machine.query_queue(out='101|RUNNING\n202|PENDING\n')
    previous = dict(machine.system_queue)
    def query(command):
        if '--jobs=101' not in command:
            return '202|COMPLETED\n', '', 0
        return ('', 'unavailable', 127) if problem == 'exit' else ('malformed', '', 0)
    monkeypatch.setattr('nexus.machines.execute', query)
    with pytest.raises((ValueError, RuntimeError)):
        machine.query_queue()
    assert dict(machine.system_queue) == previous
    assert not request.finished and 101 in machine.processes


def test_site_can_parse_its_own_live_fallback_format(tracked_generic_job, monkeypatch):
    machine, request = tracked_generic_job
    machine.queue_fallback_command = 'site-fallback'
    monkeypatch.setattr(machine, 'parse_queue_fallback_output',
                        lambda output: {int(output.strip()): 'waiting'})
    def query(command):
        assert command == 'site-fallback'
        return '101\n', '', 0
    monkeypatch.setattr('nexus.machines.execute', query)
    machine.query_queue(out='')
    assert not request.finished and machine.system_queue[101] == 'waiting'


@pytest.mark.parametrize('accounting', ['', '101|COMPLETED\n'])
def test_live_identity_recovers_accepted_unsaved_id_missing_from_accounting(
        tracked_generic_job, workflow_context, monkeypatch, accounting):
    machine, request = tracked_generic_job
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
        user = recovery.recovery_user(machine)
        return f'202|accepted|{sim.job.abs_dir}|{user}\n', '', 0
    monkeypatch.setattr('nexus.machines.execute', query)
    monkeypatch.setattr(ProjectManager, 'machine', machine)
    manager = ProjectManager()
    manager.add_simulations(sim)
    recovery.reconcile_submissions(manager)
    assert len(commands) == 1
    assert sim.process_id == sim.job.system_id == 202
    assert not sim.job.finished and not sim.finished and not sim.failed
    assert 202 in machine.processes and len(machine.waiting)==0
    # Identity metadata supplements, rather than rewrites, the accounting view.
    assert 202 not in machine.system_queue
    assert not workflow_context.event_log.exists()


def test_empty_restricted_accounting_does_not_invoke_unsupported_metadata(tracked_generic_job):
    machine, request = tracked_generic_job
    machine.queue_query_command = 'restricted-accounting'
    machine.processes.clear()
    machine.running.clear()
    machine.system_queue.clear()
    result = recovery.lookup_submissions(machine, lambda command: pytest.fail(command))
    assert result.status is recovery.LookupStatus.UNSUPPORTED
    assert not request.finished


@pytest.mark.parametrize('header,style', [
    ('JOBID JOBNAME PARTITION ACCOUNT ALLOCCPUS STATE EXITCODE\n', 'legacy7'),
    ('jobid jobname partition account alloccpus state exitcode\n', 'legacy7'),
    ('ID NAME PARTITION ACCOUNT CPUS STATE EXITCODE\n', 'legacy7'),
    ('job_id name partition account cpus state exitcode\n', 'legacy7'),
    ('JOBIDRAW|STATE\n', 'explicit'),
    ('jobidraw|state\n', 'explicit'),
])
def test_accounting_header_case_and_legacy_labels_remain_accepted(
        tracked_generic_job, header, style):
    machine, request = tracked_generic_job
    machine.query_queue(out=header + accounting_row('101', 'RUNNING', style))
    assert machine.system_queue[101] == 'running'
    assert machine.processes[101].job is request and not request.finished
