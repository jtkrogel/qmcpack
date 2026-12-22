"""Independent Slurm state/row fixtures; no live queue and no Riker policy.

Default squeue fields and state meanings were checked against
https://slurm.schedmd.com/squeue.html and
https://slurm.schedmd.com/job_state_codes.html on 2026-12-21.
"""
import pytest

from .test_slurm_query_failures import tracked_generic_job
from .test_workflow_dags import workflow_context
from .workflow_support import WorkflowInput, WorkflowSimulation
from pathlib import Path
import json


@pytest.mark.parametrize('state,meaning', [
    ('PD', 'waiting'), ('R', 'running'), ('CG', 'exiting'), ('RQ', 'requeued'),
])
def test_nonterminal_queue_states_remain_tracked(tracked_generic_job, state, meaning):
    machine, request = tracked_generic_job
    machine.query_queue(out=f'101 generic task testuser {state} 0:01 1 generic001\n')
    assert machine.system_queue[101] == meaning
    assert not request.finished
    assert request.system_id in machine.processes


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason='WF-BUG-003: invalid query replaces the last valid queue observation')
@pytest.mark.parametrize('invalid', [
    '101 generic task\n',
    '101 generic task testuser UNKNOWN 0:01 1 generic001\n',
])
def test_invalid_query_preserves_previous_observation(tracked_generic_job, invalid):
    machine, request = tracked_generic_job
    machine.query_queue(out='101 generic task testuser R 0:01 1 generic001\n')
    previous = dict(machine.system_queue)
    with pytest.raises((ValueError, RuntimeError)):
        machine.query_queue(out=invalid)
    assert dict(machine.system_queue) == previous
    assert not request.finished and request.system_id in machine.processes


@pytest.mark.parametrize('state', ['F', 'CA', 'TO', 'NF', 'OOM'])
@pytest.mark.parametrize('valid_result', [True, False])
def test_transient_terminal_queue_record_defers_outcome_to_simulation(
        tracked_generic_job, workflow_context, state, valid_result):
    machine, request = tracked_generic_job
    context = workflow_context
    sim = WorkflowSimulation(identifier='observed', path='observed', job=request,
                             input=WorkflowInput('observed', 5, context.event_log))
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
    assert request.finished and request.system_id not in machine.processes
    sim.check_status()
    assert sim.finished and sim.failed == (not valid_result)
    sim.analyze()
    analyzer = sim.load_analyzer_image()
    if valid_result:
        assert analyzer.result['value'] == 5
    else:
        assert analyzer.result is None
    assert not context.event_log.exists()


@pytest.mark.parametrize('tracked_generic_job', ['sacct'], indirect=True)
@pytest.mark.parametrize('step_first', [
    True,
    pytest.param(False, marks=pytest.mark.xfail(strict=True, raises=AssertionError,
        reason='WF-BUG-020: a completed step overwrites its active parent accounting row')),
])
def test_accounting_step_completion_cannot_finish_running_parent(tracked_generic_job, step_first):
    machine, request = tracked_generic_job
    assert machine.queue_querier == 'sacct'
    # Use canonical long-form state codes with the production state mapping.
    parent = '101 workflow generic testuser 1 RUNNING 0:0\n'
    step = '101.0 mpi_step generic testuser 1 COMPLETED 0:0\n'
    machine.query_queue(out=step+parent if step_first else parent+step)
    assert not request.finished, 'An individual finished step ended its running parent job'
    assert request.system_id in machine.processes
    assert machine.system_queue[101] == 'running'
