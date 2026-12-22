"""Unrecoverable joins must not keep healthy roots polling forever."""
from collections import Counter
import time

import pytest

from nexus.bundle import bundle
from nexus.developer import NexusError
from nexus.machines import Machine
from nexus.project_manager import ProjectManager
from .test_workflow_dags import make_sim,read_starts,workflow_context
from .test_workflow_slurm import emulated_queue,generic_machine


@pytest.mark.xfail(strict=True, raises=AssertionError, reason='WF-BUG-015: failed join input leaves a healthy completed root polling forever')
@pytest.mark.parametrize('bundled',[False,True])
def test_failed_join_quiesces_after_independent_work_finishes(workflow_context,emulated_queue,monkeypatch,bundled):
    context=workflow_context
    generic=None
    if bundled:
        generic=generic_machine()
        context.machine=generic
        monkeypatch.setattr(ProjectManager,'machine',generic)
    try:
        bad=make_sim(context,'bad',1,fail=True)
        healthy=make_sim(context,'healthy',3)
        independent=make_sim(context,'independent',7)
        joined=make_sim(context,'joined',11,[(bad,'artifact'),(healthy,'artifact')])
        simulations=[bad,healthy,independent,joined]
        if bundled:
            group=bundle(bad,healthy,identifier='group',path='bundle')
            simulations.append(group)
        manager=ProjectManager();manager.add_simulations(simulations)
        original=manager.progress_cascades
        overall_deadline=time.monotonic()+45
        idle_deadline=None
        def bounded_progress():
            nonlocal idle_deadline
            original()
            if bad.failed and healthy.completed() and independent.completed() and not context.machine.processes and not context.machine.waiting:
                if idle_deadline is None:idle_deadline=time.monotonic()+5
                if time.monotonic()>idle_deadline:
                    assert not manager.progressing_cascades,'Unrecoverable join keeps a healthy completed root polling with no active jobs'
            if time.monotonic()>overall_deadline:
                raise TimeoutError('Failure/join probe did not reach its required observable state')
        manager.progress_cascades=bounded_progress
        try:
            manager.run_project()
        except (NexusError,RuntimeError) as error:
            if not any(word in str(error).lower() for word in ['fail','depend','join']):raise
        assert bad.failed
        assert healthy.completed() and independent.completed()
        assert not joined.submitted
        assert read_starts(context)==Counter(bad=1,healthy=1,independent=1)
    finally:
        if generic is not None:Machine.machines.pop(generic.name)


def test_initially_blocked_side_of_join_does_not_strand_healthy_root(workflow_context):
    context=workflow_context
    blocked=make_sim(context,'blocked',1);blocked.block=True
    healthy=make_sim(context,'healthy',3)
    joined=make_sim(context,'joined',11,[(blocked,'artifact'),(healthy,'artifact')])
    manager=ProjectManager();manager.add_simulations(blocked,healthy,joined)
    manager.run_project()
    assert healthy.completed()
    assert not blocked.submitted and not joined.submitted
    assert not manager.progressing_cascades
    assert read_starts(context)==Counter(healthy=1)
