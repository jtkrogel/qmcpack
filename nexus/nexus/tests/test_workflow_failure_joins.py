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
