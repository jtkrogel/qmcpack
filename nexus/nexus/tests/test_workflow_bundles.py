"""Data-carrying bundle execution through the private generic queue."""
from collections import Counter
import json

import pytest

from nexus.bundle import bundle
from nexus.machines import Machine
from nexus.project_manager import ProjectManager
from .test_workflow_dags import make_sim, read_starts, run_project, workflow_context
from .test_workflow_slurm import emulated_queue, generic_machine


@pytest.mark.parametrize('serial', [False, True])
def test_bundle_external_inputs_and_member_outputs(workflow_context, emulated_queue, monkeypatch, serial):
    machine=generic_machine()
    monkeypatch.setattr(ProjectManager,'machine',machine)
    workflow_context.machine=machine
    try:
        a=make_sim(workflow_context,'A',2)
        b=make_sim(workflow_context,'B',11)
        left=make_sim(workflow_context,'left',3,[(a,'value','artifact')])
        right=make_sim(workflow_context,'right',5,[(b,'artifact')])
        group=bundle(left,right,identifier='group',path='bundle',serial=serial)
        joined=make_sim(workflow_context,'joined',13,[(left,'value','artifact'),(right,'artifact')])
        simulations=[a,b,left,right,group,joined]
        run_project(workflow_context,simulations)
        assert all(sim.completed() and not sim.failed for sim in simulations)
        for sim,value in [(left,7),(right,16),(joined,43)]:
            assert json.loads(sim.result_path().read_text())['value']==value
        assert read_starts(workflow_context)==Counter(A=1,B=1,left=1,right=1,joined=1)
        records=emulated_queue('inspect')['jobs']
        assert len(records)==4  # two roots, one bundle, and one consumer
        assert sum('group.sbatch.in' in r['script'] for r in records.values())==1
        assert all(r['state']=='CD' and r['starts']==1 for r in records.values())
        run_project(workflow_context,simulations)
        assert len(emulated_queue('inspect')['jobs'])==4
        assert read_starts(workflow_context)==Counter(A=1,B=1,left=1,right=1,joined=1)
    finally:
        Machine.machines.pop(machine.name)


def test_bundle_rejects_internal_dependency(workflow_context, emulated_queue):
    # Use the generic batch resource representation even for validation;
    # workstation bundle support is a separate capability investigation.
    machine=generic_machine()
    workflow_context.machine=machine
    try:
        a=make_sim(workflow_context,'A',2)
        b=make_sim(workflow_context,'B',3,[(a,'artifact')])
        with pytest.raises(ValueError,match='depend on each other'):
            bundle(a,b,identifier='invalid_group',path='invalid_bundle')
        assert not workflow_context.event_log.exists()
        assert not machine.processes
        assert emulated_queue('inspect')['jobs'] == {}
    finally:
        Machine.machines.pop(machine.name)
