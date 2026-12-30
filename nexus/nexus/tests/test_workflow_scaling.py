"""Bounded traversal stress; no scientific or child application execution."""
from collections import Counter
import json
import random

import pytest

from nexus.project_manager import ProjectManager
from nexus.simulation import Simulation
from .test_workflow_dags import make_sim, workflow_context


def stress_graph(depth, width, seed):
    rng=random.Random(seed)
    graph={}
    for level in range(depth+1):
        for component,root_count in [('A',2),('B',1),('C',1)]:
            size=root_count if level==0 else (1 if level==depth else width)
            for offset in range(size):
                label=f'{component}{level}_{offset}'
                if level==0:
                    parents=[]
                else:
                    previous=root_count if level==1 else width
                    indices=list(range(previous)) if level==depth else sorted({offset%previous,(offset+1)%previous})
                    parents=[f'{component}{level-1}_{index}' for index in indices]
                    if level>2 and rng.random()<0.2:
                        shortcut=f'{component}{rng.randrange(level-1)}_0'
                        if shortcut not in parents:parents.append(shortcut)
                    rng.shuffle(parents)
                graph[label]=parents
    return graph


@pytest.mark.parametrize('depth,width,seed',[(7,4,101),(10,5,202),(12,5,303)])
def test_reconvergent_traversal_visits_each_node_once(workflow_context,monkeypatch,depth,width,seed):
    # Repeated splits and joins create many paths to the same node.
    # Processing each path can multiply the work.
    graph=stress_graph(depth,width,seed)
    simulations={}
    for label,parents in graph.items():
        simulations[label]=make_sim(workflow_context,label,len(simulations)+1,
                                    [(simulations[parent],'artifact') for parent in parents])
    calls=Counter()
    reset_calls=0
    original=Simulation.reset_wait_ids
    def counted_reset(sim):
        nonlocal reset_calls
        reset_calls+=1
        assert reset_calls<=500_000,'Bounded traversal stress exceeded its reset-operation budget'
        return original(sim)
    monkeypatch.setattr(Simulation,'reset_wait_ids',counted_reset)
    manager=ProjectManager();manager.add_simulations(list(simulations.values()))
    seen=set()
    def observe(sim):
        label=sim.identifier
        assert set(graph[label])<=seen
        seen.add(label);calls[label]+=1
    manager.traverse_cascades(observe)
    assert calls==Counter({label:1 for label in graph})
    report={'seed':seed,'depth':depth,'width':width,'roots':4,'components':3,
            'nodes':len(graph),'edges':sum(map(len,graph.values())),
            'operation_calls':sum(calls.values()),'reset_calls':reset_calls,'graph':graph}
    (workflow_context.root/'traversal_stress.json').write_text(json.dumps(report,indent=2)+'\n')
    assert not workflow_context.event_log.exists()
