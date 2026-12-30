"""Expected-correct graph validation and failure-attribution contracts."""

import json
import re

import pytest

from nexus.project_manager import ProjectManager
from .test_workflow_dags import make_sim, read_starts, run_project, workflow_context


@pytest.mark.parametrize('shape', ['self', 'rootless_cycle', 'reachable_cycle', 'disconnected_cycle'])
def test_cycles_are_rejected_before_progress(workflow_context, shape):
    a = make_sim(workflow_context, 'A', 2)
    b = make_sim(workflow_context, 'B', 3)
    if shape == 'self':
        a.depends(a, 'value')
    elif shape == 'rootless_cycle':
        a.depends(b, 'artifact')
        b.depends(a, 'artifact')
    elif shape == 'disconnected_cycle':
        a.depends(b, 'artifact')
        b.depends(a, 'artifact')
        make_sim(workflow_context, 'independent', 11)
    else:
        c = make_sim(workflow_context, 'C', 5, [(b, 'artifact')])
        b.depends(a, 'value')
        b.depends(c, 'artifact')
    manager = ProjectManager()
    manager.add_simulations()
    error = None
    try:
        manager.init_cascades()
    except Exception as caught:
        error = caught
    assert error is not None, 'Invalid cyclic workflow was silently accepted'
    assert not isinstance(error, RecursionError), 'Graph validation overflowed Python recursion'
    assert re.search(r'cycle|cyclic|self.?depend', str(error), re.I) is not None, str(error)
    assert len(workflow_context.machine.waiting)==0
    assert not workflow_context.event_log.exists()


@pytest.mark.parametrize('call_style', [
    'no_arguments',
    'subset_list', 'subset_positional', 'all_list', 'all_positional', 'empty_list',
])
def test_public_run_project_uses_all_created_simulations(workflow_context, call_style):
    # A list containing only a consumer used to omit its producer and
    # unrelated work.
    import warnings
    from nexus import run_project as public_run_project
    a = make_sim(workflow_context, 'A', 2)
    b = make_sim(workflow_context, 'B', 3, [(a, 'value', 'artifact')])
    independent = make_sim(workflow_context, 'independent', 11)
    arguments = {'no_arguments': (), 'empty_list': ([],), 'subset_list': ([b],),
                 'subset_positional': (b,), 'all_list': ([a, b, independent],),
                 'all_positional': (a, b, independent)}[call_style]
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter('always')
        public_run_project(*arguments)
    assert all(sim.completed() and not sim.failed for sim in (a, b, independent))
    assert read_starts(workflow_context) == {'A': 1, 'B': 1, 'independent': 1}
    for sim, expected in [(a, 2), (b, 7), (independent, 11)]:
        assert json.loads(sim.result_path().read_text())['value'] == expected
    deprecated = [item for item in recorded if issubclass(item.category, DeprecationWarning)]
    assert bool(deprecated) == (call_style != 'no_arguments')
    if deprecated:
        assert any('run_project' in str(item.message) for item in deprecated)


def test_downstream_input_exception_is_attributed_to_its_node(workflow_context, monkeypatch):
    a = make_sim(workflow_context, 'A', 2)
    b = make_sim(workflow_context, 'B', 3, [(a, 'artifact')])
    independent = make_sim(workflow_context, 'independent', 11)
    def fail_input(filepath=None):
        raise RuntimeError('Injected failure while writing B input')
    monkeypatch.setattr(b.input, 'write_text', fail_input)
    run_project(workflow_context, [a, b, independent])
    assert independent.completed() and not independent.failed
    assert a.finished and a.result_path().exists()
    assert b.failed, 'The failing downstream node was not marked failed'
    assert not a.failed, 'A healthy completed ancestor inherited its consumer error'
    assert read_starts(workflow_context) == {'A': 1, 'independent': 1}


def test_cycle_in_unlisted_descendants_is_rejected(workflow_context):
    # Checking only the explicitly registered nodes can miss a cycle
    # reached during recursive traversal.
    a = make_sim(workflow_context, 'root', 2)
    b = make_sim(workflow_context, 'B', 3, [(a, 'artifact')])
    c = make_sim(workflow_context, 'C', 5, [(b, 'artifact')])
    b.depends(c, 'artifact')
    manager = ProjectManager()
    manager.add_simulations(a)
    from nexus.developer import NexusError
    with pytest.raises(NexusError, match='Cyclic simulation dependencies') as error:
        manager.init_cascades()
    assert 'B' in str(error.value) and 'C' in str(error.value)
    assert not workflow_context.event_log.exists()
    assert len(workflow_context.machine.waiting)==0
