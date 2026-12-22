"""Errors before log-directory creation retain their original diagnostic."""
from pathlib import Path

import pytest

from nexus.project_manager import ProjectManager
from .test_workflow_dags import make_sim, workflow_context


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason='WF-BUG-025: early log creation replaces the original filesystem error')
def test_error_before_log_directory_exists_preserves_original_failure(workflow_context, capsys):
    context = workflow_context
    simulation = make_sim(context, 'A', 5)
    directory = Path(simulation.locdir)
    directory.parent.mkdir(parents=True)
    directory.write_text('existing user file\n')
    manager = ProjectManager()
    manager.add_simulations(simulation)
    error = None
    try:
        manager.run_project()
    except OSError as caught:
        error = caught
    assert directory.read_text() == 'existing user file\n'
    assert not context.event_log.exists()
    assert not context.machine.processes and not context.machine.waiting
    if error is not None:
        assert isinstance(error, FileExistsError), 'Log creation replaced the original directory error'
        assert 'cannot create directory' in str(error)
    else:
        output = capsys.readouterr()
        assert simulation.failed and simulation.finished
        assert 'cannot create directory' in output.out + output.err
