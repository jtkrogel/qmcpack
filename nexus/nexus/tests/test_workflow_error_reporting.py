"""Errors before log-directory creation retain their original diagnostic."""
from pathlib import Path

import pytest

from nexus.project_manager import ProjectManager
from .test_workflow_dags import make_sim, workflow_context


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
    assert len(context.machine.processes)==0 and len(context.machine.waiting)==0
    if error is not None:
        assert isinstance(error, FileExistsError), 'Log creation replaced the original directory error'
        assert 'cannot create directory' in str(error)
    else:
        output = capsys.readouterr()
        assert simulation.failed and simulation.finished
        assert 'cannot create directory' in output.out + output.err


@pytest.mark.parametrize('failure', ['open', 'write'])
def test_log_failure_reports_original_exception(workflow_context, monkeypatch, capsys, failure):
    # An error writing the log can mask the exception the user needs to fix.
    from unittest.mock import mock_open
    from nexus.simulation import sim_err_handler
    simulation = make_sim(workflow_context, 'A', 5)
    unavailable_log = mock_open()
    if failure == 'open':
        unavailable_log.side_effect = PermissionError('log permission denied')
    else:
        unavailable_log.return_value.write.side_effect = OSError('log disk full')
    monkeypatch.setattr('builtins.open', unavailable_log)
    with sim_err_handler(simulation):
        raise RuntimeError('original simulation failure')
    captured = capsys.readouterr()
    assert 'RuntimeError: original simulation failure' in captured.err
    assert 'Unable to write simulation log' in captured.err
    assert simulation.failed and simulation.finished
