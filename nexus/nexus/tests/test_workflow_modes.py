"""Selected execution paths and stage transitions with real controlled children."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shlex
import sys

import pytest

from nexus.nexus_base import SimStage, nexus_config
from .test_workflow_dags import make_sim, read_starts, run_project, workflow_context
from .test_workflow_recovery import require_precondition, start_driver, starts, stop_owned_processes


def test_direct_local_chain_uses_environment_and_presub_commands(workflow_context):
    a = make_sim(workflow_context, 'A', 5)
    b = make_sim(workflow_context, 'B', 3, [(a, 'value', 'artifact')])
    for sim in (a, b):
        sim.job.local = True
        sim.job.set_environment(NEXUS_COMMAND_PAYLOAD=17)
        sim.job.presub = 'export NEXUS_COMMAND_PAYLOAD=23'
    run_project(workflow_context, [a, b])
    assert all(sim.completed() and not sim.failed for sim in (a, b))
    assert read_starts(workflow_context) == Counter(A=1, B=1)
    assert not workflow_context.machine.processes and not workflow_context.machine.running
    for sim, expected in ((a, 5), (b, 13)):
        data = json.loads(sim.result_path().read_text())
        assert data['value'] == expected
        assert data['command_value'] == '23'
    run_project(workflow_context, [a, b])
    assert read_starts(workflow_context) == Counter(A=1, B=1)


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason='WF-BUG-023: postsub is concatenated onto the application command')
@pytest.mark.parametrize('direct', [False, True])
def test_postsub_command_does_not_change_application_arguments(workflow_context, direct):
    a = make_sim(workflow_context, 'A', 5)
    a.job.local = direct
    a.job.postsub = 'printf complete > postsub.marker'
    run_project(workflow_context, [a])
    assert a.completed() and not a.failed
    assert json.loads(a.result_path().read_text())['value'] == 5
    assert (Path(a.locdir)/'postsub.marker').read_text() == 'complete'
    assert read_starts(workflow_context) == Counter(A=1)


@pytest.mark.skip(reason='WF-BUG-024 excluded by user; outcomes remain subclass-owned')
@pytest.mark.parametrize('direct', [False, True])
def test_nonzero_launch_status_cannot_be_reported_success(workflow_context, monkeypatch, direct):
    context = workflow_context
    a = make_sim(context, 'A', 5)
    a.job.local = direct
    wrapper = context.root/'fails_after_valid_output.py'
    wrapper.write_text('import subprocess,sys\n'
                       'subprocess.run([sys.executable,*sys.argv[1:]],check=True)\n'
                       'raise SystemExit(42)\n')
    worker = Path(__file__).with_name('workflow_worker.py')
    a.job.app_command = shlex.join([sys.executable, str(wrapper), str(worker),
                                   a.infile, a.result_path().name])
    observed = []
    if direct:
        import nexus.simulation as module
        actual_popen = module.Popen
        def observe_popen(*args, **kwargs):
            process = actual_popen(*args, **kwargs)
            communicate = process.communicate
            def communicate_and_record(*args, **kwargs):
                result = communicate(*args, **kwargs)
                observed.append(process.returncode)
                return result
            process.communicate = communicate_and_record
            return process
        monkeypatch.setattr(module, 'Popen', observe_popen)
    else:
        determine = a.job.determine_end_status
        def record_status(status):
            observed.append(os.waitstatus_to_exitcode(status))
            return determine(status)
        a.job.determine_end_status = record_status
    run_project(context, [a])
    require_precondition(observed == [42], 'actual child return code was not observed')
    require_precondition(json.loads(a.result_path().read_text())['value'] == 5,
                         'controlled application must leave complete-looking valid output')
    assert a.failed, 'A nonzero application launch was reported as successful'
    assert a.finished
    assert read_starts(context) == Counter(A=1)


@pytest.mark.skip(reason='WF-BUG-022 setup-alone contract unresolved; generate-only deferral already exists')
def test_setup_only_chain_does_not_require_completed_producer(workflow_context):
    a = make_sim(workflow_context, 'A', 5)
    b = make_sim(workflow_context, 'B', 3, [(a, 'value', 'artifact')])
    nexus_config.stages = SimStage.setup
    manager = run_project(workflow_context, [a, b])
    assert not a.failed and not b.failed, 'Preparation requested an unavailable runtime result'
    assert not manager.progressing_cascades
    assert all(sim.setup and not sim.submitted for sim in (a, b))
    assert not workflow_context.event_log.exists()
    assert all((Path(sim.locdir)/sim.infile).is_file() for sim in (a, b))


def test_finished_unanalyzed_producer_resumes_then_feeds_new_consumer(tmp_path):
    manifest = tmp_path/'manifest.json'
    nodes = [{'label': 'A', 'seed': 5}]
    manifest.write_text(json.dumps({'nodes': nodes, 'stages': ['setup', 'submit', 'get_output'],
                                    'expect_complete': False}))
    drivers = []
    try:
        first = start_driver(tmp_path, manifest, 'without-analysis')
        drivers.append(first)
        require_precondition(first.wait(timeout=60) == 0, 'selected-stage producer run')
        report = json.loads((tmp_path/'driver_result.json').read_text())['A']
        require_precondition(report['setup'] and report['submitted'] and not report['analyzed'],
                             'producer analysis should remain pending')
        require_precondition(Counter(e['label'] for e in starts(tmp_path)) == Counter(A=1),
                             'initial application count')
        nodes.insert(0, {'label': 'B', 'seed': 3, 'dependencies': [
            {'producer': 'A', 'results': ['value', 'artifact']}]})
        manifest.write_text(json.dumps({'nodes': nodes}))
        resumed = start_driver(tmp_path, manifest, 'with-analysis-and-extension')
        drivers.append(resumed)
        assert resumed.wait(timeout=60) == 0, (tmp_path/'with-analysis-and-extension.log').read_text()
        assert Counter(e['label'] for e in starts(tmp_path)) == Counter(A=1, B=1)
        layout = json.loads((tmp_path/'layout.json').read_text())
        assert json.loads(Path(layout['B']['result']).read_text())['value'] == 13
        assert all(s['completed'] for s in json.loads((tmp_path/'driver_result.json').read_text()).values())
    finally:
        stop_owned_processes(tmp_path, drivers)


def test_status_only_completed_script_preserves_input_bytes_and_mtime(tmp_path):
    manifest = tmp_path/'manifest.json'
    specification = {'nodes': [
        {'label': 'A', 'seed': 5},
        {'label': 'B', 'seed': 3, 'dependencies': [
            {'producer': 'A', 'results': ['value', 'artifact']}]},
    ]}
    manifest.write_text(json.dumps(specification))
    drivers = []
    try:
        reference = start_driver(tmp_path, manifest, 'reference')
        drivers.append(reference)
        require_precondition(reference.wait(timeout=60) == 0, 'status reference run')
        layout = json.loads((tmp_path/'layout.json').read_text())
        def inputs():
            return {label: (hashlib.sha256(Path(row['input']).read_bytes()).hexdigest(),
                            Path(row['input']).stat().st_mtime_ns)
                    for label, row in layout.items()}
        before = inputs()
        specification['status_only'] = True
        manifest.write_text(json.dumps(specification))
        inspected = start_driver(tmp_path, manifest, 'status-only')
        drivers.append(inspected)
        assert inspected.wait(timeout=60) == 0
        assert inputs() == before
        assert Counter(e['label'] for e in starts(tmp_path)) == Counter(A=1, B=1)
    finally:
        stop_owned_processes(tmp_path, drivers)


@pytest.mark.parametrize('stage_spelling', ['string', 'flag'])
def test_public_generate_only_prepares_runtime_dependency_chain(workflow_context, monkeypatch, stage_spelling):
    from nexus import settings, run_project as public_run_project
    context = workflow_context
    monkeypatch.chdir(context.root)
    settings(machine=context.machine.name, local_directory=str(context.root),
             remote_directory=str(context.root), command_line=False, quiet=True,
             stages='setup' if stage_spelling == 'string' else SimStage.setup,
             generate_only=True)
    a = make_sim(context, 'A', 5)
    b = make_sim(context, 'B', 3, [(a, 'value', 'artifact')])
    public_run_project()
    assert all(sim.setup and not sim.failed and not sim.submitted for sim in (a, b))
    assert all(sim.sent_files == (stage_spelling == 'flag') for sim in (a, b))
    assert all((Path(sim.locdir)/sim.infile).is_file() for sim in (a, b))
    assert not context.event_log.exists()
    assert not context.machine.waiting and not context.machine.processes
