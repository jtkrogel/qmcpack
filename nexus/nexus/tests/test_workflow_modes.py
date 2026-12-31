"""Local execution, stage selection and saved controls."""

import json
import os
import shlex
import sys
from collections import Counter
from pathlib import Path

import pytest

from ..nexus_base import SimStage, nexus_config
from ..testing import value_eq
from . import NexusTestOrder, isolate_nexus_core
from .workflow_support import (
    make_sim,
    read_simulation_state,
    read_starts,
    require_precondition,
    run_project,
    run_script,
    set_flags,
    stage_historical,
    starts,
)

pytestmark = pytest.mark.order(NexusTestOrder.PROJECT_MANAGER)


def test_local_environment(workflow_context):
    """Pass the environment and pre-run commands through a local dependency chain."""
    a = make_sim(workflow_context, 'A', 5)
    b = make_sim(workflow_context, 'B', 3, [(a, 'value', 'artifact')])
    for sim in (a, b):
        sim.job.local = True
        sim.job.set_environment(NEXUS_COMMAND_PAYLOAD=17)
        sim.job.presub = 'export NEXUS_COMMAND_PAYLOAD=23'
    run_project(workflow_context, [a, b])
    for sim in (a, b):
        assert sim.completed() and not sim.failed, \
            f'{sim.identifier} failed during local execution with pre-run commands'
    assert read_starts(workflow_context) == Counter(A=1, B=1)
    assert len(workflow_context.machine.processes) == 0 and len(workflow_context.machine.running) == 0
    for sim, expected in ((a, 5), (b, 13)):
        data = json.loads(sim.result_path().read_text())
        assert data['value'] == expected
        assert data['command_value'] == '23', \
            f'The pre-run export must reach the local application for {sim.identifier}'
    run_project(workflow_context, [a, b])
    assert read_starts(workflow_context) == Counter(A=1, B=1)
#end def test_local_environment


@pytest.mark.parametrize('direct', [False, True])
def test_postsub_arguments(workflow_context, direct):
    """A missing newline can turn the first word of the post-run command into an
    application argument.
    """
    a = make_sim(workflow_context, 'A', 5)
    a.job.local   = direct
    a.job.postsub = 'printf complete > postsub.marker'
    run_project(workflow_context, [a])
    assert a.completed() and not a.failed
    assert json.loads(a.result_path().read_text())['value'] == 5, \
        'The post-run command must not become an argument to the application'
    marker = Path(a.locdir)/'postsub.marker'
    assert marker.is_file(), 'The post-run command was skipped after the local run'
    assert marker.read_text() == 'complete'
    assert read_starts(workflow_context) == Counter(A=1)
#end def test_postsub_arguments


@pytest.mark.parametrize('direct', [False, True])
@pytest.mark.parametrize('accept_result', [False, True])
def test_launch_status(workflow_context, monkeypatch, direct, accept_result):
    """Leave the scientific outcome to the simulation after a nonzero exit."""
    from ..machines import job
    from .workflow_support import WorkflowInput, WorkflowSimulation
    class OutcomeSimulation(WorkflowSimulation):
        def check_sim_status(self):
            super().check_sim_status()
            if self.finished and not accept_result:
                self.failed = True
    context = workflow_context
    a = OutcomeSimulation(
                          identifier = 'A',
                          path       = 'A',
                          job        = job(machine=context.machine.name, cores=1, serial=True),
                          input      = WorkflowInput('A', 5, context.event_log)
                          )
    a.job.local = direct
    b = make_sim(context, 'B', 3, [(a, 'value', 'artifact')]); b.job.local = direct
    wrapper = context.root/'fails_after_valid_output.py'
    wrapper.write_text('import subprocess,sys\n'
                       'subprocess.run([sys.executable,*sys.argv[1:]],check=True)\n'
                       'raise SystemExit(42)\n')
    worker = Path(__file__).with_name('workflow_worker.py')
    a.job.app_command = shlex.join([sys.executable, str(wrapper), str(worker),
                                   a.infile, a.result_path().name])
    observed = []
    if direct:
        from .. import simulation as module
        actual_popen = module.Popen
        def observe_popen(*args, **kwargs):
            process = actual_popen(*args, **kwargs)
            communicate = process.communicate
            def communicate_and_record(*args, **kwargs):
                result = communicate(*args, **kwargs)
                if str(wrapper) in process.args:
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
    run_project(context, [a, b])
    require_precondition(observed == [42], 'actual child return code was not observed')
    require_precondition(json.loads(a.result_path().read_text())['value'] == 5,
                         'controlled application must leave complete-looking valid output')
    assert a.failed == (not accept_result), \
        'The simulation decides whether a nonzero exit invalidates its result'
    assert a.completed() == accept_result
    assert a.finished
    assert read_starts(context) == (Counter(A=1, B=1) if accept_result else Counter(A=1)), \
        'Only results accepted by the producer may release downstream work'
    if accept_result:
        assert json.loads(b.result_path().read_text())['value'] == 13
    else:
        assert not b.result_path().exists() and not b.submitted
#end def test_launch_status


def test_setup_chain(workflow_context):
    """During setup the upstream calculation has no output yet for a consumer to read."""
    a = make_sim(workflow_context, 'A', 5)
    b = make_sim(workflow_context, 'B', 3, [(a, 'value', 'artifact')])
    nexus_config.stages = SimStage.setup
    manager = run_project(workflow_context, [a, b])
    assert not a.failed and not b.failed, 'Preparation requested an unavailable runtime result'
    assert len(manager.progressing_cascades) == 0, \
        'Setup must finish without waiting for calculations that have not run'
    assert all(sim.setup and not sim.submitted for sim in (a, b))
    assert not workflow_context.event_log.exists()
    assert all((Path(sim.locdir)/sim.infile).is_file() for sim in (a, b))
#end def test_setup_chain


def test_pending_analysis(tmp_path):
    """Analyze the finished producer before supplying its result to a new consumer."""
    manifest = tmp_path/'manifest.json'
    nodes = [{'label': 'A', 'seed': 5}]
    manifest.write_text(json.dumps({'nodes': nodes, 'stages': ['setup', 'submit', 'get_output'],
                                    'expect_complete': False}))
    run_script(tmp_path, manifest, 'without-analysis')
    report = json.loads((tmp_path/'driver_result.json').read_text())['A']
    require_precondition(report['setup'] and report['submitted'] and not report['analyzed'],
                         'producer analysis should remain pending')
    require_precondition(Counter(e['label'] for e in starts(tmp_path)) == Counter(A=1),
                         'initial application count')
    nodes.insert(0, {'label': 'B', 'seed': 3, 'dependencies': [
        {'producer': 'A', 'results': ['value', 'artifact']}]})
    manifest.write_text(json.dumps({'nodes': nodes}))
    run_script(tmp_path, manifest, 'with-analysis-and-extension')
    assert Counter(e['label'] for e in starts(tmp_path)) == Counter(A=1, B=1), \
        'Analyze the finished producer and launch only its new consumer'
    layout = json.loads((tmp_path/'layout.json').read_text())
    assert json.loads(Path(layout['B']['result']).read_text())['value'] == 13
    assert all(s['completed'] for s in json.loads((tmp_path/'driver_result.json').read_text()).values())
#end def test_pending_analysis


def test_status_only(tmp_path):
    """Status inspection must leave completed and in-flight runs untouched."""
    manifest = tmp_path/'manifest.json'
    specification = {'nodes': [
        {'label': 'A', 'seed': 5},
        {'label': 'B', 'seed': 3, 'dependencies': [
            {'producer': 'A', 'results': ['value', 'artifact']}]},
    ]}
    manifest.write_text(json.dumps(specification))
    run_script(tmp_path, manifest, 'reference')
    layout = json.loads((tmp_path/'layout.json').read_text())
    # B has produced output but Nexus has not recorded its completion.
    set_flags(Path(layout['B']['image']), 'unset', 'finished', 'got_output', 'analyzed')
    def snapshot():
        paths = (Path(row[key]) for row in layout.values() for key in ('input', 'image'))
        return {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in paths}
    before = snapshot()
    specification.update(status_only=True, expect_complete=False)
    manifest.write_text(json.dumps(specification))
    run_script(tmp_path, manifest, 'status-only')
    assert snapshot() == before, 'Reading status must not rewrite inputs or checkpoints'
    report = json.loads((tmp_path/'driver_result.json').read_text())
    assert report['A']['completed'] and not report['B']['completed']
    assert Counter(e['label'] for e in starts(tmp_path)) == Counter(A=1, B=1)
#end def test_status_only


@pytest.mark.parametrize('stage_spelling', ['string', 'flag'])
def test_generate_only(workflow_context, monkeypatch, stage_spelling):
    """Prepare deferred dependencies without claiming that the calculation ran."""
    from .. import run_project as public_run_project
    from .. import settings
    context = workflow_context
    monkeypatch.chdir(context.root)
    settings(
             machine          = context.machine.name,
             local_directory  = str(context.root),
             remote_directory = str(context.root),
             command_line     = False,
             quiet            = True,
             stages           = 'setup' if stage_spelling == 'string' else SimStage.setup,
             generate_only    = True
             )
    a = make_sim(context, 'A', 5)
    b = make_sim(context, 'B', 3, [(a, 'value', 'artifact')])
    public_run_project()
    assert all(sim.setup and not sim.failed and not sim.submitted for sim in (a, b)), \
        'Generation must prepare the entire chain without submitting it'
    assert all(sim.sent_files == (stage_spelling == 'flag') for sim in (a, b))
    assert all((Path(sim.locdir)/sim.infile).is_file() for sim in (a, b))
    assert not context.event_log.exists()
    assert len(context.machine.waiting) == 0 and len(context.machine.processes) == 0
#end def test_generate_only


@pytest.mark.parametrize('stage_spelling', ['string', 'flag'])
def test_setup_then_run(workflow_context, monkeypatch, stage_spelling):
    """Setup must leave the graph runnable in the same Python process."""
    from .. import run_project as public_run_project
    from .. import settings
    context = workflow_context
    monkeypatch.chdir(context.root)
    settings(
             machine          = context.machine.name,
             local_directory  = str(context.root),
             remote_directory = str(context.root),
             command_line     = False,
             quiet            = True,
             stages           = 'setup' if stage_spelling == 'string' else SimStage.setup,
             generate_only    = False,
             sleep            = 0.005,
             timeout          = 5
             )
    selected = nexus_config.stages
    a = make_sim(context, 'A', 5)
    b = make_sim(context, 'B', 3, [(a, 'value', 'artifact')])
    get_result = a.get_result
    def ready_result(*args, **kwargs):
        assert a.finished and a.analyzed, 'Preparation fetched a result before its producer ran'
        return get_result(*args, **kwargs)
    monkeypatch.setattr(a, 'get_result', ready_result)
    public_run_project()
    assert nexus_config.stages == selected and not nexus_config.generate_only, \
        'A setup pass must not leave subsequent execution in generation mode'
    assert all(sim.setup and not sim.failed and not sim.submitted for sim in (a, b))
    assert not context.event_log.exists()
    assert all(sim.sent_files == (stage_spelling == 'flag') for sim in (a, b))
    nexus_config.stages = SimStage.all
    public_run_project()
    for sim in (a, b):
        assert sim.completed() and not sim.failed, \
            f'{sim.identifier} must remain runnable after a setup-only pass'
    assert read_starts(context) == Counter(A=1, B=1)
    assert json.loads(b.result_path().read_text())['value'] == 13, \
        'The prepared input must be updated with the producer result before B runs'
#end def test_setup_then_run


@pytest.mark.parametrize('producer_complete', [False, True])
def test_pwscf_setup(workflow_context, monkeypatch, producer_complete):
    """Use available structures during setup and defer missing ones."""
    @isolate_nexus_core
    def check():
        import numpy as np

        from ..machines import job
        from ..pwscf import Pwscf
        from ..pwscf_input import PwscfInput
        from . import create_pseudo_files
        context = workflow_context
        provenance = stage_historical('pwscf_analyzers/pre_package', context.root)
        nexus_config.runs    = ''
        nexus_config.results = 'results'
        create_pseudo_files(context.root, ['C.BFD.upf'])
        initial = PwscfInput(context.root/'relax/relax.in')
        system = initial.return_system(C=4)
        a = Pwscf(
                  identifier = 'relax',
                  path       = 'relax',
                  input      = initial,
                  system     = system,
                  job        = job(machine=context.machine.name, cores=1, serial=True)
                  )
        b_input = PwscfInput(context.root/'relax/relax.in'); b_input.control.calculation = 'scf'
        b = Pwscf(
                  identifier   = 'scf',
                  path         = 'scf',
                  input        = b_input,
                  system       = system.copy(),
                  job          = job(machine=context.machine.name, cores=1, serial=True),
                  dependencies = (a, 'structure')
                  )
        if producer_complete:
            a.setup = a.sent_files = a.submitted = a.finished = a.got_output = a.analyzed = True
        else:
            monkeypatch.setattr(a, 'get_result', lambda *args: pytest.fail('Read an unavailable structure'))
        nexus_config.stages = SimStage.setup
        manager = run_project(context, [a, b])
        assert len(manager.progressing_cascades) == 0
        assert b.setup and b.sent_files and not b.submitted and not b.failed
        written = PwscfInput(Path(b.locdir)/b.infile).return_structure(); written.change_units('B')
        if producer_complete:
            expected = provenance['expected']
            axes = np.asarray(expected['axes_bohr'])
            assert written.axes.shape == axes.shape
            assert np.isfinite(written.axes).all() and np.isfinite(written.pos).all()
            assert value_eq(written.axes, axes, atol=1e-7, rtol=1e-7), \
                'SCF setup must use the relaxed cell when relaxation results are available'
            displacement = written.pos - np.asarray(expected['pos_bohr'])
            difference = displacement.dot(np.linalg.inv(written.axes))
            assert value_eq(difference - np.rint(difference),
                            np.zeros_like(difference), atol=1e-7), (
                'Prepared SCF positions must match the relaxed structure up to '
                'periodic images'
                )
        assert len(context.machine.waiting) == 0 and len(context.machine.processes) == 0

    check()
#end def test_pwscf_setup


def nodes():
    return [{'label': 'A', 'seed': 2}, {'label': 'B', 'seed': 3},
            {'label': 'C', 'seed': 11, 'dependencies': [
                {'producer': 'A', 'results': ['value', 'artifact']},
                {'producer': 'B', 'results': ['artifact']}]}]
#end def nodes


@pytest.mark.parametrize('backend,bundle_mode,preparation', [
    ('workstation', 'none', 'generate_all'),
    ('workstation', 'none', 'setup_only'),
    ('generic_slurm', 'none', 'setup_only'),
    ('generic_slurm', 'concurrent', 'generate_all'),
    ('generic_slurm', 'serial', 'setup_only'),
])
def test_preparation_flags(tmp_path, emulated_queue, backend, bundle_mode, preparation):
    """Preparation alone must never mark a calculation complete."""
    spec = dict(backend=backend, nodes=nodes(), expect_complete=False)
    if preparation == 'generate_all':
        spec['generate_only'] = True
    else:
        spec['stages'] = ['setup']
    if bundle_mode != 'none':
        spec['bundles'] = [dict(label='group', members=['A', 'B'], serial=bundle_mode == 'serial')]
    manifest = tmp_path/'manifest.json'; manifest.write_text(json.dumps(spec))
    phase = 'generate'
    run_script(tmp_path, manifest, phase)
    assert not starts(tmp_path), 'Preparing a workflow must not start applications'
    assert len(emulated_queue('inspect')['jobs']) == 0, \
        'Preparation must not reserve jobs in the scheduler'
    layout = json.loads((tmp_path/'layout.json').read_text())
    for name, row in layout.items():
        state = read_simulation_state(row['image'])
        assert state.setup and state.sent_files
        assert not any([state.submitted, state.finished, state.failed, state.got_output, state.analyzed]), \
            f'Saved state for {name} must not make prepared work look executed on resume'
        assert state.process_id is None
    spec.pop('generate_only', None); spec.pop('stages', None); spec.pop('expect_complete')
    manifest.write_text(json.dumps(spec))
    phase = 'execute'
    run_script(tmp_path, manifest, phase)
    assert Counter(row['label'] for row in starts(tmp_path)) == Counter(A=1, B=1, C=1)
    assert json.loads(Path(layout['C']['result']).read_text())['value'] == 18, \
        'Deferred inputs must reach the final consumer after preparation'
    if backend == 'generic_slurm':
        assert len(emulated_queue('inspect')['jobs']) == (3 if bundle_mode == 'none' else 2)
#end def test_preparation_flags


@pytest.mark.parametrize('backend', ['workstation', 'generic_slurm'])
def test_completed_work(tmp_path, emulated_queue, backend):
    """Generating the script again must preserve earlier completed work."""
    spec = dict(backend=backend, nodes=nodes())
    manifest = tmp_path/'manifest.json'; manifest.write_text(json.dumps(spec))
    run_script(tmp_path, manifest, 'execute')
    layout = json.loads((tmp_path/'layout.json').read_text())
    paths = [Path(row['input']) for row in layout.values()]
    paths += [Path(row['image']).parent/'analyzer.p' for row in layout.values()]
    before = [(path.read_bytes(), path.stat().st_mtime_ns) for path in paths]
    old_ids = {name: read_simulation_state(row['image']).process_id for name, row in layout.items()}
    spec['generate_only'] = True; manifest.write_text(json.dumps(spec))
    run_script(tmp_path, manifest, 'generate')
    assert [(path.read_bytes(), path.stat().st_mtime_ns) for path in paths] == before, \
        'Regenerating an existing workflow must leave completed files untouched'
    assert Counter(row['label'] for row in starts(tmp_path)) == Counter(A=1, B=1, C=1)
    for name, row in layout.items():
        state = read_simulation_state(row['image'])
        assert state.submitted and state.finished and state.analyzed and not state.failed, \
            f'Generation must preserve the completed state of {name} on resume'
        assert state.process_id == old_ids[name]
#end def test_completed_work


@pytest.mark.parametrize('preparation', ['generate_all', 'setup_only'])
def test_pending_submission(tmp_path, emulated_queue, preparation):
    """Losing the pending ID during a preparation pass could cause a second submission
    on resume.
    """
    emulated_queue('configure', {'hold': True})
    spec = dict(
                backend         = 'generic_slurm',
                nodes           = [dict(label='A', seed=5)],
                monitor         = False,
                expect_complete = False
                )
    manifest = tmp_path/'manifest.json'; manifest.write_text(json.dumps(spec))
    run_script(tmp_path, manifest, 'submit')
    layout = json.loads((tmp_path/'layout.json').read_text())
    image = layout['A']['image']; before = read_simulation_state(image)
    assert before.submitted and not before.finished
    if preparation == 'generate_all':
        spec['generate_only'] = True
    else:
        spec['stages'] = ['setup']
    manifest.write_text(json.dumps(spec))
    run_script(tmp_path, manifest, 'generate')
    after = read_simulation_state(image)
    assert after.process_id == before.process_id, \
        'Preparation must retain the pending job ID to avoid duplicate submission'
    assert after.timestamps == before.timestamps, \
        'Preparation must not change the recorded history of the pending job'
    assert after.submitted and not after.finished and not after.analyzed
    assert len(emulated_queue('inspect')['jobs']) == 1 and not starts(tmp_path)
    spec.pop('generate_only', None); spec.pop('stages', None)
    spec.pop('monitor'); spec.pop('expect_complete')
    manifest.write_text(json.dumps(spec)); emulated_queue('configure', {'hold': False})
    run_script(tmp_path, manifest, 'resume')
    assert Counter(row['label'] for row in starts(tmp_path)) == Counter(A=1)
#end def test_pending_submission


def test_block_prepared(tmp_path):
    """Restoring yesterday's unblocked state could launch work the current script
    reserves for another machine.
    """
    manifest = tmp_path/'manifest.json'
    node = {'label': 'A', 'seed': 5}
    manifest.write_text(json.dumps({'nodes': [node], 'stages': ['setup'],
                                    'expect_complete': False}))
    run_script(tmp_path, manifest, 'prepared')
    require_precondition(starts(tmp_path) == [], 'setup must not execute the application')
    node['block'] = True
    manifest.write_text(json.dumps({'nodes': [node], 'expect_complete': False}))
    run_script(tmp_path, manifest, 'blocked')
    assert starts(tmp_path) == [], 'Restoring old state ignored the new block request'
    assert not json.loads((tmp_path/'driver_result.json').read_text())['A']['submitted']
    node['block'] = False
    manifest.write_text(json.dumps({'nodes': [node]}))
    run_script(tmp_path, manifest, 'unblocked')
    assert Counter(e['label'] for e in starts(tmp_path)) == Counter(A=1)
#end def test_block_prepared


@pytest.mark.parametrize('field', ['block', 'block_subcascade'])
@pytest.mark.parametrize('saved,current', [(False, True), (True, False)])
@pytest.mark.parametrize('image_format', ['dictionary', 'legacy_object'])
def test_saved_controls(workflow_context, field, saved, current, image_format):
    """The current script decides which nodes are blocked on resume."""
    import pickle
    from types import SimpleNamespace

    simulation = make_sim(workflow_context, 'A', 5)
    simulation.create_directories()
    simulation[field] = saved
    simulation.save_image()
    image = Path(simulation.imlocdir) / simulation.sim_image
    if image_format == 'legacy_object':
        with image.open('rb') as stream:
            fields = pickle.load(stream)
        with image.open('wb') as stream:
            pickle.dump(SimpleNamespace(**fields), stream)
    simulation[field] = current
    simulation.finished = True
    simulation.load_image()
    assert simulation[field] is current, \
        f"The current script's {field} setting must override the saved value"
    assert simulation.finished is False, 'Execution state must still load normally'
#end def test_saved_controls


@pytest.mark.parametrize('disabled', [True, False])
def test_startup_reports(workflow_context, monkeypatch, disabled):
    """Shared scripts and missing package metadata must not block startup."""
    from importlib import metadata
    from logging.handlers import RotatingFileHandler
    from unittest.mock import Mock

    from .. import settings
    root = workflow_context.root
    monkeypatch.setattr(sys, 'argv', [str(root/'example.py')])
    (root/'example.nexus.log').write_text('previous run\n')
    rotate = Mock(side_effect=PermissionError('read-only script directory'))
    monkeypatch.setattr(RotatingFileHandler, 'doRollover', rotate)
    monkeypatch.setattr(metadata, 'version', Mock(side_effect=metadata.PackageNotFoundError))
    settings(
        machine         = workflow_context.machine.name,
        disable_logging = disabled,
        command_line    = False,
        )
    assert rotate.call_count == (0 if disabled else 1), \
        'Disabled logging must not touch existing logs'
#end def test_startup_reports
