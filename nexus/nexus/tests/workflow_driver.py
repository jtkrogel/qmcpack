"""Fresh-interpreter driver for static workflow recovery investigations."""

import argparse
import builtins
import json
import os
from pathlib import Path
import signal
import sys

import nexus
import time

from nexus.machines import Workstation, job
from nexus.nexus_base import SimStage, nexus_config
from nexus.project_manager import ProjectManager
from nexus.simulation import SimulationImage
from nexus.tests.workflow_support import WorkflowAnalyzer, WorkflowInput, WorkflowSimulation


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--kill-during-image-save', action='store_true')
    parser.add_argument('--kill-at-boundary', choices=['input_write', 'copy', 'before_submit',
                        'after_submit', 'analysis', 'analysis_committed', 'incorporation',
                        'sim_image_write', 'input_image_write', 'analyzer_image_write',
                        'adoption_member', 'attempt_checkpoint', 'accepted_checkpoint', 'workstation_launch'])
    arguments = parser.parse_args()
    root = arguments.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    (root/'driver_environment.json').write_text(json.dumps({
        'nexus': nexus.__file__, 'python': sys.version, 'executable': sys.executable,
    }))
    manifest = json.loads(arguments.manifest.read_text())
    if manifest.get('backend') == 'generic_slurm':
        from nexus.tests.test_workflow_slurm import generic_machine
        import shutil
        queue = Path(os.environ['NEXUS_TEST_QUEUE'])
        for command in ('sbatch', 'squeue', 'scancel'):
            assert Path(shutil.which(command)) == queue/'bin'/command
        machine = generic_machine()
        identity_status = manifest.get('identity_status', 'complete')
        if identity_status != 'complete':
            from nexus.submission_recovery import LookupResult, LookupStatus
            machine.lookup_submissions = lambda: LookupResult(
                LookupStatus[identity_status.upper()], message='test optional metadata unavailable')
    else:
        machine = Workstation('workflow_script_ws2', 2, 'mpirun')
    ProjectManager.machine = machine
    nexus_config.local_directory = str(root)
    nexus_config.remote_directory = str(root)
    nexus_config.results = manifest.get('results', nexus_config.results)
    nexus_config.sleep = 0.01
    nexus_config.quiet = True
    nexus_config.monitor = manifest.get('monitor', True)
    nexus_config.generate_only = manifest.get('generate_only', False)
    nexus_config.timeout = manifest.get('application_timeout', nexus_config.timeout)
    if 'stages' in manifest:
        nexus_config.stages = SimStage.from_list(manifest['stages'])
    simulations = {}
    for entry in manifest['nodes']:
        label = entry['label']
        simulations[label] = WorkflowSimulation(
            identifier=label, path=entry.get('path', label),
            job=job(machine=machine.name, cores=entry.get('cores', 1), serial=True,
                    local=entry.get('local', False)),
            input=WorkflowInput(label, entry['seed'], root/'events.jsonl',
                                gate=entry.get('gate', ''), fail=entry.get('fail', False)),
            block=entry.get('block', False),
        )
        if entry.get('asset'):
            asset = Path(entry['asset']).resolve()
            simulations[label].files.add(asset.name)
            simulations[label].input.artifact_inputs['external'] = asset.name
            nexus_config.file_locations.append(str(asset.parent))
    for entry in manifest['nodes']:
        dependencies = [(simulations[item['producer']], *item['results'])
                        for item in entry.get('dependencies', [])]
        simulations[entry['label']].depends(*dependencies)
    for entry in manifest.get('bundles', []):
        from nexus.bundle import bundle
        label = entry['label']
        assert label not in simulations
        simulations[label] = bundle(
            *[simulations[name] for name in entry['members']],
            identifier=label, path='bundle_' + label,
            serial=entry.get('serial', False))
    layout = {name: {'image': str(Path(sim.imlocdir)/sim.sim_image),
                     'result': str(sim.result_path()) if hasattr(sim, 'result_path') else None,
                     'input': str(Path(sim.locdir)/sim.infile) if sim.infile is not None else None} for name, sim in simulations.items()}
    (root/'layout.json').write_text(json.dumps(layout))

    if arguments.kill_during_image_save:
        sim = next(iter(simulations.values()))
        sim.load_image()
        # Interrupt the actual serialization target, including an unpublished
        # temporary image when atomic replacement is enabled.
        image = (Path(sim.imlocdir)/sim.sim_image).resolve()
        previous_size = image.stat().st_size
        assert previous_size > 0
        original_open = builtins.open
        def kill_after_image_open(filename, mode='r', *args, **kwargs):
            stream = original_open(filename, mode, *args, **kwargs)
            target = Path(filename).resolve()
            if mode == 'wb' and (target == image or
                    (target.parent == image.parent and target.name.startswith('.nexus-image-'))):
                assert image.stat().st_size == (0 if target == image else previous_size)
                (root/'kill_boundary.json').write_text(json.dumps({
                    'boundary': 'replacement_image_open', 'controller_pid': os.getpid(),
                    'path': str(image), 'previous_bytes': previous_size,
                    'bytes_written': 0}))
                os.kill(os.getpid(), signal.SIGKILL)
            return stream
        builtins.open = kill_after_image_open
        sim.save_image()
        raise AssertionError('The injected process kill did not occur')

    if arguments.kill_at_boundary:
        selected = simulations[manifest.get('boundary_sim', 'A')]
        def kill_at_boundary(**evidence):
            evidence.update(boundary=arguments.kill_at_boundary, controller_pid=os.getpid())
            (root/'kill_boundary.json').write_text(json.dumps(evidence))
            os.kill(os.getpid(), signal.SIGKILL)
        if arguments.kill_at_boundary == 'workstation_launch':
            import nexus.machines as machines_module
            original_popen = machines_module.Popen
            def barrier_launch(*args, **kwargs):
                child = original_popen(*args, **kwargs)
                kill_at_boundary(system_id=child.pid)
            machines_module.Popen = barrier_launch
        elif arguments.kill_at_boundary in ('attempt_checkpoint', 'accepted_checkpoint'):
            original_save = selected.save_image
            state = 'attempting' if arguments.kill_at_boundary == 'attempt_checkpoint' else 'accepted'
            def barrier_checkpoint():
                original_save()
                if selected.submission_state == state:
                    kill_at_boundary(system_id=selected.process_id, submission_state=state)
            selected.save_image = barrier_checkpoint
        elif arguments.kill_at_boundary == 'adoption_member':
            from nexus import submission_recovery
            original_publish = submission_recovery._publish_image
            def barrier_member_publish(sim):
                original_publish(sim)
                if sim is selected and sim.bundled:
                    kill_at_boundary(system_id=sim.bundler.process_id)
            submission_recovery._publish_image = barrier_member_publish
        elif arguments.kill_at_boundary == 'input_write':
            original_open = builtins.open
            expected_input = (Path(selected.locdir)/selected.infile).resolve()
            class PartialInputWriter:
                def __init__(self, stream):
                    self.stream = stream
                def __enter__(self):
                    self.stream.__enter__()
                    return self
                def __exit__(self, *exception):
                    return self.stream.__exit__(*exception)
                def __getattr__(self, name):
                    return getattr(self.stream, name)
                def write(self, text):
                    partial = text[:max(1, len(text)//2)]
                    self.stream.write(partial)
                    self.stream.flush()
                    kill_at_boundary(path=str(expected_input), bytes_written=len(partial), total_bytes=len(text))
            def barrier_open(filename, mode='r', *args, **kwargs):
                stream = original_open(filename, mode, *args, **kwargs)
                if mode == 'w' and Path(filename).resolve() == expected_input:
                    return PartialInputWriter(stream)
                return stream
            builtins.open = barrier_open
        elif arguments.kill_at_boundary.endswith('_image_write'):
            import pickle
            original_dump = pickle.dump
            selected_type = {'sim_image_write': SimulationImage,
                             'input_image_write': WorkflowInput,
                             'analyzer_image_write': WorkflowAnalyzer}[arguments.kill_at_boundary]
            class PartialPickleWriter:
                def __init__(self, stream):
                    self.stream = stream
                def __getattr__(self, name):
                    return getattr(self.stream, name)
                def write(self, data):
                    written = self.stream.write(data[:32])
                    self.stream.flush()
                    kill_at_boundary(path=str(Path(self.stream.name).resolve()),
                                     bytes_written=written, total_bytes=len(data))
            def barrier_dump(obj, stream, *args, **kwargs):
                is_target = isinstance(obj, selected_type)
                if arguments.kill_at_boundary == 'sim_image_write':
                    is_target = (isinstance(obj, dict)
                                 and {'identifier', 'timestamps', 'submitted', 'process_id'} <= obj.keys()
                                 and obj['identifier'] == selected.identifier
                                 and Path(stream.name).resolve().parent == Path(selected.imlocdir).resolve())
                if is_target:
                    stream = PartialPickleWriter(stream)
                return original_dump(obj, stream, *args, **kwargs)
            pickle.dump = barrier_dump
        elif arguments.kill_at_boundary == 'copy':
            import shutil
            original_copy2 = shutil.copy2
            asset = Path(manifest['nodes'][0]['asset']).resolve()
            def barrier_copy2(src, dst, *args, **kwargs):
                source = Path(src).resolve()
                if source == asset:
                    destination = Path(dst)
                    if destination.is_dir():
                        destination /= source.name
                    with source.open('rb') as incoming, destination.open('wb') as outgoing:
                        written = outgoing.write(incoming.read(128))
                        outgoing.flush()
                        kill_at_boundary(source=str(source), destination=str(destination.resolve()),
                                         bytes_written=written, total_bytes=source.stat().st_size)
                return original_copy2(src, dst, *args, **kwargs)
            shutil.copy2 = barrier_copy2
        elif arguments.kill_at_boundary in ('before_submit', 'after_submit'):
            original_submit = machine.submit_job
            def barrier_submit(request):
                if request.identifier == 'A' and arguments.kill_at_boundary == 'before_submit':
                    kill_at_boundary(system_id=request.system_id)
                result = original_submit(request)
                if request.identifier == 'A':
                    kill_at_boundary(system_id=request.system_id)
                return result
            machine.submit_job = barrier_submit
        elif arguments.kill_at_boundary == 'analysis':
            original_analyze = WorkflowAnalyzer.analyze
            def barrier_analyze(analyzer):
                result = original_analyze(analyzer)
                if Path(analyzer.result_file).resolve() == selected.result_path():
                    kill_at_boundary(value=analyzer.result['value'])
                return result
            WorkflowAnalyzer.analyze = barrier_analyze
        elif arguments.kill_at_boundary == 'analysis_committed':
            original_analyze = selected.analyze
            def barrier_committed_analysis():
                result = original_analyze()
                kill_at_boundary(analyzed=selected.analyzed)
                return result
            selected.analyze = barrier_committed_analysis
        elif arguments.kill_at_boundary == 'incorporation':
            original_incorporate = WorkflowSimulation.incorporate_result
            def barrier_incorporation(sim, result_name, result, producer):
                original_incorporate(sim, result_name, result, producer)
                if sim.identifier == 'B' and result_name == 'value':
                    kill_at_boundary(producer=producer.identifier, value=result.value)
            WorkflowSimulation.incorporate_result = barrier_incorporation

    manager = ProjectManager()
    manager.add_simulations(list(simulations.values()))
    progress = manager.progress_cascades
    deadline = time.monotonic() + manifest.get('driver_timeout', 120)
    def bounded_progress():
        if time.monotonic() > deadline:
            raise TimeoutError('Workflow driver exceeded its execution deadline')
        progress()
        (root/'driver_reconstructed').write_text(str(os.getpid()))
    manager.progress_cascades = bounded_progress
    manager.run_project(status_only=manifest.get('status_only', False))
    report = {name: {'completed': sim.completed(), 'failed': sim.failed,
                     'setup': sim.setup, 'submitted': sim.submitted,
                     'analyzed': sim.analyzed, 'process_id': sim.process_id}
              for name, sim in simulations.items()}
    (root/'driver_result.json').write_text(json.dumps(report))
    if manifest.get('expect_complete', not nexus_config.generate_only) and not all(item['completed'] for item in report.values()):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
