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
from nexus.tests.workflow_support import WorkflowInput, WorkflowSimulation


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--kill-at-boundary', choices=[
        'input_write', 'adoption_member', 'workstation_launch'])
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
