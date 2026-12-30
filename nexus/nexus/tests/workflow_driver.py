"""Fresh-interpreter driver for static workflow recovery investigations."""

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import nexus
from ..machines import Workstation, job
from ..nexus_base import SimStage, nexus_config
from ..project_manager import ProjectManager
from .workflow_support import (
    WorkflowInput, WorkflowSimulation, generic_machine, unfinished_work,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    arguments = parser.parse_args()
    run(arguments.root, arguments.manifest)
#end def main


def run(root, manifest):
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    (root/'driver_environment.json').write_text(json.dumps({
        'nexus': nexus.__file__, 'python': sys.version, 'executable': sys.executable,
    }))
    manifest = json.loads(Path(manifest).read_text())
    if manifest.get('backend') == 'generic_slurm':
        queue = Path(os.environ['NEXUS_TEST_QUEUE'])
        for command in ('sbatch', 'squeue', 'scancel'):
            assert Path(shutil.which(command)) == queue/'bin'/command
        machine = generic_machine()
        identity_status = manifest.get('identity_status', 'complete')
        if identity_status != 'complete':
            from ..submission_recovery import LookupResult, LookupStatus
            machine.lookup_submissions = lambda: LookupResult(
                LookupStatus[identity_status.upper()], message='test optional metadata unavailable')
    else:
        machine = Workstation('workflow_script_ws2', 2, 'mpirun')
    ProjectManager.machine        = machine
    nexus_config.local_directory  = str(root)
    nexus_config.remote_directory = str(root)
    nexus_config.results          = manifest.get('results', nexus_config.results)
    nexus_config.sleep            = 0.01
    nexus_config.quiet            = True
    nexus_config.monitor          = manifest.get('monitor', True)
    nexus_config.generate_only    = manifest.get('generate_only', False)
    nexus_config.timeout          = manifest.get('application_timeout', nexus_config.timeout)
    if 'stages' in manifest:
        nexus_config.stages = SimStage.from_list(manifest['stages'])
    simulations = {}
    for entry in manifest['nodes']:
        label = entry['label']
        simulations[label] = WorkflowSimulation(
            identifier = label,
            path       = entry.get('path', label),
            job        = job(
                    machine = machine.name,
                    cores   = entry.get('cores', 1),
                    serial  = True,
                    local   = entry.get('local', False)
                    ),
            input      = WorkflowInput(label, entry['seed'], root/'events.jsonl',
                                gate = entry.get('gate', ''),
                                fail = entry.get('fail', False)
                                ),
            block      = entry.get('block', False),
            )
    for entry in manifest['nodes']:
        dependencies = [(simulations[item['producer']], *item['results'])
                        for item in entry.get('dependencies', [])]
        simulations[entry['label']].depends(*dependencies)
    for entry in manifest.get('bundles', []):
        from ..bundle import bundle
        label = entry['label']
        assert label not in simulations
        simulations[label] = bundle(
            *[simulations[name] for name in entry['members']],
            identifier = label,
            path       = 'bundle_' + label,
            serial     = entry.get('serial', False)
            )
    layout = {name: {'image': str(Path(sim.imlocdir)/sim.sim_image),
                     'result': str(sim.result_path()) if hasattr(sim, 'result_path') else None,
                     'input': str(Path(sim.locdir)/sim.infile) if sim.infile is not None else None} for name, sim in simulations.items()}
    (root/'layout.json').write_text(json.dumps(layout))

    manager = ProjectManager()
    manager.add_simulations(list(simulations.values()))
    progress = manager.progress_cascades
    deadline = time.monotonic() + manifest.get('driver_timeout', 120)
    def bounded_progress():
        if time.monotonic() > deadline:
            pending = unfinished_work(simulations.values())
            raise TimeoutError(f'Workflow driver timed out\n{pending}')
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
        pending = unfinished_work(simulations.values())
        raise SystemExit(f'Workflow ended with unfinished calculations\n{pending}')
#end def run


if __name__ == '__main__':
    main()
