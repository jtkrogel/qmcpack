"""Unchanged pre-package engine: genuine Slurm SCF stopped before analysis."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import socket
import sys

import nexus
import machines
import simulation
import project_manager
from nexus import settings, job, run_project, generate_physical_system, generate_pwscf
from machines import Supercomputer

parser=argparse.ArgumentParser()
parser.add_argument('--root',type=Path,required=True)
args=parser.parse_args()
root=args.root.resolve(strict=True)
assert socket.gethostname().startswith('riker')
expected=Path(os.environ['NEXUS_HISTORICAL_SOURCE']).resolve(strict=True)
for module in (nexus,machines,simulation,project_manager):
    assert Path(module.__file__).resolve().is_relative_to(expected),module.__file__
os.chdir(root)

class HistoricalRiker(Supercomputer):
    name             ='workflow_historical_riker'
    requires_account =True
    def pre_process_job(self,request):
        request.queue='batch'
    def post_process_job(self,request):
        request.run_options.add(
                                N        = f'-N {request.nodes}',
                                n        = f'-n {request.processes}',
                                c        = f'-c {request.threads}',
                                cpu_bind = '--cpu-bind=cores'
                                )
    def write_job_header(self,request):
        return ('#!/bin/bash\n#SBATCH --account='+request.account+
                '\n#SBATCH --partition=batch\n#SBATCH --qos=normal\n#SBATCH --nodes=1'+
                '\n#SBATCH --ntasks='+str(request.processes)+
                '\n#SBATCH --cpus-per-task=1\n#SBATCH --mem=2G'+
                '\n#SBATCH --time='+request.sbatch_walltime()+
                '\n#SBATCH --job-name=historical_scf\n#SBATCH --output='+request.outfile+
                '\n#SBATCH --error='+request.errfile+'\n\ncd "$SLURM_SUBMIT_DIR"\n')

machine=HistoricalRiker(128,2,64,2267,1000,'srun','sbatch','squeue','scancel')
settings(
         machine          = machine.name,
         pseudo_dir       = str(root/'pseudos'),
         local_directory  = '.',
         remote_directory = '.',
         runs             = 'runs',
         results          = 'results',
         command_line     = False,
         stages           = ['setup','send_files','submit','get_output'],
         sleep            = 1,
         verbose          = False
         )
binary=Path('/lustre/orion/mat151/scratch/jtkrogel/nexus_workflow_testing/applications/qe-7.5-gcc14-mpich5/bin/pw.x')
assert binary.is_file()
(root/'launchers').mkdir(exist_ok=True)
launcher=root/'launchers/scf'
launcher.write_text('#!/bin/bash\nset -euo pipefail\nprintf "%s %s %s\\n" scf "$SLURM_JOB_ID" "$BASHPID" >> '+shlex.quote(str(root/'application_starts.log'))+'\nexec '+shlex.quote(str(binary))+' "$@"\n')
launcher.chmod(0o700)
module_setup='''source /etc/profile
set -e
module load gcc/14.2.0 mpich/5.0.1 hdf5/1.14.6-mpi fftw/3.3.11-mpi-omp netlib-lapack/3.12.1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
'''
system=generate_physical_system(
        units  = 'A',
        axes   = [[1.785,1.785,0],[0,1.785,1.785],[1.785,0,1.785]],
        elem   = ['C','C'],
        pos    = [[0,0,0],[0.8925,0.8925,0.8925]],
        kgrid  = (1,1,1),
        kshift = (0,0,0),
        C      = 4
        )
scf=generate_pwscf(
        identifier       = 'scf',
        path             = 'diamond/scf',
        job              = job(
                machine = machine.name,
                account = 'mat151',
                queue   = 'batch',
                qos     = 'normal',
                nodes   = 1,
                cores   = 2,
                threads = 1,
                minutes = 15,
                app     = str(launcher),
                presub  = module_setup
                ),
        input_type       = 'generic',
        calculation      = 'scf',
        system           = system,
        pseudos          = ['C.BFD.upf'],
        input_dft        = 'lda',
        ecutwfc          = 40,
        conv_thr         = 1e-7,
        electron_maxstep = 150,
        mixing_beta      = 0.4,
        nosym            = True,
        nogamma          = True,
        prefix           = 'pwscf',
        outdir           = 'pwscf_output'
        )
run_project(scf)
assert scf.finished and scf.got_output and not scf.analyzed and not scf.failed
analyzer=scf.analyzer_type(scf,analyze=True)
energy=float(analyzer.E)
assert math.isfinite(energy) and energy<0
record={'revision':'b87b5be77e782193b0b6d2b041c0b21100a9482d','python':sys.version,
        'source_origins':{m.__name__:m.__file__ for m in (nexus,machines,simulation,project_manager)},
        'boundary':'finished_output_retrieved_before_analysis','scientific_executable_invoked':True,
        'state_files_rewritten':False,'scheduler_id':scf.process_id,'energy_Ry':energy,
        'flags':{name:bool(getattr(scf,name)) for name in ('setup','sent_files','submitted','finished','got_output','analyzed','failed')},
        'binary_sha256':hashlib.sha256(binary.read_bytes()).hexdigest(),'state_files':{}}
original=root/'historical_provenance/original_state';original.mkdir(parents=True)
for path in (root/'runs').rglob('*.p'):
    data=path.read_bytes();relative=path.relative_to(root)
    record['state_files'][str(relative)]={'sha256':hashlib.sha256(data).hexdigest(),'bytes':len(data)}
    target=original/relative;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
(root/'historical_prepared.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(record),flush=True)
