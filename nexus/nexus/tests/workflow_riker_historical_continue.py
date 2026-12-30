"""Current engine finishes old SCF analysis, then consumes its genuine density."""
import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import shlex
import socket

import h5py
import numpy as np
import nexus
from nexus import settings,job,run_project,generate_physical_system,generate_pwscf

parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True)
args=parser.parse_args();root=args.root.resolve(strict=True)
assert socket.gethostname().startswith('riker')
os.chdir(root)
old=json.loads((root/'historical_prepared.json').read_text())
settings(
         machine          = 'riker',
         pseudo_dir       = str(root/'pseudos'),
         local_directory  = '.',
         remote_directory = '.',
         runs             = 'runs',
         results          = 'results',
         command_line     = False,
         sleep            = 1,
         quiet            = True
         )
binary=Path('/lustre/orion/mat151/scratch/jtkrogel/nexus_workflow_testing/applications/qe-7.5-gcc14-mpich5/bin/pw.x')
module_setup='''source /etc/profile
set -e
module load gcc/14.2.0 mpich/5.0.1 hdf5/1.14.6-mpi fftw/3.3.11-mpi-omp netlib-lapack/3.12.1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
'''
def request(label):
    launcher=root/'launchers'/label
    content='#!/bin/bash\nset -euo pipefail\nprintf "%s %s %s\\n" '+shlex.quote(label)+' "$SLURM_JOB_ID" "$BASHPID" >> '+shlex.quote(str(root/'application_starts.log'))+'\nexec '+shlex.quote(str(binary))+' "$@"\n'
    if launcher.exists():assert launcher.read_text()==content
    else:launcher.write_text(content);launcher.chmod(0o700)
    return job(
               machine = 'riker',
               account = 'mat151',
               queue   = 'batch',
               qos     = 'normal',
               nodes   = 1,
               cores   = 2,
               threads = 1,
               minutes = 15,
               app     = str(launcher),
               presub  = module_setup
               )
system=generate_physical_system(
        units  = 'A',
        axes   = [[1.785,1.785,0],[0,1.785,1.785],[1.785,0,1.785]],
        elem   = ['C','C'],
        pos    = [[0,0,0],[0.8925,0.8925,0.8925]],
        kgrid  = (1,1,1),
        kshift = (0,0,0),
        C      = 4
        )
common=dict(
            input_type       = 'generic',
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
scf=generate_pwscf(identifier='scf',path='diamond/scf',job=request('scf'),calculation='scf',**common)
nscf=generate_pwscf(
                    identifier   = 'nscf',
                    path         = 'diamond/nscf',
                    job          = request('nscf'),
                    calculation  = 'nscf',
                    dependencies = (scf,'charge_density'),
                    **common
                    )
run_project([scf,nscf])
assert all(s.completed() and not s.failed for s in (scf,nscf))
assert scf.process_id==old['scheduler_id']
energy=float(scf.load_analyzer_image().energy('Ry'))
assert math.isfinite(energy) and abs(energy-old['energy_Ry'])<1e-6
records=[line.split() for line in (root/'application_starts.log').read_text().splitlines()]
assert Counter(r[0] for r in records)==Counter(scf=2,nscf=2)
for simulation in (scf,nscf):
    assert {r[1] for r in records if r[0]==simulation.identifier}=={str(simulation.process_id)}
left=Path(scf.locdir)/'pwscf_output/pwscf.save/charge-density.hdf5'
right=Path(nscf.locdir)/'pwscf_output/pwscf.save/charge-density.hdf5'
with h5py.File(left,'r') as a,h5py.File(right,'r') as b:
    datasets=[]
    a.visititems(lambda name,obj:datasets.append(name) if isinstance(obj,h5py.Dataset) else None)
    assert len(datasets)>0
    for name in datasets:np.testing.assert_array_equal(a[name][...],b[name][...])
record={'current_source':nexus.__file__,'old_revision':old['revision'],
        'old_scf_job':scf.process_id,'new_nscf_job':nscf.process_id,
        'scf_energy_Ry':energy,'density_datasets':datasets,
        'application_counts':dict(Counter(r[0] for r in records)),
        'old_analysis_completed_by_current':True,'status':'passed'}
(root/'historical_current_validation.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(record),flush=True)
