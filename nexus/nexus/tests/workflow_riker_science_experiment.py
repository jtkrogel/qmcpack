"""Tiny genuine calculation campaign. Execute only on Riker via its Slurm backend."""
import argparse
import hashlib
import json
import math
import socket
from pathlib import Path
import shlex
import sys

import nexus
from nexus import (settings, job, run_project, generate_physical_system,
                   generate_pwscf, generate_pw2qmcpack, generate_qmcpack, vmc)

parser=argparse.ArgumentParser()
parser.add_argument('--root',type=Path,required=True)
parser.add_argument('--phase',choices=['scf','chain','relax','all'],default='scf')
parser.add_argument('--monitor',action='store_true')
parser.add_argument('--validate-only',action='store_true')
args=parser.parse_args()
if not args.validate_only:
    assert socket.gethostname().startswith('riker'), 'Scientific execution is restricted to Riker'
    assert '/lustre/orion/mat151/scratch/jtkrogel/nexus_workflow_testing/' in str(args.root.resolve())
root=args.root.resolve()
applications=Path('/lustre/orion/mat151/scratch/jtkrogel/nexus_workflow_testing/applications')
module_setup='''source /etc/profile
set -e
module load gcc/14.2.0 mpich/5.0.1 hdf5/1.14.6-mpi fftw/3.3.11-mpi-omp netlib-lapack/3.12.1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
'''
settings(machine='riker',pseudo_dir=str(root/'pseudos'),local_directory=str(root),
         remote_directory=str(root),runs='runs',results='results',sleep=2,
         monitor=args.monitor,command_line=False,quiet=True)
(root/'launchers').mkdir(exist_ok=True)

def request(label,relative):
    binary=applications/relative
    if not args.validate_only: assert binary.is_file(), str(binary)
    wrapper=root/'launchers'/label
    content='#!/bin/bash\nset -euo pipefail\nprintf "%s %s %s\\n" '+shlex.quote(label)+' "$SLURM_JOB_ID" "$BASHPID" >> '+shlex.quote(str(root/'application_starts.log'))+'\nexec '+shlex.quote(str(binary))+' "$@"\n'
    if wrapper.exists():
        assert wrapper.read_text()==content, 'Existing queued-job launcher differs'
    else:
        temporary=wrapper.with_suffix('.tmp')
        temporary.write_text(content)
        temporary.chmod(0o700)
        temporary.replace(wrapper)
    wrapper.chmod(0o700)
    return job(machine='riker',account='mat151',queue='batch',qos='normal',
               nodes=1,cores=2,threads=1,minutes=15,app=str(wrapper),
               presub=module_setup)

system=generate_physical_system(
    units='A',axes=[[1.785,1.785,0],[0,1.785,1.785],[1.785,0,1.785]],
    elem=['C','C'],pos=[[0,0,0],[0.8925,0.8925,0.8925]],
    kgrid=(1,1,1),kshift=(0,0,0),C=4)
common=dict(input_type='generic',input_dft='lda',ecutwfc=40,conv_thr=1e-7,
            electron_maxstep=150,mixing_beta=0.4,nosym=True,nogamma=True,
            prefix='pwscf',outdir='pwscf_output',system=system,pseudos=['C.BFD.upf'])
scf=generate_pwscf(identifier='scf',path='diamond/scf',
                   job=request('scf','qe-7.5-gcc14-mpich5/bin/pw.x'),
                   calculation='scf',**common)
simulations=[scf]
if args.phase in ('chain','all'):
    nscf=generate_pwscf(identifier='nscf',path='diamond/nscf',
                        job=request('nscf','qe-7.5-gcc14-mpich5/bin/pw.x'),
                        calculation='nscf',dependencies=(scf,'charge_density'),**common)
    converter=generate_pw2qmcpack(identifier='converter',path='diamond/nscf',
                 job=request('converter','qe-7.5-gcc14-mpich5/bin/pw2qmcpack.x'),
                 prefix='pwscf',outdir='pwscf_output',write_psir=False,
                 dependencies=(nscf,'orbitals'))
    simulations.extend([nscf,converter])
    for variant,binary in [('real','qmcpack-4.4.0-real-gcc14-mpich5/bin/qmcpack'),
                           ('complex','qmcpack-4.4.0-complex-gcc14-mpich5/bin/qmcpack_complex')]:
        qmc=generate_qmcpack(identifier='vmc_'+variant,path='diamond/vmc_'+variant,
                  job=request('vmc_'+variant,binary),input_type='basic',driver='batched',
                  system=system,pseudos=['C.BFD.xml'],jastrows=[],
                  calculations=[vmc(total_walkers=16,warmupsteps=4,blocks=64,
                                    steps=64,substeps=1,timestep=0.3)],
                  dependencies=(converter,'orbitals'))
        simulations.append(qmc)
if args.phase in ('relax','all'):
    distorted=system.copy()
    distorted.structure.pos[1,0]+=0.05
    relax_common=dict(common)
    relax_common['system']=distorted
    relax=generate_pwscf(identifier='relax',path='diamond/relax',
               job=request('relax','qe-7.5-gcc14-mpich5/bin/pw.x'),
               calculation='relax',ion_dynamics='bfgs',nstep=30,
               forc_conv_thr=5e-3,etot_conv_thr=1e-5,**relax_common)
    geometry_scf=generate_pwscf(identifier='geometry_scf',path='diamond/geometry_scf',
               job=request('geometry_scf','qe-7.5-gcc14-mpich5/bin/pw.x'),
               calculation='scf',dependencies=(relax,'structure'),**common)
    simulations.extend([relax,geometry_scf])
if args.phase=='all':
    optimizer=generate_qmcpack(identifier='opt_v2',path='diamond/opt_v2',
               job=request('opt_v2','qmcpack-4.4.0-real-gcc14-mpich5/bin/qmcpack'),
               input_type='basic',driver='batched',system=system,pseudos=['C.BFD.xml'],
               J2=True,qmc='opt',minmethod='OneShiftOnly',cycles=2,init_cycles=0,
               samples=2048,walkers_per_rank=8,warmupsteps=8,blocks=16,steps=16,
               substeps=1,timestep=0.3,dependencies=(converter,'orbitals'))
    optimized_vmc=generate_qmcpack(identifier='optimized_vmc_v2',path='diamond/optimized_vmc_v2',
               job=request('optimized_vmc_v2','qmcpack-4.4.0-real-gcc14-mpich5/bin/qmcpack'),
               input_type='basic',driver='batched',system=system,pseudos=['C.BFD.xml'],
               J2=True,qmc='vmc',walkers_per_rank=8,warmupsteps=8,blocks=16,steps=4,
               substeps=1,timestep=0.3,
               dependencies=[(converter,'orbitals'),(optimizer,'jastrow')])
    simulations.extend([optimizer,optimized_vmc])
if args.validate_only:
    directory=root/'construction_inputs'
    directory.mkdir(exist_ok=True)
    for sim in simulations:
        sim.input.write(directory/(sim.identifier+'.in'))
    print(json.dumps({'validation_only':True,'nodes':[s.identifier for s in simulations],
                      'source':nexus.__file__}),flush=True)
    raise SystemExit(0)
print(json.dumps({'source':nexus.__file__,'phase':args.phase,'monitor':args.monitor,
                  'expected_nodes':[s.identifier for s in simulations]}),flush=True)
manager=run_project(simulations)
report={s.identifier:{'completed':s.completed(),'failed':s.failed,'process_id':s.process_id,
                       'locdir':s.locdir,'input':s.infile,'output':s.outfile}
        for s in simulations}
(root/(args.phase+('-complete' if args.monitor else '-submitted')+'.json')).write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report),flush=True)
if args.monitor:
    assert all(s.completed() and not s.failed for s in simulations), report
    energy=float(scf.load_analyzer_image().energy('Ry'))
    assert math.isfinite(energy) and energy<0
    records=[line.split() for line in (root/'application_starts.log').read_text().splitlines()]
    for s in simulations:
        starts={record[1] for record in records if record[0]==s.identifier}
        assert starts=={str(s.process_id)}, (s.identifier,starts,s.process_id)
        ranks=[r for r in records if r[0]==s.identifier]
        assert len(ranks)==s.job.processes and len({r[2] for r in ranks})==s.job.processes
    validation={'scf_energy_Ry':energy,'application_job_ids':{s.identifier:s.process_id for s in simulations}}
    if args.phase in ('chain','all'):
        import h5py
        orbital=Path(converter.locdir)/'pwscf_output/pwscf.pwscf.h5'
        with h5py.File(orbital,'r') as data:
            assert all(key in data for key in ('atoms','electrons','supercell'))
            validation['orbital_groups']=sorted(data.keys())
        validation['orbital_sha256']=hashlib.sha256(orbital.read_bytes()).hexdigest()
        for s in [s for s in simulations if s.identifier.startswith('vmc_') or s.identifier=='optimized_vmc_v2']:
            analyzer=s.load_analyzer_image()
            values=[float(q.scalars.LocalEnergy.mean) for q in analyzer.qmc.values()]
            assert values and all(math.isfinite(v) for v in values)
            validation[s.identifier+'_LocalEnergy_Ha']=values
    if args.phase in ('relax','all'):
        import numpy as np
        from nexus.pwscf_input import PwscfInput
        expected=relax.load_analyzer_image().relaxed_structure(units='B')
        expected.change_units('B')
        received=PwscfInput(Path(geometry_scf.locdir)/geometry_scf.infile).return_structure()
        received.change_units('B')
        assert list(expected.elem)==list(received.elem)
        np.testing.assert_allclose(received.axes,expected.axes,atol=1e-7)
        fractional=(received.pos-expected.pos).dot(np.linalg.inv(expected.axes))
        np.testing.assert_allclose(fractional-np.rint(fractional),0,atol=1e-7)
        validation['relaxed_positions_bohr']=expected.pos.tolist()
        validation['geometry_scf_energy_Ry']=float(geometry_scf.load_analyzer_image().energy('Ry'))
    if args.phase=='all':
        from xml.etree import ElementTree
        optimal=Path(optimizer.get_result('jastrow',optimized_vmc).opt_file)
        def coefficients(path):
            values={}
            for row in ElementTree.parse(path).findall('.//jastrow/correlation/coefficients'):
                values[row.attrib['id']]=[float(v) for v in row.text.split()]
            return values
        expected=coefficients(optimal)
        received=coefficients(Path(optimized_vmc.locdir)/optimized_vmc.infile)
        assert expected and received.keys()==expected.keys(),(expected,received)
        import numpy as np
        for name in expected:
            np.testing.assert_allclose(received[name],expected[name],rtol=1e-7,atol=1e-9)
        validation['optimized_jastrow_coefficients']=expected
        validation['optimal_wavefunction_sha256']=hashlib.sha256(optimal.read_bytes()).hexdigest()
    (root/(args.phase+'-validation.json')).write_text(json.dumps(validation,indent=2)+'\n')
    print(json.dumps(validation),flush=True)
