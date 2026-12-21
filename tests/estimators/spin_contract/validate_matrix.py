#!/usr/bin/python3
"""Sequential CPU build, execution-mode and spin-observable validation matrix.

Run under the lane CPU mask. Builds use -j2; application rank*thread count is at
most four. Every command, cache, binary/input identity, raw block history and
analysis stays in the supplied lane workspace. Existing completed profiles may
be resumed; existing measurement files are never overwritten.
"""
import argparse,hashlib,json,os,subprocess,sys,time
from pathlib import Path

MODES={'serial':(False,False,1,1),'mpi':(True,False,2,1),
       'omp':(False,True,1,2),'hybrid':(True,True,2,2)}
DEFAULT=['complex-mixed-serial','real-full-serial','real-mixed-mpi','complex-full-hybrid',
         'complex-full-serial','complex-full-mpi','complex-full-omp','complex-mixed-mpi',
         'complex-mixed-omp','complex-mixed-hybrid','real-full-mpi','real-full-omp',
         'real-full-hybrid','real-mixed-serial','real-mixed-omp','real-mixed-hybrid']
p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);p.add_argument('--profile',action='append',choices=DEFAULT)
p.add_argument('--cmake',default='/tmp/qmcpack-cmake3/cmake/data/bin/cmake');p.add_argument('--python',default='/usr/bin/python3')
p.add_argument('--nexus-python',default='/tmp/qmcpack-nexus-venv/bin/python');p.add_argument('--resume',action='store_true');a=p.parse_args()
workspace=a.workspace.resolve();source=workspace/'qmcpack';here=Path(__file__).resolve().parent
assert set(os.sched_getaffinity(0)) <= {4,5,6,7,14,15},'Use the assigned lane CPU mask'
environment=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',OMP_DYNAMIC='false')
revision=subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'],text=True).strip()
progress=workspace/'matrix_progress.json';summary_file=workspace/'matrix_summary.json'
summary=json.loads(summary_file.read_text()) if summary_file.exists() else []
def completed():return sum(row.get('complete',row.get('passed',False)) and row['revision']==revision for row in summary)
def strict_passed():return sum(row.get('passed',False) and row['revision']==revision for row in summary)

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def record(profile,stage,**extra):
    data=dict(profile=profile,stage=stage,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),pid=os.getpid(),revision=revision,**extra)
    progress.write_text(json.dumps(data,indent=2));print(json.dumps(data),flush=True)
def run(profile,stage,command,log,cwd=None,env=None):
    log.parent.mkdir(parents=True,exist_ok=True);record(profile,stage,command=list(map(str,command)),log=str(log))
    with log.open('w') as output:
        process=subprocess.Popen(list(map(str,command)),cwd=cwd or workspace,env=env or environment,stdout=output,stderr=subprocess.STDOUT)
        tick=time.monotonic()
        while process.poll() is None:
            time.sleep(2)
            if time.monotonic()-tick>=45:
                tail=log.read_text(errors='replace').splitlines()[-1:]
                record(profile,stage,command=list(map(str,command)),log=str(log),child_pid=process.pid,last_log_line=tail[0] if tail else '')
                tick=time.monotonic()
    if process.returncode:
        record(profile,'FAILED',failed_stage=stage,exit_code=process.returncode,log=str(log));raise subprocess.CalledProcessError(process.returncode,command)

def helper(profile,script,arguments,log,env=None):run(profile,script,[a.python,here/script,*arguments],log,env=env)

for profile in a.profile or DEFAULT:
    if a.resume and any(row['profile']==profile and row.get('complete',row.get('passed',False)) and row['revision']==revision for row in summary):continue
    flavor,precision,mode=profile.split('-');complex_build=flavor=='complex';mixed=precision=='mixed'
    mpi,omp,ranks,threads=MODES[mode];assert ranks*threads<=4
    build=workspace/'builds'/('complex' if profile=='complex-full-hybrid' else profile)
    logs=workspace/'logs/matrix'/revision[:10]/profile;outputs=workspace/'runs/matrix'/revision[:10]/profile;outputs.mkdir(parents=True,exist_ok=True)
    flags={'QMC_COMPLEX':complex_build,'QMC_MIXED_PRECISION':mixed,'QMC_MPI':mpi,'QMC_OMP':omp}
    command=[a.cmake,'-S',source,'-B',build,'-DCMAKE_BUILD_TYPE=Release','-DBUILD_AFQMC=OFF','-DQMC_GPU=',
             '-DPython3_EXECUTABLE='+a.nexus_python]+['-D'+name+'='+('ON' if value else 'OFF') for name,value in flags.items()]
    if mpi:command+=['-DMPI_CXX_COMPILER_INCLUDE_DIRS=/usr/lib/x86_64-linux-gnu/openmpi/include;/usr/lib/x86_64-linux-gnu/openmpi/include/openmpi',
                     '-DMPI_CXX_LIB_NAMES=mpi','-DMPI_mpi_LIBRARY=/usr/lib/x86_64-linux-gnu/libmpi.so']
    run(profile,'configure',command,logs/'configure.log')
    targets=['qmcpack','test_estimators']+(['test_hamiltonian_ham'] if complex_build else [])
    run(profile,'build',[a.cmake,'--build',build,'-j2','--target',*targets],logs/'build.log')
    binary=build/'bin'/('qmcpack_complex' if complex_build else 'qmcpack')
    tests=build/'src/Estimators/tests';unit=tests/'test_estimators'
    run(profile,'estimator_unit',[unit],logs/'unit.log',cwd=tests/'deterministic-unit_test_estimators-r1-t1')
    mode_environment=dict(environment,OMP_NUM_THREADS=str(threads))
    unit_command=(['mpirun','--bind-to','none','-np',str(ranks),'/usr/bin/taskset','-c',','.join(map(str,sorted(os.sched_getaffinity(0))))] if ranks>1 else [])+[unit,'[spin_contract]']
    run(profile,'mode_unit',unit_command,logs/'mode-unit.log',cwd=tests/'deterministic-unit_test_estimators-r1-t1',env=mode_environment)
    if complex_build:
        ham=build/'src/QMCHamiltonians/tests'
        run(profile,'soc_unit',[ham/'test_hamiltonian_ham','SOECPotential*'],logs/'soc-unit.log',cwd=ham/'deterministic-unit_test_hamiltonian_ham-r1-t1')
        helper(profile,'run_ci_matrix.py',[binary,outputs/'ci','--ranks',ranks,'--threads',threads]+(['--record-mixed-conditioning'] if mixed else []),logs/'ci.log')
    for label,generator in ([('pair','make_spinor_pair.py'),('periodic','make_spinor_periodic.py')] if complex_build else [])+[('collinear','make_collinear.py')]:
        for seed in [71,109]:
            directory=outputs/f'{label}-{seed}'
            if list(directory.glob('*.stat.h5')):raise RuntimeError('Refusing to overwrite measurements: '+str(directory))
            helper(profile,generator,[directory,'--seed',seed,'--blocks',128 if label=='collinear' else 256,'--threads',threads]+(['--periodic-boundary'] if label=='periodic' else []),logs/f'{label}-{seed}-prepare.log')
            helper(profile,'execute.py',[binary,directory,'--ranks',ranks,'--threads',threads],logs/f'{label}-{seed}.log')
            helper(profile,'analyze_collinear.py' if label=='collinear' else 'analyze_spinor_reference.py',[directory],logs/f'{label}-{seed}-analysis.log')
            nexus_environment=dict(environment,PYTHONPATH=str(source/'nexus'))
            if label!='pair':run(profile,'reader',[a.nexus_python,here/'check_readers.py',directory/'spinor_ci.s000.stat.h5']+(['--all-selections'] if label=='collinear' else []),logs/f'{label}-{seed}-reader.log',env=nexus_environment)
    for seed in [71,109]:
        directory=outputs/f'legacy-energy-{seed}'
        helper(profile,'make_legacy_collinear.py',[directory,'--seed',seed,'--blocks',128,'--threads',threads],logs/f'legacy-energy-{seed}-prepare.log')
        helper(profile,'execute.py',[binary,directory,'--ranks',ranks,'--threads',threads],logs/f'legacy-energy-{seed}.log')
        helper(profile,'analyze_legacy_energy.py',[directory],logs/f'legacy-energy-{seed}-analysis.log')
        nexus_environment=dict(environment,PYTHONPATH=str(source/'nexus'))
        run(profile,'legacy_reader',[a.nexus_python,here/'check_legacy_energy_reader.py',directory],logs/f'legacy-energy-{seed}-reader.log',env=nexus_environment)
    if complex_build:
        for seed in [71,109]:
            directory=outputs/f'soc-{seed}'
            helper(profile,'make_soc.py',[directory,'--seed',seed,'--blocks',64,'--threads',threads,'--walkers',4*ranks*threads],logs/f'soc-{seed}-prepare.log')
            helper(profile,'execute.py',[binary,directory,'--ranks',ranks,'--threads',threads],logs/f'soc-{seed}.log')
            helper(profile,'analyze_energy.py',[directory,'--mixed' if mixed else '--full'],logs/f'soc-{seed}-analysis.log')
        helper(profile,'negative_inputs.py',[binary,outputs/'periodic-71/input.xml',outputs/'negative_inputs','--ranks',ranks,'--threads',threads],logs/'negative-inputs.log')
    linked=subprocess.check_output(['ldd',str(binary)],text=True)
    ci=json.loads((outputs/'ci/ci_summary.json').read_text()) if complex_build else []
    limits=[dict(directory=case['directory'],history=history) for case in ci for history in case.get('precision_limits',[])]
    row=dict(profile=profile,revision=revision,flags=flags,ranks=ranks,threads=threads,binary=str(binary),binary_sha256=digest(binary),cache_sha256=digest(build/'CMakeCache.txt'),linked_libraries=linked,outputs=str(outputs),complete=True,passed=not limits,measurement_references_passed=True,precision_limits=limits)
    summary.append(row);summary_file.write_text(json.dumps(summary,indent=2));record(profile,'PASSED' if not limits else 'COMPLETE_WITH_PRECISION_LIMIT',completed=completed(),strict_passed=strict_passed(),history_entries=len(summary))
limited=completed()!=strict_passed()
record('all','COMPLETE_WITH_LIMITATIONS' if limited else 'COMPLETE',completed=completed(),strict_passed=strict_passed(),history_entries=len(summary))
if limited:raise SystemExit(1)
