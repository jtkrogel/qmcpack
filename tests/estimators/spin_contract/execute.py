#!/usr/bin/python3
"""Run one bounded lane workload and retain exact build/input identities."""
import argparse,hashlib,json,os,subprocess,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('binary',type=Path);p.add_argument('directory',type=Path);p.add_argument('--input',default='input.xml');p.add_argument('--ranks',type=int,default=1);p.add_argument('--threads',type=int,default=1);a=p.parse_args();assert a.ranks*a.threads<=4
binary=a.binary.resolve();directory=a.directory.resolve();source=next((parent for parent in Path(__file__).resolve().parents if (parent/'src/Estimators').is_dir()), Path(__file__).resolve().parents[1]/'qmcpack');cache=binary.parents[1]/'CMakeCache.txt';env=dict(os.environ,OMP_NUM_THREADS=str(a.threads),OMP_DYNAMIC='false',OMP_PROC_BIND='false',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1');command=([str(binary)] if a.ranks==1 else ['mpirun','--oversubscribe','--bind-to','none','-np',str(a.ranks),str(binary)])+[a.input]
if a.ranks>1:
 mask=','.join(map(str,sorted(os.sched_getaffinity(0))))
 command=['mpirun','--oversubscribe','--bind-to','none','-np',str(a.ranks),'/usr/bin/taskset','-c',mask,str(binary),a.input]
build_options={}
for line in cache.read_text().splitlines():
 if line.startswith(('QMC_COMPLEX:','QMC_MIXED_PRECISION:','QMC_MPI:','QMC_OMP:')):
  name,value=line.split('=',1);build_options[name.split(':')[0]]=value.upper() in ('ON','TRUE','YES','1')
assert a.ranks>=1 and a.threads>=1
assert a.ranks==1 or build_options['QMC_MPI'],'Multiple ranks require an MPI build'
assert a.threads==1 or build_options['QMC_OMP'],'Multiple threads require an OpenMP build'
record=dict(command=command,ranks=a.ranks,threads=a.threads,cpu_mask=os.sched_getaffinity(0),source_head=subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'],text=True).strip(),source_diff_sha256=hashlib.sha256(subprocess.check_output(['git','-C',str(source),'diff','HEAD'])).hexdigest(),binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),input_sha256=hashlib.sha256((directory/a.input).read_bytes()).hexdigest(),cmake_cache_sha256=hashlib.sha256(cache.read_bytes()).hexdigest(),build_options=build_options,runtime_environment={k:env[k] for k in ['OMP_NUM_THREADS','OMP_DYNAMIC','OMP_PROC_BIND','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']});record['cpu_mask']=list(record['cpu_mask']);start=time.monotonic()
with (directory/(a.input+'.log')).open('w') as log:result=subprocess.run(command,cwd=directory,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=3600)
record.update(exit_code=result.returncode,seconds=time.monotonic()-start);(directory/(a.input+'.run.json')).write_text(json.dumps(record,indent=2));print(directory,record['exit_code'],record['seconds'],flush=True);raise SystemExit(result.returncode)
