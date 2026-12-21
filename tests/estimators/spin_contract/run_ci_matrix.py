#!/usr/bin/python3
"""Sequential physical CI, restart and statistical-reference validation."""
import argparse,json,subprocess,sys
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('binary',type=Path);p.add_argument('output',type=Path);p.add_argument('--ranks',type=int,default=1);p.add_argument('--threads',type=int,default=1);p.add_argument('--blocks',type=int,default=128);a=p.parse_args();assert a.ranks*a.threads<=4
here=Path(__file__).resolve().parent;summary=[]
def call(script,*arguments):subprocess.run([sys.executable,str(here/script),*map(str,arguments)],check=True)
for particles,generator,variant in [(1,'make_spinor_ci.py','ci1'),(1,'make_spinor_p_ci.py','ci1p'),(2,'make_twoelectron_ci.py','ci2')]:
 for algorithm in ['table_method','precomputed_table_method','adjoint']:
  for seed in [71,109]:
   directory=a.output/f'{variant}-{algorithm}-{seed}'
   if list(directory.glob('*.stat.h5')):raise RuntimeError('Refusing to overwrite completed measurements: '+str(directory))
   call(generator,directory,'--algorithm',algorithm,'--seed',seed,'--blocks',a.blocks,'--threads',a.threads)
   call('execute.py',a.binary,directory,'--ranks',a.ranks,'--threads',a.threads)
   call('make_restart.py',directory,'--ranks',a.ranks)
   call('execute.py',a.binary,directory,'--ranks',a.ranks,'--threads',a.threads,'--input','restart.xml')
   result=subprocess.run([sys.executable,str(here/'analyze_ci.py'),str(directory)],capture_output=True,text=True)
   (directory/'statistics.json').write_text(result.stdout);(directory/'analysis.log').write_text(result.stderr);result.check_returncode()
   rows=json.loads(result.stdout);summary.append(dict(directory=str(directory),particles=particles,variant=variant,algorithm=algorithm,seed=seed,max_abs_z=max([abs(z) for row in rows for component in row['z'] for z in component]+[abs(z) for row in rows for z in row.get('pair_z',[])]),blocks=[row['blocks'] for row in rows]))
   (a.output/'ci_summary.json').write_text(json.dumps(summary,indent=2));print(summary[-1],flush=True)
