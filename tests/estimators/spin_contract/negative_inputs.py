#!/usr/bin/python3
"""Exercise setup rejection against an actual spinor wavefunction/ParticleSet."""
import argparse,copy,hashlib,json,os,subprocess
from pathlib import Path
import xml.etree.ElementTree as E
p=argparse.ArgumentParser();p.add_argument('binary',type=Path);p.add_argument('template',type=Path);p.add_argument('output',type=Path);p.add_argument('--ranks',type=int,default=1);p.add_argument('--threads',type=int,default=1);a=p.parse_args();assert 1<=a.ranks*a.threads<=4 and a.ranks>=1 and a.threads>=1
binary=a.binary.resolve();binary_sha=hashlib.sha256(binary.read_bytes()).hexdigest()
cache=binary.parents[1]/'CMakeCache.txt';build_options={}
for line in cache.read_text().splitlines():
 if line.startswith(('QMC_COMPLEX:','QMC_MIXED_PRECISION:','QMC_MPI:','QMC_OMP:')):
  name,value=line.split('=',1);build_options[name.split(':')[0]]=value.upper() in ('ON','TRUE','YES','1')
assert a.ranks==1 or build_options['QMC_MPI'],'Multiple ranks require an MPI build'
assert a.threads==1 or build_options['QMC_OMP'],'Multiple threads require an OpenMP build'
command=(['mpirun','--oversubscribe','--bind-to','none','-np',str(a.ranks)] if a.ranks>1 else [])+[str(binary),'input.xml']
cpu_mask=sorted(os.sched_getaffinity(0))
if a.ranks>1:command=['mpirun','--oversubscribe','--bind-to','none','-np',str(a.ranks),'/usr/bin/taskset','-c',','.join(map(str,cpu_mask)),str(binary),'input.xml']
environment=dict(os.environ,OMP_NUM_THREADS=str(a.threads),OMP_DYNAMIC='false',OMP_PROC_BIND='false',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
source=next(parent for parent in Path(__file__).resolve().parents if (parent/'src/Estimators').is_dir())
source_head=subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'],text=True).strip()
source_diff=hashlib.sha256(subprocess.check_output(['git','-C',str(source),'diff','HEAD'])).hexdigest()
root=E.parse(a.template).getroot();a.output.mkdir(parents=True,exist_ok=True)
for node in root.iter():
 for attr in ['href','src']:
  if attr in node.attrib:node.set(attr,str((a.template.parent/node.get(attr)).resolve()))
results=[]
for type in ['SpinDensity','PairCorrelation','OneBodyDensityMatrices','EnergyDensity','MomentumDistribution','StructureFactor']:
 for option in ['yes','no']+(['omitted'] if type=='SpinDensity' else []):
  for form in ['attribute','parameter'] if option!='omitted' else ['absent']:
   directory=a.output/(type+'-'+option+'-'+form);directory.mkdir(exist_ok=True)
   if (directory/'run.log').exists() or list(directory.glob('*.stat.h5')):raise RuntimeError('Refusing to overwrite negative-input evidence: '+str(directory))
   r=copy.deepcopy(root);es=r.find('qmcsystem/estimators')
   for q in r.findall('qmc'):
    count=q.find("parameter[@name='crowds']")
    if count is not None:count.text=str(a.threads)
   target=es.find("estimator[@type='"+type+"']")
   if target is None:
    target=E.SubElement(es,'estimator',type=type,name='negative');E.SubElement(target,'parameter',name='grid').text='2 2 2'
   if form=='attribute':target.set('spin_resolved',option)
   elif form=='parameter':E.SubElement(target,'parameter',name='spin_resolved').text=option
   E.ElementTree(r).write(directory/'input.xml')
   with (directory/'run.log').open('w') as log:
    result=subprocess.run(command,cwd=directory,stdout=log,stderr=subprocess.STDOUT,env=environment,timeout=120)
   text=(directory/'run.log').read_text();ok=result.returncode!=0 and ('spin_resolved' in text or 'SpinDensity: spinor' in text) and not list(directory.glob('*.stat.h5'))
   results.append(dict(type=type,option=option,form=form,exit=result.returncode,pass_setup_rejection=ok,command=command,ranks=a.ranks,threads=a.threads,cpu_mask=cpu_mask,build_options=build_options,runtime_environment={key:environment[key] for key in ['OMP_NUM_THREADS','OMP_DYNAMIC','OMP_PROC_BIND','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']},binary_sha256=binary_sha,input_sha256=hashlib.sha256((directory/'input.xml').read_bytes()).hexdigest(),source_head=source_head,source_diff_sha256=source_diff));print(results[-1],flush=True)
(a.output/'results.json').write_text(json.dumps(results,indent=2))
if not all(x['pass_setup_rejection'] for x in results):raise AssertionError('setup rejection regression')
