#!/usr/bin/python3
"""Exercise setup rejection against an actual spinor wavefunction/ParticleSet."""
import argparse,copy,json,os,subprocess
from pathlib import Path
import xml.etree.ElementTree as E
p=argparse.ArgumentParser();p.add_argument('binary',type=Path);p.add_argument('template',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
root=E.parse(a.template).getroot();a.output.mkdir(parents=True,exist_ok=True)
for node in root.iter():
 for attr in ['href','src']:
  if attr in node.attrib:node.set(attr,str((a.template.parent/node.get(attr)).resolve()))
results=[]
for type in ['SpinDensity','PairCorrelation','OneBodyDensityMatrices','EnergyDensity','MomentumDistribution','StructureFactor']:
 for option in ['yes','no']+(['omitted'] if type=='SpinDensity' else []):
  for form in ['attribute','parameter'] if option!='omitted' else ['absent']:
   directory=a.output/(type+'-'+option+'-'+form);directory.mkdir(exist_ok=True)
   r=copy.deepcopy(root);es=r.find('qmcsystem/estimators')
   for q in r.findall('qmc'):
    count=q.find("parameter[@name='crowds']")
    if count is not None:count.text='1'
   target=es.find("estimator[@type='"+type+"']")
   if target is None:
    target=E.SubElement(es,'estimator',type=type,name='negative');E.SubElement(target,'parameter',name='grid').text='2 2 2'
   if form=='attribute':target.set('spin_resolved',option)
   elif form=='parameter':E.SubElement(target,'parameter',name='spin_resolved').text=option
   E.ElementTree(r).write(directory/'input.xml')
   with (directory/'run.log').open('w') as log:
    result=subprocess.run([str(a.binary.resolve()),'input.xml'],cwd=directory,stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),timeout=120)
   text=(directory/'run.log').read_text();ok=result.returncode!=0 and ('spin_resolved' in text or 'SpinDensity: spinor' in text) and not list(directory.glob('*.stat.h5'))
   results.append(dict(type=type,option=option,form=form,exit=result.returncode,pass_setup_rejection=ok));print(results[-1],flush=True)
(a.output/'results.json').write_text(json.dumps(results,indent=2))
if not all(x['pass_setup_rejection'] for x in results):raise AssertionError('setup rejection regression')
