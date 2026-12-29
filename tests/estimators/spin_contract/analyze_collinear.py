#!/usr/bin/python3
import sys,json
from pathlib import Path
import numpy as np,h5py
from analyze_ci import statistics
for directory in map(Path,sys.argv[1:]):
 results={}
 with h5py.File(directory/'spinor_ci.s000.stat.h5') as f:
  for name in ('density','energy','sf','pairs'):
   def arrays(group):
    out={}
    group.visititems(lambda key,value:out.update({key:value[()]})
                     if isinstance(value,h5py.Dataset) and key.endswith('/value') else None)
    return out
   first=arrays(f[name]);second=arrays(f[name+'_second'])
   assert first.keys()==second.keys(),name
   for key in first:
    np.testing.assert_allclose(first[key],second[key],atol=1e-10,rtol=1e-10)
   results[name+'_named_instances']=True
  for i in ('0','1'):
   np.testing.assert_allclose(f[f'density/species/{i}/value'][()].sum(axis=1),1.)
  reference=json.loads((directory/'reference.json').read_text())
  alpha=reference['alpha'];volume=reference['periodic_cell']**3
  physics={}
  k=f['momentum/output_metadata/kpoints'][()]
  total=sum(channel['value'][()] for channel in f['momentum/species'].values())
  matrices=sum(channel['value'][()] for channel in f['rdm/species'].values())
  for name,values,target in (
      ('momentum',total,2/volume*(2*np.pi/alpha)**1.5*np.exp(-np.sum(k*k,axis=1)/(2*alpha))),
      ('rdm',matrices,None),('rdm_sum',f['rdm_sum/sum/value'][()],None)):
   values=values.reshape(len(values),-1)
   mean,error,tau=statistics(values)
   if target is None:
    target=np.zeros_like(mean);target[0]=2
   z=(mean-target)/np.maximum(error,1e-8)
   physics[name]=dict(mean=mean.tolist(),error=error.tolist(),reference=target.tolist(),max_abs_z=float(abs(z).max()))
   assert np.all(abs(z)<6),name
  results['independent_physics']=physics
 (directory/'identities.json').write_text(json.dumps(results,indent=2));print(directory,results)
