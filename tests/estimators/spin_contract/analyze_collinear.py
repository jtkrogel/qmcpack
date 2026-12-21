#!/usr/bin/python3
import sys,json
from pathlib import Path
import numpy as np,h5py
from analyze_ci import statistics
for directory in map(Path,sys.argv[1:]):
 results={}
 with h5py.File(directory/'spinor_ci.s000.stat.h5') as f:
  for name in ['density','energy','sf','pairs']:
   def arrays(group):
    out={};group.visititems(lambda key,value:out.update({key:value[()]}) if isinstance(value,h5py.Dataset) and key.endswith(('/value','/values')) else None);return out
   default=arrays(f[name]);yes=arrays(f[name+'_yes']);assert default.keys()==yes.keys(),name
   for key in default:np.testing.assert_allclose(default[key],yes[key],atol=1e-10,rtol=1e-10)
   results[name+'_default_equals_yes']=True
  density=f['density/total/value'][()];np.testing.assert_allclose(density,f['density/u/value'][()]+f['density/d/value'][()],atol=1e-10);np.testing.assert_allclose(density,f['density_no/total/value'][()],atol=1e-10);results['density_sum']=True
  energy=f['energy/grids/grid/value'][()];np.testing.assert_allclose(energy[...,:3],energy[...,3:6]+energy[...,6:9],atol=1e-10);np.testing.assert_allclose(energy[...,:3],f['energy_no/grids/grid/value'][()],atol=1e-10);results['energy_sum']=True
  pairs=f['pairs/gofr_e_0_1/values'][()];np.testing.assert_allclose(pairs,f['pairs_no/gofr_e_total/values'][()],atol=1e-10);results['pair_population_sum']=True
  np.testing.assert_allclose(f['sf/total'][()],f['sf_no/total'][()],atol=1e-10);results['structure_total']=True
  for name in ['momentum','momentum_yes']:
   np.testing.assert_allclose(f[name+'/value'][()],f[name+'/species/0/value'][()]+f[name+'/species/1/value'][()],atol=1e-10)
  results['momentum_sum']=True
  reference=json.loads((directory/'reference.json').read_text())
  alpha=reference['alpha'];volume=reference['periodic_cell']**3
  physics={}
  for name in ['momentum','momentum_yes','momentum_no']:
   k=f[name+'/kpoints'][()]
   expected=2/volume*(2*np.pi/alpha)**1.5*np.exp(-np.sum(k*k,axis=1)/(2*alpha))
   mean,error,tau=statistics(f[name+'/value'][()]);z=(mean-expected)/np.maximum(error,1e-8)
   physics[name]=dict(mean=mean.tolist(),error=error.tolist(),reference=expected.tolist(),max_abs_z=float(abs(z).max()))
   assert np.all(abs(z)<6),name
  for name in ['rdm','rdm_yes','rdm_no']:
   values=f[name+'/number_matrix/total/value'][()];values=values.reshape(len(values),-1)
   mean,error,tau=statistics(values);expected=np.zeros_like(mean);expected[0]=2
   z=(mean-expected)/np.maximum(error,1e-8)
   physics[name]=dict(mean=mean.tolist(),error=error.tolist(),reference=expected.tolist(),max_abs_z=float(abs(z).max()))
   assert np.all(abs(z)<6),name
  results['independent_physics']=physics
 (directory/'identities.json').write_text(json.dumps(results,indent=2));print(directory,results)
