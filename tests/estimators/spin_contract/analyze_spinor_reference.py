#!/usr/bin/python3
import json,sys,math
from pathlib import Path
import h5py,numpy as np
from analyze_ci import statistics

# This script is separate from analyze_ci's CLI entry point.
for path in map(Path,sys.argv[1:]):
 ref=json.loads((path/'reference.json').read_text());alpha=ref['alpha'];results={}
 with h5py.File(path/'spinor_ci.s000.stat.h5') as f:
  def compare(name,blocks,expected):
   mean,error,tau=statistics(blocks);expected=np.broadcast_to(expected,mean.shape);z=(mean-expected)/np.maximum(error,1e-8)
   results[name]=dict(mean=mean.tolist(),error=error.tolist(),tau_blocks=tau.tolist(),reference=expected.tolist(),z=z.tolist(),pass_6sigma=bool(np.all(abs(z)<6)))
  pair=f['pairs/species/0/0/value'][()]
  # Periodic pair normalization contains V rather than the open-system unit volume.
  periodic='periodic_cell' in ref
  compare('pair',pair,np.array(ref['pair'])*(ref['periodic_cell']**3 if periodic else 1))
  energy=f['energy/species/0/value'][()].sum(axis=1)+f['energy/outside/species/0/value'][()]
  if 'fixed_species' in f['energy']:
   energy[:,2]+=sum(channel['value'][()].sum(axis=1) for channel in f['energy/fixed_species'].values())
  compare('kinetic',energy[:,1],ref['kinetic'])
  if not periodic:compare('potential',energy[:,2],ref['ee_potential']+ref['ei_potential'])
  if periodic:
   k=f['momentum/output_metadata/kpoints'][()];expected=2/ref['periodic_cell']**3*(2*math.pi/alpha)**1.5*np.exp(-np.sum(k*k,axis=1)/(2*alpha));compare('momentum',f['momentum/species/0/value'][()],expected)
   k=f['sf/output_metadata/kpoints'][()];expected=1+np.exp(-np.sum(k*k,axis=1)/(4*alpha));compare('structure',f['sf/species/0/0/value'][()],expected)
   matrix=f['rdm/species/0/value'][()];expected=np.zeros((2,2,2));expected[0,0,0]=expected[1,1,0]=1;compare('rdm',matrix,expected)
 (path/'statistics.json').write_text(json.dumps(results,indent=2));print(path,{key:result['pass_6sigma'] for key,result in results.items()})
 if not all(x['pass_6sigma'] for x in results.values()):raise AssertionError(path)
 if 'periodic_center' in ref:
  with h5py.File(path/'spinor_ci.s000.config.h5') as f:
   positions=f['state_0/walkers'][()];spins=f['state_0/walker_spins'][()]
   initial=np.array([[.2,.1,7.9],[7.8,7.9,.3]])
   lower=int(np.count_nonzero((positions<0)&(initial<1)))
   upper=int(np.count_nonzero((positions>8)&(initial>7)))
   if not lower or not upper:raise AssertionError('No accepted crossings of both periodic faces')
   if not np.all(np.isfinite(spins)):raise AssertionError('Nonfinite arbitrary spin coordinates')
   crossings=dict(lower_face_crossings=lower,upper_face_crossings=upper,min_spin=float(spins.min()),max_spin=float(spins.max()),note='Positions are unwrapped; distance tables use periodic minimum images.')
   (path/'boundary_crossings.json').write_text(json.dumps(crossings,indent=2));print(crossings)
