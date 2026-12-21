#!/usr/bin/python3
"""Independent finite-sphere Gaussian/Coulomb references for measured legacy grids."""
import argparse,json,math,sys
from pathlib import Path
import h5py
import numpy as np
from analyze_ci import statistics,arithmetic_context
p=argparse.ArgumentParser();p.add_argument('directory',type=Path);a=p.parse_args()
mixed=arithmetic_context(a.directory)
ref=json.loads((a.directory/'reference.json').read_text());alpha=ref['alpha'];radius=ref['radius'];beta=2*alpha

def probability(r):
 return math.erf(math.sqrt(beta)*r)-2*math.sqrt(beta/math.pi)*r*math.exp(-beta*r*r)
def kinetic(r):
 return 1.5*alpha*probability(r)+4*alpha*alpha*math.sqrt(beta/math.pi)*r**3*math.exp(-beta*r*r)
def electron_ion_integral(r):
 return 2*math.sqrt(beta/math.pi)*(1-math.exp(-beta*r*r))
def electron_pair_integral(r):
 return 2*math.sqrt(beta/math.pi)*(math.erf(math.sqrt(2*beta)*r)/math.sqrt(2)-math.exp(-beta*r*r)*math.erf(math.sqrt(beta)*r))
def electron_potential(r):
 return electron_pair_integral(r)-electron_ion_integral(r)
v_electron_full=2*math.sqrt(alpha/math.pi)-2*math.sqrt(beta/math.pi)
v_ion_full=-2*math.sqrt(beta/math.pi)
results={}
def compare(name,blocks,expected):
 mean,error,tau=statistics(blocks);expected=np.broadcast_to(expected,mean.shape);z=(mean-expected)/np.maximum(error,1e-9)
 results[name]=dict(mean=mean.tolist(),error=error.tolist(),tau_blocks=tau.tolist(),reference=expected.tolist(),z=z.tolist(),pass_6sigma=bool(np.all(abs(z)<6)))
file=next(a.directory.glob('*.stat.h5'))
with h5py.File(file) as h:
 data={}
 for name in ['energy','energy_yes','energy_no']:
  sg=h[name+'/spacegrid1'];nf=int(np.asarray(sg['nvalues_per_domain' if 'nvalues_per_domain' in sg else 'nvalues_per_domain_']).reshape(-1)[0]);nd=int(np.asarray(sg['ndomains']).reshape(-1)[0]);values=sg['value'][...].reshape(-1,nd,nf);outside=h[name+'/outside/value'][...]
  assert nd==8 and nf==(3 if name=='energy_no' else 9)
  assert np.all(np.isfinite(values)) and np.all(np.isfinite(outside))
  data[name]=(values,outside)
  np.testing.assert_allclose(values[...,0].sum(axis=1)+outside[:,0],2,atol=1e-10,rtol=0)
  if nf==9:
   for start in [3,6]:
    np.testing.assert_allclose(values[...,start].sum(axis=1)+outside[:,start],1,atol=1e-10,rtol=0)
   np.testing.assert_allclose(values[...,:3],values[...,3:6]+values[...,6:9],atol=1e-10,rtol=0)
   np.testing.assert_allclose(outside[:,:3],outside[:,3:6]+outside[:,6:9],atol=1e-10,rtol=0)
  compare(name+'/inside_weight',values[...,0].sum(axis=1),2*probability(radius))
  compare(name+'/outside_weight',outside[:,0],2*(1-probability(radius)))
  compare(name+'/inside_kinetic',values[...,1].sum(axis=1),2*kinetic(radius))
  compare(name+'/outside_kinetic',outside[:,1],3*alpha-2*kinetic(radius))
  compare(name+'/total_kinetic',values[...,1].sum(axis=1)+outside[:,1],3*alpha)
  compare(name+'/inside_potential',values[...,2].sum(axis=1),electron_potential(radius))
  compare(name+'/outside_potential',outside[:,2],v_electron_full-electron_potential(radius))
  compare(name+'/electron_potential',values[...,2].sum(axis=1)+outside[:,2],v_electron_full)
  ions=h[name+'/ions/value'][...]
  np.testing.assert_allclose(ions[...,0],1,atol=1e-10,rtol=0)
  np.testing.assert_allclose(ions[...,1],0,atol=1e-10,rtol=0)
  compare(name+'/ion_potential',ions[...,2].sum(axis=1),v_ion_full)
  compare(name+'/full_energy',values[...,1:3].sum(axis=(1,2))+outside[:,1:3].sum(axis=1)+ions[...,1:3].sum(axis=(1,2)),3*alpha+v_electron_full+v_ion_full)
  pbin=np.repeat(np.diff([0,probability(radius/2),probability(radius)])/4,4)
  tbin=np.repeat(np.diff([0,kinetic(radius/2),kinetic(radius)])/4,4)
  compare(name+'/voxel_weight',values[...,0],2*pbin)
  compare(name+'/voxel_kinetic',values[...,1],2*tbin)
  vbin=np.repeat(np.diff([0,electron_potential(radius/2),electron_potential(radius)])/4,4)
  compare(name+'/voxel_potential',values[...,2],vbin)
  volumes=np.asarray(sg['domain_volumes']).reshape(-1)
  expected_volumes=np.repeat(np.diff([0,4*math.pi/3*(radius/2)**3,4*math.pi/3*radius**3])/4,4)
  np.testing.assert_allclose(volumes,expected_volumes,atol=1e-12,rtol=1e-12)
  if nf==9:
   for start,label in [(3,'u'),(6,'d')]:
    compare(name+'/'+label+'_voxel_weight',values[...,start],pbin)
    compare(name+'/'+label+'_voxel_kinetic',values[...,start+1],tbin)
    compare(name+'/'+label+'_voxel_potential',values[...,start+2],vbin/2)
    compare(name+'/'+label+'_potential',values[...,start+2].sum(axis=1)+outside[:,start+2],v_electron_full/2)
 for (v,o) in data.values():
  np.testing.assert_allclose(v[...,:3],data['energy'][0][...,:3],atol=1e-10,rtol=0)
  np.testing.assert_allclose(o[:,:3],data['energy'][1][:,:3],atol=1e-10,rtol=0)
 scalar=next(a.directory.glob('*.scalar.dat'));header=scalar.read_text().splitlines()[0].lstrip('#').split();values=np.loadtxt(scalar)
 grid,outside=data['energy']
 total=grid[...,1:3].sum(axis=(1,2))+outside[:,1:3].sum(axis=1)+h['energy/ions/value'][...,1:3].sum(axis=(1,2))
 np.testing.assert_allclose(total,values[:,header.index('LocalEnergy')],atol=2e-4 if mixed else 1e-7,rtol=2e-6 if mixed else 1e-8)
 assert np.count_nonzero(outside[:,0])==len(outside)
(a.directory/'statistics.json').write_text(json.dumps(results,indent=2));print('Physical references:',len(results),'max z',max(float(np.max(np.abs(r['z']))) for r in results.values()))
assert all(r['pass_6sigma'] for r in results.values())
