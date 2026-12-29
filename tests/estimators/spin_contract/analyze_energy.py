#!/usr/bin/python3
import argparse,json
from pathlib import Path
import h5py,numpy as np
p=argparse.ArgumentParser();p.add_argument('directory',type=Path);p.add_argument('--project',default='soc');p.add_argument('--mixed',action='store_true');p.add_argument('--full',action='store_true');a=p.parse_args();results=[]
for hdf in sorted(a.directory.glob(a.project+'.s*.stat.h5')):
 scalar=hdf.with_suffix('').with_suffix('.scalar.dat')
 # stat.h5 -> scalar.dat without altering the series stem.
 scalar=hdf.parent/(hdf.name.removesuffix('.stat.h5')+'.scalar.dat')
 header=scalar.read_text().splitlines()[0].lstrip('#').split();values=np.loadtxt(scalar);values=np.atleast_2d(values);columns={k:values[:,i] for i,k in enumerate(header)}
 with h5py.File(hdf) as f:
  for name in ['energy','energy_window']:
   if name not in f:continue
   ed=f[name]
   total=sum(channel['value'][()].sum(axis=1)+ed[f'outside/species/{index}/value'][()]
             for index,channel in ed['species'].items())
   if 'fixed_species' in ed:
    total[:,2]+=sum(species['value'][()].sum(axis=1) for species in ed['fixed_species'].values())
   np.testing.assert_allclose(total[:,1]+total[:,2],columns['LocalEnergy'],rtol=2e-6 if a.mixed else 2e-8,atol=2e-4 if a.mixed else 1e-5)
   np.testing.assert_allclose(total[:,1],columns['Kinetic'],rtol=2e-6 if a.mixed else 2e-8,atol=2e-4 if a.mixed else 1e-5)
   result=dict(file=str(hdf),instance=name,blocks=len(total),max_energy_error=float(abs(total[:,1]+total[:,2]-columns['LocalEnergy']).max()),max_kinetic_error=float(abs(total[:,1]-columns['Kinetic']).max()),mean_WTV=total.mean(axis=0).tolist())
   if 'SOECP' in columns:
    result['mean_SOECP']=float(columns['SOECP'].mean());result['SOECP_block_error']=float(columns['SOECP'].std(ddof=1)/np.sqrt(len(total)));assert np.any(abs(columns['SOECP'])>1e-8)
   results.append(result)
(a.directory/'conservation.json').write_text(json.dumps(results,indent=2));print(json.dumps(results,indent=2))
