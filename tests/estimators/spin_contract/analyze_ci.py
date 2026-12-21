#!/usr/bin/python3
import json,sys
from pathlib import Path
import h5py,numpy as np

def statistics(x):
    x=np.asarray(x);n=len(x);mean=x.mean(0);center=x-mean
    variance=np.mean(center**2,axis=0);tau=np.ones_like(mean)
    for lag in range(1,min(n//4,32)):
        rho=np.mean(center[:-lag]*center[lag:],axis=0)/np.maximum(variance,1e-30)
        if np.all(rho<=0):break
        tau+=2*np.maximum(rho,0)
    error=np.sqrt(variance*tau/(n-1));return mean,error,tau

if __name__ == '__main__':
 results=[]
 for path in map(Path,sys.argv[1:]):
     ref=json.loads((path/'reference.json').read_text());expected=np.array(ref['overlap'])
     for filename in sorted(path.glob('*.stat.h5')):
         with h5py.File(filename) as f:
             x=f['overlap/value'][()].reshape(-1,2,2);mean,error,tau=statistics(x)
             z=(mean-expected)/np.maximum(error,1e-10)
             scalar=filename.parent/(filename.name.removesuffix('.stat.h5')+'.scalar.dat')
             header=scalar.read_text().splitlines()[0].lstrip('#').split()
             energy=np.atleast_2d(np.loadtxt(scalar))[:,header.index('LocalEnergy')]
             if len(energy)!=len(x) or not np.all(np.isfinite(energy)):
                 raise AssertionError('CI scalar energy is nonfinite or block histories differ')
             energy_info=dict(mean_energy=float(energy.mean()))
             if 'expected_energy' in ref:
                 error_energy=float(np.max(abs(energy-ref['expected_energy'])))
                 if error_energy>1e-2:
                     raise AssertionError('harmonic-shell CI is not the expected exact eigenstate')
                 energy_info.update(reference_energy=ref['expected_energy'],max_energy_error=error_energy)
             if ref.get('particles',1)==1:
                 pair=f['pairs/gofr_e_total/values'][()]
                 if np.any(pair):raise AssertionError('one-electron self-pair contribution')
             entry=dict(path=str(filename),blocks=len(x),mean=mean.tolist(),error=error.tolist(),tau_blocks=tau.tolist(),reference=expected.tolist(),z=z.tolist(),pass_6sigma=bool(np.all(abs(z)<6)))
             entry.update(energy_info)
             if 'pair' in ref:
                 pair=f['pairs/gofr_e_total/values'][()]
                 pm,pe,pt=statistics(pair);pz=(pm-np.array(ref['pair']))/np.maximum(pe,1e-10)
                 entry.update(pair_mean=pm.tolist(),pair_error=pe.tolist(),pair_tau_blocks=pt.tolist(),pair_z=pz.tolist())
                 entry['pass_6sigma']=entry['pass_6sigma'] and bool(np.all(abs(pz)<6))
             results.append(entry)
 print(json.dumps(results,indent=2))
 if not all(r['pass_6sigma'] for r in results):sys.exit(1)
