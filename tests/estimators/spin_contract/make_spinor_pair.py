#!/usr/bin/python3
"""Two-electron coherent spinors with an analytic spatial pair distribution."""
import sys,copy,json,math
from pathlib import Path
import xml.etree.ElementTree as E
import numpy as np,h5py
from scipy.special import erf
from make_spinor_ci import *
# Invoke as make_spinor_pair.py DIR --blocks N --seed S (same CLI as CI generator).
r=E.parse(a.directory/'input.xml').getroot();sysnode=r.find('qmcsystem');electron=sysnode.find("particleset[@name='e']/group");electron.set('size','2');electron.find("attrib[@name='position']").text='0.2 0.1 -0.1 -0.2 -0.1 0.3';electron.find("attrib[@name='spins']").text='.37 1.8'
w=sysnode.find('wavefunction');ds=w.find('determinantset');ds.remove(ds.find('multideterminant'));sl=E.SubElement(ds,'slaterdeterminant');E.SubElement(sl,'determinant',sposet='myspo')
es=sysnode.find('estimators');es.remove(es.find("estimator[@type='SelfHealingOverlap']"));pair=es.find("estimator[@type='PairCorrelation']");pair.set('num_bin','16');pair.set('rmax','2');h=sysnode.find('hamiltonian');E.SubElement(h,'pairpot',type='coulomb',name='ElecElec',source='e',target='e')
# VMC reference is trial-density exact; DMC changes the spatial state and is excluded.
for q in list(r.findall('qmc'))[1:]:r.remove(q)
E.indent(r);E.ElementTree(r).write(a.directory/'input.xml')
with h5py.File(a.directory/'orbitals.h5','r+') as f:
 for name,values in [('eigenset_0',[1,1]),('eigenset_0_imag',[0,0]),('eigenset_1',[0,0]),('eigenset_1_imag',[1,-1])]:f['Super_Twist/'+name][...]=np.array(values)[:,None]/math.sqrt(2)
alpha=2.5;edges=np.linspace(0,2,17);cdf=erf(math.sqrt(alpha)*edges)-2*np.sqrt(alpha/math.pi)*edges*np.exp(-alpha*edges**2);shell=4*math.pi/3*np.diff(edges**3);gofr=np.diff(cdf)/shell
(a.directory/'reference.json').write_text(json.dumps(dict(seed=a.seed,blocks=a.blocks,alpha=alpha,pair=gofr.tolist(),kinetic=3*alpha,ee_potential=2*math.sqrt(alpha/math.pi),ei_potential=-4*math.sqrt(2*alpha/math.pi)),indent=2))
