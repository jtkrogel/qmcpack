#!/usr/bin/python3
"""Actual LCAO spinor CI with a closed-form spin-Gram overlap reference."""
import argparse,json,shutil
from pathlib import Path
import xml.etree.ElementTree as E
import numpy as np
p=argparse.ArgumentParser();p.add_argument('directory',type=Path);p.add_argument('--algorithm',default='table_method');p.add_argument('--seed',type=int,default=71);p.add_argument('--blocks',type=int,default=128);p.add_argument('--threads',type=int,default=1);p.add_argument('--periodic-boundary',action='store_true');a=p.parse_args()
source=next((parent for parent in Path(__file__).resolve().parents if (parent/'src/Estimators').is_dir()), Path(__file__).resolve().parents[1]/'qmcpack');a.directory.mkdir(parents=True,exist_ok=True)
shutil.copy(source/'src/QMCWaveFunctions/tests/lcao_spinor.h5',a.directory/'orbitals.h5')
r=E.Element('simulation');project=E.SubElement(r,'project',id='spinor_ci',series='0');E.SubElement(project,'parameter',name='driver_version').text='batched';E.SubElement(r,'random',seed=str(a.seed));sys=E.SubElement(r,'qmcsystem')
cell=E.SubElement(sys,'simulationcell')
for k,v in [('lattice','8 0 0 0 8 0 0 0 8'),('bconds','n n n')]:E.SubElement(cell,'parameter',name=k).text=v
ions=E.SubElement(sys,'particleset',name='ion');g=E.SubElement(ions,'group',name='H',size='1');E.SubElement(g,'parameter',name='charge').text='1';E.SubElement(g,'attrib',name='position',datatype='posArray').text='4 4 4'
e=E.SubElement(sys,'particleset',name='e',spinor='yes');g=E.SubElement(e,'group',name='u',size='1');E.SubElement(g,'parameter',name='charge').text='-1';E.SubElement(g,'attrib',name='position',datatype='posArray').text='4.2 4.1 3.9';E.SubElement(g,'attrib',name='spins',datatype='scalarArray').text='0.37'
w=E.SubElement(sys,'wavefunction',name='psi0',target='e');b=E.SubElement(w,'sposet_builder',name='spinorbuilder',type='molecularorbital',source='ion',href='orbitals.h5',precision='double');E.SubElement(b,'basisset',transform='yes');E.SubElement(b,'sposet',name='myspo',size='2');ds=E.SubElement(w,'determinantset');md=E.SubElement(ds,'multideterminant',optimize='no',spo_0='myspo',algorithm=a.algorithm);dl=E.SubElement(md,'detlist',size='2',type='DETS',nc0='0',ne0='1',nstates='2',cutoff='1e-20');c=np.array([.8+.1j,-.25+.35j]);
for ci,occ in zip(c,['10','01']):E.SubElement(dl,'ci',coeff_real=str(ci.real),coeff_imag=str(ci.imag),occ0=occ)
h=E.SubElement(sys,'hamiltonian',name='h0',type='generic',target='e');E.SubElement(h,'pairpot',type='coulomb',name='ElecIon',source='ion',target='e')
es=E.SubElement(sys,'estimators');E.SubElement(es,'estimator',type='SelfHealingOverlap',name='overlap');ed=E.SubElement(es,'estimator',type='EnergyDensity',name='energy',dynamic='e',static='ion');E.SubElement(ed,'parameter',name='grid').text='2 2 2';E.SubElement(ed,'parameter',name='cell').text='8 0 0 0 8 0 0 0 8';E.SubElement(ed,'parameter',name='corner').text='0 0 0';E.SubElement(es,'estimator',type='PairCorrelation',name='pairs',num_bin='4',rmax='4')
for method,blocks,steps in [('vmc',a.blocks,32),('dmc',64,8),('vmc',16,16)]:
 q=E.SubElement(r,'qmc',method=method,move='pbyp',checkpoint='1')
 for k,v in dict(total_walkers=16,crowds=a.threads,blocks=blocks,steps=steps,warmupsteps=128 if method=='vmc' else 16,timestep=.1 if method=='vmc' else .002,spin_mass=.1,substeps=2 if method=='vmc' else 1).items():E.SubElement(q,'parameter',name=k).text=str(v)
E.indent(r);E.ElementTree(r).write(a.directory/'input.xml')
# phi_i(r,s)=normalized Gaussian(r)*(up_i exp(is)+down_i exp(-is)).
# Integrating ds/(2pi) eliminates unlike spin harmonics exactly. Spatial norm cancels.
u=np.array([.25+.75j,.75+.25j]);d=np.array([-.2+.8j,.8-.2j]);G=np.outer(u.conj(),u)+np.outer(d.conj(),d);reference=G@c/np.vdot(c,G@c).real
(a.directory/'reference.json').write_text(json.dumps(dict(coefficients=[[z.real,z.imag] for z in c],gram=[[[z.real,z.imag] for z in row] for row in G],overlap=[[z.real,z.imag] for z in reference],algorithm=a.algorithm,seed=a.seed,blocks=a.blocks),indent=2))
