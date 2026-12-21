#!/usr/bin/python3
"""Genuine two-electron spinor CI in a degenerate harmonic-oscillator shell."""
import json,math
import h5py,numpy as np
from make_spinor_ci import *
r=E.parse(a.directory/'input.xml').getroot();system=r.find('qmcsystem');g=system.find("particleset[@name='e']/group");g.set('size','2');g.find("attrib[@name='position']").text='4.2 4.1 3.9 3.8 4.3 4.2';g.find("attrib[@name='spins']").text='.37 1.8';system.find('.//sposet').set('size','4');detlist=system.find('.//detlist');detlist.set('ne0','2');detlist.set('nstates','4')
for ci,occupation in zip(detlist,['1100','0011']):ci.set('occ0',occupation)
h=system.find('hamiltonian')
for term in list(h):h.remove(term)
E.SubElement(h,'extpot',type='harmonic_ext',mass='1',frequency='5',center='4 4 4')
# Keep this estimator fixture away from the existing mixed-precision proposed-
# gradient failure seen with drifted VMC. DMC still uses its usual drift path,
# with longer blocks so diffusion correlations are resolved in block errors.
for q in r.findall('qmc'):
 if q.get('method')=='vmc':E.SubElement(q,'parameter',name='usedrift').text='no'
 else:
  q.find("parameter[@name='steps']").text='32'
  q.find("parameter[@name='warmupsteps']").text='128'
es=system.find('estimators')
for estimator in list(es):
 if estimator.get('type') not in ['SelfHealingOverlap','PairCorrelation']:es.remove(estimator)
 else:
  if estimator.get('type')=='PairCorrelation':estimator.set('num_bin','8');estimator.set('rmax','2')
E.indent(r);E.ElementTree(r).write(a.directory/'input.xml')
up=np.array([[1,0,0],[0,1,0],[0,0,1],[1,0,0]],complex)/math.sqrt(2)
down=np.array([[1j,0,0],[0,-1j,0],[0,0,1],[-1j,0,0]],complex)/math.sqrt(2)
with h5py.File(a.directory/'orbitals.h5','r+') as f:
 f['basisset/atomicBasisSet0/basisGroup0/l'][...]=[1]
 f['basisset/atomicBasisSet0/basisGroup0/n'][...]=[1]
 for name,matrix in [('eigenset_0',up.real),('eigenset_0_imag',up.imag),('eigenset_1',down.real),('eigenset_1_imag',down.imag)]:
  del f['Super_Twist/'+name];f['Super_Twist'].create_dataset(name,data=matrix)
ref=json.loads((a.directory/'reference.json').read_text());coeff=np.array([complex(*z) for z in ref['coefficients']]);expected=coeff/np.vdot(coeff,coeff).real;ref.update(particles=2,orbital_gram='identity: orthogonal Cartesian p orbitals and orthogonal spinors for repeated px',gram=[[[1,0],[0,0]],[[0,0],[1,0]]],overlap=[[z.real,z.imag] for z in expected],expected_energy=25)
from p_shell_pair_reference import pair_reference
ref.update(pair_reference(coeff))
(a.directory/'reference.json').write_text(json.dumps(ref,indent=2))
