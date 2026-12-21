#!/usr/bin/python3
"""Actual orthonormal p-shell spinor CI with a zero reference spin derivative."""
import math
import h5py
from make_spinor_ci import *

shutil.copy(source/'src/Estimators/tests/lcao_spinor_p_shell.h5',a.directory/'orbitals.h5')
r=E.parse(a.directory/'input.xml').getroot();system=r.find('qmcsystem')
system.find("particleset[@name='e']/group/attrib[@name='position']").text='4.25 4.25 4.5'
system.find("particleset[@name='e']/group/attrib[@name='spins']").text='0'
system.find('.//sposet').set('size','4');detlist=system.find('.//detlist');detlist.set('nstates','4')
for ci,occupation in zip(detlist,['0010','0001']):ci.set('occ0',occupation)
h=system.find('hamiltonian')
for term in list(h):h.remove(term)
E.SubElement(h,'extpot',type='harmonic_ext',mass='1',frequency='5',center='4 4 4')
es=system.find('estimators');es.remove(es.find("estimator[@type='EnergyDensity']"))
for q in r.findall("qmc[@method='dmc']"):
 q.find("parameter[@name='blocks']").text='128';q.find("parameter[@name='steps']").text='32';q.find("parameter[@name='warmupsteps']").text='128'
return_vmc=r.findall("qmc[@method='vmc']")[-1]
return_vmc.find("parameter[@name='blocks']").text='32';return_vmc.find("parameter[@name='steps']").text='32'
E.indent(r);E.ElementTree(r).write(a.directory/'input.xml')
with h5py.File(a.directory/'orbitals.h5','r+') as f:
 up=f['Super_Twist/eigenset_0'][()]+1j*f['Super_Twist/eigenset_0_imag'][()]
 down=f['Super_Twist/eigenset_1'][()]+1j*f['Super_Twist/eigenset_1_imag'][()]
 up[2]=np.array([.25,-.25+.5j,.5])/math.sqrt(1.25)
 down[2]=np.array([-.25,.25+.5j,.5])/math.sqrt(1.25)
 up[3]=[.5,.5,0];down[3]=[-.5,-.5,0]
 for name,values in [('eigenset_0',up.real),('eigenset_0_imag',up.imag),('eigenset_1',down.real),('eigenset_1_imag',down.imag)]:f['Super_Twist/'+name][...]=values
selected=[2,3];gram=up[selected].conj()@up[selected].T+down[selected].conj()@down[selected].T
np.testing.assert_allclose(gram,np.eye(2),atol=1e-14)
expected=gram@c/np.vdot(c,gram@c).real
reference=json.loads((a.directory/'reference.json').read_text())
reference.update(particles=1,gram=[[[z.real,z.imag] for z in row] for row in gram],overlap=[[z.real,z.imag] for z in expected],expected_energy=12.5,zero_spin_reference=True,orbital_gram='Used spinors 2/3 are orthonormal; reference spin derivative is zero at s=0 and x=y while the full CI derivative is finite.')
(a.directory/'reference.json').write_text(json.dumps(reference,indent=2))
