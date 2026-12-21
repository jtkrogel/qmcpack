#!/usr/bin/python3
"""Compare default, explicit yes and explicit no on one actual collinear state."""
import copy
from make_spinor_periodic import *
r=E.parse(a.directory/'input.xml').getroot();system=r.find('qmcsystem');particles=system.find("particleset[@name='e']");particles.attrib.pop('spinor');g=particles.find('group');g.set('size','1');g.find("attrib[@name='position']").text='4.2 4.1 3.9';g.remove(g.find("attrib[@name='spins']"));other=copy.deepcopy(g);other.set('name','d');other.find("attrib[@name='position']").text='3.8 3.9 4.3';particles.append(other)
w=system.find('wavefunction');w.find('.//sposet').set('size','1');sl=w.find('.//slaterdeterminant');sl.append(copy.deepcopy(sl[0]));es=system.find('estimators');sd=E.SubElement(es,'estimator',type='SpinDensity',name='density');E.SubElement(sd,'parameter',name='grid').text='2 2 2'
es.find("estimator[@type='EnergyDensity']").set('ion_points','yes')
rdm=es.find("estimator[@type='OneBodyDensityMatrices']");rdm.find("parameter[@name='normalized']").text='no';E.SubElement(rdm,'parameter',name='normalization_points').text='32'
for estimator in list(es):
 name=estimator.get('name')
 for mode in ['yes','no']:
  clone=copy.deepcopy(estimator);clone.set('name',name+'_'+mode);clone.set('spin_resolved',mode);es.append(clone)
E.indent(r);E.ElementTree(r).write(a.directory/'input.xml')
