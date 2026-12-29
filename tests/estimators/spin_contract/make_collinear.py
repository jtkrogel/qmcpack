#!/usr/bin/python3
"""Measure named species channels and a shared-basis sum in one collinear state."""
import copy
from make_spinor_periodic import *
r=E.parse(a.directory/'input.xml').getroot();system=r.find('qmcsystem');particles=system.find("particleset[@name='e']");particles.attrib.pop('spinor');g=particles.find('group');g.set('size','1');g.find("attrib[@name='position']").text='4.2 4.1 3.9';g.remove(g.find("attrib[@name='spins']"));other=copy.deepcopy(g);other.set('name','d');other.find("attrib[@name='position']").text='3.8 3.9 4.3';particles.append(other)
w=system.find('wavefunction');w.find('.//sposet').set('size','1');sl=w.find('.//slaterdeterminant');sl.append(copy.deepcopy(sl[0]));es=system.find('estimators');sd=E.SubElement(es,'estimator',type='SpinDensity',name='density');E.SubElement(sd,'parameter',name='grid').text='2 2 2'
rdm=es.find("estimator[@type='OneBodyDensityMatrices']")
# Duplicate deterministic estimators once to test independent named histories.
for estimator in list(es):
 name=estimator.get('name')
 if estimator.get('type') in ('SpinDensity','EnergyDensity','PairCorrelation','StructureFactor') and not name.endswith('_second'):
  clone=copy.deepcopy(estimator);clone.set('name',name+'_second');es.append(clone)
summed=copy.deepcopy(rdm);summed.set('name','rdm_sum');summed.set('species_summed','yes');es.append(summed)
E.indent(r);E.ElementTree(r).write(a.directory/'input.xml')
