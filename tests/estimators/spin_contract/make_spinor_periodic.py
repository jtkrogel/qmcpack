#!/usr/bin/python3
import math,json
from pathlib import Path
import xml.etree.ElementTree as E
import numpy as np
from make_spinor_pair import *
r=E.parse(a.directory/'input.xml').getroot();r.find("qmcsystem/simulationcell/parameter[@name='bconds']").text='p p p';sysnode=r.find('qmcsystem');h=sysnode.find('hamiltonian')
for term in list(h):h.remove(term)
if a.periodic_boundary:
 sysnode.find("particleset[@name='ion']/group/attrib[@name='position']").text='0 0 0'
 sysnode.find("particleset[@name='e']/group/attrib[@name='position']").text='.2 .1 7.9 7.8 7.9 .3'
es=sysnode.find('estimators');sf=E.SubElement(es,'estimator',type='StructureFactor',name='sf',target='e',writerho='yes');E.SubElement(sf,'parameter',name='kpoints').text='0 0 0 1 0 0 -1 0 0 0 1 0 0 0 1';E.SubElement(es,'estimator',type='MomentumDistribution',name='momentum',samples='64',kmax='1.0');rdm=E.SubElement(es,'estimator',type='OneBodyDensityMatrices',name='rdm')
for k,v in dict(basis='myspo',integrator='density',samples=32,warmup=32,normalization='numerical',normalization_points=32).items():E.SubElement(rdm,'parameter',name=k).text=str(v)
E.indent(r);E.ElementTree(r).write(a.directory/'input.xml')
ref=json.loads((a.directory/'reference.json').read_text());ref.update(periodic_cell=8,rdm=[[1,0],[0,1]],momentum_formula='2/V * (2*pi/alpha)**1.5 * exp(-k**2/(2*alpha))',structure_formula='1 + exp(-k**2/(4*alpha))');(a.directory/'reference.json').write_text(json.dumps(ref,indent=2))
if a.periodic_boundary:
 ref['periodic_center']=[0,0,0];(a.directory/'reference.json').write_text(json.dumps(ref,indent=2))
