#!/usr/bin/python3
"""Retain total/listener/ion/outside conservation in an actual SO-ECP run."""
import argparse
from pathlib import Path
import xml.etree.ElementTree as E
p=argparse.ArgumentParser();p.add_argument('directory',type=Path);p.add_argument('--blocks',type=int,default=64);p.add_argument('--walkers',type=int,default=4);p.add_argument('--threads',type=int,default=1);p.add_argument('--seed',type=int,default=71);a=p.parse_args();a.directory.mkdir(parents=True,exist_ok=True)
source=Path(__file__).resolve().parents[3];fixture=source/'tests/solids/bccMo_2x1x1_SOREP';r=E.parse(fixture/'det_Mo-vmcbatch-dmcbatch.in.xml').getroot();system=r.find('qmcsystem')
for node in list(r):
 if node.tag in ['particleset','wavefunction','hamiltonian']:r.remove(node);system.append(node)
r.find('project').set('id','soc');r.find('project/parameter').text='batched';r.find('random').set('seed',str(a.seed))
for node in r.iter():
 if node.get('href'):node.set('href',str(fixture/node.get('href')))
for node in r.findall('.//pseudo'):node.set('href',str(source/'tests/pseudopotentials_for_tests/Mo.ccECP.SOREP.xml'))
es=E.SubElement(system,'estimators')
for name in ('energy', 'energy_window'):
 ed=E.SubElement(es,'estimator',type='EnergyDensity',name=name,dynamic='e',static='i')
 E.SubElement(ed,'parameter',name='grid').text='2 2 2'
 if name == 'energy_window':
  E.SubElement(ed,'parameter',name='cell').text='3 0 0 0 3 0 0 0 3'
  E.SubElement(ed,'parameter',name='corner').text='0 0 0'
for q in list(r.findall('qmc')):r.remove(q)
for method,blocks,steps in [('vmc',a.blocks,8),('dmc',32,4)]:
 q=E.SubElement(r,'qmc',method=method,move='pbyp',checkpoint='1')
 for k,v in dict(total_walkers=a.walkers,crowds=a.threads,blocks=blocks,steps=steps,warmupsteps=64 if method=='vmc' else 16,timestep=.15 if method=='vmc' else .005,spin_mass=.1).items():E.SubElement(q,'parameter',name=k).text=str(v)
E.indent(r);E.ElementTree(r).write(a.directory/'input.xml')
