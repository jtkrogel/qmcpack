#!/usr/bin/python3
"""Prepare an isolated physical collinear compatibility-grid reader case."""
import argparse
import copy
import json
from pathlib import Path
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

p = argparse.ArgumentParser()
p.add_argument('directory', type=Path)
p.add_argument('--seed', type=int, default=71)
p.add_argument('--threads', type=int, default=1)
p.add_argument('--blocks', type=int, default=128)
a = p.parse_args()
root = Path(__file__).resolve().parent
if list(a.directory.glob('*.stat.h5')):
    raise RuntimeError('Refusing to overwrite actual measurements')
subprocess.run([sys.executable, str(root / 'make_collinear.py'),
                str(a.directory), '--seed', str(a.seed), '--blocks', str(a.blocks), '--threads', str(a.threads)], check=True)
simulation = ET.parse(a.directory / 'input.xml').getroot()
simulation.find("qmcsystem/simulationcell/parameter[@name='bconds']").text = 'n n n'
hamiltonian = simulation.find('qmcsystem/hamiltonian')
ET.SubElement(hamiltonian, 'pairpot', type='coulomb', name='ElecElec', source='e', target='e')
ET.SubElement(hamiltonian, 'pairpot', type='coulomb', name='ElecIon', source='ion', target='e')
estimators = simulation.find('qmcsystem/estimators')
for estimator in list(estimators):
    if estimator.get('type') != 'EnergyDensity':
        estimators.remove(estimator)
        continue
    for child in list(estimator):
        if child.tag == 'parameter' and child.get('name') in ('grid', 'dr', 'cell', 'corner', 'center', 'folding'):
            estimator.remove(child)
    points = ET.SubElement(estimator, 'reference_points', coord='cartesian')
    points.text = '\n r1 1 0 0\n r2 0 1 0\n r3 0 0 1\n'
    grid = ET.SubElement(estimator, 'spacegrid', coord='spherical')
    ET.SubElement(grid, 'origin', p1='ion1')
    for index, axis in enumerate(('r', 'phi', 'theta'), 1):
        ET.SubElement(grid, 'axis', p1='r'+str(index), scale='.5', label=axis, grid='0 (.5) 1')
ET.indent(simulation)
ET.ElementTree(simulation).write(a.directory / 'input.xml')
reference = json.loads((a.directory / 'reference.json').read_text())
reference = dict(seed=a.seed,blocks=a.blocks,threads=a.threads,alpha=reference['alpha'],
                 backend='spacegrid_compatibility',radius=.5,
                 kinetic=reference['kinetic'],ee_potential=reference['ee_potential'],
                 ei_potential=reference['ei_potential'],
                 kinetic_per_species=reference['kinetic']/2,
                 species_populations={'u':1,'d':1},
                 hamiltonian='open Coulomb electron-electron and electron-ion',
                 purpose='Physical species allocation, spherical cells, ions, outside and reader')
(a.directory / 'reference.json').write_text(json.dumps(reference,indent=2))
print(a.directory)
