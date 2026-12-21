#!/usr/bin/env python3
"""Run existing Nexus readers on measured estimator instances."""
import argparse,json
from pathlib import Path
from nexus.hdfreader import HDFreader
from nexus.developer import obj
from nexus.qmcpack_analyzer_base import QAanalyzer
from nexus.qmcpack_quantity_analyzers import EnergyDensityAnalyzer,StructureFactorAnalyzer,DensityMatricesAnalyzer
p=argparse.ArgumentParser();p.add_argument('file',type=Path);p.add_argument('--energy',default='energy');p.add_argument('--structure',default='sf');p.add_argument('--rdm',default='rdm');a=p.parse_args();reader=HDFreader(str(a.file));source=reader.obj;QAanalyzer.method_info=obj(nblocks_exclude=0);results={}
if a.energy in source:
 analyzer=EnergyDensityAnalyzer(a.energy);analyzer.load_data_local(source);analyzer.analyze_local()
 results['energy_fields']=list(analyzer.grids.grid.integral.keys())
if a.structure in source:
 analyzer=StructureFactorAnalyzer(a.structure);analyzer.load_data_local(source);analyzer.analyze_local();results['structure_channels']=list(analyzer.data.keys())
if a.rdm in source:
 analyzer=DensityMatricesAnalyzer(a.rdm);analyzer.load_data_local(source);results['rdm_channels']={name:list(channels.keys()) for name,channels in analyzer.data.items()}
print(json.dumps(results,indent=2));reader.hdf.close()
