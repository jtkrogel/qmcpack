#!/usr/bin/env python3
"""Run existing Nexus readers on measured estimator instances."""
import argparse,json
from pathlib import Path
import numpy as np
from nexus.hdfreader import HDFreader
from nexus.developer import obj
from nexus.qmcpack_analyzer_base import QAanalyzer
from nexus.qmcpack_quantity_analyzers import EnergyDensityAnalyzer,StructureFactorAnalyzer,DensityMatricesAnalyzer,SpinDensityAnalyzer
from nexus.observables import MomentumDistributionQMC
p=argparse.ArgumentParser();p.add_argument('file',type=Path);p.add_argument('--energy',default='energy');p.add_argument('--structure',default='sf');p.add_argument('--rdm',default='rdm');p.add_argument('--density',default='density');p.add_argument('--momentum',default='momentum');a=p.parse_args();reader=HDFreader(str(a.file));source=reader.obj;QAanalyzer.method_info=obj(nblocks_exclude=0);results={}
if a.energy in source:
 analyzer=EnergyDensityAnalyzer(a.energy);analyzer.load_data_local(source);analyzer.analyze_local()
 results['energy_fields']=list(analyzer.grids.grid.integral.keys())
if a.structure in source:
 analyzer=StructureFactorAnalyzer(a.structure);analyzer.load_data_local(source);analyzer.analyze_local();results['structure_channels']=list(analyzer.data.keys())
if a.rdm in source:
 analyzer=DensityMatricesAnalyzer(a.rdm);analyzer.load_data_local(source);results['rdm_channels']={name:list(channels.keys()) for name,channels in analyzer.data.items()}
if a.density in source:
 QAanalyzer.run_info=obj(system=obj(structure=obj(axes=np.asarray(source[a.density].cell))),file_prefix=a.file.stem,source_path=str(a.file.parent),input=obj())
 QAanalyzer.method_info.series=0
 analyzer=SpinDensityAnalyzer(a.density);analyzer.load_data_local(source);results['density_channels']=list(analyzer.data.keys())
if a.momentum in source:
 momentum=MomentumDistributionQMC();momentum.read_stat_h5(str(a.file),name=a.momentum);results['momentum_reader']='passed'
print(json.dumps(results,indent=2));reader.hdf.close()
