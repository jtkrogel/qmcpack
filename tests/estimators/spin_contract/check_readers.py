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
p=argparse.ArgumentParser();p.add_argument('file',type=Path);p.add_argument('--energy',default='energy');p.add_argument('--structure',default='sf');p.add_argument('--rdm',default='rdm');p.add_argument('--density',default='density');p.add_argument('--momentum',default='momentum');p.add_argument('--all-selections',action='store_true');a=p.parse_args()

def check_selection(suffix):
 names={key:getattr(a,key)+suffix for key in ['energy','structure','rdm','density','momentum']}
 reader=HDFreader(str(a.file));source=reader.obj;QAanalyzer.method_info=obj(nblocks_exclude=0);results={}
 try:
  if a.all_selections:
   missing=[name for name in names.values() if name not in source]
   if missing:raise AssertionError('Missing named collinear reader instances: '+str(missing))
  if names['energy'] in source:
   analyzer=EnergyDensityAnalyzer(names['energy']);analyzer.load_data_local(source);analyzer.analyze_local()
   results['energy_fields']=list(analyzer.grids.grid.integral.keys())
  if names['structure'] in source:
   analyzer=StructureFactorAnalyzer(names['structure']);analyzer.load_data_local(source);analyzer.analyze_local();results['structure_channels']=list(analyzer.data.keys())
  if names['rdm'] in source:
   analyzer=DensityMatricesAnalyzer(names['rdm']);analyzer.load_data_local(source);results['rdm_channels']={name:list(channels.keys()) for name,channels in analyzer.data.items()}
  if names['density'] in source:
   QAanalyzer.run_info=obj(system=obj(structure=obj(axes=np.asarray(source[names['density']].cell))),file_prefix=a.file.stem,source_path=str(a.file.parent),input=obj())
   QAanalyzer.method_info.series=0
   analyzer=SpinDensityAnalyzer(names['density']);analyzer.load_data_local(source);results['density_channels']=list(analyzer.data.keys())
  if names['momentum'] in source:
   momentum=MomentumDistributionQMC();momentum.read_stat_h5(str(a.file),name=names['momentum']);results['momentum_reader']='passed'
  return results
 finally:reader.hdf.close()

results={name:check_selection(suffix) for name,suffix in [('default',''),('yes','_yes'),('no','_no')]} if a.all_selections else check_selection('')
print(json.dumps(results,indent=2))
