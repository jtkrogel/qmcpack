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

reader=HDFreader(str(a.file))
QAanalyzer.method_info=obj(nblocks_exclude=0,series=0)
results={}
try:
 source=reader.obj
 suffixes=['','_second'] if a.all_selections else ['']
 for suffix in suffixes:
  ed=getattr(a,'energy')+suffix
  if ed in source:
   analyzer=EnergyDensityAnalyzer(ed);analyzer.load_data_local(source);analyzer.analyze_local()
   results[ed]=list(analyzer.species.keys())
  sf=getattr(a,'structure')+suffix
  if sf in source:
   analyzer=StructureFactorAnalyzer(sf);analyzer.load_data_local(source);analyzer.analyze_local()
   results[sf]=list(analyzer.data.keys())
  sd=getattr(a,'density')+suffix
  if sd in source:
   geometry=source[sd].output_metadata
   QAanalyzer.run_info=obj(system=obj(structure=obj(axes=np.asarray(geometry.cell))),
                           file_prefix=a.file.stem,source_path=str(a.file.parent),input=obj())
   analyzer=SpinDensityAnalyzer(sd);analyzer.load_data_local(source)
   results[sd]=list(analyzer.data.keys())
 for name in [a.rdm,a.rdm+'_sum'] if a.all_selections else [a.rdm]:
  if name in source:
   analyzer=DensityMatricesAnalyzer(name);analyzer.load_data_local(source)
   results[name]={kind:list(channels.keys()) for kind,channels in analyzer.data.items()}
 if a.momentum in source:
  momentum=MomentumDistributionQMC();momentum.read_stat_h5(str(a.file),name=a.momentum)
  results[a.momentum]=list(momentum.raw.keys())
finally:
 reader.hdf.close()
print(json.dumps(results,indent=2))
