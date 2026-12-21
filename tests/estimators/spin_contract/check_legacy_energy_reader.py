#!/usr/bin/python3
"""Validate Nexus legacy energy fields against actual native block histories."""
import argparse,json
from pathlib import Path
import h5py
import numpy as np
from nexus.developer import obj
from nexus.hdfreader import HDFreader
from nexus.numerics import simstats
from nexus.qmcpack_analyzer_base import QAanalyzer
from nexus.qmcpack_quantity_analyzers import EnergyDensityAnalyzer
p=argparse.ArgumentParser();p.add_argument('directory',type=Path);a=p.parse_args()
file=next(a.directory.glob('*.stat.h5'));results={}
QAanalyzer.method_info=obj(nblocks_exclude=0)
QAanalyzer.run_info=obj(type='standalone')
reader=HDFreader(str(file))
with h5py.File(file) as h5:
 for name in ['energy','energy_yes','energy_no']:
  group=h5[name];sg=group['spacegrid1'];nfields=int(np.asarray(sg['nvalues_per_domain' if 'nvalues_per_domain' in sg else 'nvalues_per_domain_']).reshape(-1)[0]);ndomains=int(np.asarray(sg['ndomains']).reshape(-1)[0]);volume=np.asarray(sg['domain_volumes']).reshape(-1)
  values=sg['value'][...].reshape(-1,ndomains,nfields);outside=group['outside/value'][...]
  labels=[x.decode() if isinstance(x,bytes) else str(x) for x in group['fields'][...].reshape(-1)]
  analyzer=EnergyDensityAnalyzer(name);analyzer.info.reordered=True;analyzer.load_data_local(reader.obj);analyzer.analyze_local();grid=analyzer.spacegrids[0]
  fields={'D':values[...,0],'T':values[...,1],'V':values[...,2],'E':values[...,1]+values[...,2]}
  for i in range(3,nfields):fields[labels[i]]=values[...,i]
  for i in range(3,nfields,3):fields[labels[i].removesuffix('_W')+'_E']=values[...,i+1]+values[...,i+2]
  row=dict(fields=labels,nfields=nfields,ndomains=ndomains,domain_volumes=volume.tolist(),outside_weight_range=[float(outside[:,0].min()),float(outside[:,0].max())],missing_fields=[],field_comparisons={})
  for field,blocks in fields.items():
   if field not in grid:
    row['missing_fields'].append(field);continue
   mean,var,error,kappa=simstats(blocks,dim=0)
   observed=grid[field]
   np.testing.assert_allclose(observed.mean,mean/volume,atol=2e-12,rtol=2e-12)
   np.testing.assert_allclose(observed.error,error/volume,atol=2e-12,rtol=2e-12)
   im,iv,ie,ik=simstats(blocks.sum(axis=1))
   np.testing.assert_allclose(grid.integrate_data(field),[im,ie],atol=2e-12,rtol=2e-12)
   column=0 if field=='D' else 1 if field=='T' else 2 if field=='V' else None
   if field=='E':ob=outside[:,1]+outside[:,2]
   elif column is not None:ob=outside[:,column]
   elif field.endswith('_E'):
    start=labels.index(field.removesuffix('_E')+'_W');ob=outside[:,start+1]+outside[:,start+2]
   else:ob=outside[:,labels.index(field)]
   om,ov,oe,ok=simstats(ob)
   np.testing.assert_allclose(analyzer.outside[field].mean,om,atol=2e-12,rtol=2e-12)
   np.testing.assert_allclose(analyzer.outside[field].error,oe,atol=2e-12,rtol=2e-12)
   row['field_comparisons'][field]=dict(max_mean_difference=float(np.max(np.abs(observed.mean-mean/volume))),max_error_difference=float(np.max(np.abs(observed.error-error/volume))),expected_error=(error/volume).tolist(),actual_error=np.asarray(observed.error).tolist())
  row['grid_plus_outside_weight_max_error']=float(np.max(np.abs(values[...,0].sum(axis=1)+outside[:,0]-2)))
  assert not row['missing_fields'],row
  assert 'u_W' not in analyzer.ions
  results[name]=row
reader.hdf.close()
output=a.directory/'legacy_reader_checks.json';output.write_text(json.dumps(results,indent=2));print(json.dumps(results,indent=2))
