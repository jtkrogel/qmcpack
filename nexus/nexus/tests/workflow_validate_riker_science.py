"""Read-only comparison of native reference and recovered/extended workflows."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import pickle
from xml.etree import ElementTree

import h5py
import numpy as np
from nexus.pwscf_input import PwscfInput

parser=argparse.ArgumentParser()
parser.add_argument('--main',type=Path,required=True)
parser.add_argument('--reference',type=Path,required=True)
args=parser.parse_args()
labels=['scf','nscf','converter','vmc_real','vmc_complex','relax','geometry_scf','opt_v2','optimized_vmc_v2']

def cache(root,row,label):
    directory=Path(row['locdir']).relative_to(root)
    with (root/'results'/directory/('sim_'+label)/'analyzer.p').open('rb') as stream:
        return pickle.load(stream)

def coefficients(path):
    return {node.attrib['id']:np.fromstring(node.text,sep=' ')
            for node in ElementTree.parse(path).findall('.//jastrow/correlation/coefficients')}

def validate(root):
    complete=json.loads((root/'all-complete.json').read_text())
    assert set(complete)==set(labels)
    assert all(r['completed'] and not r['failed'] for r in complete.values())
    audit=[line.split() for line in (root/'application_starts.log').read_text().splitlines()]
    counts=Counter(row[0] for row in audit)
    for label in labels:
        rows=[row for row in audit if row[0]==label]
        assert len(rows)==2 and len({row[2] for row in rows})==2
        assert {row[1] for row in rows}=={str(complete[label]['process_id'])}
    extra={label:count for label,count in counts.items() if label not in labels}
    assert extra in ({},{'opt':2}),extra
    report={'root':str(root),'jobs':{name:r['process_id'] for name,r in complete.items()},
            'rank_starts':dict(counts),'preserved_failed_attempts':extra,'qmc':{}}
    scf=cache(root,complete['scf'],'scf')
    report['scf_energy_Ry']=float(scf.energy('Ry'))
    assert math.isfinite(report['scf_energy_Ry']) and report['scf_energy_Ry']<0
    density_paths=[Path(complete[label]['locdir'])/'pwscf_output/pwscf.save/charge-density.hdf5'
                   for label in ('scf','nscf')]
    with h5py.File(density_paths[0],'r') as first,h5py.File(density_paths[1],'r') as second:
        datasets=[]
        first.visititems(lambda name,obj:datasets.append(name) if isinstance(obj,h5py.Dataset) else None)
        assert datasets
        for name in datasets:np.testing.assert_array_equal(first[name][...],second[name][...])
        report['equal_density_datasets']=datasets
    orbital=Path(complete['converter']['locdir'])/'pwscf_output/pwscf.pwscf.h5'
    scf_input=PwscfInput(Path(complete['scf']['locdir'])/complete['scf']['input']).return_structure()
    scf_input.change_units('B')
    with h5py.File(orbital,'r') as data:
        assert int(np.asarray(data['atoms/number_of_atoms'][...]).reshape(-1)[0])==2
        assert int(np.asarray(data['electrons/number_of_electrons'][...]).sum())==8
        assert int(np.asarray(data['electrons/number_of_kpoints'][...]).reshape(-1)[0])==1
        np.testing.assert_allclose(data['supercell/primitive_vectors'][...],scf_input.axes,atol=1e-7)
        report['orbital_groups']=sorted(data.keys())
    report['orbital_sha256']=hashlib.sha256(orbital.read_bytes()).hexdigest()
    for label,blocks in [('vmc_real',64),('vmc_complex',64),('optimized_vmc_v2',16)]:
        row=complete[label]
        builder=ElementTree.parse(Path(row['locdir'])/row['input']).find('.//sposet_builder')
        assert (Path(row['locdir'])/builder.attrib['href']).resolve()==orbital.resolve()
        analyzer=cache(root,row,label)
        values=[]
        for section in analyzer.qmc.values():
            energy=section.scalars.LocalEnergy
            mean,error=float(energy.mean),float(energy.error)
            assert math.isfinite(mean) and math.isfinite(error) and error>=0
            values.append({'mean_Ha':mean,'error_Ha':error})
        assert values
        scalars=list(Path(row['locdir']).glob(label+'.s*.scalar.dat'))
        assert len(scalars)==1
        rows=[line for line in scalars[0].read_text().splitlines() if line.strip() and not line.lstrip().startswith('#')]
        assert len(rows)==blocks,(label,len(rows),blocks)
        report['qmc'][label]={'sections':values,'blocks':len(rows)}
    oracle=cache(root,complete['relax'],'relax').relaxed_structure(units='B')
    received=PwscfInput(Path(complete['geometry_scf']['locdir'])/complete['geometry_scf']['input']).return_structure()
    received.change_units('B')
    assert list(received.elem)==list(oracle.elem)==['C','C']
    np.testing.assert_allclose(received.axes,oracle.axes,atol=1e-7)
    difference=(received.pos-oracle.pos).dot(np.linalg.inv(oracle.axes))
    np.testing.assert_allclose(difference-np.rint(difference),0,atol=1e-7)
    initial=PwscfInput(Path(complete['relax']['locdir'])/complete['relax']['input']).return_structure()
    initial.change_units('B')
    moved=(oracle.pos-initial.pos).dot(np.linalg.inv(oracle.axes))
    assert float(np.max(np.abs(moved-np.rint(moved))))>1e-4
    report['relaxed_positions_bohr']=oracle.pos.tolist()
    report['geometry_scf_energy_Ry']=float(cache(root,complete['geometry_scf'],'geometry_scf').energy('Ry'))
    optimization=cache(root,complete['opt_v2'],'opt_v2').results.optimization
    optimal=Path(complete['opt_v2']['locdir'])/str(optimization.optimal_file)
    producer=coefficients(optimal)
    consumer=coefficients(Path(complete['optimized_vmc_v2']['locdir'])/complete['optimized_vmc_v2']['input'])
    assert producer and producer.keys()==consumer.keys()
    for name in producer:np.testing.assert_allclose(consumer[name],producer[name],rtol=1e-7,atol=1e-9)
    report['selected_optimization_file']=str(optimal)
    report['optimized_jastrow_coefficients']={name:array.tolist() for name,array in producer.items()}
    return report

main=validate(args.main.resolve(strict=True))
reference=validate(args.reference.resolve(strict=True))
assert abs(main['scf_energy_Ry']-reference['scf_energy_Ry'])<1e-6
comparisons={}
for label in ('vmc_real','vmc_complex'):
    a=main['qmc'][label]['sections'][0];b=reference['qmc'][label]['sections'][0]
    tolerance=6*math.sqrt(a['error_Ha']**2+b['error_Ha']**2)+1e-3
    difference=abs(a['mean_Ha']-b['mean_Ha'])
    assert difference<=tolerance,(label,difference,tolerance)
    comparisons[label]={'difference_Ha':difference,'tolerance_Ha':tolerance}
record={'status':'passed','main':main,'reference':reference,'no_jastrow_energy_comparisons':comparisons,
        'optimized_comparison':'Each consumer matches its own selected stochastic optimization result; identical optimized coefficients are not required.'}
(args.main/'reference_comparison.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(record),flush=True)
