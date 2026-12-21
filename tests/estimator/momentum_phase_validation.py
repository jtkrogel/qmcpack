#!/usr/bin/env python3
"""Independent CPU production momentum reference. Requires numpy and h5py.

Generate: python momentum_phase_validation.py generate SOURCE OUT [--real]
Run each OUT/*/input.xml with the same build, then:
Analyze: python momentum_phase_validation.py analyze OUT
The analytic references never use QMCPACK ratios or estimator phase kernels.
"""
import argparse
import itertools
import json
import math
from pathlib import Path
import shutil
import sys
import xml.etree.ElementTree as ET
import h5py
import numpy as np


def replace(f, name, value):
    if name in f:
        del f[name]
    f[name] = value


def generate(source, out, real=False, polarized=False, spinor=False, different_species=False, mixed=False, tiled_pair=False, half_cell=False, filled_shell=False):
    out.mkdir(parents=True, exist_ok=True)
    L = 6.0
    alpha = 0.35
    assert not (real and spinor)
    assert sum((tiled_pair, half_cell, filled_shell, spinor, different_species)) <= 1
    families = ('heg',) if filled_shell else (('spline',) if spinor or different_species or tiled_pair or half_cell else ('heg', 'spline', 'gaussian'))
    cases = itertools.product(families, (1,) if real or tiled_pair or half_cell else (1, -1), (137, 913))
    for family, sign, seed in cases:
        twist = np.array([.5, 0., 0.]) if tiled_pair or half_cell else (np.zeros(3) if real else sign * np.array([0.19, -0.27, 0.11]))
        tag = f'{family}_{sign:+d}_{seed}'
        dest = out / tag
        dest.mkdir(exist_ok=True)
        cart_twist = twist * (2 * np.pi / L)
        if family == 'heg':
            collection = f'''<sposet_collection type="heg"><sposet name="spo" size="{7 if filled_shell else 1}" twist="{' '.join(map(str, twist))}"/></sposet_collection>'''
        elif family == 'spline':
            shutil.copyfile(source / 'tests/solids/diamondC_1x1x1_pp/pwscf.pwscf.h5', dest / 'orbitals.h5')
            with h5py.File(dest / 'orbitals.h5', 'r+') as f:
                replace(f, 'supercell/primitive_vectors', np.eye(3) * L)
                replace(f, 'atoms/number_of_atoms', [1])
                replace(f, 'atoms/positions', np.zeros((1,3)))
                replace(f, 'atoms/species_ids', [0])
                replace(f, 'electrons/number_of_electrons', [1, 1])
                replace(f, 'electrons/kpoint_0/reduced_k', twist)
                # Retain the original generous reciprocal mesh; only the known modes survive.
                gv = f['electrons/kpoint_0/gvectors'][()]
                coeff = np.zeros((len(gv), 2))
                modes = [(0, 0, 0)] if tiled_pair else ([(0, 0, 0), (-1, 0, 0)] if half_cell else ([(1, 0, -1), (-1, 0, 1)] if real else [(1, 0, -1)]))
                for mode in modes:
                    coeff[np.all(gv == mode, axis=1), 0] = 1.0
                assert np.count_nonzero(coeff) == len(modes)
                coeff /= np.linalg.norm(coeff)
                replace(f, 'electrons/kpoint_0/spin_0/state_0/psi_g', coeff)
                replace(f, 'electrons/kpoint_0/spin_0/number_of_states', [1])
                replace(f, 'electrons/kpoint_0/spin_0/eigenvalues', [0.])
                if tiled_pair:
                    replace(f, 'supercell/primitive_vectors', np.diag([3., 6., 6.]))
                    replace(f, 'electrons/number_of_electrons', [1, 0] if polarized else [1, 1])
                    replace(f, 'electrons/number_of_kpoints', [2])
                    replace(f, 'electrons/kpoint_0/reduced_k', [.25, 0., 0.])
                    replace(f, 'electrons/kpoint_0/weight', [.5])
                    f.copy('electrons/kpoint_0', f['electrons'], name='kpoint_1')
                    replace(f, 'electrons/kpoint_1/reduced_k', [-.25, 0., 0.])
                if spinor or different_species:
                    replace(f, 'electrons/number_of_spins', [2])
                    f.copy('electrons/kpoint_0/spin_0', f['electrons/kpoint_0'], name='spin_1')
                    coeff[:] = 0
                    coeff[np.all(gv == [0,1,0], axis=1), 0] = 1.
                    if real:
                        coeff[np.all(gv == [0,-1,0], axis=1), 0] = 1.
                    coeff /= np.linalg.norm(coeff)
                    replace(f, 'electrons/kpoint_0/spin_1/state_0/psi_g', coeff)
            collection = '''<sposet_collection type="bspline" source="ion0" href="orbitals.h5" twistnum="0" meshfactor="1" precision="double"><sposet name="spo" size="1" spindataset="0"/></sposet_collection>'''
            if different_species:
                collection = collection.replace('</sposet_collection>', '<sposet name="spo_d" size="1" spindataset="1"/></sposet_collection>')
        else:
            shutil.copyfile(source / 'tests/solids/diamondC_1x1x1-Gaussian_pp_MSD/MultiDet.h5', dest / 'orbitals.h5')
            with h5py.File(dest / 'orbitals.h5', 'r+') as f:
                replace(f, 'Cell/LatticeVectors', np.eye(3) * L)
                replace(f, 'Super_Twist/Coord', cart_twist.reshape(1,3))
                for name, value in [('numAO',1),('numMO',1),('NbAlpha',1),('NbBeta',1),('NbTotElec',2)]:
                    replace(f, 'parameters/' + name, [value])
                replace(f, 'Super_Twist/eigenset_0', [[1.]])
                replace(f, 'Super_Twist/eigenset_0_imag', [[0.]])
                replace(f, 'Super_Twist/eigenset_unsorted_0', [[1.]])
                replace(f, 'Super_Twist/eigenset_unsorted_0_imag', [[0.]])
                replace(f, 'Super_Twist/eigenval_0', [[0.]])
                b = 'basisset/atomicBasisSet0/'
                replace(f, b + 'NbBasisGroups', [1])
                for i in range(1,5):
                    del f[b + f'basisGroup{i}']
                replace(f, b + 'basisGroup0/NbRadFunc', [1])
                for i in range(1,8):
                    del f[b + f'basisGroup0/radfunctions/DataRad{i}']
                replace(f, b + 'basisGroup0/radfunctions/DataRad0/exponent', [alpha])
                replace(f, b + 'basisGroup0/radfunctions/DataRad0/contraction', [1.])
            collection = f'''<sposet_collection type="MolecularOrbital" source="ion0" href="orbitals.h5" twist="{' '.join(map(str, cart_twist))}" PBCimages="2 2 2" transform="yes"><sposet name="spo" size="1"><occupation mode="ground"/><coefficient size="1" spindataset="0"/></sposet></sposet_collection>'''
        if mixed:
            collection = collection.replace('precision="double"', 'precision="float"')
        xml = f'''<simulation>
<project id="phase" series="0"><parameter name="driver_version">batch</parameter></project>
<random seed="{seed}"/>
<qmcsystem>
<simulationcell><parameter name="lattice">6 0 0 0 6 0 0 0 6</parameter><parameter name="bconds">p p p</parameter><parameter name="LR_dim_cutoff">10</parameter></simulationcell>
<particleset name="ion0"><group name="C" size="1"><parameter name="charge">0</parameter><attrib name="position" datatype="posArray">0 0 0</attrib></group></particleset>
<particleset name="e" random="yes"><group name="u" size="1"><parameter name="charge">-1</parameter><parameter name="mass">1</parameter></group><group name="d" size="1"><parameter name="charge">-1</parameter><parameter name="mass">1</parameter></group></particleset>
<wavefunction name="psi0" target="e">{collection}<determinantset><slaterdeterminant><determinant id="up" group="u" sposet="spo" size="1"/><determinant id="down" group="d" sposet="spo" size="1"/></slaterdeterminant></determinantset></wavefunction>
<hamiltonian name="h0" type="generic" target="e"/>
</qmcsystem>
<qmc method="vmc" move="pbyp"><parameter name="walkers_per_rank">8</parameter><parameter name="crowds">1</parameter><parameter name="warmupsteps">100</parameter><parameter name="blocks">64</parameter><parameter name="steps">16</parameter><parameter name="timestep">0.7</parameter><estimator type="MomentumDistribution" name="momentum" samples="256" kmax="3.2" spin_resolved="yes"/></qmc>
</simulation>'''
        if different_species:
            xml = xml.replace('id="down" group="d" sposet="spo"', 'id="down" group="d" sposet="spo_d"')
        if polarized or spinor:
            xml = xml.replace('<group name="d" size="1"><parameter name="charge">-1</parameter><parameter name="mass">1</parameter></group>', '')
            xml = xml.replace('<determinant id="down" group="d" sposet="spo" size="1"/>', '')
        if spinor:
            xml = xml.replace('<particleset name="e" random="yes">', '<particleset name="e" random="yes" spinor="yes">')
            xml = xml.replace(' spin_resolved="yes"', '')
        if tiled_pair or filled_shell:
            root = ET.fromstring(xml)
            if tiled_pair:
                ions = root.find("./qmcsystem/particleset[@name='ion0']/group")
                ions.set('size', '2')
                ions.find('attrib').text = '0 0 0 3 0 0'
            for group in root.findall("./qmcsystem/particleset[@name='e']/group"):
                group.set('size', '7' if filled_shell else '2')
            collection_node = root.find('./qmcsystem/wavefunction/sposet_collection')
            if tiled_pair:
                collection_node.set('tilematrix', '2 0 0 0 1 0 0 0 1')
            collection_node.find('sposet').set('size', '7' if filled_shell else '2')
            for determinant in root.findall('./qmcsystem/wavefunction/determinantset/slaterdeterminant/determinant'):
                determinant.set('size', '7' if filled_shell else '2')
            xml = ET.tostring(root, encoding='unicode')
        population = 7 if filled_shell else (2 if tiled_pair else 1)
        (dest / 'input.xml').write_text(xml)
        (dest / 'reference.json').write_text(json.dumps(dict(family=family, twist=twist.tolist(), L=L, alpha=alpha, seed=seed, real=real, spinor=spinor, different_species=different_species, tiled_pair=tiled_pair, half_cell=half_cell, filled_shell=filled_shell, spline_precision="float" if mixed else "double", populations=[population] if polarized or spinor else [population, population]),indent=2))


def block_stats(x):
    n = len(x)
    # Conservative standard error: retain maximum over consecutive-block rebinning.
    errors = []
    y = x.copy()
    for _ in range(4):
        errors.append(y.std(axis=0, ddof=1) / math.sqrt(len(y)))
        if len(y) % 2:
            y = y[:-1]
        y = (y[::2] + y[1::2]) / 2
    sem = np.max(errors, axis=0)
    centered = x - x.mean(axis=0)
    den = np.sum(centered ** 2, axis=0)
    rho1 = np.divide(np.sum(centered[1:] * centered[:-1], axis=0), den, out=np.zeros_like(den), where=den>0)
    return x.mean(axis=0), sem, rho1


def analyze(out):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'nexus'))
    from nexus.observables import MomentumDistributionQMC
    results = []
    for dest in sorted(out.glob('*')):
        if not (dest / 'reference.json').exists():
            continue
        ref = json.loads((dest / 'reference.json').read_text())
        with h5py.File(dest / 'phase.s000.stat.h5') as f:
            g = f['momentum']
            # Labels checked independently against the configured physical Bloch twist.
            k = g['kpoints'][()]
            assert k.ndim == 2 and k.shape[1] == 3
            assert np.array_equal(g['species_populations'][()], ref['populations'])
            assert np.allclose(g['twist'][()], ref['twist'], atol=2e-6), 'output twist disagrees with physical Bloch twist'
            assert 'occupation per k' in str(g['normalization'][()])
            integers = (k * ref['L'] / (2*np.pi) - ref['twist'])
            label_error = float(np.max(np.abs(integers - np.rint(integers))))
            ints = np.rint(integers).astype(int)
            assert np.array_equal(ints, g['integer_vectors'][()]), 'integer and Cartesian labels disagree'
            if ref['family'] == 'heg':
                expected = np.all(ints == 0, axis=1).astype(float)
                if ref.get('filled_shell'):
                    candidates = list(itertools.product(range(-2,3), repeat=3))
                    modes = np.array(sorted(candidates, key=lambda n: (float(np.sum((np.array(n) + ref['twist'])**2)), n))[:7])
                    expected = np.any(np.all(ints[:,None,:] == modes[None,:,:], axis=2), axis=1).astype(float) / 7
            elif ref['family'] == 'spline':
                expected = np.all(ints == [1,0,-1], axis=1).astype(float)
                if ref.get('spinor'):
                    expected = .5 * (expected + np.all(ints == [0,1,0], axis=1))
                if ref['real']:
                    expected = .5 * (expected + np.all(ints == [-1,0,1], axis=1))
                if ref.get('tiled_pair') or ref.get('half_cell'):
                    expected = .5 * (np.all(ints == 0, axis=1) + np.all(ints == [-1,0,0], axis=1).astype(float))
            else:
                # Fourier transform of sum_T exp(i t.T) exp(-alpha |r-T|^2).
                allints = np.array(list(itertools.product(range(-12,13), repeat=3)))
                allk = (allints + ref['twist']) * (2*np.pi/ref['L'])
                norm = np.exp(-np.sum(allk**2, axis=1)/(2*ref['alpha'])).sum()
                expected = np.exp(-np.sum(k**2, axis=1)/(2*ref['alpha'])) / norm
            x = g['value'][()]
            mean, sem, rho = block_stats(x)
            population = sum(ref['populations'])
            expected_species = [p * expected for p in ref['populations']]
            if ref.get('different_species'):
                dn = np.all(ints == [0,1,0], axis=1).astype(float)
                if ref['real']:
                    dn = .5 * (dn + np.all(ints == [0,-1,0], axis=1))
                expected_species[1] = dn
            expected_total = sum(expected_species)
            residual = np.abs(mean - expected_total)
            z = residual / np.maximum(sem, 1e-7)
            species_error = 0.
            channel_z = []
            species_sum = np.zeros_like(x)
            for s in range(0 if ref.get('spinor') else len(ref['populations'])):
                sx = g[f'species/{s}/value'][()]
                species_sum += sx
                sm, se, _ = block_stats(sx)
                channel_z.append(float(np.max(np.abs(sm - expected_species[s]) / np.maximum(se,1e-7))))
            species_error = 0. if ref.get('spinor') else float(np.max(np.abs(x - species_sum)))
            reader = MomentumDistributionQMC()
            reader.read_stat_h5(str(dest / 'phase.s000.stat.h5'), name='momentum')
            assert np.allclose(reader.raw.tot.k, k)
            reader_error = float(np.max(np.abs(reader.raw.tot.nk - mean)))
            assert reader_error < 1e-12
            if not ref.get('spinor'):
                assert np.allclose(reader.raw.u.nk, g['species/0/value'][()].mean(axis=0))
                if len(ref['populations']) == 2:
                    assert np.allclose(reader.raw.d.nk, g['species/1/value'][()].mean(axis=0))
            polarization_z = None
            if not ref.get('spinor') and len(ref['populations']) == 2:
                difference = g['species/0/value'][()] - g['species/1/value'][()]
                pm, pe, _ = block_stats(difference)
                assert np.allclose(reader.raw.pol.nk, pm)
                polarization_z = float(np.max(np.abs(pm - (expected_species[0] - expected_species[1])) / np.maximum(pe, 1e-7)))
            peak = int(np.argmax(expected_total))
            result = dict(case=dest.name, blocks=len(x), label_error=label_error,
                max_z=float(z.max()), channel_max_z=channel_z, nexus_reader_max_error=reader_error, polarization_max_z=polarization_z, peak_k=k[peak].tolist(),
                peak_expected=float(expected_total[peak]), peak_mean=float(mean[peak]), peak_sem=float(sem[peak]),
                peak_lag1=float(rho[peak]), species_reconstruction_error=species_error,
                covered_reference_weight=float(expected.sum()),
                passed=bool(label_error < 2e-6 and z.max() < 7 and max(channel_z, default=0) < 7 and species_error < 1e-10 and (polarization_z is None or polarization_z < 7)))
            results.append(result)
    (out / 'analysis.json').write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))
    if not results or not all(r['passed'] for r in results):
        raise SystemExit(1)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='action', required=True)
    g = sub.add_parser('generate'); g.add_argument('source',type=Path); g.add_argument('out',type=Path); g.add_argument('--real',action='store_true'); g.add_argument('--polarized',action='store_true'); g.add_argument('--spinor',action='store_true'); g.add_argument('--different-species',action='store_true'); g.add_argument('--mixed',action='store_true'); g.add_argument('--tiled-pair',action='store_true'); g.add_argument('--half-cell',action='store_true'); g.add_argument('--filled-shell',action='store_true')
    a = sub.add_parser('analyze'); a.add_argument('out',type=Path)
    args = p.parse_args()
    if args.action == 'generate': generate(args.source,args.out,args.real,args.polarized,args.spinor,args.different_species,args.mixed,args.tiled_pair,args.half_cell,args.filled_shell)
    else: analyze(args.out)
