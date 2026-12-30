"""Output schema regressions for CPU batched estimators."""
import h5py
import numpy as np
import pytest

from ..developer import obj
from ..hdfreader import HDFgroup
from ..qmcpack_analyzer_base import QAanalyzer
from ..qmcpack_quantity_analyzers import (
    DensityMatricesAnalyzer, EnergyDensityAnalyzer, HDFAnalyzer, SpinDensityAnalyzer, StructureFactorAnalyzer,
)
from ..estimator_hdf import decode_hdf_string, read_density_matrices, read_estimator_instances
from ..numerics import simstats


def group(**fields):
    result = HDFgroup()
    result.update(**fields)
    return result


@pytest.mark.parametrize('legacy_groups', [False, True])
def test_structure_factor_blocks_exclude_static_metadata(monkeypatch, legacy_groups):
    blocks = np.array([[1., 3.], [2., 4.], [4., 6.]])
    payload = group(kpoints=group(value=np.zeros((2, 3))),
                    species_populations=np.array([2, 1]),
                    species_names=np.array(['u', 'd']),
                    sfk_e_e=group(value=blocks.copy()) if legacy_groups else blocks.copy(),
                    rhok_e=group(value=blocks[..., None].copy()) if legacy_groups else blocks[..., None].copy())
    source = obj(measured=payload)
    analyzer = StructureFactorAnalyzer('measured')
    monkeypatch.setattr(QAanalyzer, 'method_info', obj(nblocks_exclude=1))
    analyzer.load_data_local(source)
    assert 'measured' not in source
    assert set(analyzer.data.keys()) == {'sfk_e_e', 'rhok_e'}
    assert 'kpoints' in analyzer.metadata
    analyzer.analyze_local()
    np.testing.assert_allclose(analyzer.sfk_e_e.mean, [3., 5.])
    # Ensemble operations must see block arrays wrapped in HDFgroup, too.
    analyzer.data.normalize(2)
    np.testing.assert_allclose(analyzer.data.sfk_e_e.value, blocks / 2)


@pytest.mark.parametrize('resolved', [False, True])
@pytest.mark.parametrize('grouped,writerho', [(True, True), (True, False), (False, True)])
def test_structure_factor_reconstructs_independent_blocks(resolved, grouped, writerho):
    scale = np.array([[1., 2.], [3., 4.]])
    if resolved:
        power_labels = ['pair_0_0_real', 'pair_0_1_real', 'pair_0_1_imag', 'pair_1_1_real']
        power = [4, -1, 2, 5]
        density_labels = ['density_0_real', 'density_0_imag', 'density_1_real', 'density_1_imag']
        density = [2, -1, 3, 4]
    else:
        power_labels = ['total_power']
        power = [7]
        density_labels = ['density_total_real', 'density_total_imag']
        density = [5, 3]

    def history(rows, labels):
        return group(value=scale[:, None, :] * np.array(rows)[None, :, None],
                     value_components=np.array(labels, dtype='S'))

    payload = group(species_populations=np.array([2, 1]),
                    rhok_ion=np.array([[[1., 2.]], [[2., 1.]]]))
    if grouped:
        payload.sofk = history(power, power_labels)
        if writerho:
            payload.rho = history(density, density_labels)
    else:
        payload.update(**history(power + density, power_labels + density_labels))
    if resolved:
        payload.species_pair_indices = np.array([[0, 0], [0, 1], [1, 1]])
    analyzer = StructureFactorAnalyzer('measured')
    analyzer.load_data_local(obj(measured=payload))
    np.testing.assert_array_equal(analyzer.data.sfk_e_e.value, 7 * scale)
    np.testing.assert_allclose(analyzer.data.total.value, 7 * scale / 3)
    np.testing.assert_array_equal(analyzer.metadata.sfk_ion_ion, [18.])
    assert ('rhok_e' in analyzer.data) == writerho
    assert ('species_rho' in analyzer.data) == (writerho and resolved)
    if writerho:
        np.testing.assert_array_equal(analyzer.data.rhok_e.value, scale[..., None] * [5., 3.])
    if resolved:
        np.testing.assert_array_equal(analyzer.data.species_pair.value[:, 0, ...],
                                      scale[..., None] * [4., 0.])
        np.testing.assert_array_equal(analyzer.data.species_pair.value[:, 1, ...],
                                      scale[..., None] * [-1., 2.])
        if writerho:
            np.testing.assert_array_equal(analyzer.data.species_rho.value[:, 1, ...],
                                          scale[..., None] * [3., 4.])


def test_versioned_structure_factor_species_pairs(monkeypatch):
    scale = np.array([[1., 2.], [3., 4.]])
    payload = group(
        output_metadata=group(schema_version=0, species=group(**{
            '0': group(name='u', population=2), '1': group(name='d', population=1)})),
        species=group(**{
            '0': group(**{'0': group(value=4 * scale), '1': group(value=scale[..., None] * [-1., 2.])}),
            '1': group(**{'1': group(value=5 * scale)})}),
        rho=group(species=group(**{
            '0': group(value=scale[..., None] * [2., -1.]),
            '1': group(value=scale[..., None] * [3., 4.])})),
        fixed_species=group(**{'0': group(rho=group(value=np.array([[3., 3.], [1., 0.]])))}))
    analyzer = StructureFactorAnalyzer('measured')
    monkeypatch.setattr(QAanalyzer, 'method_info', obj(nblocks_exclude=0))
    analyzer.load_data_local(obj(measured=payload))
    analyzer.analyze_local()
    np.testing.assert_array_equal(analyzer.data.sfk_e_e.value, 7 * scale)
    np.testing.assert_allclose(analyzer.data.total.value, 7 * scale / 3)
    np.testing.assert_array_equal(analyzer.data.rhok_e.value, scale[..., None] * [5., 3.])
    np.testing.assert_array_equal(analyzer.data.species_pair.value[:, 1, ...], scale[..., None] * [-1., 2.])
    np.testing.assert_array_equal(analyzer.metadata.sfk_ion_ion, [18., 1.])


def test_structure_factor_legacy_total_only():
    source = obj(measured=group(value=np.ones((3, 2)), value_squared=np.ones((3, 2))))
    analyzer = StructureFactorAnalyzer('measured')
    analyzer.load_data_local(source)
    assert set(analyzer.data.keys()) == {'total'}
    np.testing.assert_array_equal(analyzer.data.total.value, np.ones((3, 2)))


def energy_metadata(grid, **species):
    return group(type='EnergyDensity', name='energy', schema_version=np.array(0),
                 representation='cartesian_histogram', grid=np.asarray(grid), cell=np.eye(3),
                 corner=np.zeros(3), boundary_conditions=np.array(['open'] * 3),
                 length_units='Bohr', voxel_order='c_order', reference_voxel_volume=1. / np.prod(grid),
                 species=group(**species))


def energy_fields(blocks):
    return group(**{name: group(value=blocks[..., i].copy())
                    for i, name in enumerate(('weight', 'kinetic', 'potential'))})


def test_direct_energy_density_uses_plain_grid_fields_and_covariant_integrals(monkeypatch):
    blocks = np.array([[[1.,2.,3.],[1.,4.,5.]],
                       [[1.,3.,4.],[1.,5.,6.]],
                       [[1.,4.,5.],[1.,6.,7.]]])
    metadata = energy_metadata([2,1,1], **{'0': group(name='u', population=np.array(2))})
    metadata.fixed_species = group(**{'0': group(name='C', population=np.array(1))})
    payload = group(output_metadata=metadata,
                    species=group(**{'0': energy_fields(blocks)}),
                    outside=group(species=group(**{'0': energy_fields(np.zeros((3,1,3)))})),
                    fixed_species=group(**{'0': group(potential=group(value=np.full((3,1), 10.)))}))
    source = obj(energy=payload)
    analyzer = EnergyDensityAnalyzer('energy')
    monkeypatch.setattr(QAanalyzer, 'method_info', obj(nblocks_exclude=1))
    analyzer.load_data_local(source)
    assert not source
    analyzer.analyze_local()
    result = analyzer.species['0']
    np.testing.assert_allclose(result.W.mean, np.ones((2,1,1)))
    np.testing.assert_allclose(result.E.mean.ravel(), [8.,12.])
    assert result.integral.E.mean == 20.
    assert result.integral.T.mean == 9.
    assert analyzer.fixed_species['0'].integral.mean == 10.
    assert analyzer.integral.mean == 30.
    assert analyzer.metadata.reference_voxel_volume == 0.5
    analyzer.data.normalize(2)
    np.testing.assert_allclose(analyzer.data['species/0/kinetic'].value, blocks[..., 1]/2)


def test_separate_density_matrix_sizes_and_metadata():
    up = np.arange(12,dtype=float).reshape(3,2,2)
    down = np.arange(54,dtype=float).reshape(3,3,3,2)
    payload = group(type='OneBodyDensityMatrices',matrix_convention='adjoint',
                    proposal_reference=group(target=group(positions=np.array([[0.,0.,0.],[1.,1.,1.]]))),
                    species_populations=np.array([1,1]),
                    number_matrix=group(
                        u=group(value=up.copy(),basis_sposets=np.array(['up']),basis_factors=np.ones(2)),
                        d=group(value=down.copy(),basis_sposets=np.array(['down']),basis_factors=np.ones(3))))
    source = obj(rdm=payload)
    analyzer = DensityMatricesAnalyzer('rdm')
    analyzer.load_data_local(source)
    assert not source
    assert set(analyzer.data.keys())=={'number_matrix'}
    assert analyzer.data.number_matrix.u.value.shape==(3,2,2)
    assert analyzer.data.number_matrix.d.value.shape==(3,3,3)
    np.testing.assert_array_equal(analyzer.data.number_matrix.d.value,down[...,0]+1j*down[...,1])
    assert set(analyzer.info.metadata.keys())=={'type','matrix_convention','species_populations','proposal_reference'}
    assert set(analyzer.info.basis_metadata.keys())=={'u','d'}
    assert set(analyzer.data.number_matrix.u.keys())=={'value'}
    analyzer.data.normalize(2)
    np.testing.assert_allclose(analyzer.data.number_matrix.u.value,up/2)
    np.testing.assert_array_equal(analyzer.info.metadata.proposal_reference.target.positions,
                                  np.array([[0.,0.,0.],[1.,1.,1.]]))
    np.testing.assert_array_equal(analyzer.info.basis_metadata.u.basis_factors,np.ones(2))


def test_direct_density_matrix_uses_adjoint_analysis_convention():
    native = np.array([[[.7 + .02j, .2 + .3j], [.4 - .15j, .5 - .03j]]])
    packed = np.stack((native.real, native.imag), axis=-1)
    payload = group(matrix_convention=np.array([b'direct']),
                    number_matrix=group(u=group(value=packed),
                                        d=group(kpoints=np.zeros((1, 3)), block_0=group(value=native.real.copy()))))
    analyzer = DensityMatricesAnalyzer('rdm')
    analyzer.load_data_local(obj(rdm=payload))
    assert analyzer.info.matrix_convention == 'adjoint'
    np.testing.assert_array_equal(analyzer.info.metadata.matrix_convention, [b'direct'])
    np.testing.assert_array_equal(analyzer.data.number_matrix.u.value, native.swapaxes(-1, -2).conjugate())
    np.testing.assert_array_equal(analyzer.data.number_matrix['d/block_0'].value, native.real.swapaxes(-1, -2))


def test_density_matrix_analysis_handles_empty_and_truncated_species(monkeypatch):
    partial = np.repeat(np.diag([0.2,0.1])[None,...],4,axis=0)
    empty = np.zeros((4,3,3))
    payload = group(number_matrix=group(u=group(value=partial),d=group(value=empty)),
                    species_names=np.array(['u','d']),species_populations=np.array([5,0]))
    analyzer = DensityMatricesAnalyzer('rdm')
    monkeypatch.setattr(QAanalyzer,'method_info',obj(nblocks_exclude=0))
    monkeypatch.setattr(QAanalyzer,'run_info',obj(request=obj(dm_settings=obj(jackknife=False))))
    analyzer.load_data_local(obj(rdm=payload))
    analyzer.analyze_local()
    np.testing.assert_allclose(analyzer.number_matrix.u.trace,0.3)
    np.testing.assert_allclose(analyzer.number_matrix.u.matrix_full,np.diag([0.2,0.1]))
    np.testing.assert_allclose(np.sort(analyzer.number_matrix.u.eigval),[0.1,0.2])
    np.testing.assert_allclose(analyzer.number_matrix.d.trace,0.)
    np.testing.assert_allclose(analyzer.number_matrix.d.eigval,np.zeros(3))
    assert np.isfinite(analyzer.number_matrix.d.matrix_error_full).all()


def test_direct_energy_species_fields_remain_labeled_and_exclude_ions(monkeypatch):
    u = np.array([[[2.,5.,12.]], [[2.,7.,16.]], [[2.,9.,20.]]])
    d = np.array([[[1.,0.,1.]], [[1.,0.,2.]], [[1.,0.,3.]]])
    metadata = energy_metadata([1,1,1], **{'0': group(name='u'), '1': group(name='d')})
    payload = group(output_metadata=metadata, species=group(**{'0': energy_fields(u), '1': energy_fields(d)}),
                    outside=group(species=group(**{i: energy_fields(np.zeros((3,1,3))) for i in ('0','1')})))
    analyzer = EnergyDensityAnalyzer('energy')
    monkeypatch.setattr(QAanalyzer, 'method_info', obj(nblocks_exclude=0))
    analyzer.load_data_local(obj(energy=payload))
    analyzer.analyze_local()
    result = analyzer.species['0'].integral
    assert analyzer.species['0'].name == 'u'
    assert result.W.mean == 2.
    assert result.T.mean == 7.
    assert result.V.mean == 16.
    assert result.E.mean == result.T.mean + result.V.mean
    assert analyzer.integral.mean == 25.


def legacy_energy_payload(scalar_coordinate=True,nvalues_name='nvalues_per_domain_'):
    """Two equal cells with perfectly correlated block histories."""
    n = np.arange(1.,9.)
    blocks = np.column_stack((2+0*n,7*n,12*n,1+0*n,2*n,4*n,
                              1+0*n,5*n,8*n))
    values = np.repeat(blocks[:,None,:],2,axis=1)
    grid = group(coordinate=np.array(0) if scalar_coordinate else np.array([0]),
                 ndomains=np.array(2),domain_volumes=np.array([[.125],[.125]]),
                 domain_centers=np.array([[.125,.25,.5],[.375,.25,.5]]),
                 origin=np.zeros(3),axes=np.diag([.5,.5,1.]),
                 axinv=np.diag([2.,2.,1.]),volume=np.array(.25),
                 dimensions=np.array([[2],[1],[1]]),dm=np.ones((3,1),dtype=int),
                 axtypes=np.arange(3)[:,None],umin=np.zeros((3,1)),
                 umax=np.ones((3,1)),odu=np.array([[2.],[1.],[1.]]),
                 domain_uwidths=np.array([[.5,1.,1.],[.5,1.,1.]]),
                 gmap1=np.array([[0],[1]]),gmap2=np.array([[0]]),
                 gmap3=np.array([[0]]),value=values.reshape(8,-1))
    grid[nvalues_name] = np.array(9)
    payload = group(fields=np.array(['W','T','V','u_W','u_T','u_V','d_W','d_T','d_V']),
                    reference_points=group(zero=np.zeros(3)),spacegrid1=grid,
                    outside=group(value=blocks/2),
                    ions=group(value=np.repeat(np.array([[[1.,0.,11.]]]),8,axis=0)))
    return payload,values


@pytest.mark.parametrize('scalar_coordinate',[False,True])
@pytest.mark.parametrize('nvalues_name',['nvalues_per_domain','nvalues_per_domain_'])
def test_legacy_energy_species_density_errors_and_covariant_integrals(
        monkeypatch,scalar_coordinate,nvalues_name):
    payload,values = legacy_energy_payload(scalar_coordinate,nvalues_name)
    monkeypatch.setattr(QAanalyzer,'method_info',obj(nblocks_exclude=1))
    monkeypatch.setattr(QAanalyzer,'run_info',obj(type='standalone'))
    analyzer = EnergyDensityAnalyzer('energy')
    analyzer.info.reordered = True
    analyzer.load_data_local(obj(energy=payload))
    analyzer.analyze_local()
    grid = analyzer.spacegrids[0]
    mean,var,error,kappa = simstats(values[1:,:,4],dim=0)
    np.testing.assert_allclose(grid.u_T.mean,mean/.125)
    np.testing.assert_allclose(grid.u_T.error,error/.125)
    mean,var,error,kappa = simstats((values[1:,:,4]+values[1:,:,5]).sum(axis=1))
    integrated_mean,integrated_error = grid.integrate_data('u_E')
    np.testing.assert_allclose([integrated_mean,integrated_error],[mean,error])
    # Cell errors cannot be added independently for these correlated histories.
    assert integrated_error > grid.integrate('u_E')[1]
    assert 'u_P' not in grid
    assert 'u_P' not in analyzer.outside
    np.testing.assert_allclose(analyzer.outside.u_E.mean,
                              ((values[1:,0,4]+values[1:,0,5])/2).mean())
    np.testing.assert_allclose(analyzer.ions.V.mean,[11.])
    assert 'u_W' not in analyzer.ions
    copied = grid.copy()
    copied.u_T.mean += 1
    np.testing.assert_allclose(grid.u_T.mean,
                              (values[1:,:,4]/.125).mean(axis=0))


def test_legacy_energy_requires_matching_species_field_labels(monkeypatch):
    payload,_ = legacy_energy_payload()
    payload.fields = payload.fields[:6]
    monkeypatch.setattr(QAanalyzer,'method_info',obj(nblocks_exclude=0))
    analyzer = EnergyDensityAnalyzer('energy')
    analyzer.load_data_local(obj(energy=payload))
    with pytest.raises(ValueError,match='field labels do not match'):
        analyzer.analyze_local()


def test_ragged_density_analysis_retains_filtered_orbital_identity(tmp_path, monkeypatch):
    import h5py
    path = tmp_path / 'ragged_analysis.h5'
    with h5py.File(path, 'w') as hdf:
        measured = hdf.create_group('rdm')
        reference = _density_manifest(measured, 4)
        channel = measured.create_group('number_matrix/u')
        channel['basis_manifest'] = reference
        channel['matrix_layout'] = 'kpoint_blocks'
        channel['kpoints'] = [[0., 0., 0.], [.25, 0., 0.]]
        channel['kpoint_cell'] = np.eye(3)
        for index, (indices, diagonal) in enumerate([([0, 2, 3], [.2, 0., .8]), ([1], [.6])]):
            channel[f'block_{index}/orbital_indices'] = indices
            channel[f'block_{index}/value'] = np.repeat(np.diag(diagonal)[None, ...], 8, axis=0)

    def convert(value):
        if isinstance(value, h5py.Group):
            return group(**{key: convert(child) for key, child in value.items()})
        return value[()]

    with h5py.File(path) as hdf:
        payload = convert(hdf['rdm'])
    analyzer = DensityMatricesAnalyzer('rdm')
    monkeypatch.setattr(QAanalyzer, 'method_info', obj(nblocks_exclude=0))
    monkeypatch.setattr(QAanalyzer, 'run_info',
                        obj(request=obj(dm_settings=obj(jackknife=False, occ_tol=.05, coup_tol=0., stat_tol=0.))))
    analyzer.load_data_local(obj(rdm=payload))
    assert set(analyzer.data.number_matrix.keys()) == {'u/block_0', 'u/block_1'}
    assert analyzer.data.number_matrix['u/block_0'].value.shape == (8, 3, 3)
    assert analyzer.data.number_matrix['u/block_1'].value.shape == (8, 1, 1)
    analyzer.analyze_local()
    result = analyzer.number_matrix['u/block_0']
    np.testing.assert_allclose(result.matrix_full, np.diag([.2, 0., .8]))
    np.testing.assert_allclose(np.sort(result.eigval), [.2, .8])
    np.testing.assert_array_equal(result.orbital_indices, [0, 2, 3])
    np.testing.assert_array_equal(result.retained_orbital_indices, [0, 3])
    np.testing.assert_array_equal(result.eigenvector_row_indices, [0, 3])
    assert [axis['local_index'] for axis in result.orbital_axes] == [7, 11, 3]
    assert [axis['local_index'] for axis in result.retained_orbital_axes] == [7, 3]
    assert analyzer.number_matrix['u/block_1'].orbital_axes[0]['local_index'] == 2


def test_missing_density_matrix_is_removed():
    analyzer = DensityMatricesAnalyzer('absent')
    analyzer.load_data_local(obj())
    assert analyzer.info.should_remove

@pytest.mark.parametrize('diagonal', [False, True])
def test_complex_density_analysis_uses_component_uncertainties(monkeypatch, diagonal):
    steps = np.arange(32.)
    base = np.array([[.6+.03j, .13+.21j], [.1-.17j, .4-.02j]])
    real_noise = np.sin(.71*steps)[:, None, None] * np.array([[.03, .04], [.02, .05]])
    imag_noise = np.cos(1.13*steps)[:, None, None] * np.array([[.02, .01], [.03, .04]])
    history = base[None, ...] + real_noise + 1j*imag_noise
    packed = np.stack((history.real, history.imag), axis=-1)
    analyzer = DensityMatricesAnalyzer('rdm')
    monkeypatch.setattr(QAanalyzer, 'method_info', obj(nblocks_exclude=2))
    monkeypatch.setattr(QAanalyzer, 'run_info',
                        obj(request=obj(dm_settings=obj(jackknife=False, diagonal=diagonal,
                                                       occ_tol=0., coup_tol=0., stat_tol=0.))))
    analyzer.load_data_local(obj(rdm=group(number_matrix=group(u=group(value=packed)))))
    analyzer.analyze_local()
    result = analyzer.number_matrix.u
    real_mean, _, real_error, _ = simstats(history[2:].real.transpose((1, 2, 0)))
    imag_mean, _, imag_error, _ = simstats(history[2:].imag.transpose((1, 2, 0)))
    if diagonal:
        np.testing.assert_allclose(result.eigmean, np.diag(real_mean + 1j*imag_mean))
        np.testing.assert_allclose(result.eigerr, np.diag(real_error + 1j*imag_error))
    else:
        np.testing.assert_allclose(result.matrix_full, real_mean + 1j*imag_mean)
        np.testing.assert_allclose(result.matrix_error_full, real_error + 1j*imag_error)
        assert np.isfinite(result.eigval).all()
        assert not result.insig_stat.any()

def test_complex_density_jackknife_constant_spectrum_has_finite_errors(monkeypatch):
    diagonal = np.array([.37+.11j, .13-.07j])
    history = np.repeat(np.diag(diagonal)[None, ...], 128, axis=0)
    payload = group(number_matrix=group(u=group(value=np.stack((history.real, history.imag), axis=-1))))
    analyzer = DensityMatricesAnalyzer('rdm')
    monkeypatch.setattr(QAanalyzer, 'method_info', obj(nblocks_exclude=0))
    monkeypatch.setattr(QAanalyzer, 'run_info',
                        obj(request=obj(dm_settings=obj(jackknife=True, occ_tol=0., coup_tol=0., stat_tol=0.))))
    analyzer.load_data_local(obj(rdm=payload))
    with np.errstate(invalid='raise'):
        analyzer.analyze_local()
    result = analyzer.number_matrix.u
    assert np.isfinite(result.eigerr).all()
    np.testing.assert_allclose(result.eigerr, 0., atol=2e-14)
    np.testing.assert_allclose(np.sort_complex(result.eigmean), np.sort_complex(diagonal), atol=2e-14)


def test_versioned_instance_discovery(tmp_path):
    path = tmp_path / 'mixed-stat.h5'
    with h5py.File(path, 'w') as f:
        new = f.create_group('arbitrary_name')
        new['output_metadata/type'] = 'StructureFactor'
        new['output_metadata/name'] = 'arbitrary_name'
        new['output_metadata/schema_version'] = np.array([0], dtype=np.int32)
        new['output_metadata/representation'] = 'reciprocal_vector'
        new['input/writerho'] = True
        new['input/kmax'] = 4.0
        new['input/basis'] = np.array(['only_one'], dtype=h5py.string_dtype())
        new['input/_provenance/kmax'] = True
        f['old/type'] = 'StructureFactor'
        f['old/name'] = 'old'
        f['old/input/writerho'] = False
    records = read_estimator_instances(path, estimator_type='StructureFactor')
    assert set(records) == {'arbitrary_name', 'old'}
    new = records['arbitrary_name']
    assert new['schema_version'] == 0 and not new['legacy']
    assert new['representation'] == 'reciprocal_vector'
    assert isinstance(new['input']['writerho'], np.bool_) and new['input']['writerho']
    assert new['input']['kmax'] == 4.0
    assert new['input']['basis'] == ['only_one']
    assert new['input']['_provenance']['kmax']
    assert records['old']['schema_version'] is None and records['old']['legacy']
    assert list(read_estimator_instances(path, name='old')) == ['old']
    with pytest.raises(KeyError):
        read_estimator_instances(path, name='missing')
    with h5py.File(path, 'a') as f:
        f['arbitrary_name/output_metadata/schema_version'][...] = -1
    with pytest.raises(ValueError, match='Invalid schema_version'):
        read_estimator_instances(path)



def test_legacy_strings_and_missing_identity(tmp_path):
    assert decode_hdf_string(np.array([b'PairCorrelation'])) == 'PairCorrelation'
    assert decode_hdf_string(np.array([b'S', b'K', b'\0'])) == 'SK'
    assert decode_hdf_string(np.array([83, 75, 0], dtype=np.int8)) == 'SK'
    path = tmp_path / 'legacy.h5'
    with h5py.File(path, 'w') as f:
        f['old/value'] = np.zeros((3, 5))
        f['nofabrication/value'] = np.zeros((3, 5))
    instances = read_estimator_instances(path, legacy_types={'old': 'SpinDensity'})
    assert instances['old']['legacy']
    assert instances['old']['type'] == 'SpinDensity'
    assert instances['nofabrication']['type'] is None
    with h5py.File(path, 'a') as f:
        f['old/name'] = 'wrong'
    with pytest.raises(ValueError, match='disagrees'):
        read_estimator_instances(path)



def _density_manifest(group, count):
    manifest = group.create_group('orbital_manifest')
    manifest['schema_version'] = 1
    manifest['construction_already_applied'] = True
    basis = manifest.create_group('basis_0')
    table = basis.create_group('matrix_axes')
    strings = h5py.string_dtype()
    table['sposets'] = np.asarray(['selected'] * count, dtype=strings)
    table['local_indices'] = [7, 2, 11, 3][:count]
    table['roles'] = np.asarray(['source_orbital'] * count, dtype=strings)
    table['source_norm_known'] = np.ones(count, dtype=int)
    table['source_squared_norms'] = np.ones(count)
    table['effective_factors'] = np.ones(count)
    table['normalization_domains'] = np.asarray(['simulation_cell'] * count, dtype=strings)
    table['normalization_derivations'] = np.asarray(['independent source metric'] * count, dtype=strings)
    table['source_expansion/row_offsets'] = np.arange(count + 1)
    table['source_expansion/source_indices'] = np.arange(count)
    phases = np.exp(1j * np.arange(count) * .37)
    table['source_expansion/coefficients'] = np.stack((phases.real, phases.imag), axis=-1)
    table['source_expansion/spin_harmonics'] = np.zeros(count, dtype=int)
    for index in range(count):
        source = basis.create_group(f'sources/source_{index}')
        source['file'] = 'accessible_orbitals.h5'
        source['dataset'] = f'/electrons/kpoint_0/spin_0/state_{[7, 2, 11, 3][index]}/psi_g'
        source['band_index'] = [7, 2, 11, 3][index]
    return basis.name



def test_density_dense_and_ragged_keep_manifest_identity_and_values(tmp_path):
    path = tmp_path / 'matrices.h5'
    dense = np.arange(8).reshape(2, 2, 2) + 1j * np.arange(8, 16).reshape(2, 2, 2)
    ragged = [np.arange(18).reshape(2, 3, 3), np.array([[[19.]], [[23.]]])]
    with h5py.File(path, 'w') as hdf:
        for name, blocked in [('dense', False), ('resolved', True)]:
            group = hdf.create_group(name)
            group['input/kpoint_resolved'] = blocked
            if blocked:
                metadata = group.create_group('output_metadata')
                metadata['schema_version'] = 0
                metadata['representation'] = 'orbital_basis'
                channel = metadata.create_group('species/0')
                channel['name'] = 'u'
                channel['block_count'] = 2
                history = group.create_group('species/0')
            else:
                metadata = group
                channel = group.create_group('number_matrix/u')
                history = channel
            metadata['type'] = 'OneBodyDensityMatrices'
            metadata['name'] = name
            metadata['matrix_convention'] = 'direct' if blocked else 'adjoint: sample formula'
            reference = _density_manifest(metadata, 4)
            channel['basis_manifest'] = reference
            channel['matrix_layout'] = 'kpoint_blocks' if blocked else 'dense'
            if blocked:
                hdf[reference + '/matrix_axes/requested_sposets'] = np.asarray(
                    ['first', 'first', 'second', 'second'], dtype=h5py.string_dtype())
                hdf[reference + '/matrix_axes/requested_local_indices'] = [0, 1, 0, 1]
                hdf[reference + '/matrix_axes/source_expansion/cartesian_phase_shifts'] = [
                    [0., 0., 0.], [-.25, .5, 0.], [0., 0., 0.], [0., 0., 0.]]
                gaussian = hdf[reference + '/sources/source_1']
                gaussian['gaussian_basis_index'] = 0
                context = hdf.create_group(reference + '/gaussian_bases/basis_0')
                context['center_species'] = np.asarray(['He'], dtype=h5py.string_dtype())
                context['centers_bohr'] = [[0., .5, 0.]]
                channel['kpoints'] = [[0., 0., 0.], [.25, 0., 0.]]
                channel['kpoint_cell'] = np.diag([2., 3., 4.])
                for index, selected in enumerate(([0, 2, 3], [1])):
                    channel[f'block_{index}/matrix_axis_indices'] = selected
                    channel[f'block_{index}/orbital_indices'] = ([10, 23, 15] if index == 0 else [-1])
                    history[f'block_{index}/value'] = ragged[index]
            else:
                channel['orbital_indices'] = [2, 0]
                channel['value'] = np.stack((dense.real, dense.imag), axis=-1)
    records = read_density_matrices(path)
    assert set(records) == {'dense', 'resolved'}
    assert records['dense']['matrix_convention'] == 'adjoint: sample formula'
    assert records['resolved']['matrix_convention'] == 'direct'
    block = records['dense']['channels']['u']['blocks'][0]
    np.testing.assert_array_equal(block['values'], dense)  # No second basis transformation.
    assert [axis['local_index'] for axis in block['axes']] == [11, 7]
    assert all('requested_sposet' not in axis for axis in block['axes'])
    assert block['axes'][0]['source_terms'][0]['source']['band_index'] == 11
    assert block['axes'][0]['source_terms'][0]['coefficient'] == pytest.approx(np.exp(.74j))
    channel = records['resolved']['channels']['0']
    assert [b['values'].shape for b in channel['blocks']] == [(2, 3, 3), (2, 1, 1)]
    assert channel['species_name'] == 'u'
    assert [b['orbital_indices'].tolist() for b in channel['blocks']] == [[10, 23, 15], [-1]]
    assert [[a['local_index'] for a in b['axes']] for b in channel['blocks']] == [[7, 11, 3], [2]]
    assert [[a['requested_sposet'] for a in b['axes']] for b in channel['blocks']] == [
        ['first', 'second', 'second'], ['first'],
    ]
    assert [[a['requested_local_index'] for a in b['axes']] for b in channel['blocks']] == [
        [0, 0, 1], [1],
    ]
    np.testing.assert_array_equal(channel['kpoint_cell'], np.diag([2., 3., 4.]))
    np.testing.assert_array_equal(block['axes'][0]['source_terms'][0]['cartesian_phase_shift'], [0., 0., 0.])
    np.testing.assert_array_equal(
        channel['blocks'][1]['axes'][0]['source_terms'][0]['cartesian_phase_shift'], [-.25, .5, 0.])

    for index, block in enumerate(channel['blocks']):
        np.testing.assert_array_equal(block['values'], ragged[index])
    context = channel['blocks'][1]['axes'][0]['source_terms'][0]['gaussian_basis']
    assert context['center_species'] == ['He']
    np.testing.assert_array_equal(context['centers_bohr'], [[0., .5, 0.]])
    assert list(read_density_matrices(path, name='resolved')) == ['resolved']
    with h5py.File(path, 'a') as hdf:
        hdf['resolved/output_metadata/species/0/basis_manifest'][...] = '/dense/orbital_manifest/basis_0'
    with pytest.raises(ValueError, match='manifest reference'):
        read_density_matrices(path)



def test_density_legacy_has_no_fabricated_axis_identity(tmp_path):
    path = tmp_path / 'legacy_density.h5'
    values = np.arange(8).reshape(2, 2, 2)
    with h5py.File(path, 'w') as hdf:
        hdf['legacy/number_matrix/u/value'] = values
    record = read_density_matrices(path, name='legacy')['legacy']
    assert record['legacy'] and record['type'] is None and record['orbital_manifest'] is None
    assert record['matrix_convention'] == 'adjoint'
    block = record['channels']['u']['blocks'][0]
    assert block['axes'] is None
    np.testing.assert_array_equal(block['values'], values)



def test_spin_density_uses_measured_grid_and_separates_metadata():
    payload = group(u=group(value=np.arange(24.).reshape(3, 8)), grid=np.array([2, 2, 2]),
                    cell=np.diag([1., 2., 3.]), corner=np.array([0.5, 0.5, 0.5]),
                    species_populations=np.array([1]), normalization='count per voxel')
    analyzer = SpinDensityAnalyzer.__new__(SpinDensityAnalyzer)
    HDFAnalyzer.__init__(analyzer)
    analyzer.info.name = 'measured'
    # Deliberately different simulation geometry: metadata owns the measurement.
    analyzer.info.xml = obj(grid=np.array([4, 4, 4]))
    source = obj(measured=payload)
    analyzer.load_data_local(source)
    assert not source
    assert set(analyzer.data.keys()) == {'u'}
    assert analyzer.data.u.value.shape == (3, 2, 2, 2)
    np.testing.assert_array_equal(analyzer.metadata.cell, np.diag([1., 2., 3.]))
