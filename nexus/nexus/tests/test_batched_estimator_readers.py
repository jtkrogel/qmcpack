"""Output schema regressions for CPU batched estimators."""
import numpy as np
import pytest

from ..developer import obj
from ..hdfreader import HDFgroup
from ..qmcpack_analyzer_base import QAanalyzer
from ..qmcpack_quantity_analyzers import EnergyDensityAnalyzer, StructureFactorAnalyzer, DensityMatricesAnalyzer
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


def test_structure_factor_legacy_total_only():
    source = obj(measured=group(value=np.ones((3, 2)), value_squared=np.ones((3, 2))))
    analyzer = StructureFactorAnalyzer('measured')
    analyzer.load_data_local(source)
    assert set(analyzer.data.keys()) == {'total'}
    np.testing.assert_array_equal(analyzer.data.total.value, np.ones((3, 2)))


def test_direct_energy_density_uses_plain_grid_fields_and_covariant_integrals(monkeypatch):
    blocks = np.array([[[1.,2.,3.],[1.,4.,5.]],
                       [[1.,3.,4.],[1.,5.,6.]],
                       [[1.,4.,5.],[1.,6.,7.]]])
    measured = group(value=blocks.copy(),outside=np.zeros((3,3)),
                     grid=np.array([2,1,1]),cell=np.eye(3),corner=np.zeros(3),
                     coordinate_frame='fixed Cartesian',reference_voxel_volume=0.5)
    payload = group(backend='rectilinear',fields=np.array(['W','T','V']),
                    grids=group(measured=measured),outside=group(value=np.zeros((3,3))),
                    ions=group(value=np.array([[[1.,0.,10.]]]*3)),
                    variables=group(nsamples=np.array([[2],[2],[2]],dtype=np.uint64)))
    source = obj(energy=payload)
    analyzer = EnergyDensityAnalyzer('energy')
    monkeypatch.setattr(QAanalyzer, 'method_info', obj(nblocks_exclude=1))
    analyzer.load_data_local(source)
    assert not source
    analyzer.analyze_local()
    assert set(analyzer.grids.keys()) == {'measured'}
    result = analyzer.grids.measured
    np.testing.assert_allclose(result.W.mean, np.ones((2,1,1)))
    np.testing.assert_allclose(result.E.mean.ravel(), [8.,12.])
    assert result.integral.E.mean == 20.
    assert result.integral.T.mean == 9.
    assert analyzer.ions.integral.E.mean == 10.
    assert result.metadata.reference_voxel_volume == 0.5
    analyzer.data.normalize(2)
    np.testing.assert_allclose(analyzer.data.grids.measured.value,blocks/2)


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
    blocks = np.array([[[3.,5.,23.,2.,5.,12.]], [[3.,7.,27.,2.,7.,16.]],
                       [[3.,9.,31.,2.,9.,20.]]])
    measured = group(value=blocks,outside=np.zeros((3,6)),grid=np.array([1,1,1]),
                     cell=np.eye(3),corner=np.zeros(3))
    payload = group(backend='rectilinear',fields=np.array(['W','T','V','u_W','u_T','u_V']),
                    grids=group(all=measured),outside=group(value=np.zeros((3,6))))
    analyzer = EnergyDensityAnalyzer('energy')
    monkeypatch.setattr(QAanalyzer,'method_info',obj(nblocks_exclude=0))
    analyzer.load_data_local(obj(energy=payload))
    analyzer.analyze_local()
    result=analyzer.grids.all.integral
    assert result.W.mean == 3.
    assert result.u_W.mean == 2.
    assert result.T.mean == result.u_T.mean
    assert result.V.mean == result.u_V.mean+11.
    assert result.u_E.mean == result.u_T.mean+result.u_V.mean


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
    payload = group(backend='spacegrid_compatibility',
                    fields=np.array(['W','T','V','u_W','u_T','u_V','d_W','d_T','d_V']),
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
    from .test_estimator_hdf import _density_manifest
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
