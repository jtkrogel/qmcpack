"""Output schema regressions for CPU batched estimators."""
import numpy as np
import pytest

from ..developer import obj
from ..hdfreader import HDFgroup
from ..qmcpack_analyzer_base import QAanalyzer
from ..qmcpack_quantity_analyzers import EnergyDensityAnalyzer, StructureFactorAnalyzer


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
