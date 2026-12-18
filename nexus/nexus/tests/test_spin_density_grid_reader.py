import numpy as np

from ..developer import obj
from ..hdfreader import HDFgroup
from ..qmcpack_quantity_analyzers import HDFAnalyzer, SpinDensityAnalyzer


def test_spin_density_uses_measured_grid_and_separates_metadata():
    channel = HDFgroup()
    channel.value = np.arange(24.).reshape(3, 8)
    payload = HDFgroup()
    payload.u = channel
    payload.grid = np.array([2, 2, 2])
    payload.cell = np.diag([1., 2., 3.])
    payload.corner = np.array([0.5, 0.5, 0.5])
    payload.species_populations = np.array([1])
    payload.normalization = 'count per voxel'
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
