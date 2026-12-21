import h5py
import numpy as np
import pytest
from ..estimator_hdf import read_estimator_instances, decode_hdf_string


def test_named_instances_round_trip(tmp_path):
    path = tmp_path / 'stat.h5'
    with h5py.File(path, 'w') as f:
        for name, bins in [('short', 4), ('long', 9)]:
            group = f.create_group(name)
            group['type'] = 'PairCorrelation'
            group['name'] = np.bytes_(name)
            group['input/num_bin'] = bins
            group['input/enabled'] = True
            group['input/grid'] = np.array([1., 2., 3.])
            group['input/basis'] = np.array(['only_one'], dtype=h5py.string_dtype())
            group['input/_provenance/num_bin'] = name == 'short'
    instances = read_estimator_instances(path, estimator_type='PairCorrelation')
    assert set(instances) == {'short', 'long'}
    assert instances['short']['input']['num_bin'] == 4
    assert instances['long']['input']['num_bin'] == 9
    assert instances['long']['input']['basis'] == ['only_one']
    assert instances['short']['input']['enabled'].dtype.kind == 'b'
    assert instances['short']['input']['_provenance']['num_bin']
    assert list(read_estimator_instances(path, name='long')) == ['long']
    with pytest.raises(KeyError):
        read_estimator_instances(path, name='missing')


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


def test_input_round_trip_keeps_repeated_public_types(tmp_path):
    import xml.etree.ElementTree as ET
    from ..qmcpack_input import QmcpackInput
    root = ET.Element('simulation')
    estimators = ET.SubElement(ET.SubElement(root, 'qmcsystem'), 'estimators')
    kinds = ['SpinDensity', 'MagnetizationDensity', 'StructureFactor',
             'MomentumDistribution', 'OneBodyDensityMatrices', 'PairCorrelation',
             'EnergyDensity', 'SelfHealingOverlap']
    for kind in kinds:
        for suffix in ('first', 'second'):
            ET.SubElement(estimators, 'estimator', type=kind, name=kind + suffix)
    path = tmp_path / 'input.xml'
    ET.ElementTree(root).write(path)
    parsed = QmcpackInput(path)
    written = ET.fromstring(parsed.write())
    actual = written.findall('qmcsystem/estimators/estimator')
    assert len(actual) == 16
    assert {(e.get('type'), e.get('name')) for e in actual} == {
        (kind, kind + suffix) for kind in kinds for suffix in ('first', 'second')}
