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


def test_versioned_instance_discovery(tmp_path):
    path = tmp_path / 'mixed-stat.h5'
    with h5py.File(path, 'w') as f:
        new = f.create_group('arbitrary_name')
        new['output_metadata/type'] = 'StructureFactor'
        new['output_metadata/name'] = 'arbitrary_name'
        new['output_metadata/schema_version'] = np.array([0], dtype=np.int32)
        new['output_metadata/representation'] = 'reciprocal_vector'
        new['input/writerho'] = True
        f['old/type'] = 'StructureFactor'
        f['old/name'] = 'old'
        f['old/input/writerho'] = False
    records = read_estimator_instances(path, estimator_type='StructureFactor')
    assert set(records) == {'arbitrary_name', 'old'}
    new = records['arbitrary_name']
    assert new['schema_version'] == 0 and not new['legacy']
    assert new['representation'] == 'reciprocal_vector'
    assert isinstance(new['input']['writerho'], np.bool_) and new['input']['writerho']
    assert records['old']['schema_version'] is None and records['old']['legacy']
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


@pytest.mark.parametrize("schema_version", (0, 1))
def test_density_dense_and_ragged_keep_manifest_identity_and_values(tmp_path, schema_version):
    from ..estimator_hdf import read_density_matrices
    path = tmp_path / 'matrices.h5'
    dense = np.arange(8).reshape(2, 2, 2) + 1j * np.arange(8, 16).reshape(2, 2, 2)
    ragged = [np.arange(18).reshape(2, 3, 3), np.array([[[19.]], [[23.]]])]
    with h5py.File(path, 'w') as hdf:
        for name, blocked in [('dense', False), ('resolved', True)]:
            group = hdf.create_group(name)
            group['input/kpoint_resolved'] = blocked
            if blocked:
                metadata = group.create_group('output_metadata')
                metadata['schema_version'] = schema_version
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
    from ..estimator_hdf import read_density_matrices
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


def test_kpoint_resolved_xml_round_trip(tmp_path):
    import xml.etree.ElementTree as ET
    from ..qmcpack_input import QmcpackInput
    path = tmp_path / 'kpoint.xml'
    path.write_text("<simulation><qmcsystem><estimators>"
                    "<estimator type='OneBodyDensityMatrices' name='rdm'>"
                    "<parameter name='basis'>selected</parameter>"
                    "<parameter name='kpoint_resolved'>yes</parameter>"
                    "</estimator></estimators></qmcsystem></simulation>")
    estimator = ET.fromstring(QmcpackInput(path).write()).find('qmcsystem/estimators/estimator')
    assert estimator.get('kpoint_resolved') == 'yes'
