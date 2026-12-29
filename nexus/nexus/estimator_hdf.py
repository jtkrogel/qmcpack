"""Discover named stat.h5 estimator instances without inferring new-file types.

Legacy groups without identity metadata remain available by name. Their type is
reported only when supplied by the caller's legacy_types mapping.
"""
import numpy as np


def decode_hdf_string(value):
    """Normalize fixed/vlen bytes, Unicode, singleton and legacy char arrays."""
    array = np.asarray(value)
    if array.dtype.kind in 'iu' and array.dtype.itemsize == 1:
        return bytes(int(v) & 255 for v in array.reshape(-1)).decode('utf-8').rstrip('\0')
    if array.size == 1:
        value = array.reshape(-1)[0]
        return value.decode('utf-8').rstrip('\0') if isinstance(value, bytes) else str(value).rstrip('\0')
    if array.dtype.kind in 'SU':
        return ''.join(decode_hdf_string(v) for v in array.reshape(-1)).rstrip('\0')
    raise ValueError('Expected an HDF string')


def versioned_metadata(group, expected_type=None):
    """Validate the identity contract for an h5py or Nexus estimator group."""
    if 'output_metadata' not in group:
        return None
    import h5py
    metadata = group['output_metadata']
    required = ('type', 'name', 'schema_version', 'representation')
    if not hasattr(metadata, 'items') or any(key not in metadata for key in required):
        raise ValueError('Incomplete estimator output_metadata')
    stored = lambda key: metadata[key][()] if isinstance(metadata[key], h5py.Dataset) else metadata[key]
    kind = decode_hdf_string(stored('type'))
    name = decode_hdf_string(stored('name'))
    version = np.asarray(stored('schema_version'))
    if version.size != 1 or version.dtype.kind not in 'iu' or version.item() < 0:
        raise ValueError(f'Invalid schema_version for {name!r}')
    if expected_type is not None and (kind != expected_type or version.item() not in (0, 1)):
        raise ValueError(f'Unsupported estimator schema for {name!r}: {kind} version {version.item()}')
    return kind, name, int(version.item()), decode_hdf_string(stored('representation'))


def indexed_species(group):
    """Read numeric species IDs and their labels without relying on HDF order."""
    return [(key, decode_hdf_string(_hdf_value(group[key]['name'])))
            for key in sorted(group.keys(), key=int)]


def _hdf_value(value):
    import h5py
    return value[()] if isinstance(value, h5py.Dataset) else value


def cartesian_density_geometry(metadata):
    """Return versioned histogram geometry in its native Bohr coordinates."""
    grid = np.asarray(_hdf_value(metadata['grid']), dtype=int).reshape(-1)
    cell = np.asarray(_hdf_value(metadata['cell']))
    corner = np.asarray(_hdf_value(metadata['corner'])).reshape(-1)
    boundaries = tuple(decode_hdf_string(b) for b in _hdf_value(metadata['boundary_conditions']))
    if (grid.shape != (3,) or (grid <= 0).any() or cell.shape != (3, 3) or corner.shape != (3,) or
            len(boundaries) != 3 or any(b not in ('periodic', 'open') for b in boundaries)):
        raise ValueError('Invalid Cartesian density geometry')
    if (decode_hdf_string(_hdf_value(metadata['length_units'])) != 'Bohr' or
            decode_hdf_string(_hdf_value(metadata['voxel_order'])) != 'c_order'):
        raise ValueError('Unsupported Cartesian density coordinates or voxel order')
    return grid, cell, corner, tuple(b == 'periodic' for b in boundaries)


def _read_input(group):
    import h5py
    result = {}
    for key, value in group.items():
        if isinstance(value, h5py.Group):
            result[key] = _read_input(value)
        else:
            data = value[()]
            if value.dtype.kind in 'SOU':
                array = np.asarray(data)
                string_type = h5py.check_string_dtype(value.dtype)
                vector = array.ndim > 0 and string_type is not None and string_type.length is None
                data = [decode_hdf_string(v) for v in array.reshape(-1)] if vector else decode_hdf_string(data)
            result[key] = data
    return result


def read_estimator_instances(path, *, estimator_type=None, name=None, legacy_types=None):
    """Return independent instance descriptions, optionally selected by type/name.

    Each description includes the estimator type, name, optional schema version,
    and typed input. The version and representation are read from output_metadata
    for versioned files. Legacy files can declare identity at their instance root.
    A supplied name absent from the file raises KeyError.
    """
    import h5py
    instances = {}
    with h5py.File(path, 'r') as archive:
        for group_name, group in archive.items():
            if not isinstance(group, h5py.Group):
                continue
            if name is not None and group_name != name:
                continue
            version, representation = None, None
            identity = versioned_metadata(group)
            if identity is not None:
                kind, resolved, version, representation = identity
            else:
                kind = decode_hdf_string(group['type'][()]) if 'type' in group else (legacy_types or {}).get(group_name)
                resolved = decode_hdf_string(group['name'][()]) if 'name' in group else group_name
            if resolved != group_name:
                raise ValueError(f'Estimator name {resolved!r} disagrees with group {group_name!r}')
            if estimator_type is not None and kind != estimator_type:
                continue
            instances[resolved] = dict(type=kind, name=resolved, schema_version=version,
                                       representation=representation,
                                       input=_read_input(group['input']) if 'input' in group else {},
                                       legacy=version is None)
    if name is not None and not instances:
        raise KeyError(name)
    return instances


def _read_manifest_tree(group):
    """Retain vector strings and typed metadata without joining axis labels."""
    import h5py
    vectors = {'sposets', 'requested_sposets', 'roles', 'normalization_domains',
               'normalization_derivations', 'center_species'}
    result = {}
    for key, value in group.items():
        if hasattr(value, 'items'):
            result[key] = _read_manifest_tree(value)
        else:
            data = value[()] if isinstance(value, h5py.Dataset) else value
            array = np.asarray(data)
            if array.dtype.kind in 'SOU':
                data = ([decode_hdf_string(item) for item in array.reshape(-1)]
                        if key in vectors or array.size > 1 else decode_hdf_string(data))
            result[key] = data
    return result


def _density_manifest_axes(basis):
    table = basis['matrix_axes']
    expansion = table['source_expansion']
    offsets = np.asarray(expansion['row_offsets'], dtype=int)
    indices = np.asarray(expansion.get('source_indices', []), dtype=int)
    packed = np.asarray(expansion.get('coefficients', np.empty((0, 2))))
    coefficients = packed[:, 0] + 1j * packed[:, 1]
    harmonics = np.asarray(expansion.get('spin_harmonics', []), dtype=int)
    phases = np.asarray(expansion.get('cartesian_phase_shifts', np.zeros((len(indices), 3))), dtype=float)
    if phases.shape != (len(indices), 3) or not np.isfinite(phases).all():
        raise ValueError('Invalid Cartesian phase shifts in density-matrix source expansion')
    requested_sposets = table.get('requested_sposets')
    requested_indices = table.get('requested_local_indices')
    if requested_sposets is not None or requested_indices is not None:
        count = len(table['local_indices'])
        if (requested_sposets is None or len(requested_sposets) != count or
                np.shape(requested_indices) != (count,)):
            raise ValueError('Invalid requested SPO mapping in density-matrix manifest')
    axes = []
    for index, local_index in enumerate(table['local_indices']):
        terms = []
        for entry in range(int(offsets[index]), int(offsets[index + 1])):
            source_index = int(indices[entry])
            source = basis['sources'][f'source_{source_index}']
            term = dict(source_index=source_index, coefficient=coefficients[entry],
                        spin_harmonic=int(harmonics[entry]),
                        cartesian_phase_shift=phases[entry], source=source)
            if 'gaussian_basis_index' in source:
                reference = f"basis_{int(source['gaussian_basis_index'])}"
                contexts = basis.get('gaussian_bases', {})
                if reference not in contexts:
                    raise ValueError(f'Invalid Gaussian basis reference {reference}')
                term['gaussian_basis'] = contexts[reference]
            terms.append(term)
        known = bool(table['source_norm_known'][index])
        axis = dict(manifest_index=index, sposet=table['sposets'][index], local_index=int(local_index),
                    role=table['roles'][index], source_terms=terms,
                    source_squared_norm=float(table['source_squared_norms'][index]) if known else None,
                    normalization_domain=table['normalization_domains'][index],
                    normalization_derivation=table['normalization_derivations'][index],
                    effective_factor=float(table['effective_factors'][index]))
        if requested_sposets is not None:
            axis['requested_sposet'] = requested_sposets[index]
            axis['requested_local_index'] = int(requested_indices[index])
        if bool(table.get('translation_sector_known', np.zeros(len(offsets) - 1))[index]):
            axis['kpoint'] = np.asarray(table['translation_sectors'][index])
            axis['kpoint_cell'] = np.asarray(table['translation_cells'][index]).reshape(3, 3)
        axes.append(axis)
    return axes


def _density_values(group, size, complex_output):
    if 'value' not in group:
        return np.empty((0, size, size), dtype=complex if complex_output else float)
    values = np.asarray(group['value'][()])
    if values.ndim == 4 and values.shape[-1] == 2:
        values = values[..., 0] + 1j * values[..., 1]
    if values.ndim != 3 or values.shape[1:] != (size, size):
        raise ValueError(f'Invalid density-matrix history shape at {group.name}')
    return values


def read_density_matrices(path, *, name=None, legacy_types=None):
    """Read named 1RDM histories with exact axis identities and no basis transforms.

    Channels contain actual-sized blocks; dense data has one block. Values have
    shape [Monte Carlo block,row,column], using complex dtype when needed.
    Values retain the stored orientation and each instance reports its
    matrix_convention. Unmarked historical files use the adjoint convention.
    Matrix axis indices address the manifest. Versioned orbital indices address
    the source file and use -1 when an axis has no unique stored orbital. Construction metadata describes the basis already used in the values.
    """
    import h5py
    descriptions = read_estimator_instances(
        path, name=name, legacy_types=legacy_types,
        estimator_type=None if name is not None else 'OneBodyDensityMatrices')
    result = {}
    with h5py.File(path, 'r') as archive:
        for instance, description in descriptions.items():
            group = archive[instance]
            identity = versioned_metadata(group, 'OneBodyDensityMatrices')
            modern = identity is not None
            if modern:
                metadata = group['output_metadata']
                if 'sum' in metadata:
                    channels = [('sum', metadata['sum'], group.get('sum'))]
                else:
                    channels = [(key, metadata['species'][key], group.get('species/' + key))
                                for key, _ in indexed_species(metadata['species'])
                                if 'matrix_layout' in metadata['species'][key]]
            else:
                if 'number_matrix' not in group:
                    if name is not None:
                        raise ValueError(f'{instance!r} has no number_matrix')
                    continue
                metadata = group
                channels = [(key, channel, channel) for key, channel in group['number_matrix'].items()
                            if isinstance(channel, h5py.Group)]
            record = dict(description)
            record['matrix_convention'] = (decode_hdf_string(metadata['matrix_convention'][()])
                                           if 'matrix_convention' in metadata else 'adjoint')
            record['orbital_manifest'] = (_read_manifest_tree(metadata['orbital_manifest'])
                                           if 'orbital_manifest' in metadata else None)
            record['channels'] = {}
            for channel_name, channel, history in channels:
                basis, axes = None, None
                manifest_path = (decode_hdf_string(channel['basis_manifest'][()])
                                 if 'basis_manifest' in channel else None)
                if manifest_path is not None:
                    prefix = metadata.name + '/orbital_manifest/'
                    if not manifest_path.startswith(prefix) or manifest_path not in archive:
                        raise ValueError(f'Invalid basis manifest reference at {channel.name}')
                    basis = _read_manifest_tree(archive[manifest_path])
                    axes = _density_manifest_axes(basis)
                block_names = sorted((key for key in channel if key.startswith('block_') and
                                      isinstance(channel[key], h5py.Group)),
                                     key=lambda key: int(key[6:]))
                layout = (decode_hdf_string(channel['matrix_layout'][()]) if 'matrix_layout' in channel
                          else 'kpoint_blocks' if block_names else 'dense')
                if layout not in ('dense', 'kpoint_blocks'):
                    raise ValueError(f'Unknown density-matrix layout {layout!r}')
                kpoints = np.asarray(channel['kpoints'][()]) if 'kpoints' in channel else None
                if layout == 'kpoint_blocks':
                    if (history is not None and 'value' in history) or kpoints is None or kpoints.shape != (len(block_names), 3):
                        raise ValueError(f'Inconsistent k-point blocks at {channel.name}')
                    if block_names != [f'block_{i}' for i in range(len(block_names))]:
                        raise ValueError(f'Nonconsecutive block identifiers at {channel.name}')
                    groups = [(key, channel[key]) for key in block_names]
                else:
                    if block_names:
                        raise ValueError(f'Dense and sector histories mixed at {channel.name}')
                    groups = [(None, channel)]
                complex_output = (bool(np.asarray(channel['complex_output'][()]).reshape(-1)[0])
                                  if 'complex_output' in channel else False)
                blocks = []
                for block_index, (block_name, block) in enumerate(groups):
                    values_group = history.get(block_name) if block_name is not None and history is not None else history
                    if modern:
                        selected = np.asarray(block['matrix_axis_indices'][()], dtype=int)
                        source_indices = np.asarray(block['orbital_indices'][()], dtype=np.int64)
                        if source_indices.shape != selected.shape or np.any(source_indices < -1):
                            raise ValueError(f'Invalid source orbital indices at {block.name}')
                    elif 'orbital_indices' in block:
                        selected = np.asarray(block['orbital_indices'][()], dtype=int)
                        source_indices = selected
                    elif 'value' in block:
                        selected = source_indices = np.arange(block['value'].shape[1], dtype=int)
                    elif axes is not None:
                        selected = source_indices = np.arange(len(axes), dtype=int)
                    else:
                        selected = source_indices = np.empty(0, dtype=int)
                    if selected.ndim != 1 or np.any(selected < 0):
                        raise ValueError(f'Invalid matrix axis indices at {block.name}')
                    if axes is not None and np.any(selected >= len(axes)):
                        raise ValueError(f'Matrix axis indices exceed the manifest at {block.name}')
                    values = (_density_values(values_group, len(selected), complex_output) if values_group is not None
                              else np.empty((0, len(selected), len(selected))))
                    blocks.append(dict(name=block_name, index=block_index, orbital_indices=source_indices,
                                       matrix_axis_indices=selected,
                                       axes=[axes[int(i)] for i in selected] if axes is not None else None,
                                       kpoint=kpoints[block_index] if kpoints is not None else None,
                                       values=values))
                if len({len(block['values']) for block in blocks}) > 1:
                    raise ValueError(f'Inconsistent Monte Carlo history lengths at {channel.name}')
                record['channels'][channel_name] = dict(
                    layout=layout, blocks=blocks, basis_manifest=manifest_path, basis=basis,
                    species_name=decode_hdf_string(channel['name'][()]) if modern and 'name' in channel else channel_name,
                    kpoints=kpoints,
                    kpoint_cell=channel['kpoint_cell'][()] if 'kpoint_cell' in channel else None)
            result[instance] = record
    return result
