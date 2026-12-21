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

    Each description contains type, name, input (typed nested values), and legacy.
    A supplied name absent from the file raises KeyError. New identity metadata
    must agree with the containing group, avoiding silent aliasing.
    """
    import h5py
    instances = {}
    with h5py.File(path, 'r') as archive:
        for group_name, group in archive.items():
            if not isinstance(group, h5py.Group):
                continue
            if name is not None and group_name != name:
                continue
            kind = decode_hdf_string(group['type'][()]) if 'type' in group else (legacy_types or {}).get(group_name)
            resolved = decode_hdf_string(group['name'][()]) if 'name' in group else group_name
            if resolved != group_name:
                raise ValueError(f'Estimator name {resolved!r} disagrees with group {group_name!r}')
            if estimator_type is not None and kind != estimator_type:
                continue
            instances[resolved] = dict(type=kind, name=resolved,
                                       input=_read_input(group['input']) if 'input' in group else {},
                                       legacy='name' not in group or 'input' not in group)
    if name is not None and not instances:
        raise KeyError(name)
    return instances
