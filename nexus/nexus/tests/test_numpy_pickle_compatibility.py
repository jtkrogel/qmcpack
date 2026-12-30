"""NumPy 2 array/scalar caches remain readable with the minimum NumPy stack."""
import builtins
import hashlib
import importlib
from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from nexus.nexus_base import NexusUnpickler

FIXTURES = Path(__file__).with_name('historical_workflow_files')/'numpy2_pickle'


@pytest.mark.parametrize('protocol', [4, 5])
def test_genuine_numpy2_arrays_and_scalars_load_without_cache_rewrite(protocol):
    provenance = json.loads((FIXTURES/'provenance.json').read_text())
    assert provenance['numpy'].startswith('2.')
    path = FIXTURES/f'protocol{protocol}.p'
    original = path.read_bytes()
    assert hashlib.sha256(original).hexdigest() == provenance['files'][path.name]
    with path.open('rb') as stream:
        loaded = SimpleNamespace(**NexusUnpickler(stream).load())
    np.testing.assert_array_equal(loaded.matrix, [[1.25, -2.5], [3.75, 0]])
    assert loaded.matrix.dtype == np.dtype('float64')
    np.testing.assert_array_equal(loaded.integers, [-2, 0, 2147483647])
    assert loaded.integers.dtype == np.dtype('int32')
    np.testing.assert_array_equal(loaded.labels, ['Ge', 'C'])
    np.testing.assert_array_equal(loaded.fortran, [[1, 2, 3], [4, 5, 6]])
    assert loaded.fortran.dtype == np.dtype('float32') and loaded.fortran.flags.f_contiguous
    assert loaded.empty.shape == (0, 3) and loaded.empty.dtype == np.dtype('int16')
    assert loaded.zero_dim.shape == () and loaded.zero_dim.item() == 7
    assert [type(value) for value in loaded.scalars] == [np.float64, np.int16, np.complex128, np.bool_]
    assert loaded.scalars == (2.75, -7, 1+2j, True)
    assert path.read_bytes() == original


@pytest.mark.parametrize('module,name,target', [
    ('numpy._core.numeric', '_frombuffer', 'numpy.core.numeric'),
    ('numpy._core.multiarray', '_reconstruct', 'numpy.core.multiarray'),
    ('numpy._core.multiarray', 'scalar', 'numpy.core.multiarray'),
])
def test_known_numpy_constructors_have_an_exact_missing_module_fallback(monkeypatch, module, name, target):
    # Older NumPy versions can store the same constructors under another name.
    expected = getattr(importlib.import_module(target), name)
    original = builtins.__import__
    def without_numpy2(path, *args, **kwargs):
        if path == module:
            raise ModuleNotFoundError('NumPy 2 private module absent', name='numpy._core')
        return original(path, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', without_numpy2)
    assert NexusUnpickler(BytesIO()).find_class(module, name) is expected


def test_unknown_numpy_globals_are_not_guessed(monkeypatch):
    original = builtins.__import__
    def without_numpy2(path, *args, **kwargs):
        if path == 'numpy._core.multiarray':
            raise ModuleNotFoundError('NumPy 2 private module absent', name='numpy._core')
        return original(path, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', without_numpy2)
    with pytest.raises(ModuleNotFoundError, match='private module absent'):
        NexusUnpickler(BytesIO()).find_class('numpy._core.multiarray', 'not_a_pickle_constructor')


def test_unrelated_numpy_import_failure_is_not_remapped(monkeypatch):
    original = builtins.__import__
    def broken_numpy(path, *args, **kwargs):
        if path == 'numpy._core.numeric':
            raise ModuleNotFoundError('Missing actual dependency', name='unrelated_dependency')
        return original(path, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', broken_numpy)
    with pytest.raises(ModuleNotFoundError, match='actual dependency'):
        NexusUnpickler(BytesIO()).find_class('numpy._core.numeric', '_frombuffer')
