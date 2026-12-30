"""Resume archived workflows and load historical analyzer and NumPy caches."""

import builtins
import hashlib
import importlib
import json
import os
import pickle
import shutil
from collections import Counter
from copy import deepcopy
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from ..machines import job
from ..nexus_base import NexusUnpickler, nexus_config
from ..pwscf import Pwscf
from ..pwscf_input import PwscfInput
from ..testing import value_eq
from . import NexusTestOrder, create_pseudo_files, isolate_nexus_core
from .workflow_support import SOURCE_ROOT, run_script, starts

pytestmark = pytest.mark.order(NexusTestOrder.PWSCF_SIMULATION)


FIXTURES = Path(__file__).with_name('historical_workflow_files')
CASES = [prefix+'_'+boundary for prefix in ('pre_package', 'pre_timestamps')
       for boundary in ('setup', 'finished', 'completed')]


@pytest.mark.parametrize('case', CASES)
def test_historical_resume(tmp_path, case, monkeypatch):
    """Rewriting these images with current defaults would hide missing fields from
    older Nexus versions.
    """
    original = FIXTURES/case
    provenance = json.loads((original/'provenance.json').read_text())
    assert provenance['state_files_rewritten'] is False
    for filename, digest in provenance['files'].items():
        assert hashlib.sha256((original/filename).read_bytes()).hexdigest() == digest, \
            f'Historical fixture {case}/{filename} changed before the resume test ran'
    shutil.copytree(original, tmp_path, dirs_exist_ok=True)
    manifest = tmp_path/'manifest.json'
    manifest.write_text(json.dumps({'nodes': [
        {'label': 'D', 'seed': 11, 'dependencies': [
            {'producer': 'B', 'results': ['value', 'artifact']},
            {'producer': 'C', 'results': ['artifact']}]},
        {'label': 'A', 'seed': 5},
        {'label': 'C', 'seed': 7},
        {'label': 'B', 'seed': 3, 'dependencies': [
            {'producer': 'A', 'results': ['value', 'artifact']}]},
    ]}))
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    monkeypatch.delenv('NEXUS_WORKFLOW_OLD_LAYOUT', raising=False)
    phase = 'resumed'
    run_script(tmp_path, manifest, phase)
    imported = json.loads((tmp_path/'driver_environment.json').read_text())
    assert Path(imported['nexus']).is_relative_to(SOURCE_ROOT)
    assert Counter(event['label'] for event in starts(tmp_path)) == Counter(A=1, B=1, C=1, D=1), \
        f'Resuming {case} must run only unfinished or newly added calculations'
    layout = json.loads((tmp_path/'layout.json').read_text())
    for label, value in {'A': 5, 'B': 13, 'C': 7, 'D': 44}.items():
        assert json.loads(Path(layout[label]['result']).read_text())['value'] == value, \
            f'Restoring {case} must preserve dependency values for {label}'
    join = json.loads(Path(layout['D']['input']).read_text())
    assert join['scalar_inputs'] == {'B': 13}
    assert join['artifact_inputs'] == {'B': layout['B']['result'], 'C': layout['C']['result']}, \
        'The new join must use files from the restored run tree'
#end def test_historical_resume


@isolate_nexus_core
def test_cached_system(tmp_path):
    """Stage pseudos with systems saved before and after binding was supported."""
    from ..pseudoset import PseudoSet
    from ..pwscf import generate_pwscf
    from .test_pwscf_simulation import get_system

    nexus_config.local_directory  = str(tmp_path)
    nexus_config.remote_directory = str(tmp_path)
    create_pseudo_files(tmp_path, ['C.BFD.upf'], ['library copy'])
    for bound in (False, True):
        system = get_system()
        if bound:
            pseudos = PseudoSet(
                codes    = 'espresso',
                pseudos  = {'C': tmp_path/'pseudopotentials/C.BFD.upf'},
                Zeff_map = {'C': 4},
                )
            system.update_pseudos(pseudos)
            # An explicitly bound file need not be in the library.
            PseudoSet.pseudo_files.clear()
        else:
            del system.pseudos
        restored = NexusUnpickler(BytesIO(pickle.dumps(system))).load()
        sim = generate_pwscf(
            identifier  = 'bound' if bound else 'legacy',
            path        = 'bound' if bound else 'legacy',
            system      = restored,
            job         = job(machine='ws1', cores=1),
            pseudos     = None if bound else ['C.BFD.upf'],
            calculation = 'scf',
            ecutwfc     = 20,
            )
        sim.create_directories()
        sim.write_inputs()
        # A setup-only image copied from another host names its old library.
        current_files = sim.files
        sim.files = {str(tmp_path/'old-library/C.BFD.upf')}
        sim.save_image()
        sim.files = current_files
        sim.reconstruct_cascade()
        sim.send_files()
        staged = Path(sim.remdir)/'C.BFD.upf'
        assert staged.read_text() == 'library copy'
        staged.write_text('edited copy')
        sim.sent_files = False
        sim.send_files()
        assert staged.read_text() == 'edited copy', \
            'Restaging a calculation must preserve its locally edited pseudopotential'
#end def test_cached_system


@isolate_nexus_core
def test_native_scf(tmp_path):
    """A new density consumer must be able to use an old SCF run even when QE is
    unavailable locally.
    """
    original = Path(__file__).with_name('historical_workflow_files')/'native_pwscf_finished'
    provenance = json.loads((original/'provenance.json').read_text())
    assert provenance['scientific_executable_invoked'] is True
    assert provenance['state_files_rewritten'] is False
    for name, digest in provenance['files'].items():
        assert hashlib.sha256((original/name).read_bytes()).hexdigest() == digest
    case = tmp_path/'case'
    shutil.copytree(original, case)
    pseudo = Path(__file__).parents[1]/'examples/qmcpack/pseudopotentials/C.BFD.upf'
    create_pseudo_files(tmp_path, ['C.BFD.upf'], [pseudo.read_text()])
    shutil.copyfile(pseudo, case/'runs/diamond/scf/C.BFD.upf')
    nexus_config.local_directory  = '.'
    nexus_config.remote_directory = '.'
    nexus_config.runs             = 'runs'
    nexus_config.results          = 'results'
    nexus_config.quiet            = True
    previous = os.getcwd()
    try:
        os.chdir(case)
        input = PwscfInput('runs/diamond/scf/scf.in')
        system = input.return_system(C=4)
        producer = Pwscf(
                       identifier = 'scf',
                       path       = 'diamond/scf',
                       input      = input,
                       system     = system,
                       job        = job(machine='ws1', cores=1, serial=True)
                       )
        machine = producer.job.get_machine()
        before = (set(machine.waiting), set(machine.running), set(machine.processes))
        producer.reconstruct_cascade()
        assert producer.finished and producer.got_output and not producer.analyzed
        assert not producer.failed and producer.process_id == provenance['scheduler_id'], \
            'Adopt the original SCF result and scheduler identity for further analysis'
        producer.analyze()
        assert producer.analyzed
        energy = producer.load_analyzer_image().energy('Ry')
        assert np.isfinite(energy)
        assert value_eq(energy, provenance['energy_Ry'], atol=1e-6, rtol=0), \
            'Reading old SCF output must reproduce its recorded energy in Ry'
        received_input = PwscfInput('runs/diamond/scf/scf.in')
        received_input.control.calculation = 'nscf'
        consumer = Pwscf(
                       identifier = 'consumer',
                       path       = 'diamond/consumer',
                       input      = received_input,
                       system     = deepcopy(system),
                       job        = job(machine='ws1', cores=1, serial=True)
                       )
        consumer.sync_from_scf = False
        consumer.depends(producer, 'charge_density')
        assert producer.check_result('charge_density', consumer)
        consumer.create_directories()
        consumer.get_dependencies()
        consumer.write_inputs()
        source = Path(producer.locdir)/'pwscf_output/pwscf.save/charge-density.hdf5'
        destination = Path(consumer.locdir)/'pwscf_output/pwscf.save/charge-density.hdf5'
        assert destination.is_symlink() and destination.resolve() == source.resolve()
        with h5py.File(source, 'r') as expected, h5py.File(destination, 'r') as actual:
            for name in ('MillerIndices', 'rhotot_g'):
                np.testing.assert_array_equal(actual[name][...], expected[name][...])
        written = PwscfInput(Path(consumer.locdir)/consumer.infile)
        assert written.control.calculation == 'nscf' and written.system.nat == 2
        assert (set(machine.waiting), set(machine.running), set(machine.processes)) == before, \
            'Analyzing archived output must not trigger another calculation'
    finally:
        os.chdir(previous)
#end def test_native_scf


ANALYZERS = Path(__file__).with_name('historical_workflow_files') / 'pwscf_analyzers'


@pytest.mark.parametrize('version', [
    'current',
    'pre_package', 'pre_timestamps',
])
@pytest.mark.parametrize('cache_only', [False, True])
def test_relaxation_cache(tmp_path, version, cache_only):
    """Read an older relaxed structure even when the raw output is no longer present."""
    @isolate_nexus_core
    def check(tmp_path):
        original = ANALYZERS / ('pre_package' if version == 'current' else version)
        provenance = json.loads((original / 'provenance.json').read_text())
        assert provenance['state_files_rewritten'] is False
        assert provenance['scientific_executable_invoked'] is False
        for name, digest in provenance['files'].items():
            assert hashlib.sha256((original / name).read_bytes()).hexdigest() == digest
        shutil.copytree(original, tmp_path, dirs_exist_ok=True)
        nexus_config.local_directory  = str(tmp_path)
        nexus_config.remote_directory = str(tmp_path)
        nexus_config.runs             = ''
        nexus_config.results          = 'results'
        nexus_config.quiet            = True
        create_pseudo_files(tmp_path, ['C.BFD.upf'])
        initial = PwscfInput(tmp_path / 'relax' / 'relax.in')
        system = initial.return_system(C=4)
        producer = Pwscf(
                         identifier = 'relax',
                         path       = 'relax',
                         input      = initial,
                         system     = system,
                         job        = job(machine='ws1', cores=1)
                         )
        if version == 'current':
            producer.save_analyzer_image(producer.analyzer_type(producer, analyze=True))
        image = Path(producer.imresdir) / producer.analyzer_image
        assert image.is_file()
        original_cache = image.read_bytes()
        if cache_only:
            (tmp_path/'relax/relax.out').unlink()
        expected = provenance['expected']
        assert expected['relaxation_steps'] == 4
        assert expected['pos_bohr'][0] == [-0.089936864] * 3
        for label in ('scf_left', 'scf_right'):
            input = PwscfInput(tmp_path / 'relax' / 'relax.in')
            input.control.calculation = 'scf'
            consumer = Pwscf(
                             identifier = label,
                             path       = label,
                             input      = input,
                             system     = system.copy(),
                             job        = job(machine='ws1', cores=1)
                             )
            consumer.depends(producer, 'structure')
            assert producer.check_result('structure', consumer), \
                'A saved relaxation must supply a new SCF input without rerunning QE'
            consumer.create_directories()
            consumer.get_dependencies()
            consumer.write_inputs()
            written = PwscfInput(Path(consumer.locdir) / consumer.infile)
            received = written.return_structure()
            received.change_units('B')
            assert list(received.elem) == expected['elem']
            axes = np.asarray(expected['axes_bohr'])
            assert received.axes.shape == axes.shape
            assert np.isfinite(received.axes).all() and np.isfinite(received.pos).all()
            assert value_eq(received.axes, axes, atol=1e-7, rtol=1e-7), \
                f'The new SCF must use the cell from the {version} cache'
            # PWSCF input generation may wrap equivalent periodic images.
            fractional_difference = (received.pos - np.asarray(expected['pos_bohr'])).dot(
                np.linalg.inv(axes))
            assert value_eq(fractional_difference - np.rint(fractional_difference),
                            np.zeros_like(fractional_difference), atol=1e-7), \
                f'SCF positions must match the {version} relaxation up to periodic images'
        assert image.read_bytes() == original_cache, \
            'Reading an old analyzer must not rewrite the cache needed by the original run'
    check(tmp_path)
#end def test_relaxation_cache


@pytest.mark.parametrize('contents', [b'not a pickle', b'\x80\x05'])
def test_corrupt_analyzer(tmp_path, contents):
    """Report the original error when a cache is corrupt."""
    from ..nexus_base import NexusCore
    image = tmp_path/'bad.p'; image.write_bytes(contents)
    with pytest.raises((pickle.UnpicklingError, EOFError)):
        NexusCore().load(image)
#end def test_corrupt_analyzer


def test_removed_class(tmp_path, monkeypatch):
    import sys
    from types import ModuleType

    from ..nexus_base import NexusCore
    module = ModuleType('unrelated_cache_fixture')
    cls = type('RemovedType', (), {'__module__': module.__name__})
    module.RemovedType = cls
    monkeypatch.setitem(sys.modules, module.__name__, module)
    image = tmp_path/'unknown.p'; image.write_bytes(pickle.dumps(cls()))
    del module.RemovedType
    with pytest.raises(AttributeError, match='RemovedType'):
        NexusCore().load(image)
#end def test_removed_class


def test_user_class(tmp_path, monkeypatch):
    """A broad pickle compatibility rule could silently substitute a Nexus class for a
    user's class.
    """
    import sys
    from types import ModuleType

    from ..nexus_base import NexusCore
    module = ModuleType('structure')
    cls = type('Structure', (), {'__module__': 'structure'})
    module.Structure = cls
    monkeypatch.setitem(sys.modules, 'structure', module)
    payload = cls(); payload.user_value = 7
    image = tmp_path/'current.p'; image.write_bytes(pickle.dumps(SimpleNamespace(payload=payload)))
    loaded = NexusCore(); loaded.load(image)
    assert type(loaded.payload) is cls and loaded.payload.user_value == 7, \
        'Loading a historical cache must not substitute a Nexus type for a user class'
#end def test_user_class


NUMPY_CACHES = Path(__file__).with_name('historical_workflow_files')/'numpy2_pickle'


@pytest.mark.parametrize('protocol', [4, 5])
def test_numpy2_cache(protocol):
    """Preserve array layout and scalar types when reopening older NumPy caches."""
    provenance = json.loads((NUMPY_CACHES/'provenance.json').read_text())
    assert provenance['numpy'].startswith('2.')
    path = NUMPY_CACHES/f'protocol{protocol}.p'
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
#end def test_numpy2_cache


@pytest.mark.parametrize('module,name,target', [
    ('numpy._core.numeric', '_frombuffer', 'numpy.core.numeric'),
    ('numpy._core.multiarray', '_reconstruct', 'numpy.core.multiarray'),
    ('numpy._core.multiarray', 'scalar', 'numpy.core.multiarray'),
])
def test_numpy_constructors(monkeypatch, module, name, target):
    """Older NumPy versions can store the same constructors under another name."""
    expected = getattr(importlib.import_module(target), name)
    original = builtins.__import__
    def without_numpy2(path, *args, **kwargs):
        if path == module:
            raise ModuleNotFoundError('NumPy 2 private module absent', name='numpy._core')
        return original(path, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', without_numpy2)
    assert NexusUnpickler(BytesIO()).find_class(module, name) is expected
#end def test_numpy_constructors


def test_unknown_numpy_global(monkeypatch):
    original = builtins.__import__
    def without_numpy2(path, *args, **kwargs):
        if path == 'numpy._core.multiarray':
            raise ModuleNotFoundError('NumPy 2 private module absent', name='numpy._core')
        return original(path, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', without_numpy2)
    with pytest.raises(ModuleNotFoundError, match='private module absent'):
        NexusUnpickler(BytesIO()).find_class('numpy._core.multiarray', 'not_a_pickle_constructor')
#end def test_unknown_numpy_global


def test_numpy_import_error(monkeypatch):
    original = builtins.__import__
    def broken_numpy(path, *args, **kwargs):
        if path == 'numpy._core.numeric':
            raise ModuleNotFoundError('Missing actual dependency', name='unrelated_dependency')
        return original(path, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', broken_numpy)
    with pytest.raises(ModuleNotFoundError, match='actual dependency'):
        NexusUnpickler(BytesIO()).find_class('numpy._core.numeric', '_frombuffer')
#end def test_numpy_import_error
