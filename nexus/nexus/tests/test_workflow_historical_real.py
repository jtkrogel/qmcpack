"""Old real-analyzer caches feeding newly added real consumers; no QE launch."""
import hashlib
import json
import pickle
from pathlib import Path
import shutil

import numpy as np
import pytest

from nexus.machines import job
from nexus.nexus_base import nexus_config
from nexus.pwscf import Pwscf
from nexus.pwscf_input import PwscfInput
from . import create_pseudo_files, isolate_nexus_core

FIXTURES = Path(__file__).with_name('historical_workflow_files') / 'pwscf_analyzers'


@pytest.mark.parametrize('version', [
    'current',
    'pre_package', 'pre_timestamps',
])
@pytest.mark.parametrize('cache_only', [False, True])
def test_historical_relaxation_cache_feeds_new_written_scf(tmp_path, version, cache_only):
    @isolate_nexus_core
    def check(tmp_path):
        original = FIXTURES / ('pre_package' if version == 'current' else version)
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
            assert producer.check_result('structure', consumer)
            consumer.create_directories()
            consumer.get_dependencies()
            consumer.write_inputs()
            written = PwscfInput(Path(consumer.locdir) / consumer.infile)
            received = written.return_structure()
            received.change_units('B')
            assert list(received.elem) == expected['elem']
            np.testing.assert_allclose(received.axes, expected['axes_bohr'], atol=1e-7)
            # PWSCF input generation may wrap equivalent periodic images.
            fractional_difference = (received.pos - np.asarray(expected['pos_bohr'])).dot(
                np.linalg.inv(np.asarray(expected['axes_bohr'])))
            np.testing.assert_allclose(fractional_difference - np.rint(fractional_difference),
                                       0, atol=1e-7)
        assert image.read_bytes() == original_cache
    check(tmp_path)


@pytest.mark.parametrize('contents', [b'not a pickle', b'\x80\x05'])
def test_corrupt_analyzer_cache_keeps_deserialization_error(tmp_path, contents):
    from nexus.nexus_base import NexusCore
    image = tmp_path/'bad.p'; image.write_bytes(contents)
    with pytest.raises((pickle.UnpicklingError, EOFError)):
        NexusCore().load(image)


def test_unrelated_removed_class_is_not_mapped(tmp_path, monkeypatch):
    import sys
    from types import ModuleType
    from nexus.nexus_base import NexusCore
    module = ModuleType('unrelated_cache_fixture')
    cls = type('RemovedType', (), {'__module__': module.__name__})
    module.RemovedType = cls
    monkeypatch.setitem(sys.modules, module.__name__, module)
    image = tmp_path/'unknown.p'; image.write_bytes(pickle.dumps(cls()))
    del module.RemovedType
    with pytest.raises(AttributeError, match='RemovedType'):
        NexusCore().load(image)


def test_current_user_class_keeps_its_module_even_if_named_like_nexus(tmp_path, monkeypatch):
    # A broad pickle compatibility rule could silently substitute a
    # Nexus class for a user's class.
    import sys
    from types import ModuleType
    from nexus.developer import obj
    from nexus.nexus_base import NexusCore
    module = ModuleType('structure')
    cls = type('Structure', (), {'__module__': 'structure'})
    module.Structure = cls
    monkeypatch.setitem(sys.modules, 'structure', module)
    payload = cls(); payload.user_value = 7
    image = tmp_path/'current.p'; image.write_bytes(pickle.dumps(obj(payload=payload)))
    loaded = NexusCore(); loaded.load(image)
    assert type(loaded.payload) is cls and loaded.payload.user_value == 7
