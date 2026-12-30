"""Sequential controller handoff under the single-ProjectManager contract."""
from collections import Counter
import json
import signal
from pathlib import Path

from .workflow_support import (
    start_driver, starts, stop_owned_processes, wait_for, read_simulation_state,
)


def test_sequential_controllers_preserve_one_surviving_execution(tmp_path):
    # Keep A alive across restarts. A new controller must neither
    # duplicate A nor hold up independent C.
    spec = dict(
        monitor         = False,
        expect_complete = False,
        nodes           = [
        dict(label='A', seed=5, gate=str(tmp_path/'release'))]
        )
    manifest = tmp_path/'manifest.json'; manifest.write_text(json.dumps(spec))
    drivers = []
    try:
        original_id = None
        for phase in ['first-controller', 'second-controller']:
            spec['monitor'] = phase == 'second-controller'
            manifest.write_text(json.dumps(spec))
            controller = start_driver(tmp_path, manifest, phase); drivers.append(controller)
            if phase == 'first-controller':
                assert controller.wait(timeout=120) == 0
            else:
                wait_for(lambda: (tmp_path/'driver_reconstructed').read_text() == str(controller.pid), timeout=60)
                controller.kill()
                assert controller.wait(timeout=10) == -signal.SIGKILL
            wait_for(lambda: len(starts(tmp_path))>0, timeout=60)
            layout = json.loads((tmp_path/'layout.json').read_text())
            saved = read_simulation_state(layout['A']['image'])
            if original_id is None:
                original_id = saved.process_id
            assert saved.process_id == original_id
            assert Counter(row['label'] for row in starts(tmp_path)) == Counter(A=1)
        spec.pop('monitor'); spec.pop('expect_complete')
        spec['nodes'] += [dict(
            label        = 'B',
            seed         = 3,
            dependencies = [
            dict(producer='A', results=['value', 'artifact'])]
            ), dict(label='C', seed=7)]
        manifest.write_text(json.dumps(spec))
        final = start_driver(tmp_path, manifest, 'extended-controller'); drivers.append(final)
        wait_for(lambda: (tmp_path/'runs/C/C.result.json').is_file(), timeout=60)
        assert Counter(row['label'] for row in starts(tmp_path)) == Counter(A=1, C=1)
        (tmp_path/'release').touch()
        assert final.wait(timeout=120) == 0
        assert Counter(row['label'] for row in starts(tmp_path)) == Counter(A=1, B=1, C=1)
        layout = json.loads((tmp_path/'layout.json').read_text())
        assert json.loads(Path(layout['B']['result']).read_text())['value'] == 13
        assert read_simulation_state(layout['A']['image']).process_id == original_id
    finally:
        stop_owned_processes(tmp_path, drivers)
