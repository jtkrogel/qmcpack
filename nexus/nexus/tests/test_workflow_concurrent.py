"""Sequential controller handoff under the single-ProjectManager contract."""
from collections import Counter
import json
from pathlib import Path

from .test_workflow_recovery import start_driver, starts, stop_owned_processes, wait_for
from .workflow_support import read_simulation_state


def test_sequential_controllers_preserve_one_surviving_execution(tmp_path):
    spec = dict(monitor=False, expect_complete=False, nodes=[
        dict(label='A', seed=5, gate=str(tmp_path/'release'))])
    manifest = tmp_path/'manifest.json'; manifest.write_text(json.dumps(spec))
    drivers = []
    try:
        original_id = None
        for phase in ['first-controller', 'second-controller']:
            controller = start_driver(tmp_path, manifest, phase); drivers.append(controller)
            assert controller.wait(timeout=120) == 0
            wait_for(lambda: starts(tmp_path), timeout=60)
            layout = json.loads((tmp_path/'layout.json').read_text())
            saved = read_simulation_state(layout['A']['image'])
            if original_id is None:
                original_id = saved.process_id
            assert saved.process_id == original_id
            assert Counter(row['label'] for row in starts(tmp_path)) == Counter(A=1)
        spec.pop('monitor'); spec.pop('expect_complete')
        spec['nodes'] += [dict(label='B', seed=3, dependencies=[
            dict(producer='A', results=['value', 'artifact'])]), dict(label='C', seed=7)]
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
