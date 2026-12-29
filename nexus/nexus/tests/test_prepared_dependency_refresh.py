"""Generated files receive actual dependencies before first execution."""
from collections import Counter
import json
from pathlib import Path
import signal

import pytest

from .workflow_support import start_driver, starts, stop_owned_processes
from .test_workflow_slurm import emulated_queue


@pytest.mark.parametrize('backend', ['workstation', 'generic_slurm'])
@pytest.mark.parametrize('interrupt_refresh', [False, True])
def test_prepared_input_refresh_is_recoverable(tmp_path, emulated_queue, backend, interrupt_refresh):
    nodes = [{'label': 'A', 'seed': 2}, {'label': 'B', 'seed': 3, 'dependencies': [
        {'producer': 'A', 'results': ['value', 'artifact']}]}]
    spec = {'backend': backend, 'nodes': nodes, 'generate_only': True,
            'stages': ['setup'], 'expect_complete': False}
    manifest = tmp_path/'manifest.json'; manifest.write_text(json.dumps(spec))
    drivers = []
    try:
        prepared = start_driver(tmp_path, manifest, 'prepared'); drivers.append(prepared)
        assert prepared.wait(timeout=90) == 0
        assert not starts(tmp_path)
        layout = json.loads((tmp_path/'layout.json').read_text())
        assert json.loads(Path(layout['B']['input']).read_text())['scalar_inputs'] == {}
        spec = {'backend': backend, 'nodes': nodes, 'boundary_sim': 'B'}
        manifest.write_text(json.dumps(spec))
        if interrupt_refresh:
            interrupted = start_driver(tmp_path, manifest, 'refresh-kill', boundary='input_write')
            drivers.append(interrupted)
            assert interrupted.wait(timeout=90) == -signal.SIGKILL
            assert Counter(e['label'] for e in starts(tmp_path)) == Counter(A=1)
        resumed = start_driver(tmp_path, manifest, 'execute'); drivers.append(resumed)
        assert resumed.wait(timeout=120) == 0, (tmp_path/'execute.log').read_text()
        assert Counter(e['label'] for e in starts(tmp_path)) == Counter(A=1, B=1)
        assert json.loads(Path(layout['B']['result']).read_text())['value'] == 7
        payload = json.loads(Path(layout['B']['input']).read_text())
        assert payload['scalar_inputs'] == {'A': 2}
        assert payload['artifact_inputs'] == {'A': layout['A']['result']}
        unchanged = start_driver(tmp_path, manifest, 'unchanged'); drivers.append(unchanged)
        assert unchanged.wait(timeout=90) == 0
        assert Counter(e['label'] for e in starts(tmp_path)) == Counter(A=1, B=1)
    finally:
        stop_owned_processes(tmp_path, drivers)
