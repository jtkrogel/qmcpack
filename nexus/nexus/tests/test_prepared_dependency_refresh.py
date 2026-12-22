"""Generated files receive actual dependencies before first execution."""
from collections import Counter
import json
from pathlib import Path
import pickle
import signal

import pytest

from nexus.developer import obj
from nexus.nexus_base import nexus_config
from .test_workflow_dags import make_sim, workflow_context
from .test_workflow_recovery import start_driver, starts, stop_owned_processes
from .test_workflow_slurm import emulated_queue


@pytest.mark.parametrize('backend', ['workstation', 'generic_slurm'])
@pytest.mark.parametrize('legacy', [False, True])
@pytest.mark.parametrize('interrupt_refresh', [False, True])
def test_prepared_input_refresh_is_recoverable(tmp_path, emulated_queue, backend, legacy, interrupt_refresh):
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
        if legacy:
            for item in layout.values():
                path = Path(item['image']); fields = pickle.loads(path.read_bytes())
                fields.pop('submission_state', None); fields.pop('process_identity', None)
                path.write_bytes(pickle.dumps(fields))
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


@pytest.mark.parametrize('submitted', [False, True])
def test_refresh_changes_only_unstarted_data_consumers(workflow_context, monkeypatch, submitted):
    a = make_sim(workflow_context, 'A', 2)
    b = make_sim(workflow_context, 'B', 3, [(a, 'value')])
    nexus_config.generate_only = True
    b.create_directories(); b.get_dependencies(); b.write_inputs(); b.send_files()
    path = Path(b.locdir)/b.infile
    original = path.read_bytes(), path.stat().st_mtime_ns
    nexus_config.generate_only = False; b.got_dependencies = False
    b.submitted = submitted
    if submitted:
        b.job.status = b.job.states.running
    b.renew_app_command = True
    monkeypatch.setattr(a, 'get_result', lambda *args: obj(value=2))
    monkeypatch.setattr(b, 'app_command', lambda: 'updated-command '+str(b.input.scalar_inputs.get('A')))
    b.get_dependencies()
    assert b.setup == submitted and b.sent_files == submitted
    assert b.job.app_command == 'updated-command 2'
    assert (path.read_bytes(), path.stat().st_mtime_ns) == original
    if not submitted:
        b.write_inputs(); b.send_files()
        assert json.loads(path.read_text())['scalar_inputs'] == {'A': 2}


def test_order_only_dependencies_do_not_invalidate_prepared_files(workflow_context):
    a = make_sim(workflow_context, 'A', 2)
    b = make_sim(workflow_context, 'B', 3, [(a, 'other')])
    nexus_config.generate_only = True
    b.create_directories(); b.get_dependencies(); b.write_inputs(); b.send_files()
    path = Path(b.locdir)/b.infile
    original = path.read_bytes(), path.stat().st_mtime_ns
    nexus_config.generate_only = False; b.got_dependencies = False
    b.get_dependencies()
    assert b.setup and b.sent_files
    assert (path.read_bytes(), path.stat().st_mtime_ns) == original
