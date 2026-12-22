"""Opt-in investigation outside the supported single-controller contract."""
from collections import Counter
import json
from pathlib import Path

from .workflow_support import read_simulation_state

from .test_workflow_recovery import (require_precondition,start_driver,starts,
                                    stop_owned_processes,wait_for)


def investigate_concurrent_controllers(tmp_path):
    manifest=tmp_path/'manifest.json'
    manifest.write_text(json.dumps({'nodes':[
        {'label':'A','seed':5,'gate':str(tmp_path/'release')},
        {'label':'B','seed':3,'dependencies':[
            {'producer':'A','results':['value','artifact']}]}]}))
    drivers=[]
    try:
        first=start_driver(tmp_path,manifest,'first-controller')
        drivers.append(first)
        wait_for(lambda: starts(tmp_path),timeout=30)
        image=Path(json.loads((tmp_path/'layout.json').read_text())['A']['image'])
        def saved_identity():
            state=read_simulation_state(image)
            return state.submitted and state.process_id is not None
        wait_for(saved_identity,timeout=30)
        require_precondition(first.poll() is None,'original gated controller exited before contention')
        require_precondition(Counter(e['label'] for e in starts(tmp_path))==Counter(A=1),'original application-start count')
        second=start_driver(tmp_path,manifest,'second-controller')
        drivers.append(second)
        def second_decided():
            return (second.poll() is not None or len(starts(tmp_path))>1 or
                    (tmp_path/'driver_reconstructed').read_text()==str(second.pid))
        wait_for(second_decided,timeout=30)
        early_success=second.poll()==0
        (tmp_path/'release').touch()
        assert first.wait(timeout=120)==0,'Concurrent access damaged the original controller'
        second_code=second.wait(timeout=120)
        assert not early_success,'Second controller reported completion while required work was still gated'
        if second_code!=0:
            diagnostic=(tmp_path/'second-controller.log').read_text().lower()
            assert any(text in diagnostic for text in ['concurrent','lock','already running','in use']),diagnostic
        assert Counter(e['label'] for e in starts(tmp_path))==Counter(A=1,B=1)
        layout=json.loads((tmp_path/'layout.json').read_text())
        assert json.loads(Path(layout['B']['result']).read_text())['value']==13
    finally:
        stop_owned_processes(tmp_path,drivers)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=False)
    investigate_concurrent_controllers(args.root)
