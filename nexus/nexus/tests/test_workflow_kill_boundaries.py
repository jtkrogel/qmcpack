"""Real controller SIGKILL at production I/O and progression boundaries."""
from collections import Counter
import json
from pathlib import Path
import signal

import pytest

from .test_workflow_recovery import require_precondition, start_driver, starts, stop_owned_processes
from .test_workflow_slurm import emulated_queue


def manifest_for(root, copy=False, backend='workstation'):
    root.mkdir(parents=True,exist_ok=True)
    a={'label':'A','seed':5}
    if copy:
        source=root/'assets'/'payload.json'
        source.parent.mkdir()
        source.write_text(json.dumps({'label':'external','value':19,'padding':'x'*70000}))
        a['asset']=str(source)
    spec={'backend':backend,'nodes':[a,{'label':'B','seed':3,'dependencies':[
        {'producer':'A','results':['value','artifact']}]}]}
    path=root/'manifest.json';path.write_text(json.dumps(spec))
    return path,spec


def result_values(root):
    layout=json.loads((root/'layout.json').read_text())
    return {label:json.loads(Path(item['result']).read_text())['value'] for label,item in layout.items()}


def finish_and_validate(root,manifest,drivers,copy=False):
    resumed=start_driver(root,manifest,'final')
    drivers.append(resumed)
    assert resumed.wait(timeout=120)==0
    expected={'A':24,'B':51} if copy else {'A':5,'B':13}
    assert result_values(root)==expected
    assert Counter(event['label'] for event in starts(root))==Counter(A=1,B=1)
    if copy:
        assert (root/'runs/A/payload.json').read_bytes()==(root/'assets/payload.json').read_bytes()
    return expected


@pytest.mark.parametrize('boundary',[
    'input_write', 'input_image_write', 'analyzer_image_write',
    pytest.param('sim_image_write', marks=pytest.mark.xfail(strict=True, raises=AssertionError,
        reason='WF-BUG-001: interrupted serialization leaves an unreadable simulation image')),
    pytest.param('copy', marks=pytest.mark.xfail(strict=True, raises=AssertionError,
        reason='WF-BUG-012: interrupted file copy is reused as its own input source')),
    'before_submit','analysis','analysis_committed','incorporation',
])
def test_kill_resume_preserves_results_and_application_count(tmp_path,boundary):
    reference=tmp_path/'reference'
    reference_manifest,_=manifest_for(reference,copy=boundary=='copy')
    root=tmp_path/'interrupted'
    manifest,_=manifest_for(root,copy=boundary=='copy')
    drivers=[]
    try:
        control=start_driver(reference,reference_manifest,'uninterrupted')
        drivers.append(control)
        require_precondition(control.wait(timeout=120)==0, 'uninterrupted reference did not complete')
        expected_reference={'A':24,'B':51} if boundary=='copy' else {'A':5,'B':13}
        require_precondition(result_values(reference)==expected_reference, 'uninterrupted reference values')
        require_precondition(Counter(event['label'] for event in starts(reference))==Counter(A=1,B=1), 'uninterrupted reference starts')
        interrupted=start_driver(root,manifest,'killed',boundary=boundary)
        drivers.append(interrupted)
        require_precondition(interrupted.wait(timeout=120)==-signal.SIGKILL, 'requested SIGKILL boundary was not reached')
        evidence=json.loads((root/'kill_boundary.json').read_text())
        require_precondition(evidence['boundary']==boundary, 'wrong SIGKILL boundary')
        require_precondition(evidence['controller_pid']==interrupted.pid, 'wrong killed controller')
        if boundary in ('input_write','copy','sim_image_write','input_image_write','analyzer_image_write'):
            require_precondition(0<evidence['bytes_written']<evidence['total_bytes'], 'I/O was not interrupted after a partial write')
            path=Path(evidence['destination'] if boundary=='copy' else evidence['path'])
            require_precondition(path.stat().st_size==evidence['bytes_written'], 'partial artifact size changed before resume')
        expected=finish_and_validate(root,manifest,drivers,copy=boundary=='copy')
        assert result_values(reference)==expected
        assert Counter(event['label'] for event in starts(reference))==Counter(A=1,B=1)
    finally:
        stop_owned_processes(root,drivers)


def test_repeated_kills_across_static_workflow_boundaries(tmp_path):
    manifest,_=manifest_for(tmp_path)
    drivers=[]
    try:
        for boundary in ['input_write','before_submit','analysis','incorporation']:
            interrupted=start_driver(tmp_path,manifest,'killed-'+boundary,boundary=boundary)
            drivers.append(interrupted)
            require_precondition(interrupted.wait(timeout=120)==-signal.SIGKILL, 'requested SIGKILL boundary was not reached')
            assert json.loads((tmp_path/'kill_boundary.json').read_text())['boundary']==boundary
        finish_and_validate(tmp_path,manifest,drivers)
    finally:
        stop_owned_processes(tmp_path,drivers)


@pytest.mark.parametrize('boundary',[
    'before_submit',
    pytest.param('after_submit', marks=pytest.mark.xfail(strict=True, raises=AssertionError,
        reason='WF-BUG-011: accepted job identity is lost and current upstream resubmits it')),
])
def test_generic_slurm_submission_window_resumes(tmp_path,emulated_queue,boundary):
    manifest,spec=manifest_for(tmp_path,backend='generic_slurm')
    emulated_queue('configure',{'hold':True})
    drivers=[]
    try:
        interrupted=start_driver(tmp_path,manifest,'killed',boundary=boundary)
        drivers.append(interrupted)
        require_precondition(interrupted.wait(timeout=120)==-signal.SIGKILL, 'requested SIGKILL boundary was not reached')
        evidence=json.loads((tmp_path/'kill_boundary.json').read_text())
        require_precondition(evidence['boundary']==boundary, 'wrong SIGKILL boundary')
        before=emulated_queue('inspect')['jobs']
        require_precondition(len(before)==(0 if boundary=='before_submit' else 1), 'unexpected scheduler acceptance state')
        if before:require_precondition(evidence['system_id']==next(iter(before.values()))['id'], 'accepted scheduler identity mismatch')
        require_precondition(starts(tmp_path)==[], 'a held scheduler job unexpectedly started')
        spec.update(monitor=False,expect_complete=False)
        manifest.write_text(json.dumps(spec))
        resumed=start_driver(tmp_path,manifest,'one-poll-resume')
        drivers.append(resumed)
        assert resumed.wait(timeout=120)==0
        records=emulated_queue('inspect')['jobs']
        assert len(records)==1,'A required unsubmitted job was stranded'
        actual_id=next(iter(records.values()))['id']
        report=json.loads((tmp_path/'driver_result.json').read_text())
        assert report['A']['process_id']==actual_id,'Accepted scheduler identity was not recovered'
        spec.pop('monitor');spec.pop('expect_complete')
        manifest.write_text(json.dumps(spec))
        emulated_queue('configure',{'hold':False})
        finish_and_validate(tmp_path,manifest,drivers)
        assert len(emulated_queue('inspect')['jobs'])==2
    finally:
        stop_owned_processes(tmp_path,drivers)
