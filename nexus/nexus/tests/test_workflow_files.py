"""File-stage integrity and path handling with test-owned data only."""
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from nexus.nexus_base import nexus_config
from nexus.project_manager import ProjectManager
from nexus.tests.workflow_support import WorkflowInput,WorkflowSimulation
from nexus.machines import job
from .test_workflow_dags import make_sim,read_starts,run_project,workflow_context
from .workflow_support import SOURCE_ROOT,starts


def test_missing_required_file_can_be_repaired_before_submission(workflow_context):
    context=workflow_context
    nexus_config.local_directory  =str(context.root/'local')
    nexus_config.remote_directory =str(context.root/'remote')
    nexus_config.results          ='collected'
    assets=context.root/'assets';assets.mkdir()
    nexus_config.file_locations.append(str(assets))
    sim=make_sim(context,'A',5)
    sim.files.add('required payload.dat')
    sim.create_directories();sim.get_dependencies();sim.write_inputs()
    with pytest.raises(FileNotFoundError,match='required payload.dat'):
        sim.send_files()
    assert not sim.sent_files and not sim.submitted
    assert len(context.machine.processes)==0
    expected=b'input data\x00with binary contents\xff\n'
    (assets/'required payload.dat').write_bytes(expected)
    sim.send_files()
    assert sim.sent_files
    assert (Path(sim.remdir)/'required payload.dat').read_bytes()==expected
    assert (Path(sim.remdir)/sim.infile).read_bytes()==(Path(sim.locdir)/sim.infile).read_bytes()
    assert Path(sim.imremdir,sim.sim_image).exists()
    assert not context.event_log.exists()


def test_unique_identifiers_can_share_a_working_directory(workflow_context):
    # Sharing a directory is safe when the simulations use disjoint files.
    context=workflow_context
    a=WorkflowSimulation(
        identifier = 'A',
        path       = 'shared',
        job        = job(machine=context.machine.name,cores=1,serial=True),
        input      = WorkflowInput('A',5,context.event_log)
        )
    b=WorkflowSimulation(
        identifier   = 'B',
        path         = 'shared',
        job          = job(machine=context.machine.name,cores=1,serial=True),
        input        = WorkflowInput('B',3,context.event_log),
        dependencies = [(a,'value','artifact')]
        )
    run_project(context,[a,b])
    assert a.locdir==b.locdir and a.imlocdir!=b.imlocdir
    assert a.completed() and b.completed()
    assert json.loads(b.result_path().read_text())['value']==13
    assert read_starts(context)==Counter(A=1,B=1)


@pytest.mark.parametrize('field',['infile','outfile','errfile'])
def test_colliding_files_are_rejected_before_application_start(workflow_context,field):
    context=workflow_context
    sims=[]
    for label in ['A','B']:
        sims.append(WorkflowSimulation(
            identifier = label,
            path       = 'shared',
            job        = job(machine=context.machine.name,cores=1,serial=True),
            input      = WorkflowInput(label,1,context.event_log),
            **{field:'collision.txt'}
            ))
    manager=ProjectManager();manager.add_simulations(sims)
    with pytest.raises((FileExistsError,ValueError),match='overlap|collis|same file'):
        manager.run_project()
    assert len(context.machine.processes)==0 and not context.event_log.exists()


def test_space_in_workflow_path_preserves_unrelated_sibling(tmp_path):
    # Every shell token produced by the existing unsafe rm remains confined
    # to this test directory. The deliberately exposed sibling is test-owned.
    root=tmp_path/'project space';root.mkdir()
    sibling=tmp_path/'project';sibling.write_text('unrelated sibling must remain\n')
    manifest=root/'manifest.json'
    manifest.write_text(json.dumps({'nodes':[
        {'label':'A','seed':5},{'label':'B','seed':3,'dependencies':[
            {'producer':'A','results':['value','artifact']}]}]}))
    environment=os.environ.copy();environment['PYTHONPATH']=str(SOURCE_ROOT)
    with (root/'driver.log').open('w') as log:
        result=subprocess.run([sys.executable,'-B','-m','nexus.tests.workflow_driver',
            '--root',str(root),'--manifest',str(manifest)],
            cwd     = tmp_path,
            env     = environment,
            stdout  = log,
            stderr  = subprocess.STDOUT,
            timeout = 120
            )
    if result.returncode!=0:
        raise RuntimeError('Space-path workflow did not establish a completed reference: '+(root/'driver.log').read_text())
    if Counter(event['label'] for event in starts(root))!=Counter(A=1,B=1):
        raise RuntimeError('Space-path reference did not execute the intended applications once')
    layout=json.loads((root/'layout.json').read_text())
    assert json.loads(Path(layout['B']['result']).read_text())['value']==13
    assert sibling.is_file(),'Saving a simulation image removed an unrelated sibling file'
    assert sibling.read_text()=='unrelated sibling must remain\n'
