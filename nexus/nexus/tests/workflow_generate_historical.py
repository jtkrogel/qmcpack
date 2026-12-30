"""Generate genuine historical state using the selected old engine unchanged."""
import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import time

from nexus_workflow_fixture_support import WorkflowInput, WorkflowSimulation

parser=argparse.ArgumentParser()
parser.add_argument('--boundary',choices=['setup','finished','completed'],required=True)
args=parser.parse_args()
legacy=os.environ.get('NEXUS_WORKFLOW_OLD_LAYOUT')=='legacy'
prefix='' if legacy else 'nexus.'
base=importlib.import_module(prefix+'nexus_base')
machines=importlib.import_module(prefix+'machines')
project=importlib.import_module(prefix+'project_manager')
simulation=importlib.import_module(prefix+'simulation')
expected=Path(os.environ['NEXUS_WORKFLOW_EXPECTED_SOURCE']).resolve()
for module in (base,machines,project,simulation):
    assert Path(module.__file__).resolve().is_relative_to(expected),module.__file__
config=base.nexus_core
config.local_directory  ='.'
config.remote_directory ='.'
config.runs             ='runs'
config.results          ='results'
config.sleep            =0.01
config.verbose          =False
config.dynamic          =False
stages=['setup','send_files']
if args.boundary!='setup':stages+=['submit','get_output']
if args.boundary=='completed':stages+=['analyze']
config.stages     =stages
config.stages_set =set(stages)
config.mode       =config.modes.stages
machine=machines.Workstation('historical_fixture_ws2',2,'mpirun')
project.ProjectManager.machine=machine
sim=WorkflowSimulation(
    identifier = 'A',
    path       = 'A',
    job        = machines.job(machine=machine.name,cores=1,serial=True),
    input      = WorkflowInput('A',5,'../../events.jsonl')
    )
manager=project.ProjectManager();manager.add_simulations(sim)
progress=manager.progress_cascades
deadline=time.monotonic()+120
def bounded():
    if time.monotonic()>deadline:raise TimeoutError('Historical fixture generation did not quiesce')
    progress()
manager.progress_cascades=bounded
manager.run_project()
assert sim.setup and sim.sent_files
if args.boundary=='setup':assert not sim.submitted and not sim.finished
if args.boundary=='finished':assert sim.finished and not sim.analyzed
if args.boundary=='completed':assert sim.completed()
report={'boundary':args.boundary,'source_origins':{module.__name__:module.__file__ for module in (base,machines,project,simulation)},'python':sys.version,'source_revision':os.environ['NEXUS_WORKFLOW_OLD_REVISION'], 'layout':'legacy' if legacy else 'packaged','flags':{name:bool(sim[name]) for name in ['setup','sent_files','submitted','finished','analyzed']},'image':str(Path(sim.imlocdir)/sim.sim_image),'files':{}}
for path in Path('.').rglob('*'):
    if path.is_file() and path.name!='provenance.json':report['files'][str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
Path('provenance.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report),flush=True)
