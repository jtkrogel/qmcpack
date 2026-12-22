"""Run an unchanged historical engine against the independent generic queue."""
import importlib
import json
import os
from pathlib import Path
import shlex
import sys
import time
from nexus_workflow_fixture_support import WorkflowInput,WorkflowSimulation

legacy=os.environ['NEXUS_WORKFLOW_OLD_LAYOUT']=='legacy'
prefix='' if legacy else 'nexus.'
base=importlib.import_module(prefix+'nexus_base')
machines=importlib.import_module(prefix+'machines')
project=importlib.import_module(prefix+'project_manager')
simulation=importlib.import_module(prefix+'simulation')
source=Path(os.environ['NEXUS_WORKFLOW_EXPECTED_SOURCE']).resolve()
origins={module.__name__:module.__file__ for module in [base,machines,project,simulation]}
assert all(Path(path).resolve().is_relative_to(source) for path in origins.values())
class HistoricalGenericSlurm(machines.Supercomputer):
    batch_capable=True
    redirect_output=True
    def write_job_header(self,request):
        return ('#!/bin/bash\n#SBATCH --output='+shlex.quote(request.outfile)+
                '\n#SBATCH --error='+shlex.quote(request.errfile)+'\nset -e\n')
machine=HistoricalGenericSlurm(nodes=2,procs_per_node=1,cores_per_proc=2,
    ram_per_node=4,queue_size=3,app_launcher='srun',sub_launcher='sbatch',
    queue_querier='squeue',job_remover='scancel',name='historical_generic_slurm')
project.ProjectManager.machine=machine
config=base.nexus_core
config.local_directory='.';config.remote_directory='.'
config.runs='runs';config.results='results';config.sleep=0.01
config.verbose=False;config.dynamic=False
config.stages=['setup','send_files','submit','get_output','analyze']
config.stages_set=set(config.stages);config.mode=config.modes.stages
root=Path.cwd()
a=WorkflowSimulation(identifier='A',path='A',job=machines.job(machine=machine.name,cores=1,serial=True),
    input=WorkflowInput('A',5,root/'events.jsonl',gate=root/'release'))
b=WorkflowSimulation(identifier='B',path='B',job=machines.job(machine=machine.name,cores=1,serial=True),
    input=WorkflowInput('B',3,root/'events.jsonl'),dependencies=[(a,'value','artifact')])
(root/'old_source.json').write_text(json.dumps({'revision':os.environ['NEXUS_WORKFLOW_OLD_REVISION'],
    'origins':origins,'python':sys.version,'pid':os.getpid()},indent=2)+'\n')
manager=project.ProjectManager();manager.add_simulations(a,b)
update=manager.update_process_ids
start=time.monotonic()
def checkpoint():
    update()
    if time.monotonic()-start>300:raise TimeoutError('Historical controller exceeded its test budget')
    if a.process_id is not None:
        (root/'old_checkpoint.json').write_text(json.dumps({'process_id':a.process_id,'pid':os.getpid(),
            'image':str(Path(a.imlocdir)/a.sim_image),'submitted':a.submitted}))
manager.update_process_ids=checkpoint
manager.run_project()
