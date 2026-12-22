"""Opt-in unchanged-old/current controller transitions through a private queue."""
from collections import Counter
import argparse
import json,os,subprocess,sys,tempfile
from pathlib import Path
import pytest
parser=argparse.ArgumentParser()
parser.add_argument('--source',type=Path,required=True)
parser.add_argument('--sources',type=Path,required=True)
parser.add_argument('--root',type=Path,required=True)
parser.add_argument('--evidence',type=Path,required=True)
args=parser.parse_args()
source=args.source.resolve(strict=True)
sys.path.insert(0,str(source))
sys.path.insert(0,str(source/'nexus/tests'))
from nexus.tests.test_workflow_slurm import emulated_queue
from nexus.tests.test_workflow_recovery import wait_for,starts,stop_owned_processes
from nexus.nexus_base import NexusUnpickler
stage=args.sources.resolve(strict=True)
driver=Path(__file__).with_name('workflow_historical_queue_driver.py')
root=args.root.resolve()
root.mkdir(parents=True,exist_ok=False)
reports=[]
choices=[('pre_package','b87b5be77e782193b0b6d2b041c0b21100a9482d','legacy'),('pre_timestamps','2cd56c56531ef4d0371331238a1b0dffa9bf16da','packaged')]
for version,revision,layout in choices:
 for state in ('pending','running','finished_while_absent'):
  case=root/(version+'_'+state);case.mkdir()
  patch=pytest.MonkeyPatch();fixture=emulated_queue.__wrapped__(case,patch)
  queue=next(fixture)
  drivers=[]
  report={'version':version,'revision':revision,'boundary':state,'root':str(case)}
  try:
   if state=='pending':queue('configure',{'hold':True})
   old_environment=os.environ.copy()
   imports=stage/version/'nexus'/('lib' if layout=='legacy' else '')
   old_environment.update(PYTHONPATH=str(imports),PYTHONDONTWRITEBYTECODE='1',MPLCONFIGDIR=str(case/'matplotlib'),
       NEXUS_WORKFLOW_OLD_LAYOUT=layout,NEXUS_WORKFLOW_EXPECTED_SOURCE=str(stage/version),NEXUS_WORKFLOW_OLD_REVISION=revision,
       OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
   with (case/'old.log').open('w') as log:
    old=subprocess.Popen([sys.executable,'-B',str(driver)],cwd=case,env=old_environment,
        stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
   drivers.append(old)
   checkpoint=wait_for(lambda: json.loads((case/'old_checkpoint.json').read_text()),timeout=45)
   assert checkpoint['pid']==old.pid and checkpoint['submitted']
   with (case/checkpoint['image']).open('rb') as stream:image=NexusUnpickler(stream).load()
   assert image.process_id==checkpoint['process_id']
   if state!='pending':wait_for(lambda: starts(case),timeout=45)
   old.kill();assert old.wait(timeout=10)==-9
   initial=queue('inspect')['jobs'];assert len(initial)==1
   original_id=next(iter(initial.values()))['id']
   if state=='finished_while_absent':
    (case/'release').touch()
    wait_for(lambda:queue('inspect')['jobs'][str(original_id)]['state']=='CD',timeout=45)
   elif state=='running':
    event=starts(case)[0]
    process=Path('/proc')/str(event['pid'])
    assert process.exists() and (process/'stat').read_text().split()[2]!='Z'
   manifest=case/'manifest.json'
   manifest.write_text(json.dumps({'backend':'generic_slurm','nodes':[
    {'label':'D','seed':11,'dependencies':[{'producer':'B','results':['value','artifact']},{'producer':'C','results':['artifact']}]},
    {'label':'A','seed':5,'gate':str(case/'release')},{'label':'C','seed':7},
    {'label':'B','seed':3,'dependencies':[{'producer':'A','results':['value','artifact']}]}]}))
   current_environment=os.environ.copy()
   current_environment.update(PYTHONPATH=os.pathsep.join([str(source),str(source/'nexus/tests')]),MPLCONFIGDIR=str(case/'matplotlib'))
   current_environment.pop('NEXUS_WORKFLOW_OLD_LAYOUT',None)
   with (case/'current.log').open('w') as log:
    current=subprocess.Popen([sys.executable,'-B','-m','nexus.tests.workflow_driver','--root',str(case),'--manifest',str(manifest)],
      cwd=case,env=current_environment,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
   drivers.append(current)
   wait_for(lambda:(case/'driver_reconstructed').read_text()==str(current.pid),timeout=45)
   # Independent C may legitimately have been submitted by this point.
   assert str(original_id) in queue('inspect')['jobs']
   queue('configure',{'hold':False});(case/'release').touch()
   assert current.wait(timeout=120)==0,(case/'current.log').read_text()[-3000:]
   actual=Counter(event['label'] for event in starts(case));assert actual==Counter(A=1,B=1,C=1,D=1)
   layout_data=json.loads((case/'layout.json').read_text())
   values={label:json.loads(Path(r['result']).read_text())['value'] for label,r in layout_data.items()}
   assert values=={'A':5,'B':13,'C':7,'D':44}
   records=queue('inspect')['jobs'];assert len(records)==4 and all(r['state']=='CD' for r in records.values())
   report.update(status='passed',job_count=len(records),application_counts=dict(actual),values=values,old_source=json.loads((case/'old_source.json').read_text()))
  except Exception as error:
   report.update(status='failed',error=repr(error))
   for name in ('old.log','current.log'):
    if (case/name).exists():report[name]=(case/name).read_text()[-2500:]
  finally:
   stop_owned_processes(case,drivers)
   try:next(fixture)
   except StopIteration:pass
   patch.undo()
  reports.append(report);print(json.dumps(report),flush=True)
(root/'report.json').write_text(json.dumps(reports,indent=2)+'\n')
args.evidence.write_text(json.dumps(reports,indent=2)+'\n')
print(json.dumps({'root':str(root),'passed':sum(r['status']=='passed' for r in reports),'total':len(reports)}),flush=True)
raise SystemExit(any(r['status']!='passed' for r in reports))
