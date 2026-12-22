"""Submit a versioned science controller via existing conn0 and return promptly."""
import argparse
import base64
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import secrets
import subprocess

parser = argparse.ArgumentParser()
parser.add_argument('--phase', choices=['scf','chain','relax','all'], required=True)
parser.add_argument('--source', required=True)
parser.add_argument('--case', required=True)
args = parser.parse_args()
stage = Path(__file__).parent
payload = {}
for name, filename in [('driver_v2.py', 'workflow_riker_science_experiment.py'),
                       ('supervise.py', 'workflow_controller_supervisor.py')]:
    data = (stage/filename).read_bytes()
    payload[name] = {'payload': base64.b64encode(data).decode(),
                     'sha256': hashlib.sha256(data).hexdigest()}
p = Path('/home/j1k/development/nexus/remote_sockets/conn0/riker')
ssh = ['ssh','-F',str(p/'ssh_config'),'-S',str(p/'s'),'-o','ControlMaster=no',
       '-o','BatchMode=yes','-o','ProxyCommand=false','-o','ConnectTimeout=10']
subprocess.run(ssh+['-O','check','riker'],check=True,timeout=10)
invocation = args.phase+'-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+secrets.token_hex(3)
program = r'''
from pathlib import Path
import base64,hashlib,json,os,subprocess
os.umask(0o077)
campaign=Path('/lustre/orion/mat151/scratch/jtkrogel/nexus_workflow_testing')
root=Path(CASE_LITERAL).resolve(strict=True)
source=Path(SOURCE_LITERAL).resolve(strict=True)
assert root.is_relative_to(campaign/'scientific_cases')
assert source.is_relative_to(campaign/'sources')
for process in Path('/proc').iterdir():
 if not process.name.isdigit():continue
 try:
  if process.stat().st_uid!=os.getuid():continue
  command=(process/'cmdline').read_bytes().split(b'\0')
 except (FileNotFoundError,PermissionError):continue
 for i,argument in enumerate(command[:-1]):
  if argument==b'--root' and command[i+1].decode()==str(root):
   raise RuntimeError('A controller for this case is still active: '+process.name)
assets=ASSETS_LITERAL
scripts=root/'controller_scripts';scripts.mkdir(exist_ok=True)
installed={}
for name,asset in assets.items():
 data=base64.b64decode(asset['payload']);assert hashlib.sha256(data).hexdigest()==asset['sha256']
 filename=Path(name).stem+'-'+asset['sha256'][:12]+'.py'
 target=scripts/filename
 if target.exists():assert target.read_bytes()==data
 else:
  temporary=scripts/(filename+'.tmp');temporary.write_bytes(data);os.replace(temporary,target)
 installed[name]=target
run=root/'controller_runs'/INVOCATION_LITERAL;run.mkdir(parents=True,exist_ok=False)
env=os.environ.copy();env.update(PYTHONPATH=str(source),PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MPLCONFIGDIR=str(root/'matplotlib'))
python=campaign/'envs/nexus-py312-venv/bin/python'
command=[str(python),'-B','-u',str(installed['driver_v2.py']),'--root',str(root),'--phase',PHASE_LITERAL,'--monitor']
supervisor=[str(python),'-I','-B','-u',str(installed['supervise.py']),'--case',str(root),'--run',str(run),'--timeout','10800','--',*command]
with (run/'supervisor.log').open('w') as log:
 child=subprocess.Popen(supervisor,cwd=root,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True)
report={'case':str(root),'run':str(run),'supervisor_pid':child.pid,'command':command,'source':str(source),'payload_hashes':{name:asset['sha256'] for name,asset in assets.items()}}
(run/'launch.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report),flush=True)
'''
for key, value in {'CASE_LITERAL': args.case, 'SOURCE_LITERAL': args.source,
                   'ASSETS_LITERAL': payload, 'INVOCATION_LITERAL': invocation,
                   'PHASE_LITERAL': args.phase}.items():
    program = program.replace(key, repr(value))
result = subprocess.run(ssh+['-T','riker','/usr/bin/python3','-I','-B','-u','-'],
                        input=program, capture_output=True, text=True, timeout=60)
with (stage/'launches.jsonl').open('a') as log:
    for line in result.stdout.splitlines():
        if line.startswith('{'):log.write(line+'\n')
print(result.stdout)
print(result.stderr)
raise SystemExit(result.returncode)
