"""Detached task-owned controller supervisor; its logs never inherit SSH pipes."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

parser = argparse.ArgumentParser()
parser.add_argument('--case', type=Path, required=True)
parser.add_argument('--run', type=Path, required=True)
parser.add_argument('--timeout', type=float, default=10800)
parser.add_argument('command', nargs=argparse.REMAINDER)
args = parser.parse_args()
assert args.command and args.command[0] == '--'
command = args.command[1:]
assert command and args.timeout > 0
case = args.case.resolve(strict=True)
run = args.run.resolve(strict=True)
assert run.is_relative_to(case)
def save(name, record):
    temporary = run/(name+'.tmp')
    temporary.write_text(json.dumps(record, indent=2)+'\n')
    os.replace(temporary, run/name)
started = time.monotonic()
with (run/'controller.log').open('w') as log:
    child = subprocess.Popen(command, cwd=case, stdin=subprocess.DEVNULL,
                             stdout=log, stderr=subprocess.STDOUT,
                             start_new_session=True, close_fds=True)
    save('controller.json', {'pid': child.pid, 'supervisor_pid': os.getpid(),
         'command': command, 'cwd': str(case),
         'started_utc': datetime.now(timezone.utc).isoformat()})
    try:
        returncode = child.wait(timeout=args.timeout)
        timed_out = False
    except subprocess.TimeoutExpired:
        # This supervisor still owns the live Popen object and the controller's
        # private session. Scientific Slurm jobs remain independent.
        child.send_signal(signal.SIGTERM)
        try:
            child.wait(timeout=30)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait(timeout=30)
        returncode, timed_out = child.returncode, True
save('exit.json', {'pid': child.pid, 'returncode': returncode,
     'timed_out': timed_out, 'elapsed_seconds': time.monotonic()-started,
     'finished_utc': datetime.now(timezone.utc).isoformat()})
raise SystemExit(returncode if not timed_out else 124)
