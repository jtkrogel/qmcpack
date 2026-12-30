"""Private, persistent generic Slurm command emulator for workflow tests.

Only implements the command/state contracts selected by these tests. It does
not model Riker or substitute for scientific/live-scheduler evidence.
"""

from contextlib import contextmanager
import fcntl
import getpass
import json
import os
from pathlib import Path
import signal
import shlex
import subprocess
import sys
import time


@contextmanager
def registry():
    root = Path(os.environ['NEXUS_TEST_QUEUE']).resolve()
    if not (root / 'test_queue_owner').is_file():
        raise RuntimeError('Refusing to access a queue without its test-owner marker')
    with (root / 'lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = root / 'registry.json'
        state = json.loads(path.read_text())
        yield root, state
        temporary = root / ('registry.' + str(os.getpid()) + '.tmp')
        temporary.write_text(json.dumps(state, sort_keys=True))
        os.replace(temporary, path)


def submit(arguments):
    script = Path(arguments[-1]).resolve(strict=True)
    # Pause before acceptance to model an interruption with no queued job.
    acceptance_gate = os.environ.get('NEXUS_TEST_ACCEPT_GATE')
    if (acceptance_gate is not None and len(acceptance_gate)>0):
        Path(acceptance_gate + '.entered').touch()
        deadline = time.monotonic() + 120
        while not Path(acceptance_gate).exists():
            if time.monotonic() > deadline:
                raise TimeoutError('Test scheduler acceptance gate timed out')
            time.sleep(0.01)
    name = script.name
    for line in script.read_text().splitlines():
        if line.startswith('#SBATCH '):
            for token in shlex.split(line)[1:]:
                if token.startswith('--job-name='):
                    name = token.split('=', 1)[1]
    with registry() as (root, state):
        if state['config'].get('reject_submit'):
            print('sbatch: error: test-requested rejection', file=sys.stderr)
            return 1
        identifier = state['next_id']
        state['next_id'] += 1
        state['jobs'][str(identifier)] = {
            'id': identifier, 'script': str(script), 'cwd': os.getcwd(),
            'name': name, 'user': getpass.getuser(),
            'state': 'PD', 'submitted_at': time.time(), 'starts': 0,
        }
    # This independent supervisor survives abrupt death of the Nexus process.
    with (root / (str(identifier) + '.supervisor.log')).open('w') as log:
        subprocess.Popen([sys.executable, str(Path(__file__).resolve()),
                          'run-job', str(identifier)],
                         stdout            = log,
                         stderr            = log,
                         start_new_session = True,
                         close_fds         = True
                         )
    # After acceptance, a lost reply looks like a failed submission
    # even though the scheduler already owns the job.
    gate = os.environ.get('NEXUS_TEST_SUBMIT_GATE')
    if (gate is not None and len(gate)>0):
        deadline = time.monotonic() + 120
        while not Path(gate).exists():
            if time.monotonic() > deadline:
                raise TimeoutError('Test submission-response gate timed out')
            time.sleep(0.01)
    print('Submitted batch job ' + str(identifier))
    return 0


def run_job(identifier):
    deadline = time.monotonic() + 120
    while True:
        with registry() as (root, state):
            record = state['jobs'][identifier]
            if record['state'] == 'CA':
                return 0
            running = sum(job['state'] == 'R' for job in state['jobs'].values())
            if not state['config'].get('hold') and running < state['config']['slots']:
                record.update(state='R', runner_pid=os.getpid(), started_at=time.time())
                record['starts'] += 1
                selected = record.copy()
                break
        if time.monotonic() > deadline:
            raise TimeoutError('Emulated pending job exceeded its test budget')
        time.sleep(0.01)
    environment = {key: value for key, value in os.environ.items()
                   if not key.startswith('SLURM_')}
    environment.update(SLURM_JOB_ID=identifier, SLURM_SUBMIT_DIR=selected['cwd'])
    streams = {'output': root / (identifier + '.batch.log'),
               'error': root / (identifier + '.batch.err')}
    for line in Path(selected['script']).read_text().splitlines():
        if line.startswith('#SBATCH '):
            for token in shlex.split(line)[1:]:
                for key in streams:
                    if token.startswith('--' + key + '='):
                        destination = (Path(selected['cwd']) / token.split('=', 1)[1]).resolve()
                        assert destination.is_relative_to(root.parent)
                        streams[key] = destination
    with streams['output'].open('w') as output, streams['error'].open('w') as error:
        child = subprocess.Popen(['/bin/bash', selected['script']],
                                 cwd               = selected['cwd'],
                                 env               = environment,
                                 stdout            = output,
                                 stderr            = error,
                                 start_new_session = True
                                 )
        with registry() as (_, state):
            state['jobs'][identifier]['worker_pid'] = child.pid
        while child.poll() is None:
            with registry() as (_, state):
                cancelled = state['jobs'][identifier]['state'] == 'CA'
            if cancelled or time.monotonic() > deadline:
                # We still own this live child's Popen identity; its process
                # group is private to the test, including any script children.
                os.killpg(child.pid, signal.SIGKILL)
                child.wait(timeout=10)
                break
            time.sleep(0.01)
    with registry() as (_, state):
        record = state['jobs'][identifier]
        if record['state'] != 'CA':
            record['state'] = 'CD' if child.returncode == 0 else 'F'
        record.update(returncode=child.returncode, finished_at=time.time())
    return 0


def query(arguments):
    identities = any(argument.startswith('--format=') for argument in arguments)
    with registry() as (_, state):
        code = state['config'].get('identity_query_error' if identities else 'query_error', 0)
        if code!=0:
            print('squeue: test-requested temporary failure', file=sys.stderr)
            return code
        for record in state['jobs'].values():
            if record['state'] in ('PD', 'R'):
                if identities:
                    print(f"{record['id']}|{record.get('name', 'testjob')}|{record['cwd']}|{record.get('user', getpass.getuser())}")
                else:
                    print(f"{record['id']} generic testjob testuser {record['state']} 0:01 1 generic001")
    return 0


def main(argv=None):
    command, *arguments = sys.argv[1:] if argv is None else argv
    if command == 'sbatch':
        return submit(arguments)
    if command == 'run-job':
        return run_job(arguments[0])
    if command == 'squeue':
        return query(arguments)
    if command == 'scancel':
        with registry() as (_, state):
            state['jobs'][arguments[0]]['state'] = 'CA'
        return 0
    if command == 'configure':
        with registry() as (_, state):
            state['config'].update(json.loads(arguments[0]))
        return 0
    if command == 'inspect':
        with registry() as (_, state):
            print(json.dumps(state))
        return 0
    if command == 'shutdown':
        with registry() as (_, state):
            for record in state['jobs'].values():
                if record['state'] in ('PD', 'R'):
                    record['state'] = 'CA'
        return 0
    raise ValueError(command)


if __name__ == '__main__':
    raise SystemExit(main())
