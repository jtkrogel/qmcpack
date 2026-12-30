"""Observe and recover local executions without requiring child ownership."""
from contextlib import chdir
from copy import copy, deepcopy
from functools import partial
import os
from pathlib import Path
import shlex
import shutil
import re
import socket
import subprocess
import time
import uuid

EXECUTION_ENV = 'NEXUS_WORKSTATION_EXECUTION'


def host_identity():
    boot = Path('/proc/sys/kernel/random/boot_id')
    return {'host': socket.gethostname(),
            'boot': boot.read_text().strip() if boot.is_file() else None}


def observe_process(pid):
    """Return a process incarnation, or None after departure (including zombies)."""
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return None
    if Path('/proc/self/stat').is_file():
        directory = Path('/proc')/str(pid)
        try:
            fields = (directory/'stat').read_text().rsplit(')', 1)[1].split()
            if fields[0] in ('Z', 'X'):
                return None
            result = dict(host_identity(),
                          pid    = pid,
                          start  = fields[19],
                          parent = int(fields[1]),
                          uid    = directory.stat().st_uid
                          )
            if result['uid'] != os.getuid():
                result.update(cwd=None, command=[], execution_id=None)
                return result
            try:
                result['cwd'] = str((directory/'cwd').resolve(strict=True))
            except (PermissionError, FileNotFoundError):
                result['cwd'] = None
            result['command'] = ((directory/'cmdline').read_bytes()
                                 .decode(errors='replace').split('\0')[:-1])
            try:
                environment = (directory/'environ').read_bytes().split(b'\0')
                result['execution_id'] = next((entry.split(b'=', 1)[1].decode()
                    for entry in environment
                    if entry.startswith((EXECUTION_ENV+'=').encode())), None)
            except PermissionError:
                result['execution_id'] = None
            # The process can exit and its PID can be reused while we read
            # these files. Do not combine details from two different processes.
            again = (directory/'stat').read_text().rsplit(')', 1)[1].split()
            if again[0] in ('Z', 'X'):
                return None
            if again[19] != result['start']:
                return None
            return result
        except (FileNotFoundError, ProcessLookupError):
            return None
    # Portable POSIX fallback; lstart, unlike elapsed time, survives reattachment.
    result = subprocess.run(['ps', '-p', str(pid), '-o', 'stat=', '-o', 'lstart=',
                             '-o', 'uid=', '-o', 'command='],
                            capture_output = True,
                            text           = True,
                            env            = dict(os.environ, LC_ALL='C')
                            )
    if result.returncode == 1 or len(result.stdout.strip())==0:
        return None
    if result.returncode!=0:
        raise RuntimeError('Cannot inspect saved Workstation process: '+result.stderr)
    fields = result.stdout.split(None, 7)
    if len(fields) != 8:
        raise RuntimeError('Incomplete process identity from ps')
    if fields[0].startswith(('Z', 'X')):
        return None
    environment = subprocess.run(['ps', 'eww', '-p', str(pid), '-o', 'command='],
                                 capture_output = True,
                                 text           = True,
                                 env            = dict(os.environ, LC_ALL='C')
                                 )
    token = re.search(r'(?:^|\s)'+EXECUTION_ENV+r'=([0-9a-f]{32})(?:\s|$)',
                      environment.stdout)
    return dict(host_identity(),
                pid          = pid,
                start        = ' '.join(fields[1:6]),
                parent       = None,
                uid          = int(fields[6]),
                cwd          = None,
                command      = shlex.split(fields[7]),
                execution_id = token.group(1) if token is not None else None
                )


# A hostname can change during a run. A reused PID, even on the same
# host, must not be mistaken for the surviving process.
def same_execution(saved, observed):
    return (observed is not None and all(saved.get(key) == observed.get(key)
            for key in ('boot', 'pid', 'start', 'uid')))


def matches_job(job, observed):
    if observed is None or observed['uid'] != os.getuid():
        return False
    if observed['cwd'] is not None and observed['cwd'] != os.path.realpath(job.abs_dir):
        return False
    command = observed['command']
    machine = job.get_machine()
    search_path = job.env.get('PATH') if job.env is not None else None
    launch = (job.run_command(machine.app_launcher, serial=job.serial)
              if job.serial is not None
              else job.run_command(machine.app_launcher))
    for expected in (shlex.split(job.app_command), shlex.split(launch)):
        if command == expected:
            return True
        if len(command)>0 and len(expected)>0 and command[1:] == expected[1:]:
            executable = shutil.which(command[0], path=search_path)
            expected_executable = shutil.which(expected[0], path=search_path)
            if executable is None:
                executable = command[0]
            if expected_executable is None:
                expected_executable = expected[0]
            if os.path.realpath(executable) == os.path.realpath(expected_executable):
                return True
    if len(command) >= 3 and command[1] == '-c':
        return shlex.split(command[2]) == shlex.split(job.get_machine().job_command(job))
    return False


def discover_execution(job, saved):
    if Path('/proc/self/stat').is_file():
        pids = [int(path.name) for path in Path('/proc').iterdir() if path.name.isdigit()]
    else:
        result = subprocess.run(['ps', '-axo', 'pid='],
                                capture_output = True,
                                text           = True,
                                check          = True
                                )
        pids = [int(value) for value in result.stdout.split()]
    matches = {}
    for pid in pids:
        if Path('/proc/self/stat').is_file():
            try:
                if (Path('/proc')/str(pid)).stat().st_uid != os.getuid():
                    continue
            except FileNotFoundError:
                continue
        observed = observe_process(pid)
        token = saved.get('execution_id')
        if ((token is not None and observed is not None
             and observed.get('execution_id') == token)
                or (token is None and matches_job(job, observed))):
            matches[pid] = observed
    # A shell and its application are one execution, not two competing jobs.
    roots = [item for item in matches.values() if item['parent'] not in matches]
    if len(roots) > 1:
        raise RuntimeError('Multiple local executions match '+job.identifier)
    return roots[0] if len(roots)>0 else None


def checkpoint(sim, state, pid=None, *, directory):
    with chdir(directory):
        sim.submission_state = state
        if state == 'attempting':
            sim.process_id = None
            # If Nexus dies between launch and saving the PID, the child can
            # still be found by the execution ID inherited in its environment.
            sim.process_identity = dict(host_identity(),
                                        attempted_at_ns = time.time_ns(),
                                        cores           = sim.job.cores,
                                        execution_id    = uuid.uuid4().hex
                                        )
            sim.job._workstation_execution_id = sim.process_identity['execution_id']
        else:
            identity = observe_process(pid)
            sim.process_id = pid
            if identity is not None:
                sim.process_identity.update({key: identity[key] for key in
                    ('host', 'boot', 'pid', 'start', 'uid')})
        sim.save_image()


def bind_checkpoint(sim):
    sim.job._workstation_checkpoint = partial(checkpoint, sim, directory=os.getcwd())


def launch_environment(job, environment):
    token = job._workstation_execution_id
    if token is None:
        return environment
    environment = dict(os.environ if environment is None else environment)
    environment[EXECUTION_ENV] = token
    return environment


def outputs_complete(sim):
    """A subclass must establish completion from existing application evidence."""
    # Some status checks restart a calculation or move its files. Probing
    # for completed output during recovery must not trigger those actions.
    probe = copy(sim)
    probe.job         = copy(sim.job)
    probe.input       = deepcopy(sim.input)
    probe.restartable = False
    # Observing output must not log a completion or failure on the real run.
    probe.timestamps       = sim.timestamps.copy()
    probe.record_timestamp = lambda event: None
    # Do not turn an unknown exit status into success for subclasses that only
    # echo job.finished. A completion marker/result must stand on its own.
    probe.job.finished = False
    paths = [Path(probe.locdir)/probe.outfile] if probe.outfile is not None else []
    paths += [Path(probe.locdir)/name for name in probe.get_output_files()]
    # A previous attempt may have left complete output in this directory.
    # That alone cannot establish that the interrupted retry succeeded.
    stamp = ({} if sim.process_identity is None else sim.process_identity).get(
        'attempted_at_ns', 0
        )
    if not any(path.is_file() and path.stat().st_size > 0
               and path.stat().st_mtime_ns >= stamp
               for path in paths):
        return False
    probe.check_sim_status()
    return probe.finished and not probe.failed


def restore(sim, *, observe_only=False):
    """Adopt a verified execution or completed outputs; otherwise retain rerun."""
    machine, job = sim.job.get_machine(), sim.job
    saved = {} if sim.process_identity is None else sim.process_identity
    different_boot = (saved.get('boot') is not None
                      and saved['boot'] != host_identity()['boot'])
    current = None if different_boot else observe_process(sim.process_id)
    if saved.get('start') is not None:
        observed = current if same_execution(saved, current) else None
    else:
        observed = current if matches_job(job, current) else None
    if observed is None and not different_boot and (saved.get('execution_id') is not None
            or (saved.get('start') is None and sim.submission_state != 'waiting')):
        observed = discover_execution(job, saved)
    if observed is None and not (sim.process_id is not None
                                 or sim.submission_state == 'attempting'):
        return False
    complete = observed is None and not observe_only and outputs_complete(sim)
    if observed is None and not complete:
        return False
    machine.process_job(job)
    iid = job.internal_id
    machine.jobs[iid] = job
    machine.waiting.discard(iid)
    if observed is not None:
        from .developer import obj
        identity = dict(saved, **{key: observed[key]
                                  for key in ('host', 'boot', 'pid', 'start', 'uid')})
        identity['execution_id'] = saved.get('execution_id')
        if identity['execution_id'] is None or len(identity['execution_id'])==0:
            identity['execution_id'] = observed.get('execution_id')
        # An edited script may request fewer cores than the surviving job
        # still uses. Counting the new request could oversubscribe the machine.
        identity['cores'] = saved.get('cores', machine.cores)
        sim.process_id = job.system_id = observed['pid']
        sim.process_identity = identity
        job.finished         = False
        job.status           = job.states.running
        machine.running.add(iid)
        machine.processes[observed['pid']] = obj(
                                                job                = job,
                                                recovered_identity = identity,
                                                cores              = identity['cores']
                                                )
    else:
        job.system_id = sim.process_id
        job.finished  = True
        job.status    = job.states.finished
        machine.finished.add(iid)
    sim.submission_state = 'accepted'
    sim.save_image()
    return True
