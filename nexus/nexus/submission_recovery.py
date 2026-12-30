"""Recover external batch submissions with optional image checkpoints.

Queue identity data supplements the existing ID/state queue interface. A failed
or unsupported identity query is not an empty queue. Execution receipts are
optional, scheduler-owned evidence; application success remains subclass-owned.
"""
from __future__ import annotations

from dataclasses import dataclass
from contextlib import chdir
from datetime import datetime, timezone
from enum import Enum, auto
from functools import partial
import getpass
import json
import os
from pathlib import Path
import pwd
import re
from shlex import quote
import tempfile
import time


RECORDER = 'record_job.sh'
EXECUTION_EVENTS = ('submitted', 'exited_queue', 'timed_out', 'failed',
                    'finished', 'got_output', 'analyzed')


def loadleveler_summary_count(text):
    """Read a complete count summary, allowing whitespace and state-label changes."""
    normalized = ' '.join(text.split()).rstrip('.').casefold()
    match = re.fullmatch(r'([0-9]+) job step(?:s|\(s\))? in queue'
                         r'((?:, [0-9]+ [a-z][a-z _-]*)*)',
                         normalized)
    if match is None:
        return None
    count = int(match.group(1))
    if count==0 and any(int(value)!=0
                        for value in re.findall(r', ([0-9]+) ', match.group(2))):
        raise ValueError('Inconsistent LoadLeveler zero-job summary')
    return count


def empty_queue_message(backend, text):
    """Recognize whole empty responses; unrelated diagnostics must remain visible."""
    lines = []
    for line in text.splitlines():
        words = line.casefold().split()
        if len(words)==0 or set(''.join(words))<={'-', '='}:
            continue
        header = (words[0] in ('jobid', 'job_id', 'job') and {'user', 'stat'}<=set(words)
                  if backend=='bjobs' else words[0]=='id' and {'owner', 'st'}<=set(words))
        if not header:
            lines.append(line)
    if len(lines)==0:
        return False
    def empty(message):
        if backend=='bjobs':
            normalized = ' '.join(message.split()).rstrip('.').casefold()
            return re.fullmatch(r'no unfinished jobs? found', normalized) is not None
        return backend=='llq' and loadleveler_summary_count(message)==0
    return empty(' '.join(lines)) or all(empty(line) for line in lines)


def normalize_queue_response(backend, output, error, returncode):
    """Separate documented empty results from failed or diagnostic responses."""
    # LSF can return 255 for both an empty queue and an error. Only a
    # complete empty response can safely establish that jobs have left.
    empty_codes = (0, 255) if backend=='bjobs' else (0,)
    if (backend in ('bjobs', 'llq') and returncode in empty_codes
            and empty_queue_message(backend, output+'\n'+error)):
        return ''
    if returncode!=0:
        message = error if len(error.strip())>0 else output
        raise RuntimeError(f'queue query failed ({returncode}): {message}')
    # Some site commands report failure only on stderr and return zero.
    # Treating empty stdout as an empty queue would retire every tracked job.
    if len(error.strip())>0:
        raise RuntimeError('queue query returned diagnostics: '+error)
    return output


# A controller can die after the scheduler accepts a job but before sim.p
# contains its ID. Retrying blindly can run the same calculation twice.
# Conversely, a job still waiting for a Nexus queue slot has never been sent.
def checkpoints_enabled(sim):
    from .nexus_base import nexus_config
    return sim.job.batch_submission and not sim.bundled and nexus_config.submit_enabled


def checkpoint_submission(sim, state, system_id=None, *, directory):
    # The next polling cycle may never run. Save the attempt before dispatch
    # and the returned ID as soon as the scheduler acknowledges it.
    sim.submission_state = state
    if state == 'accepted':
        sim.process_id = system_id
    # Save locally at the scheduler boundary. Remote image copies are not an
    # additional prerequisite for accepting a scheduler response.
    # Submission enters the job directory. Relative image paths retain their
    # original controller context; restore the job cwd before the command runs.
    with chdir(directory):
        sim.save_image()


def bind_checkpoint(sim):
    sim.job._submission_checkpoint = partial(
        checkpoint_submission, sim, directory=os.getcwd()
        )


# An unavailable lookup cannot rule out a job that is already running.
class LookupStatus(Enum):
    COMPLETE    = auto()
    UNAVAILABLE = auto()
    UNSUPPORTED = auto()


@dataclass(frozen=True)
class QueueJob:
    system_id: int
    native_id: str
    name     : str
    directory: str
    user     : str

    def __post_init__(self):
        if (not isinstance(self.system_id, int) or isinstance(self.system_id, bool)
                or self.system_id <= 0
                or any(not isinstance(value, str) or len(value)==0
                       for value in (self.native_id, self.name, self.user))):
            raise ValueError('Missing or invalid scheduler identity field')


@dataclass(frozen=True)
class LookupResult:
    status : LookupStatus
    jobs   : tuple[QueueJob, ...] = ()
    message: str                  = ''


@dataclass(frozen=True)
class Receipt:
    system_id: int
    native_id: str
    started  : float
    path     : Path


@dataclass(frozen=True)
class ReceiptScan:
    records: tuple[Receipt, ...] = ()
    problem: str                 = ''


def scalar_job_id(backend, native_id):
    """Normalize scalar IDs to the existing core representation, retaining native IDs."""
    native = str(native_id).strip()
    if backend == 'llq':
        parts = native.rsplit('.', 2)
        value = parts[-2] if len(parts) == 3 else native
    elif backend == 'qstat':
        value = native.split('.', 1)[0]
    else:
        value = native
    if not value.isdigit() or int(value) <= 0:
        raise ValueError(f'Unsupported non-scalar {backend} job ID: {native}')
    return int(value)


def default_submission_query(machine):
    """Default native identity query; sites may replace it on Supercomputer."""
    # The scheduler may resolve a symlink that the script used. Comparing
    # the spelling alone could miss a live job and trigger a second launch.
    def canonical_directory(path):
        if not isinstance(path, str) or len(path)==0 or '\n' in path or '\x00' in path:
            raise ValueError('Missing or invalid submission directory')
        if not os.path.isabs(path):
            raise ValueError(f'Submission directory is not absolute: {path}')
        return os.path.realpath(path)

    def parse_slurm_identity(output):
        """Unbounded squeue fields: ID|name|working-directory|user."""
        jobs = []
        for line in output.splitlines():
            if len(line.strip())==0:
                continue
            fields = line.split('|')
            if len(fields) != 4:
                raise ValueError('Malformed Slurm identity response')
            native, name, directory, user = (field.strip() for field in fields)
            if not native.isdigit():
                # Nexus does not submit arrays or heterogeneous job components.
                if re.fullmatch(r'\d+(?:_.*|\+\d+)', native) is not None:
                    continue
                raise ValueError('Unrecognized Slurm job ID')
            if len(name)==0 or len(user)==0:
                raise ValueError('Missing Slurm identity field')
            job = QueueJob(
                system_id = int(native),
                native_id = native,
                name      = name,
                directory = canonical_directory(directory),
                user      = user,
                )
            jobs.append(job)
        return tuple(jobs)

    def parse_pbs_identity(output):
        if output.lstrip().startswith('{'):
            data = json.loads(output)
            if not isinstance(data.get('Jobs'), dict):
                raise ValueError('Missing PBS Jobs mapping')
            rows = data['Jobs'].items()
        else:
            rows = []
            current = None
            field = None
            for line in output.splitlines():
                if len(line.strip())==0:
                    continue
                match = re.match(r'^Job Id:\s*(\S+)\s*$', line)
                if match is not None:
                    current = {}; rows.append((match.group(1), current)); field = None
                    continue
                # qstat attributes use "name = value". A wrapped Variable_List
                # line can begin with "PBS_O_WORKDIR=value" and is continuation.
                match = re.match(r'^\s+([A-Za-z_]\w*(?:\.\w+)?)[ \t]+=[ \t]*(.*)$', line)
                if match is not None and current is not None:
                    field, value = match.groups(); current[field] = value
                elif line[:1].isspace() and current is not None and field is not None:
                    current[field] += line.lstrip()
                else:
                    raise ValueError('Unrecognized PBS long-format response')
        jobs = []
        for native, fields in rows:
            if '[' in native:  # Array ownership is not a scalar Simulation.
                continue
            owner = fields['Job_Owner'].split('@', 1)[0]
            # PBS may execute in node-local scratch. Only the submission
            # directory can identify the run that requested the job.
            variables = fields['Variable_List']
            if isinstance(variables, dict):
                directory = variables.get('PBS_O_WORKDIR')
            else:
                match = re.search(
                    r'(?:^|,)PBS_O_WORKDIR=(.*?)(?=,[A-Za-z_]\w*=|$)', variables
                    )
                directory = match.group(1) if match is not None else None
            job = QueueJob(
                system_id = scalar_job_id('qstat', native),
                native_id = native,
                name      = fields['Job_Name'],
                directory = canonical_directory(directory),
                user      = owner,
                )
            jobs.append(job)
        return tuple(jobs)

    def parse_lsf_identity(output):
        if len(output.strip())==0 or empty_queue_message('bjobs', output):
            return ()
        blocks = re.split(r'(?m)(?=^Job\s+<)', output)
        jobs = []
        for block in blocks:
            if len(block.strip())==0 or set(block.strip()) <= {'-'}:
                continue
            native = re.match(r'Job\s+<(\d+)>', block)
            if native is None:
                raise ValueError('Unrecognized LSF long-format response')
            def field(label):
                match = re.search(
                    r'(?:^|[,;]\s*|\n\s*)' + re.escape(label) + r'\s*<([^>]+)>',
                    block
                    )
                if match is None:
                    raise ValueError(f'Missing LSF {label}')
                return re.sub(r'\n[ \t]*', '', match.group(1))
            user = field('User')
            # Specified CWD can point to a different execution directory.
            directory = field('CWD')
            # LSF may abbreviate the submission directory under the owner's home.
            if directory.startswith(('$HOME/', '~/')):
                home = pwd.getpwnam(user).pw_dir
                directory = str(Path(home) / directory.split('/', 1)[1])
            if '$' in directory or directory.startswith('~'):
                raise ValueError('Unresolved variable in scheduler working directory')
            job = QueueJob(
                system_id = int(native.group(1)),
                native_id = native.group(1),
                name      = field('Job Name'),
                directory = canonical_directory(directory),
                user      = user,
                )
            jobs.append(job)
        return tuple(jobs)

    def parse_loadleveler_identity(output):
        if len(output.strip())==0:
            return ()
        if empty_queue_message('llq', output):
            return ()
        blocks = re.split(r'(?im)(?=^\s*Job Step Id\s*:)', output)
        jobs = []
        for block in blocks:
            if len(block.strip())==0 or set(block.strip()) <= {'-'}:
                continue
            fields = {key.strip(): value.strip() for key, value in
                      re.findall(r'(?m)^\s*([^:\n]+):\s*([^\n]*)$', block)}
            native = fields.get('Job Step Id', fields.get('Job Step ID'))
            if native is None:
                raise ValueError('Missing LoadLeveler step identity')
            job = QueueJob(
                system_id = scalar_job_id('llq', native),
                native_id = native,
                name      = fields['Job Name'],
                directory = canonical_directory(fields['Initial Working Dir']),
                user      = fields['Owner'],
                )
            jobs.append(job)
        return tuple(jobs)

    def parse_flux_identity(output):
        data = json.loads(output)
        rows = data.get('jobs')
        if not isinstance(rows, list):
            raise ValueError('Missing Flux jobs list')
        jobs = []
        for row in rows:
            pid = row['id']
            if not isinstance(pid, int) or isinstance(pid, bool):
                raise ValueError('Invalid Flux job ID')
            user = row.get('username')
            if user is None:
                user = pwd.getpwuid(row['userid']).pw_name
            job = QueueJob(
                system_id = pid,
                native_id = str(pid),
                name      = row['name'],
                directory = canonical_directory(row['cwd']),
                user      = user,
                )
            jobs.append(job)
        return tuple(jobs)

    backend = machine.queue_querier
    user = machine.user if isinstance(machine.user, str) else getpass.getuser()
    readers = {
        'squeue': (f"squeue --noheader --user={quote(user)} "
                   "--format='%i|%j|%Z|%u'", parse_slurm_identity),
        'sacct': (f"squeue --noheader --user={quote(user)} "
                  "--format='%i|%j|%Z|%u'", parse_slurm_identity),
        'qstat': ('qstat -f', parse_pbs_identity),
        'bjobs': ('bjobs -l', parse_lsf_identity),
        'llq': ('llq -l', parse_loadleveler_identity),
        'flux jobs': (f'flux jobs --json -a -c 0 -u {quote(user)}', parse_flux_identity),
    }
    return readers.get('flux jobs' if backend=='flux' else backend)


def lookup_submissions(machine, execute):
    """Read optional full identity metadata without modifying the ordinary queue."""
    backend = machine.queue_querier
    user = machine.user if isinstance(machine.user, str) else getpass.getuser()
    active_ids = {pid for pid in machine.system_queue if machine.queue_job_active(pid)}
    # Empty accounting is not proof of an empty live queue. In particular, held
    # or recently accepted jobs can be absent until their allocation is recorded.
    if len(active_ids)==0 and backend != 'sacct':
        lookup = LookupResult(
            status = LookupStatus.COMPLETE,
            )
        return lookup
    try:
        reader = machine.submission_query()
        if reader is None:
            lookup = LookupResult(
                status  = LookupStatus.UNSUPPORTED,
                message = (f'{backend} does not expose verified '
                           'submission-directory metadata'),
                )
            return lookup
        command, parser = reader
        output, error, rc = execute(command)
        output = machine.process_queue_response(output, error, rc)
        jobs = parser(output)
        # Other backends filter by their live snapshot. The configured sacct
        # identity reader queries the current queue, which can positively expose
        # jobs absent from accounting. Keep this evidence separate from that view.
        jobs = tuple(job for job in jobs if job.user == user
                     and (backend == 'sacct' or job.system_id in active_ids))
        represented = {job.system_id for job in jobs}
        # A truncated reply can still contain valid rows. Missing a tracked
        # job here could make an existing submission look safe to repeat.
        required = (active_ids if machine.query_with_username
                    else active_ids & machine.processes.keys())
        if backend!='sacct' and len(required-represented)>0:
            lookup = LookupResult(
                status  = LookupStatus.UNAVAILABLE,
                message = 'Identity query disagrees with the current queue',
                )
            return lookup
        lookup = LookupResult(
            status = LookupStatus.COMPLETE,
            jobs   = jobs,
            )
        return lookup
    except (OSError, RuntimeError, ValueError, KeyError,
            TypeError, AttributeError) as error:
        lookup = LookupResult(
            status  = LookupStatus.UNAVAILABLE,
            message = f'{backend} identity metadata unavailable: {error}',
            )
        return lookup


def prepare_recorder(sim):
    if not sim.job.batch_submission or sim.bundled:
        return
    machine = sim.job.get_machine()
    variables = {'squeue': 'SLURM_JOB_ID', 'sacct': 'SLURM_JOB_ID',
                 'qstat': 'PBS_JOBID', 'qstata': 'COBALT_JOBID',
                 'bjobs': 'LSB_JOBID', 'llq': 'LOADL_STEP_ID', 'flux': 'FLUX_JOB_ID',
                 'flux jobs': 'FLUX_JOB_ID'}
    variable = variables.get(machine.queue_querier)
    if variable is None:
        return
    # A job may start and leave the queue while Nexus is down. Its start
    # record lets us identify that run even if Nexus never saved the job ID.
    for path in (os.path.abspath(sim.locdir), sim.job.abs_dir):
        if (not isinstance(path, str) or not os.path.isabs(path)
                or '\n' in path or '\x00' in path):
            raise ValueError('Missing or invalid submission directory')
    fields = ['version=1', 'machine=' + machine.name, 'identifier=' + sim.identifier,
              'simulation_directory=' + os.path.realpath(os.path.abspath(sim.locdir)),
              'submission_directory=' + os.path.realpath(sim.job.abs_dir)]
    lines = ' '.join(quote(field) for field in fields)
    directory = quote(os.path.abspath(sim.imremdir))
    text = f'''#!/bin/sh
nexus_native_id=${{{variable}-}}
case "$nexus_native_id" in ''|*/*) exit 0 ;; esac
nexus_started=$(date -u '+%Y-%m-%dT%H:%M:%SZ') || exit 0
nexus_record_dir={directory}
nexus_record="$nexus_record_dir/job-$nexus_native_id.started"
nexus_tmp="$nexus_record_dir/.job-$nexus_native_id.started.tmp.$$"
printf '%s\\n' \\
    {lines} \\
    "job_id=$nexus_native_id" \\
    "started_at=$nexus_started" \\
    'record_complete=1' > "$nexus_tmp" &&
    mv -f "$nexus_tmp" "$nexus_record"
'''
    target = Path(sim.imremdir) / RECORDER
    sim.job.recording_script = str(target.absolute())
    temporary = None
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode   = 'w',
            dir    = target.parent,
            prefix = '.record_job.',
            delete = False,
            ) as stream:
            temporary = Path(stream.name)
            stream.write(text); stream.flush()
        os.replace(temporary, target)
    except OSError as error:
        sim.logger.warning('Could not prepare optional submission recorder: %s', error)
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass  # Optional recorder cleanup must not prevent execution.


def recording_command(job):
    # A missing recorder must not abort the application under shell errexit.
    script = job.recording_script
    return ('' if script is None
            else '/bin/sh ' + quote(script) + ' >/dev/null 2>&1 || :\n')


def archive_receipts(image_directory):
    directory = Path(image_directory)
    records = list(directory.glob('job-*.started'))
    if len(records)==0:
        return
    # After an explicit reset an old start record could cause Nexus to
    # adopt the previous run instead of submitting the corrected input.
    archive = directory / 'job-records.archive'
    archive.mkdir(exist_ok=True)
    index = 1
    while True:
        target = archive / f'reset-{index}'
        try:
            target.mkdir(); break
        except FileExistsError:
            index += 1
    for record in records:
        record.rename(target / record.name)


def clear_execution_times(timestamps):
    for event in EXECUTION_EVENTS:
        if event in timestamps:
            del timestamps[event]


# A bundle has one scheduler job. Advancing a member while its owner
# is being recovered could run that member a second time.
def submission_blocked(sim):
    owner = sim.bundler if sim.bundled else sim
    return (owner._submission_recovery_pending
            or owner._submission_recovery_unresolved)


def recovery_pending(sim):
    owner = sim.bundler if sim.bundled else sim
    return owner._submission_recovery_pending


def recovery_unresolved(sim):
    owner = sim.bundler if sim.bundled else sim
    return owner._submission_recovery_unresolved


def submission_owners(manager):
    """Include submission owners already reached by normal cascade traversal."""
    pending = list(manager.simulations.values()) + list(manager.cascades.values())
    seen = set()
    owners = []
    while len(pending)>0:
        sim = pending.pop()
        if sim.simid in seen:
            continue
        seen.add(sim.simid)
        pending.extend(sim.dependents.values())
        if sim.is_bundle:
            pending.extend(sim.sims)
        if not sim.bundled and sim.job.batch_submission and not sim.block:
            owners.append(sim)
    return owners


def reconcile_submissions(manager):
    """Reconcile restored owners before progression can submit or rewrite files."""
    from .nexus_base import nexus_config
    if not nexus_config.submit_enabled:
        return

    def _receipt_directory_stamp(sim):
        try:
            return Path(sim.imremdir).stat().st_mtime_ns
        except OSError:
            return None

    now = time.monotonic()
    owners = submission_owners(manager)
    pending = [sim for sim in owners if sim._submission_recovery_pending]
    pending_ids = {sim.simid for sim in pending}
    known_by_machine = {}
    for sim in owners:
        known_by_machine.setdefault(sim.job.machine,set()).update(
            (sim.process_id,sim.job.system_id)
            )
    # Passive retry discovery uses ordinary queue observations. Only new,
    # unowned IDs or a changed receipt directory cause additional inspection.
    # A user may resubmit a failed job by hand while another branch is
    # running. Watch for that replacement without retrying the failure.
    watches = []
    for sim in owners:
        if sim.simid in pending_ids or sim._submission_recovery_unresolved:
            continue
        failed = (sim.failed
                  or (sim.is_bundle and any(member.failed for member in sim.sims)))
        # A killed replacement adoption may have reset the failed member but
        # not yet published the owner's new ID. The old finished owner must
        # still discover that replacement, without requeueing ordinary finished
        # simulations that only need output or analysis.
        unfinished_bundle = (sim.is_bundle and sim.finished
                             and any(not member.finished for member in sim.sims))
        if not failed and not unfinished_bundle:
            continue
        if now < sim._submission_passive_retry_at:
            continue
        machine = sim.job.get_machine()
        unowned = frozenset(set(machine.system_queue) - known_by_machine[machine.name])
        stamp = _receipt_directory_stamp(sim)
        if (unowned != sim._submission_seen_unowned
                or stamp != sim._submission_receipt_stamp):
            watches.append(sim)
    candidates = pending + watches
    if len(candidates)==0:
        return
    # Owners reconstructed from sim.p are not in machine.processes yet. Missing
    # accounting rows cannot establish departure for their known scheduler IDs.
    accounting = {}
    for sim in pending:
        machine = sim.job.get_machine()
        if machine.queue_querier=='sacct' and sim.process_id is not None:
            accounting.setdefault(machine.name,(machine,set()))[1].add(sim.process_id)
    for machine,ids in accounting.values():
        machine.observe_accounting_jobs(ids)
    from .developer import obj
    from .machines import execute

    def scan_receipts(sim, machine, submission_directory):
        records = []
        try:
            for path in Path(sim.imremdir).glob('job-*.started'):
                fields = {}
                for line in path.read_text().splitlines():
                    key, separator, value = line.partition('=')
                    if len(separator)==0 or key in fields:
                        raise ValueError('Incomplete or duplicate receipt field')
                    fields[key] = value
                if fields.get('version') != '1' or fields.get('record_complete') != '1':
                    raise ValueError('Incomplete submission receipt')
                # A copied run tree can contain records from a different
                # submission. A matching job number alone is insufficient.
                if (fields['machine'] != machine.name
                        or fields['identifier'] != sim.identifier):
                    continue
                local = os.path.abspath(sim.locdir)
                locations = (local, fields['simulation_directory'],
                             fields['submission_directory'])
                if any(not os.path.isabs(value) or '\n' in value or '\x00' in value
                       for value in locations):
                    raise ValueError('Invalid receipt directory')
                if (os.path.realpath(fields['simulation_directory'])
                        != os.path.realpath(local)
                        or os.path.realpath(fields['submission_directory'])
                        != submission_directory):
                    continue
                native = fields['job_id']
                backend = machine.queue_querier
                if backend in ('flux', 'flux jobs') and not native.isdigit():
                    output, error, rc = execute('flux job id --to=dec ' + quote(native))
                    if rc!=0 or not output.strip().isdigit():
                        raise ValueError('Could not normalize Flux native job ID')
                    pid = int(output.strip())
                else:
                    pid = scalar_job_id(backend, native)
                started = datetime.fromisoformat(
                    fields['started_at'].replace('Z', '+00:00')
                    )
                if started.tzinfo is None:
                    raise ValueError('Receipt start time lacks timezone')
                receipt = Receipt(
                    system_id = pid,
                    native_id = native,
                    started   = started.timestamp(),
                    path      = path,
                    )
                records.append(receipt)
        except (OSError, ValueError, KeyError, TypeError) as error:
            scan = ReceiptScan(
                records = tuple(records),
                problem = f'Could not validate submission receipts: {error}',
                )
            return scan
        scan = ReceiptScan(
            records = tuple(records),
            )
        return scan

    def newest_receipt(sim, scan):
        ("Choose a strictly ordered execution; "
         "ambiguous same-time records require review.")
        records = list(scan.records)
        known = [record for record in records if record.system_id == sim.process_id]
        # Job numbers can wrap. Compare start times so an older attempt
        # with a larger ID cannot replace the run saved in sim.p.
        cutoff = None
        if len(known)>0:
            cutoff = max(record.started for record in known)
        elif 'submitted' in sim.timestamps:
            try:
                cutoff = int(datetime.fromisoformat(sim.timestamps.submitted).timestamp())
            except (ValueError, TypeError):
                pass
        candidates = [record for record in records if record.system_id != sim.process_id
                      and (cutoff is None or record.started >= cutoff)]
        if len(candidates)==0:
            return None, ''
        newest = max(record.started for record in candidates)
        if len(known)>0 and newest == cutoff:
            return None, ('Execution receipt ordering relative to the saved job '
                          'is indistinguishable')
        choices = [record for record in candidates if record.started == newest]
        if len({record.system_id for record in choices}) != 1:
            return None, 'Multiple execution receipts have indistinguishable start times'
        return choices[0], ''

    def _resolved(sim):
        sim._submission_recovery_pending    = False
        sim._submission_recovery_unresolved = False

    # An ambiguous match should stop this branch without marking the
    # calculation itself failed or preventing independent work.
    def _unresolved(sim, message):
        sim._submission_recovery_pending    = False
        sim._submission_recovery_unresolved = True
        sim.logger.error('Submission recovery for %s at %s requires review: %s',
                         sim.identifier, sim.locdir, message)

    lookups = {}
    proposals = []
    watch_ids = {sim.simid for sim in watches}
    for sim in candidates:
        machine = sim.job.get_machine()
        passive = sim.simid in watch_ids
        if not passive and now < sim._submission_retry_at:
            continue
        known = sim.process_id
        if known is not None and machine.queue_job_active(known):
            proposals.append((sim, known, True, False))
            continue
        unowned = frozenset(set(machine.system_queue) - known_by_machine[machine.name])
        if passive and len(unowned)==0:
            lookup = LookupResult(
                status = LookupStatus.COMPLETE,
                )
        else:
            if machine.name not in lookups:
                lookups[machine.name] = machine.lookup_submissions()
            lookup = lookups[machine.name]
        if passive:
            if lookup.status is LookupStatus.UNAVAILABLE:
                sim._submission_passive_retry_at = (
                    now + float(machine.submission_recovery_wait)
                    )
            else:
                sim._submission_seen_unowned  = unowned
                sim._submission_receipt_stamp = _receipt_directory_stamp(sim)
        directory = sim.job.abs_dir
        if (not isinstance(directory, str) or not os.path.isabs(directory)
                or '\n' in directory or '\x00' in directory):
            raise ValueError('Missing or invalid submission directory')
        directory = os.path.realpath(directory)
        # Different directories can each contain a job named scf. A name
        # match alone could attach this simulation to the wrong calculation.
        matches = [job for job in lookup.jobs
                   if job.name == sim.identifier and job.directory == directory]
        if len(matches) > 1:
            _unresolved(sim, 'Multiple queue jobs match the simulation identity: '
                        + ', '.join(job.native_id for job in matches))
            continue
        if len(matches)>0:
            job = matches[0]
            # Lookup jobs are verified live identities, including allocations
            # not yet visible in an accounting snapshot.
            proposals.append((sim, job.system_id, True,
                              job.system_id != known or sim.failed or not sim.submitted))
            continue
        scan = scan_receipts(sim, machine, directory)
        # A receipt's native ID remains useful on backends without cwd queries.
        receipt_active = [record for record in scan.records
                          if machine.queue_job_active(record.system_id)]
        if len({record.system_id for record in receipt_active}) > 1:
            _unresolved(sim, 'Multiple receipted jobs remain active')
            continue
        if len(receipt_active)>0:
            record = receipt_active[0]
            proposals.append((sim, record.system_id, True,
                              record.system_id != known or sim.failed
                              or not sim.submitted))
            continue
        record, ambiguity = newest_receipt(sim, scan)
        if len(ambiguity)>0:
            _unresolved(sim, ambiguity)
            continue
        if record is not None and len(scan.problem)==0:
            proposals.append((sim, record.system_id, False, True))
            continue
        if passive:
            # No evidence of a replacement is not a request to retry failure.
            continue
        if known is not None:
            # Optional metadata must not disable monitoring of an existing ID.
            proposals.append((sim, known, False, False))
            continue
        # Older images can say submitted before a queue slot opens. Waiting
        # for a scheduler ID in that case would strand the job (#6485).
        if sim.submission_state in (None, 'waiting') and len(scan.problem)==0:
            if lookup.status is not LookupStatus.COMPLETE:
                sim.logger.warning('Optional submission identity unavailable for %s; '
                                   'restoring internal waiting eligibility: %s',
                                   sim.identifier, lookup.message)
            _resolved(sim)
            if sim.submitted and not sim.failed:
                sim.job.system_id = None
                sim.job.reenter_queue()
            continue
        if not sim.submitted:
            # Preparation/reset explicitly authorizes submission, subject to
            # checking for a manually submitted replacement first.
            if lookup.status is LookupStatus.COMPLETE and len(scan.problem)==0:
                _resolved(sim)
                continue
        # A newly accepted job may take a few seconds to appear in the queue.
        # Retrying after the first empty poll could launch it twice.
        started = sim._submission_recovery_started
        if started is None:
            sim._submission_recovery_started = now
            started = now
        wait = float(machine.submission_recovery_wait)
        sim._submission_retry_at = started + wait
        if lookup.status is LookupStatus.COMPLETE and len(scan.problem)==0:
            confirmations = sim._submission_absence_confirmations + 1
            sim._submission_absence_confirmations = confirmations
            if confirmations >= 2 and now - started >= wait:
                _resolved(sim)
                # This is the existing submitted/no-ID case; register waiting
                # work only after confirming absence rather than during load.
                if sim.submitted and not sim.failed:
                    sim.job.system_id = None
                    sim.job.reenter_queue()
                continue
        elif lookup.status is LookupStatus.UNSUPPORTED or now - started >= wait:
            message = scan.problem if len(scan.problem)>0 else lookup.message
            if len(message)==0:
                message = 'Identity metadata unavailable'
            _unresolved(sim, message)

    def adopt_submission(sim, system_id, *, active, replacement):
        """Adopt an accepted job; its outputs still determine simulation outcome."""
        def _publish_image(sim):
            sim.save_image()
            if os.path.abspath(sim.imlocdir) != os.path.abspath(sim.imremdir):
                Path(sim.imremdir).mkdir(parents=True, exist_ok=True)
                sim.copy_file(str(Path(sim.imlocdir) / sim.sim_image), sim.imremdir)

        def _replace_execution_state(sim, *, active, member=False, publish=True):
            # Keep the manual edits that produced the new run. Clear the old
            # failure and analysis so consumers cannot receive stale results.
            sim.created_directories = True
            sim.got_dependencies    = True
            sim.setup               = True
            sim.sent_files          = True
            sim.submitted           = True
            sim.finished            = False
            sim.failed              = False
            sim.got_output          = False
            sim.analyzed            = False
            sim.timeout_started     = False
            sim.subcascade_finished = False
            clear_execution_times(sim.timestamps)
            sim.record_timestamp('submitted')
            if member:
                sim.submission_state = None
                sim.process_id       = None
                sim.job.system_id    = None
                sim.job.submitted    = True
                sim.job.finished     = not active
            if publish:
                _publish_image(sim)


        machine = sim.job.get_machine()
        sim.process_id       = system_id
        sim.submission_state = 'accepted'
        if replacement:
            # Publish the owner's new ID only after all member resets are saved.
            # A kill during those writes then leaves the old owner ID available
            # to rediscover/reapply the replacement on the next invocation.
            _replace_execution_state(sim, active=active, publish=False)
            if sim.is_bundle:
                for member in sim.sims:
                    _replace_execution_state(member, active=active, member=True)

        # Restore tracking without submitting the accepted job again.
        job = sim.job
        iid = job.internal_id
        for pid, process in list(machine.processes.items()):
            if process.job is job:
                del machine.processes[pid]
        machine.waiting.discard(iid)
        machine.running.discard(iid)
        machine.finished.discard(iid)
        machine.jobs[iid] = job
        job.system_id = system_id
        job.submitted = True
        job.finished  = not active
        if active:
            machine.running.add(iid)
            machine.processes[system_id] = obj(job=job)
            job.status = job.states.running
        else:
            machine.finished.add(iid)
            job.status = job.states.finished
        _resolved(sim)
        _publish_image(sim)

    def _forward_ids(root):
        pending = [root]
        seen = set()
        while len(pending)>0:
            sim = pending.pop()
            if sim.simid in seen:
                continue
            seen.add(sim.simid)
            pending.extend(sim.dependents.values())
            if sim.is_bundle:
                pending.extend(sim.sims)
        return seen

    # Never attach one scheduler job to two independently submitted simulations.
    claims = {}
    for sim, pid, active, replacement in proposals:
        claims.setdefault((sim.job.machine, pid), []).append(sim)
    for sim, pid, active, replacement in proposals:
        if len(claims[(sim.job.machine, pid)]) > 1:
            _unresolved(sim, 'A scheduler job matches multiple simulations')
            continue
        adopt_submission(sim, pid, active=active, replacement=replacement)
        if replacement:
            # A failed branch may have quiesced while independent work ran.
            affected = _forward_ids(sim)
            for cid, root in manager.cascades.items():
                if not root.bundled and len(_forward_ids(root) & affected)>0:
                    manager.progressing_cascades[cid] = root
