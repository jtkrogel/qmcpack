"""Riker-specific enabling coverage, independent of a live scheduler."""

import pytest

from nexus.machines import Machine, Riker, job


def test_registered_cpu_geometry():
    machine = Machine.get('riker')
    assert isinstance(machine, Riker)
    assert machine.cores_per_node == 128
    assert machine.procs_per_node == 2
    assert machine.queue_querier == 'squeue'


def test_partial_node_submission_and_launch():
    request = job(
                  machine     = 'riker',
                  account     = 'MAT151',
                  cores       = 4,
                  threads     = 2,
                  minutes     = 2,
                  qos         = 'normal',
                  app_command = 'worker',
                  outfile     = 'worker.out',
                  errfile     = 'worker.err'
                  )
    script = request.get_machine().write_job(request)
    assert '#SBATCH --partition=batch\n' in script
    assert '#SBATCH --account=MAT151\n' in script
    assert '#SBATCH --nodes=1\n' in script
    assert '#SBATCH --ntasks=2\n' in script
    assert '#SBATCH --cpus-per-task=2\n' in script
    assert '#SBATCH --mem-per-cpu=1024M\n' in script
    assert '#SBATCH --time=00:02:00\n' in script
    assert '#SBATCH --qos=normal\n' in script
    assert '--exclusive' not in script
    command = request.run_command()
    assert command.startswith('srun ')
    assert '-N 1' in command and '-n 2' in command and '-c 2' in command


@pytest.mark.parametrize('options', [dict(memory='--mem=2G'), dict(memory='--mem-per-cpu=512M')])
def test_explicit_submission_memory_is_not_overridden(options):
    # Conflicting per-node and per-CPU memory limits can cause Slurm rejection.
    request = job(machine='riker', account='test', cores=1, sub_options=options)
    machine = request.get_machine()
    assert '--mem-per-cpu' not in machine.write_job_header(request)
    assert options['memory'] in machine.sub_command(request)


@pytest.mark.parametrize('overrides, message', [
    (dict(queue='gpu'), 'batch partition'),
    (dict(gpus=1), 'batch partition'),
    (dict(cores=0), 'positive integer'),
    (dict(threads=0), 'positive integer'),
])
def test_reject_invalid_cpu_requests(overrides, message):
    arguments = dict(machine='riker', account='test', cores=1)
    arguments.update(overrides)
    with pytest.raises(ValueError, match=message):
        job(**arguments)


def test_requires_account():
    with pytest.raises(ValueError, match='account not specified'):
        job(machine='riker', cores=1)


def test_submission_rejects_thread_oversubscription():
    request = job(
                  machine            = 'riker',
                  account            = 'test',
                  nodes              = 1,
                  processes_per_node = 65,
                  threads            = 2
                  )
    with pytest.raises(ValueError, match='node capacity'):
        request.get_machine().write_job_header(request)


def test_existing_node_and_core_clipping_contract_is_preserved():
    request = job(machine='riker', account='test', nodes=1, cores=129)
    assert request.cores == 128
    script = request.get_machine().write_job_header(request)
    assert '#SBATCH --ntasks=128\n' in script
