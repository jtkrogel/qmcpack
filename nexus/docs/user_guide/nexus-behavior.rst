.. _nexus_execution_behavior:

Nexus Execution Behavior
========================

This section describes how Nexus behaves during execution (e.g. after calling :py:func:`~.run_project`).
The steps that a simulation goes through are documented here, as well as how Nexus handles errors both during simulation execution and after.

Resuming a Workflow
-------------------

After Nexus is interrupted, rerun the same script to continue. Keep the run
and results directories, including their ``sim_*`` subdirectories. There is
usually no need to reset the simulations.

Jobs already in a batch queue can continue while Nexus is stopped. On resume,
Nexus uses saved state and available scheduler records to resume monitoring.
If a previous submission cannot be identified safely, Nexus reports the problem
instead of submitting a duplicate. Jobs waiting inside Nexus because of a
queue-size limit remain eligible for submission as space opens.
Queue departure alone does not establish success: Nexus checks the simulation
output before allowing dependent calculations to proceed.

If a queue check fails, Nexus pauses new submissions and tries twice more.
If the problem persists, rerun the script once the queue is accessible again.

If Nexus says a submission **requires review**, check the scheduler's queue
and job history for the job name and run directory. Compare the job IDs
with any ``sim_*/job-*.started`` files. If the job is active or you are
unsure, keep the saved state and avoid resubmitting. Rerun Nexus once the
job can be identified. If it ended, check its output. If the scheduler
never accepted it, you can retry with the existing input. See the
:ref:`retry recipes <workflow-retry>`.

On a workstation, Nexus monitors a surviving calculation without starting a
second copy. If the calculation process has stopped without finishing, Nexus
starts it again from the beginning. Any restart from an application checkpoint
depends on that application's input settings.

A failed calculation blocks its dependents while independent work can continue.
After correcting the problem, use the :ref:`retry recipes <workflow-retry>` and
rerun the script to allow the dependent calculations to proceed.

Changing or Moving a Workflow
-----------------------------

You can add simulations to a partially or fully completed script and run it
again. Nexus retains the saved progress of existing simulations. Keep their
identifiers and paths unchanged; changing a simulation's ``path`` makes it a
new calculation.

To continue on another machine, copy the script and complete run and results
directories, keeping their relative layout and ``sim_*`` contents. Use the
script's controls to enable the portion intended for the current machine.
Calculations that have not started or entered a batch queue can use a different
machine or resource request. A different workstation or cluster login node
alone does not make the calculation a new run.

Preparation and Saved State
----------------------------

``generate_only`` and setup-only runs prepare files without marking calculations
as finished. Inputs that need results from earlier calculations may remain
incomplete until normal execution supplies those results.

Older saved simulation images remain supported. New writes replace ``sim.p``
only after the new image is fully written, so an interrupted write preserves
the previous valid image. Required file copies, including pseudopotentials,
are also replaced only after copying finishes.


.. _workflow-recovery-files:

Recovery Files
--------------

Keep the ``sim_<identifier>`` directories when copying a workflow. For
example, look in ``runs/water_scf/sim_water_scf/`` for a simulation named
``water_scf`` in ``runs/water_scf/``. Batch jobs can also leave start
records there. Workstation jobs store process details in ``sim.p``.

.. list-table::
    :header-rows: 1
    :widths: 38 62

    * - File or directory
      - Purpose
    * - ``sim.p``
      - Saved progress and launch details. Inspect them with :ref:`nxs-sim-showall`.
    * - ``input.p``
      - Optional copy of the input for inspection. The calculation uses the
        application input file in the run directory.
    * - ``analyzer.p``
      - Saved analysis used by later calculations. Keep the results directory
        too if Nexus stores the analyzer there.
    * - ``record_job.sh``
      - Optional helper that the batch script runs when the job starts.
    * - ``job-<job-ID>.started``
      - Records the batch job ID, start time and run location. It can identify
        a job that started while Nexus was stopped. It does not indicate success.
    * - ``job-records.archive/reset-<N>/``
      - Earlier start records moved aside on reset or when clearing ``submitted``.
        Nexus ignores these during recovery. Keep them for run history.
    * - ``backup_sim.p``
      - Created by :ref:`nxs-sim-backup`. Keep it if you want to restore that state.

An interruption can leave hidden temporary files beside their destinations.
These include ``.nexus-image-*.tmp``, ``.nexus-copy-*.tmp``, ``.nexus-job-*``,
``.record_job.*`` and ``.job-*.started.tmp.*``. Nexus ignores them on resume.
You can remove leftovers to reclaim space once Nexus and the jobs writing
those files have stopped.


.. _internal_nexus_errors:

Internal Nexus Errors
---------------------

If Nexus cannot write a log or display progress, calculations can continue.
If a simulation fails, look for the error in its ``.nexus.log`` file in the
run directory or in the terminal output.

.. dropdown:: For Developers
    :color: info
    :margin: auto auto 5 5
    :icon: code-square

    These errors occur most commonly in :py:meth:`~.ProjectManager.progress_cascades`, and are handled through the :py:class:`~.simulation.sim_err_handler` context manager.
