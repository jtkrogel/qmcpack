.. _simulation:

Simulation Module
=================

.. currentmodule:: nexus.simulation

.. _static-workflow-recovery:

Resuming Static Workflows
-------------------------

:py:class:`~nexus.project_manager.ProjectManager` organizes the simulations
created by the script. Each :py:class:`Simulation` restores its progress
from ``sim.p``. The :py:class:`~nexus.machines.Machine` manages job launches and
tracks running jobs.

Before submitting new work, :py:mod:`~nexus.submission_recovery` checks
saved job IDs and job-start records against the scheduler. A bundle owns
one submission for all its members. On a workstation,
:py:mod:`~nexus.workstation_recovery` checks for a surviving process or
completed output before starting another copy.

The ``submission_state`` field distinguishes work waiting inside Nexus
from a launch interrupted before Nexus could save the job ID.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - State
     - Meaning
   * - ``None``
     - No launch checkpoint is available. Older images can still have a job ID.
   * - ``waiting``
     - Nexus is waiting for a queue slot or workstation resources.
   * - ``attempting``
     - The job may have started or entered the queue. Check before retrying.
   * - ``accepted``
     - Nexus recorded the scheduler job ID or local process ID.

Restoring Saved State
~~~~~~~~~~~~~~~~~~~~~

On resume, the current script supplies paths and blocking controls.
A changed simulation path starts a new calculation. Nexus recomputes
``subcascade_finished`` for the current graph, including new dependents.

For batch jobs, a saved ``process_id`` still active in the queue takes
priority. Otherwise Nexus checks for a unique live match by name and
submission directory, then checks :ref:`job-start records <workflow-recovery-files>`.
Ambiguous matches require review. Without an ID or other evidence of a
launch, ``waiting`` and legacy jobs remain eligible for submission.
If interrupted at ``attempting``, Nexus retries only after the recovery
wait has elapsed and at least two complete checks found no match.

On a workstation, Nexus checks ``process_identity`` to guard against
reused process IDs. For older images it can compare the process owner,
working directory and command. A matching process or evidence of completed
output can prevent a second launch.

:py:meth:`Simulation.load_image` keeps initial values for missing status
flags. Missing ``submission_state``, ``process_identity`` and
``submission_script_hash`` default to ``None``. Without a checksum, ordinary
resume preserves an existing script. Missing ``timestamps`` default to an
empty mapping. ``_dependencies_deferred`` defaults to ``False``. When set,
it makes Nexus revisit dependencies even if ``got_dependencies`` is true.

Writing Simulation Subclasses
-----------------------------

- In ``check_sim_status()``, use application output to set ``finished`` and
  ``failed``. Queue departure alone cannot establish success. Leave incomplete
  output pending while files may still be arriving.
- Workstation recovery can call this check on a copy with ``restartable=False``.
  Guard restarts and file moves so checking output leaves the run intact.
- Make ``incorporate_result()`` safe to repeat after an interruption. Reuse a
  correct link and report a conflicting destination.
- Provide defaults when loading older images and analyzer caches that lack
  newly added fields. Preserve any values already present.

Module Reference
----------------

.. automodule:: nexus.simulation
    :members:
    :undoc-members:
    :member-order: bysource
    :show-inheritance:
