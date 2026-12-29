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


.. _internal_nexus_errors:

Internal Nexus Errors
---------------------

If a simulation fails due to an exception in Nexus, the error is reported on screen. Nexus also tries to write a file ending in ``.nexus.log`` in the simulation run directory. If that file cannot be written, Nexus still reports the original error.

.. dropdown:: For Developers
    :color: info
    :margin: auto auto 5 5
    :icon: code-square

    These errors occur most commonly in :py:meth:`~.ProjectManager.progress_cascades`, and are handled through the :py:class:`~.simulation.sim_err_handler` context manager.
