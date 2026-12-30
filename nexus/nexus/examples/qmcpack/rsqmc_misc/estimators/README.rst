Nexus Inputs for QMCPACK Estimators
=====================================
This example aims to illustrate Nexus inputs for all available QMCPACK estimators.
``iron_ldaU_dmc.py`` file uses bcc-Fe structure and Quantum ESPRESSO code for demonstration.
Only minor changes will be needed depending on the boundary conditions and the code generating the trial wave function.
For each estimator, important information is provided in the Nexus workflow as comments.
In addition, ``scripts_postproc`` directory includes some post-processing tools for these estimators.

For a real-valued QMCPACK build, export the spin-up and spin-down 1RDMs from the
production DMC series using Python with h5py and NumPy::

    python3 scripts_postproc/get_1rdms.py runs/qmc/qmc.s002.stat.h5

Both matrices use the same spin-up B-spline basis. The script writes
``1rdm_up.dat`` and ``1rdm_down.dat`` for ``plot_1rdm.py``. The corresponding
``_err.dat`` files contain standard errors assuming independent QMC blocks.
