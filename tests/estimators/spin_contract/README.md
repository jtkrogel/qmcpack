Batched estimator validation uses versioned `output_metadata` identity and
indexed species histories. A whole-spinor calculation uses `species/0` for
momentum, density matrices, and dynamic energy, and `species/0/0` for
spatial pair correlations. SpinDensity requires collinear species.
MagnetizationDensity measures the Pauli components for a spinor state.

The collinear fixtures verify independently named estimators, particle
conservation, and shared-basis `species_summed=yes` 1RDM measurements.
The EnergyDensity fixtures compare inside and outside dynamic W/T/V and
fixed-site potential energies against the same run's scalar Hamiltonian
terms, including the spin-orbit ECP when present.

Reproduction
------------
Use a Python with NumPy, SciPy, and h5py for the fixture and analysis scripts.
Nexus reader checks also need the repository's supported Python and dependencies.
The `make_*.py` scripts prepare inputs and `make_restart.py` prepares a
restart from an existing checkpoint. Run simulations separately and pass the
saved run directory to the corresponding analysis script. For example, to
check CI output from the initial and restarted runs:

    python tests/estimators/spin_contract/analyze_ci.py RUN_DIR

Use `analyze_collinear.py` for collinear estimator comparisons,
`analyze_spinor_reference.py` for spinor reference comparisons, and
`analyze_energy.py` for EnergyDensity conservation.

To check saved setup rejections:

    python tests/estimators/spin_contract/negative_inputs.py REJECTION_DIR

The directory contains a `results.json` list with `type`, `option`, `form`,
and `exit` fields for each case. Each `TYPE-OPTION-FORM` subdirectory contains
its `run.log`. The complete set covers the six estimators with both values
of `spin_resolved` in attribute and parameter form, plus
`SpinDensity-omitted-absent`. The checker uses the recorded exit status and
the fatal diagnostic, and rejects any case that produced a `stat.h5` file.

The original CPU validation used true serial, MPI-only, OpenMP-only, and
hybrid builds in real and complex arithmetic and in full and mixed precision.
The saved run records retain the input and binary identities and full block
histories.

The matrix periodic fixtures additionally use --periodic-boundary: their Gaussian
center lies on a cell face, so accepted moves cross both faces. Checkpoint-based
boundary_crossings.json records those events and the unrestricted spin range.
The genuine two-electron CI uses drifted VMC and ordinary DMC. An exact-zero
reference-gradient pivot found by the mixed-precision physical runs is covered by
a CPU spinor correctness fallback and a native analytic regression; the original
failed XML now completes unchanged. See reference_derivations.md for the retained
failure diagnosis and the determinant-linearity argument.

The CI matrix contains 18 cases: nonorthogonal one-electron s spinors, an
orthonormal one-electron p-shell state with initial spin zero and a vanishing
reference spin derivative, and genuine two-electron p-shell CI, each using
three algorithms and two independent seeds. The spin-zero failure and fix have
native analytic and actual-driver regressions. The p-shell scalar eigenvalues
are 12.5 and 25 Ha; all scalar histories are checked for finiteness.

The older spherical-grid analysis scripts remain available for archived
compatibility-grid results. The batched CPU matrix uses versioned Cartesian
energy densities and verifies named instances through Nexus. Setup negatives
use the same rank and thread configuration as the positive runs.

The 0.01 Ha exact harmonic-shell **block** guard remains strict. The CI analyzer
records every block history, mean/error, arithmetic precision and guard result
before returning failure. The archived mixed-precision sweep retained energy
block-guard failures after checking overlap and pair references and the
mean-energy guard. The sweep records completion separately from strict success.

An observed two-electron mixed/OMP case has one VMC block at 25.012791081 Ha,
versus the exact 25 Ha. Its mean is 25.000101481 +/- 0.000099919 Ha; all four
overlap/pair histories pass. An unchanged-input reproduction and an independent
analytic state trace identify a reference condition number about 1.006e7 while
the full CI amplitude stays finite. This reaches float matrix precision's
conditioning limit. Fresh evaluations reproduce accuracy loss, so it is not an
accumulated-update defect. The native algorithms and the block guard are retained;
this limitation is reported explicitly rather than introducing another algorithm
or derivative mode. Full-precision table/precomputed state checks are much more
accurate; adjoint gradients also lose accuracy at the same extreme reference.
