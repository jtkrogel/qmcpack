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
Use a Python with numpy, scipy and h5py for the fixture/analysis scripts. Nexus
reader checks additionally need the repository's supported Python and dependencies.
For example, from the lane workspace:

    taskset -c 4,6,14,15 env OPENBLAS_NUM_THREADS=1 /usr/bin/python3 \
      qmcpack/tests/estimators/spin_contract/run_ci_matrix.py \
      builds/complex/bin/qmcpack_complex runs/reproduce_ci

This runs actual one-/two-electron CI with table, precomputed-table and adjoint
algorithms, independent seeds, VMC/DMC transitions and checkpoint restarts.
The two-electron eigenstate includes the independent nontrivial spatial-pair
reference. Every run retains input/binary identities and full block histories.

The complete CPU configuration sweep is sequential and enforces the lane mask,
build -j2 and at most four rank-times-thread workers:

    taskset -c 4,5,6,7,14,15 env OPENBLAS_NUM_THREADS=1 /usr/bin/python3 \
      qmcpack/tests/estimators/spin_contract/validate_matrix.py "$PWD" --resume

It distinguishes MPI=OFF/OMP=OFF true serial, MPI-only, OpenMP-only and hybrid
builds, in real/complex and full/mixed precision. Logs, binary/cache hashes,
actual linked libraries, cases, statistics and completion status are retained.
A profile is marked passed only after all its listed commands succeed. MPI
initialization requires local runtime sockets; execute it in an environment
that permits those sockets.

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
before returning failure. `run_ci_matrix.py --record-mixed-conditioning` can
finish the other cases after a mixed-precision block-guard failure only when
all overlap/pair references and the unchanged mean-energy guard pass. Such a
case is retained as a failed diagnostic, not a strict pass. The configuration
matrix records completion separately from strict success and exits nonzero after
all profiles if any conditioning limit remains.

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
