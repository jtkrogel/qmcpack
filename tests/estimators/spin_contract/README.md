The six batched estimators StructureFactor, MomentumDistribution, SpinDensity,
PairCorrelation, OneBodyDensityMatrices and EnergyDensity accept spin_resolved
as an attribute or boolean parameter. Collinear inputs default to yes. Explicit
no requests an unresolved observable. Generators leave omitted input absent.

Spinor inputs must omit the option, including explicit no. The supported total
observable is selected automatically. SpinDensity rejects spinors entirely.
MagnetizationDensity and SelfHealingOverlap have no spin_resolved option.

SpinDensity writes total occupancy, and species occupancy when resolved.
PairCorrelation unresolved AA pairs use N*(N-1)/2, not a sum of normalized
species histograms; source sets retain physical chemical species separately.
1RDM unresolved output is number_matrix/total in the shared input basis.
Species-specific bases remain supported in resolved mode. Unresolved output
requires identical ordered SPO lists for all species, either shared input or
identical species-basis entries; differing lists require a common representation.

EnergyDensity preserves W,T,V as the first three columns. In resolved mode,
subsequent triples are electron species W,T,V in ParticleSet species order.
The fields dataset labels every column. Electron contributions inherit the
Hamiltonian listener allocation: pair interactions split equally between their
particles and one-body interactions reside on their electron. Ionic listener
shares are excluded from electron species fields, but retained in total grid
fields (ion_points=no) or separate ion values (ion_points=yes). Outside arrays
use the same columns and accounting. Spinors require one electron species and
write only total W,T,V, including listener contributions from spin-orbit terms.

Resolved PairCorrelation also writes the total AA distribution using pair-population
weights. Resolved 1RDM writes an additional total matrix when all species use
the same basis; unequal species bases retain their independent matrices. The
name ``total`` is reserved for aggregate density and shared-basis matrix output.

Electron-ion Coulomb and ECP contributions, including spin-orbit terms, use
equal electron/ion listener shares. Purely electronic one-body terms stay on
their electron. Adding electron and ion fields counts each interaction once.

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

The Nexus compatibility-grid EnergyDensity reader accepts scalar or one-element
coordinate metadata and both spellings of `nvalues_per_domain`. It retains the
legacy total `D/T/V/E/P` quantities and exposes the labeled electron-species
`W/T/V` fields plus their derived `E`. Separate ion arrays retain their original
three native columns. Grid means and standard errors both divide by the domain
volume. Use `integrate_data` when summing cells so block covariance is retained;
`integrate` combines cell errors under its independence approximation.

The matrix now runs `make_legacy_collinear.py`, `analyze_legacy_energy.py` and
`check_legacy_energy_reader.py` for both seeds in every configuration. This is
an actual open Coulomb calculation with two collinear electron species, eight
spherical cells, separate ions and nonzero outside contributions. The direct
collinear reader check covers all omitted/yes/no instances. Setup negatives use
the same rank and thread configuration as that profile's positive runs.
MPI application and mode-test ranks explicitly receive the inherited CPU mask
through `taskset`; the launch records retain that command and the build flags.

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
