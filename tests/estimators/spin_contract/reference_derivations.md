Actual spinor CI reference
-------------------------
The production molecular-orbital builder reads the repository's lcao_spinor.h5.
It contains one normalized spatial Gaussian g(r)=(2a/pi)^(3/4)exp(-a*r^2), a=2.5,
and two complex spinors phi_j=g(r)[u_j exp(is)+d_j exp(-is)], with
u=(.25+.75i,.75+.25i), d=(-.2+.8i,.8-.2i). For one electron and coefficients
c=(.8+.1i,-.25+.35i), integrate ds/(2pi):
G_ij=conj(u_i)u_j+conj(d_i)d_j;
<conj(D_i/Phi)>=(G c)_i/(c^dagger G c).
This uses no estimator ratios, determinant routines or sampled QMCPACK data.
No Jastrow is present, so no correlation prefactor is required.
DMC's spin-independent Hamiltonian changes the common spatial factor only;
the determinant ratios depend only on spin, retaining the same reference.

Coherent two-electron spatial reference
--------------------------------------
The same production LCAO file is copied and its two spinors are replaced with
(u,d)=(1,i)/sqrt(2) and (1,-i)/sqrt(2), an orthonormal coherent spin basis.
The actual Slater determinant factors into g(r1)g(r2) times its spin determinant.
The marginal spatial density is the product of independent normalized
exp(-2a*r^2) Gaussians. The distinct-pair radius has CDF
F(r)=erf(sqrt(a)r)-2 sqrt(a/pi)r exp(-a*r^2).
For open boundaries, g_bin=[F(r_hi)-F(r_lo)]/shell_volume. For periodic
normalization it acquires V; distances below 2 bohr in an 8-bohr box have
exponentially small image errors. There is exactly one distinct pair; a
one-electron CI state has exactly zero pairs.
<T>=3a for two electrons, <V_ee>=2sqrt(a/pi),
<V_ei>=-4sqrt(2a/pi) for a charge-one ion at the origin in open boundaries.
For the periodic kinetic-only fixture, total S(k)=1+exp(-k^2/(4a)),
n(k)=2/V*(2pi/a)^(3/2)exp(-k^2/(2a)); both occupied normalized spinors give
1RDM=identity in the shared spinor basis. Gaussian tails at the box boundaries
are negligible at the requested statistical precision.

Sampling: intended 128-256 production VMC blocks with 32 steps, 16 walkers,
128 warmup steps and independent seeds 71 and 109; CI includes intermediate
DMC sections and subsequent VMC state transitions. Report block errors with
an estimated integrated autocorrelation and retain full HDF block histories.

Genuine two-electron CI and DMC reference
---------------------------------------
make_twoelectron_ci.py uses four orthonormal spin orbitals in the Cartesian p
shell of a normalized a=2.5 Gaussian. Two spin orbitals share px but have
orthogonal coherent spinors (1,+i)/sqrt(2) and (1,-i)/sqrt(2); the other two
use py and pz. The expansion combines determinants occupying orbitals (0,1)
and (2,3), with complex coefficients c=(.8+.1i,-.25+.35i). The disjoint
occupations make this a genuine CI superposition. Gaussian parity and the spin
inner products give the orbital Gram matrix exactly I. Hence the determinant
Gram matrix is a common 2! times I and the overlap reference is c/(c^dagger c).

The spin-independent harmonic potential has frequency omega=5 and mass=1.
Every p orbital has energy (1+3/2)*omega, so both determinants and their CI
superposition have exact energy 25 Hartree. VMC and DMC therefore retain the
same independent coefficient-overlap reference. The harness checks the actual
scalar block energies against 25 as well as the measured overlap histories.
EnergyDensity is excluded from this fixture because the existing harmonic
operator does not supply its batched per-particle listener; no new Hamiltonian
listener or wavefunction mode is introduced for this validation.

Coordinates and open-cell execution check
----------------------------------------
All production Gaussian fixtures place the orbital/ionic center at (4,4,4) in
an explicit [0,8]^3 simulation cell; formulas above use coordinates relative
to that center. ParticleSet's checked moves enforce explicitly defined open
cell bounds. Putting a Gaussian p shell at the cell corner therefore samples
an octant and invalidates full-space orbital orthogonality, even while its
local oscillator energy remains 25 everywhere. The retained corner/no-drift
diagnostics demonstrate this failure; the centered runs restore the independent
references. The centered Gaussian density has exp(-80) suppression at cell
faces, negligible for the recorded statistical uncertainties.

Nontrivial CI spatial-pair reference
-----------------------------------
p_shell_pair_reference.py traces over the four physical two-electron spin
configurations in the analytic disjoint-determinant p-shell state. Factoring
out the independent s-Gaussian position density leaves a quartic polynomial.
The center coordinate is Gaussian with variance 1/(8a), independent of the
relative coordinate with variance 1/(2a). Three-point Gaussian quadrature in
each center coordinate and the 14-point degree-five spherical rule integrate
that quartic exactly. Its conditional angular average is A+B*r^2+C*r^4.
Incomplete gamma functions give exact radial-bin probabilities. For the chosen
coefficients, A=.37125, B=1.545833333333333, C=.61875, and the integrated weight
is exactly 2!*sum(abs(c)^2)=1.67. This supplies an independent nontrivial CI
spatial-pair reference in VMC, DMC and restarts, without a spin projection.

Precision and periodic-move validation
-------------------------------------
The first actual mixed-precision true-serial p-shell CI run failed after 92
completed VMC blocks in the proposed-move gradient path (NaNguard,
TWF::mw_calcRatioGrad), before estimator accumulation. A temporary diagnostic
reproduced a finite full-CI ratio 1.298035877+.860393402i at proposed z=4 exactly.
The reference px/py determinant has a zero z-gradient pivot on that center plane,
although the full CI derivative can remain nonzero because the other determinant
contains pz. The failed inputs, pristine binary and diagnostic patch/log remain
in the lane evidence. Nondrift VMC served only to isolate the issue.

The CPU spinor table path now handles exactly zero spatial-gradient pivots using
determinant linearity: evaluate the existing table with derivative row plus value
row, then subtract the ordinary determinant ratio. This leaves coefficient modes
and the existing algorithms intact; it is a correctness fallback, with no
multideterminant optimization or new derivative/CSF mode. Proposed, accepted and
recomputed gradients at an exact center-plane point are checked against direct
analytic determinants for table, precomputed-table and adjoint algorithms. The
original failed XML now completes unchanged with drifted VMC and ordinary DMC,
passing independent coefficient/energy/pair references. The matrix uses drifted
VMC, DMC 32-step blocks and 128 warmup steps; restarts preserve that block length.
The native lcao_spinor_p_shell.h5 fixture is generated by make_twoelectron_ci.py
from the repository's original one-Gaussian LCAO fixture.

The periodic generator's --periodic-boundary option moves the ionic/orbital
center to a cell face and initializes electrons on both sides of its periodic
image. It retains every translationally invariant reference above. Checkpoints
must show accepted lower- and upper-face crossings and finite unrestricted
spin coordinates. ParticleSet retains unwrapped coordinates; periodic distance
tables apply minimum images. The analysis verifies these crossings separately
from statistical observable comparisons.

The final two-electron protocol uses VMC 128 x 32, DMC 128 x 32, return VMC
32 x 32 and restart DMC 64 x 32 blocks x steps (VMC also uses two substeps).
One-electron restarts also use 64 blocks, retaining their eight-step DMC blocks.
An additional original-length 32 x 8 restart completed and passed overlaps but
undersampled the outermost pair tail (6.42 estimated errors); it is retained as
failed statistical evidence. The longer protocol is fixed across algorithms,
seeds and configurations, with unchanged references and acceptance thresholds.

Builder, accepted-move and coefficient trace
------------------------------------------
SPOSetBuilderFactory::createSPOSetBuilder selects LCAOSpinorBuilder for a
molecular-orbital builder when the measured ParticleSet is spinor and the build
is complex. LCAOSpinorBuilder::createSPOSetFromXML reads separate up/down LCAO
coefficient datasets and constructs SpinorSet. Its orbitals retain the actual
particle spin coordinate through up*exp(i*s)+down*exp(-i*s).

WaveFunctionFactory builds the determinant component through SlaterDetBuilder.
The latter accepts table_method, precomputed_table_method and adjoint, forwards
targetPtcl.isSpinor(), retains CI coefficients C and the occupation-to-unique-
determinant maps C2node. The first two algorithms use MultiSlaterDetTableMethod
with its precompute switch; the last uses MultiSlaterDetAdjoint. All use the
same ordered CI coefficient contract despite their internal determinant order.

The native regressions call ParticleSet::makeMoveWithSpin, TrialWaveFunction
ratio/ratio-gradient methods, TrialWaveFunction::acceptMove, ParticleSet::acceptMove
and completeUpdates. They compare actual LCAO ratios and coefficient overlaps
after every accepted move; the exact-plane regression also checks current and
freshly recomputed spatial/spin gradients. The spatial/spin-gradient zero-pivot
fallbacks are confined to the existing CPU spinor table methods in
MultiDiracDeterminant.cpp and MultiDiracDeterminant.2.cpp; adjoint is an
independent existing-algorithm control. No determinant algorithm is optimized.

MultiSlaterDetTableMethod::calcIndividualDetRatios and the corresponding adjoint
method return each input CI determinant divided by the full expansion, using
C2node and products of group determinant ratios relative to the reference.
SelfHealingOverlap::accumulate calls that API and stores the conjugate ratio,
multiplied by walker weight and exp(-2*Re(correlation_log)). Complex output is
interleaved real/imaginary components in input coefficient order. The fixtures
have no Jastrow, so this prefactor is one. The estimator's existing CI-only,
no-CSF, no-parameter-derivative restrictions are retained, with no spin_resolved
option or spin decomposition. Native per-rank accepted-move traces and actual
VMC/DMC/restart HDF histories exercise this complete path.

Zero reference spin derivative: additional physical state
--------------------------------------------------------
make_spinor_p_ci.py uses two orthonormal occupied spinors (SPO indices 2/3) in
the same Cartesian p shell. In the ordered px,py,pz basis their up/down vectors
are u0=(1/4,-1/4+i/2,1/2)/sqrt(5/4),
d0=(-1/4,1/4+i/2,1/2)/sqrt(5/4),
u1=(1/2,1/2,0), d1=(-1/2,-1/2,0).
Directly, Gij=conj(ui).uj+conj(di).dj=delta_ij. Unused SPOs do not enter the CI.
At initial spin zero and x=y, u0(r)=d0(r), so the reference spin derivative
vanishes. The other orbital has value zero but spin derivative i*(px+py),
leaving a finite full-CI spin derivative. This valid actual LCAO driver input
aborted immediately before the correction; its unchanged input now completes
VMC/DMC/restarts and matches c/(c^dagger*c), with exact scalar energy 12.5 Ha.
The existing CPU spin-gradient table paths now apply the same derivative-row
plus value-row identity as the spatial-gradient fix. No derivative mode is added.

The native regressions check initial, proposed, accepted and recomputed values
against direct analytic orbitals for all three algorithms. They also retain an
independent spatial-Laplacian check at p-shell radius one; no Laplacian algorithm
change was needed for that check. The complete CI matrix now has 18 cases:
three state families x three algorithms x two independent seeds, each including
actual VMC/DMC transitions and checkpoint restart. Scalar energies must be finite
and have the same block count as the HDF overlap history, including the generic
Coulomb state without a prescribed exact energy.
## Finite spherical Coulomb energy-density reference

The legacy-grid generator uses two opposite collinear species with spatial
orbital proportional to `exp(-alpha*r^2)`, alpha=2.5, and one unit-charge ion at
the orbital center. Let beta=2*alpha. The single-electron probability inside R is

`P(R) = erf(sqrt(beta)*R) - 2*sqrt(beta/pi)*R*exp(-beta*R^2)`.

The local kinetic energy is `3*alpha - 2*alpha^2*r^2`. Its integrated contribution
inside R is

`K(R) = 1.5*alpha*P(R) + 4*alpha^2*sqrt(beta/pi)*R^3*exp(-beta*R^2)`.

Define the nuclear radial integral and the Gaussian Hartree radial integral by

`I(R) = 2*sqrt(beta/pi)*(1-exp(-beta*R^2))`,

`J(R) = 2*sqrt(beta/pi)*(erf(sqrt(2*beta)*R)/sqrt(2)
        - exp(-beta*R^2)*erf(sqrt(beta)*R))`.

With equal pair allocation, the two electrons' total potential inside R is
`J(R)-I(R)`; each species has half this expectation. The separate ion has mean
potential `-2*sqrt(beta/pi)`. The full energy is therefore
`3*alpha + 2*sqrt(alpha/pi) - 4*sqrt(beta/pi)`.

The radius-.5 region has two radial shells and four equal solid-angle sectors.
Each sector gets one quarter of the radial P/K/J/I difference; its volume is
`pi*(R_outer^3-R_inner^3)/3`. Outside references subtract the inside integral from
the whole-space result. These formulas use independent Gaussian integrals and
do not call native wavefunction or listener evaluations. They test native species
allocation, separate ionic shares, partial cells and outside values together.
