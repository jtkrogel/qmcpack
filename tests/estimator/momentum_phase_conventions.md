# Production phase tracing

Source baseline: 845a28d519e68fae085cbc518c07546bae7531f1. Final source identity and numerical logs will be recorded in report.md.

All physical momenta below mean the eigenvalue of -i gradient in atomic units. A constant phase multiplying an orbital cancels from its moved/original ratio and cannot alter the occupation.

| Family | Construction and evaluation | Physical Bloch phase |
| --- | --- | --- |
| b-spline | `EinsplineSetBuilder::AnalyzeTwists2` converts the ES-HDF primitive reduced k into supercell fractional k and calls `ParticleSet::setTwist`. `BsplineReader::check_twists` stores **negative** `PrimCell.k_cart(primcell_kpoints[ti])` in `SplineC2C::kPoints`. `SplineC2C::assign_v` evaluates `sincos(-r.kPoints[j])` and multiplies the complex periodic spline. `OneSplineOrbData::fft_spline` uses FFTW sign +1 on the input reciprocal coefficients. | `u(r) exp(+i k.r)`; a reciprocal coefficient at G gives physical momentum G+k. The two minus signs in storage/evaluation cancel. Real Gamma orbitals have real Fourier combinations; a cosine has two occupations at opposite momenta. |
| periodic Gaussian / LCAO | `LCAOrbitalBuilder` parses `SuperTwist` in **Cartesian inverse-Bohr** units. `EvalPeriodicImagePhaseFactors` constructs `exp(+i SuperTwist.T)` for each direct-lattice image T. `SoaLocalizedBasisSet::evaluateVGL` computes `Tv=(ion-r)-minimum_image(ion-r)`. `SoaAtomicBasisSet` multiplies the image sum by `correctphase=exp(-i SuperTwist.Tv)`. Its radial Gaussian uses `dr_new=minimum_image(ion-r)+T`. | For a single Gaussian centered at the origin this is `sum_T exp(+i k.T) exp(-alpha |r-T|^2)`. Translation by L leaves the minimum image unchanged and changes Tv by -L; therefore phi(r+L)/phi(r)=exp(+i k.L). |
| HEG | `FreeOrbitalBuilder` parses a **reduced** twist, sets it on the target ParticleSet, converts through `lattice.k_cart`, and constructs the occupied k-vector list. `FreeOrbital::evaluateValue`/`evaluateVGL` use `cos(k.r)+i sin(k.r)`. Real builds reject nonzero twist and use constant, cos, sin closed-shell bases. | `exp(+i (G+k).r)`. The real cos/sin pair spans opposite plane waves. |

For collinear Slater states the estimator's `evaluateRatiosAlltoOne` evaluates the production determinant ratio Psi(r_i -> r')/Psi. The direct per-particle check uses `prepareGroup`, `makeMove`, `calcRatio`, then rejection. A one-electron determinant makes both exactly phi(r')/phi(r). Spinors require individual spatial moves with each particle's spin held fixed.

`MomentumDistribution::computePhases` obtains +k.r either from `PhaseFactors1D` recurrence or direct cosine/sine. `contract` and the BLAS plain-transpose contraction compute `Re[exp(+i k.r_i) ratio exp(-i k.r')]`. For a plane wave q, the uniform-cell integral peaks at k=q only if k and q share the same physical boundary twist. Particle positions and proposal positions use the same native precision. `registerOperatorEstimator` writes the Cartesian momenta under `kpoints`, reduced `twist`, integer vectors, species populations, normalization, and phase convention. Occupations have no additional N or volume division.

Independent references: HEG occupies its known twist mode. The controlled complex spline contains exactly the ES-HDF reciprocal coefficient G=(1,0,-1); the real spline has equal opposite coefficients. The single periodic Gaussian has Fourier amplitude proportional to exp(-|G+k|^2/(4 alpha)), hence normalized occupation exp(-|G+k|^2/(2 alpha))/sum_G exp(-|G+k|^2/(2 alpha)). The denominator is evaluated on an independently extended integer box [-12,12]^3, never by assuming the measured cutoff is complete.

A further builder issue is independent of the phase sign: the real HEG size-one closed shell (`npw=1`) previously entered the loop adding nonzero k vectors and wrote past its one-element vector. Guarding the loop by `ik<npw` makes the controlled constant-orbital reference valid in real builds too. No performance kernel changes are needed.

Independent numerical targets for the + twist fixture, cell side 6, alpha=0.35, r=(0.37,0.61,0.93), r'=(4.91,0.27,5.73):

| Family | phi(r) (arbitrary constant normalization) | phi(r')/phi(r) |
| --- | --- | --- |
| HEG | 0.999965780083465 + 0.008272766288704 i | 0.018429633466468 + 0.999830159882313 i |
| spline single plane wave | 0.837470817167796 - 0.546482049469426 i | 0.286624880315987 + 0.958042889428154 i |
| periodic Gaussian | 0.618328629680874 + 0.000048125145434 i | -0.312989127419262 + 0.964588221287272 i |

The independently expected ratio for translation (6,-6,0) is -0.968583161128631 + 0.248689887164855 i in all three cases. Absolute production orbital values can differ by a constant normalization/phase; the ratios must agree. These values are analytic targets, not execution evidence. Execution evidence is retained separately in phase_trace.log files.

## Established LCAO defect and correction

The pre-fix production traces (`runs/complex/gaussian_+1_137/pre_fix_trace.log` and the negative-twist counterpart) pass the independently predicted orbital translation ratio and moved/original ratios. However, all three ParticleSet twist components are zero instead of (+0.19,-0.27,+0.11), or their negatives. For example the actual positive-twist translation ratio is -0.9685831611+0.2486898872i while `getTwist()` reports (0,0,0). Thus the orbitals are physically twisted but the estimator constructs an incompatible Gamma momentum grid. This is a position-dependent boundary-phase/context mismatch, not a constant orbital phase and not a Fourier contraction-sign bug.

`LCAOrbitalBuilder` now publishes reduced component d = sum_j R(d,j)*SuperTwist[j]/(2*pi) for periodic targets. This converts its Cartesian input to the ParticleSet boundary-twist convention and leaves orbital values/ratios unchanged. A second regression checks the publication in the existing nonorthogonal tiled diamond LCAO fixture. HEG and b-spline traces already pass with both asymmetric twist signs before this change.

The corrected traces now pass for all three families and both signs. The positive-twist Gaussian's measured physical peak is independently predicted to be 0.580413425727774 total. The first corrected 64-block runs yield 0.5838002773 +/- 0.0118874206 (seed 137) and 0.5875556364 +/- 0.0105640587 (seed 913), using the maximum error over rebin factors 1,2,4,8. Peak lag-one correlations are 0.1367 and -0.00346. In contrast, the pre-fix output omits that physical momentum and writes a zero twist; its representative Gamma signal is 0.05778 +/- 0.02490. These Gamma and shifted-k values are different channels, so their numerical difference is not treated as a same-channel statistical test. The correctness failure is the incompatible grid and absent physical label.

## Spinor total and controlled translation checks

The production spinor fixture uses `SpinorSet::evaluateValue`: exp(+i s) times its up-component spline plus exp(-i s) times its down-component spline. `EinsplineSpinorSetBuilder` explicitly calls `setRotate(false)` so independent constant rotations cannot change the relative component phase. Both components share the positive spatial Bloch boundary phase. The controlled state has equal amplitudes at G=(1,0,-1) and G=(0,1,0), hence total spin-traced occupations 1/2 at each mode and no other occupations. No species labels are interpreted as spin projections.

Actual two-rank/two-thread traces hold the electron spin at s=0.73. For the positive twist, the evaluated old orbital is 1.985054510+0.06841753334i, the moved value is 0.5800431166+1.887569653i, and the individual ratio is 0.3245932433+0.9397030533i. The boundary translation ratio remains -0.9685831611+0.2486898872i. Both twist signs pass independent ratios and occupations for direct/recurrence phases and direct/BLAS contractions. The unsupported all-to-one shortcut is deliberately not called for spinors.

The regression also translates every walker position by (6,-6,0), recomputes the actual wavefunction, and checks that the entire momentum array remains unchanged when the same virtual positions are used. This exercises the unwrapped position/twist phases through the estimator, beyond merely checking an orbital boundary ratio. Spinor inputs omit spin_resolved; collinear fixtures explicitly select yes/no.
