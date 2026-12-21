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
