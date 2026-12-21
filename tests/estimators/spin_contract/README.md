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
