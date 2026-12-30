//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
//
// Copyright (c) 2025 QMCPACK developers.
//
// File developed by: Jaron T. Krogel, krogeljt@ornl.gov, Oak Ridge National Laboratory
//                    Peter Doak, doakpw@ornl.gov, Oak Ridge National Laboratory
//
// File refactored from: MomentumEstimator.h
//////////////////////////////////////////////////////////////////////////////////////

#ifndef QMCPLUSPLUS_MOMENTUMDISTRIBUTION_H
#define QMCPLUSPLUS_MOMENTUMDISTRIBUTION_H

#include "OperatorEstBase.h"
#include "MomentumDistributionInput.h"
#include "EstimatorKSpaceGrid.h"
#include "Particle/LongRange/PhaseFactors1D.h"

namespace qmcplusplus
{
namespace testing
{
class MomentumDistributionTests;
}

/** Collinear momentum occupations, n(k)=sum_i <exp(ik.(r_i-r')) Psi_i(r')/Psi>/M.
 * Uniform positions cover the simulation cell; no extra volume or population factor
 * belongs in this occupation convention. The estimator reports each particle species.
 */
class MomentumDistribution : public OperatorEstBase
{
public:
  using RealType  = QMCTraits::RealType;
  using ValueType = QMCTraits::ValueType;
  using PosType   = QMCTraits::PosType;
  using Real      = QMCTraits::FullPrecRealType;
  using Value     = QMCTraits::FullPrecValueType;
  using Complex   = std::complex<Real>;

  MomentumDistributionInput input_;
  const PosType twist;
  const Lattice lattice;
  const Real norm_nofK;

  /// Build the occupation grid at G + twist and record the species layout for all crowds.
  MomentumDistribution(MomentumDistributionInput&& input,
                       const ParticleSet& particles,
                       DataLocality locality = DataLocality::crowd);
  // Compatibility constructor for single-channel tests without a configured ParticleSet.
  MomentumDistribution(MomentumDistributionInput&& input,
                       size_t np,
                       const PosType& twist,
                       const Lattice& lattice,
                       DataLocality locality = DataLocality::crowd);
  /// Share the immutable k grid and allocate independent phase and contraction buffers.
  MomentumDistribution(const MomentumDistribution& other, DataLocality locality);
  void startBlock(int) override {}
  std::unique_ptr<OperatorEstBase> spawnCrowdClone() const override;
  void accumulate(const RefVector<MCPWalker>& walkers,
                  const RefVector<ParticleSet>& psets,
                  const RefVector<TrialWaveFunction>& wfns,
                  const RefVector<QMCHamiltonian>& hams,
                  RandomBase<FullPrecRealType>& rng) override;
  void collect(const RefVector<OperatorEstBase>& estimators) override;
  void registerOperatorEstimator(hdf_archive& file) override;
  const EstimatorKSpaceGrid& getGrid() const { return *grid_; }

private:
  MomentumDistribution(MomentumDistributionInput&& input,
                       size_t np,
                       const PosType& twist,
                       const Lattice& lattice,
                       const ParticleSet* particles,
                       DataLocality locality);
  MomentumDistribution(const MomentumDistribution& other);
  void allocate();
  /// Fill the active columns of one k tile for particle or integration positions.
  void computePhases(const PosType* positions,
                     size_t count,
                     size_t kbegin,
                     size_t nk,
                     Matrix<Real>& cosine,
                     Matrix<Real>& sine);
  /// Contract ratios and phases for particles in [first, last) belonging to one species.
  void contract(size_t first, size_t last, size_t nk, Real* result);
  void evaluateMomentum(const ParticleSet& particles, Real weight);
  void validateParticles(const ParticleSet& particles) const;

  static constexpr size_t k_tile = 64;
  const size_t num_particles_;
  std::shared_ptr<const EstimatorKSpaceGrid> grid_;
  std::vector<int> populations_;
  std::vector<size_t> species_offsets_;
  std::array<int, 3> max_m_{};
  std::unique_ptr<PhaseFactors1D<3, 64, Real>> phase_tables_;
  VectorSoaContainer<Real, 3> position_tile_;
  std::vector<PosType> vPos;
  std::vector<ValueType> psi_ratios;
  Matrix<Value> psi_ratios_all; // [particle,sample], kept in full precision for contraction
  Matrix<Real> particle_cos_, particle_sin_, sample_cos_, sample_sin_;
#ifdef QMC_COMPLEX
  Matrix<Complex> particle_complex_;
#else
  Matrix<Real> contraction_imag_;
#endif
  Matrix<Value> contraction_;
  Vector<Real> nofK;
  // Automatic selection is benchmarked separately; tests exercise both kernels.
  enum class Kernel
  {
    automatic,
    direct,
    blas
  };
  Kernel kernel_ = Kernel::automatic;
  friend class testing::MomentumDistributionTests;
};
} // namespace qmcplusplus
#endif
