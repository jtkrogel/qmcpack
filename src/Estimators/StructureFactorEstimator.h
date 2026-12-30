//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
//
// Copyright (c) 2025 QMCPACK developers.
//
// File developed by: Peter W. Doak, doakpw@ornl.gov, Oak Ridge National Laboratory
//
// Some code refactored from: QMCHamiltonian/{SkEstimator.h, SkAllEstimator.h}
//////////////////////////////////////////////////////////////////////////////////////

#ifndef QMCPLUSPLUS_STRUCTUREFACTORESTIMATOR_H
#define QMCPLUSPLUS_STRUCTUREFACTORESTIMATOR_H

#include "OperatorEstBase.h"
#include "StructureFactorInput.h"
#include "EstimatorKSpaceGrid.h"
#include "Particle/LongRange/PhaseFactors1D.h"
#include <ParticleSetPool.h>
#include <array>

namespace qmcplusplus
{
namespace testing
{
class StructureFactorAccess;
}

/** Weighted Fourier moments with the positive exp(i G.r) convention.
 * The payload stores the independent species pairs, then optional species means.
 */
class StructureFactorEstimator : public OperatorEstBase
{
public:
  using Real         = QMCTraits::FullPrecRealType;
  using FullPrecReal = Real;
  using Complex      = std::complex<Real>;
  using KPt          = TinyVector<Real, QMCTraits::DIM>;
  using PSPool       = ParticleSetPool::PoolType;

  /// Borrow the target and optional fixed source from the pool. Both must outlive the estimator.
  StructureFactorEstimator(const StructureFactorInput& input,
                           const PSPool& pool,
                           DataLocality locality = DataLocality::crowd);
  StructureFactorEstimator(const StructureFactorEstimator& other, DataLocality locality);
  void accumulate(const RefVector<MCPWalker>& walkers,
                  const RefVector<ParticleSet>& psets,
                  const RefVector<TrialWaveFunction>& wfns,
                  const RefVector<QMCHamiltonian>& hams,
                  RandomBase<FullPrecReal>& rng) override;
  void startBlock(int) override {}
  UPtr<OperatorEstBase> spawnCrowdClone() const override;
  void registerOperatorEstimator(hdf_archive& file) override;
  void zero() override;

  std::size_t getNumKPoints() const { return grid_->cartesian.size(); }
  const auto& getKLists() const { return elns_.getSimulationCell().getKLists(); }
  /// The measurement grid can differ from the simulation cell k list.
  const EstimatorKSpaceGrid& getGrid() const { return *grid_; }

private:
  StructureFactorEstimator(const StructureFactorInput& input,
                           const ParticleSet& ions,
                           const ParticleSet& electrons,
                           DataLocality locality = DataLocality::crowd);
  static const ParticleSet& getParticleSet(const PSPool& pool, const std::string& name);
  void allocate();
  void configurePhaseTables();
  /// Compute species Fourier sums, reusing particle data only for a compatible cached grid.
  void computeRho(const ParticleSet& particles, Matrix<Complex>& rho, bool allow_cache = true);
  bool cacheMatches(const ParticleSet& particles) const;

  StructureFactorInput input_;
  const ParticleSet& elns_;
  const ParticleSet* ions_;
  const int elec_num_species_;
  Lattice phase_lattice_;
  std::shared_ptr<const EstimatorKSpaceGrid> grid_;
  bool use_cache_ = false;
  std::array<int, 3> max_m_{};
  std::unique_ptr<PhaseFactors1D<3, 64, Real>> phases_;
  VectorSoaContainer<Real, 3> position_tile_;
  Matrix<Complex> rho_scratch_;
  /// Independent channels of conj(rho_i) * rho_j, including the diagonal self contribution.
  std::vector<TinyVector<int, 2>> pair_indices_;
  std::vector<int> populations_;

  friend class testing::StructureFactorAccess;
};
} // namespace qmcplusplus
#endif
