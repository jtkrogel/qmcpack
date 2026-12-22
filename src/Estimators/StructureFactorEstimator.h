//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
// Copyright (c) 2026 QMCPACK developers.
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
namespace testing { class StructureFactorAccess; }

/** Weighted Fourier moments with the positive exp(i G.r) convention.
 * sfk_e_e is the legacy raw <|rho_total|^2>; species_pair contains the upper
 * triangle <conj(rho_a) rho_b>, including cross-species correlations.
 */
class StructureFactorEstimator : public OperatorEstBase
{
public:
  using Real = QMCTraits::FullPrecRealType;
  using FullPrecReal = Real;
  using Complex = std::complex<Real>;
  using KPt = TinyVector<Real, QMCTraits::DIM>;
  using PSPool = ParticleSetPool::PoolType;

  StructureFactorEstimator(const StructureFactorInput& input, const PSPool& pool,
                           DataLocality locality = DataLocality::crowd);
  StructureFactorEstimator(const StructureFactorEstimator& other, DataLocality locality);
  void accumulate(const RefVector<MCPWalker>& walkers, const RefVector<ParticleSet>& psets,
                  const RefVector<TrialWaveFunction>& wfns, const RefVector<QMCHamiltonian>& hams,
                  RandomBase<FullPrecReal>& rng) override;
  void normalize(Real inverse_weight) override;
  void startBlock(int) override {}
  UPtr<OperatorEstBase> spawnCrowdClone() const override;
  void packData(PooledData<Real>& buffer) const override;
  void unpackData(PooledData<Real>& buffer) override;
  std::size_t getFullDataSize() const override;
  void registerOperatorEstimator(hdf_archive& file) override;
  void write(hdf_archive& file) override;
  void resumeOutput(hdf_archive& file) override;
  void collect(const RefVector<OperatorEstBase>& estimators) override;
  void zero() override;

  std::size_t getNumKPoints() const { return grid_->cartesian.size(); }
  const auto& getKLists() const { return elns_.getSimulationCell().getKLists(); }
  const EstimatorKSpaceGrid& getGrid() const { return *grid_; }
  const Vector<Real>& getSKElecElec() const { return sfk_e_e_; }
  const Vector<Complex>& getRhoKElec() const { return rhok_e_; }
  const Matrix<Complex>& getSpeciesPairs() const { return species_pairs_; }
  const Matrix<Complex>& getSpeciesRho() const { return species_rho_; }

private:
  StructureFactorEstimator(const StructureFactorInput& input, const ParticleSet& ions,
                           const ParticleSet& electrons, DataLocality locality = DataLocality::crowd);
  static const ParticleSet& getParticleSet(const PSPool& pool, const std::string& name);
  void allocate();
  void configurePhaseTables();
  void computeRho(const ParticleSet& particles, Matrix<Complex>& rho, bool split_species);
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
  Vector<Real> sfk_e_e_;
  Vector<Complex> rhok_e_;
  Matrix<Complex> species_pairs_;
  Matrix<Complex> species_rho_;
  std::vector<TinyVector<int, 2>> pair_indices_;
  std::vector<int> populations_;
  Vector<Real> normalized_total_;
  std::array<std::size_t, 5> append_positions_{};

  friend class testing::StructureFactorAccess;
};
} // namespace qmcplusplus
#endif
