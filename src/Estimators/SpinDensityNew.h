//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
//
// Copyright (c) 2020 QMCPACK developers.
//
// File developed by: Peter Doak, doakpw@ornl.gov, Oak Ridge National Laboratory
//
// File refactored from: SpinDensity.h
//////////////////////////////////////////////////////////////////////////////////////

#ifndef QMCPLUSPLUS_SPINDENSITYNEW_H
#define QMCPLUSPLUS_SPINDENSITYNEW_H
#include "OperatorEstBase.h"
#include "RectilinearGrid.h"

namespace qmcplusplus
{
class SpeciesSet;
namespace testing { class SpinDensityNewTests; }

/** Per-species unconditional occupancy with dense or bounded sparse crowd storage. */
class SpinDensityNew : public OperatorEstBase
{
public:
  using QMCT = QMCTraits;
  using FullPrecRealType = QMCT::FullPrecRealType;
  SpinDensityNew(SpinDensityInput&& input, const ParticleSet& particles,
                 DataLocality locality = DataLocality::crowd);
  SpinDensityNew(SpinDensityInput&& input, const Lattice& simulation_lattice,
                 const SpeciesSet& species, DataLocality locality = DataLocality::crowd);
  SpinDensityNew(const SpinDensityNew& other, DataLocality locality);
  void startBlock(int steps) override;
  std::unique_ptr<OperatorEstBase> spawnCrowdClone() const override;
  void accumulate(const RefVector<MCPWalker>& walkers, const RefVector<ParticleSet>& psets,
                  const RefVector<TrialWaveFunction>& wfns, const RefVector<QMCHamiltonian>& hams,
                  RandomBase<FullPrecRealType>& rng) override;
  void collect(const RefVector<OperatorEstBase>& estimators) override;
  void registerOperatorEstimator(hdf_archive& file) override;
  using OperatorEstBase::zero;
  void zero() override;

private:
  SpinDensityNew(const SpinDensityNew& other) : SpinDensityNew(other, other.data_locality_) {}
  static std::vector<int> getSpeciesSize(const SpeciesSet& species);
  std::size_t getFullDataSize() const override { return full_data_size_; }
  static std::size_t checkedDataSize(const SpeciesSet& species, const RectilinearGrid& grid);
  void accumulateToData(std::size_t point, FullPrecRealType weight);
  struct Entry { std::size_t point; FullPrecRealType weight; };
  const SpinDensityInput input_;
  const SpeciesSet& species_;
  const std::vector<int> species_size_;
  RectilinearGrid grid_;
  const std::size_t full_data_size_;
  const std::size_t sparse_limit_;
  std::vector<Entry> queue_;
  bool dense_queue_ = false;
  friend class testing::SpinDensityNewTests;
};
} // namespace qmcplusplus
#endif
