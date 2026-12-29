//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
//
// Copyright (c) 2025 QMCPACK developers.
//
// File developed by: Peter W. Doak, doakpw@ornl.gov, Oak Ridge National Laboratory
//
// Some code refactored from: QMCHamiltonian/PairCorrEstimator.h
//////////////////////////////////////////////////////////////////////////////////////
#ifndef QMCPLUSPLUS_PAIRCORRELATIONESTIMATOR_H
#define QMCPLUSPLUS_PAIRCORRELATIONESTIMATOR_H

#include "PairCorrelationInput.h"
#include <ParticleSetPool.h>
#include "OperatorEstBase.h"
#include "Particle/DistanceTable.h"

namespace qmcplusplus
{
namespace testing { class PairCorrelationEstimatorAccess; }
/** gofr estimator
 *
 * Compute pair correlation function for the target particle set and optionally one fixed particle set
 */
class PairCorrelationEstimator : public OperatorEstBase
{
public:
  using QMCT         = QMCTraits;
  using Real         = QMCT::FullPrecRealType;
  using FullPrecReal = QMCT::FullPrecRealType;
  using PSPool       = typename ParticleSetPool::PoolType;

  /** This is the Constructor called by the application
   *  the Pair correlation estimator can specify arbitrary source and
   *  target particle set names.
   *
   *  The target particle set must be non const since this constructor
   *  could add new distance tables and/or update the mode of an
   *  existing distance table of the target particle set.
   *  I don't like this design at all I do not think estimators should
   *  update golden elements of the job but for now there is not
   *  another straightforward way to make sure the target particle set
   *  can meet the distance table requirements of the estimator.
   *
   */
  PairCorrelationEstimator(const PairCorrelationInput& pci,
                           const PSPool& pset_pool,
                           ParticleSet& elecs,
                           DataLocality data_locality = DataLocality::crowd);

  PairCorrelationEstimator(const PairCorrelationEstimator& pce, DataLocality dl);

  /** accumulate 1 or more walkers of PairCorrelationEstimator
   */
  void accumulate(const RefVector<MCPWalker>& walkers,
                  const RefVector<ParticleSet>& psets,
                  const RefVector<TrialWaveFunction>& wfns,
                  const RefVector<QMCHamiltonian>& hams,
                  RandomBase<FullPrecReal>& rng) override;

  /** start block entry point
   */
  void startBlock(int steps) override;

  UPtr<OperatorEstBase> spawnCrowdClone() const override;

  /// Register radial axes, populations and block histories.
  void registerOperatorEstimator(hdf_archive& file) override;

private:
  friend class testing::PairCorrelationEstimatorAccess;
  /// generate the unique pair id from the group ids of particle i and j and the number of species
  static int gen_pair_id(const int ig, const int jg, const int ns);

  void report();

  void set_norm_factor();

  struct ParticleLayout
  {
    std::string name;
    std::vector<std::string> species;
    std::vector<int> group_ids, populations;
    int particles = 0;
  };
  static ParticleLayout layout(const ParticleSet& particles);
  static void validateLayout(const ParticleSet& particles, const ParticleLayout& expected);
  void validateParticles(const ParticleSet& particles) const;

  const ParticleSet& getParticleSet(const PSPool& psetpool, const std::string& psname) const;

private:
  PairCorrelationInput input_;
  ParticleLayout target_layout_;
  const ParticleSet* fixed_ = nullptr;
  ParticleLayout fixed_layout_;
  Lattice lattice_;
  // Reused by AA evalRow; every crowd clone owns its rows.
  DistanceTable::DistRow aa_distances_;
  DistanceTable::DisplRow aa_displacements_;

  // While these seem like they should be the same as in input there
  // is a bunch ways these can get updated.
  Real rmax_;
  int num_bins_;
  Real delta_;

  Real delta_inv_;
  /// volume of the cell
  Real volume_;
  ///save pair indices
  std::vector<int> pair_ids_;
  int ab_id_ = -1;
  int ab_offset_ = 0;
  ///normalization factor
  Matrix<Real> norm_factor_;
  int num_species_;
  int n_e_;
  std::vector<Real> n_vec_;
  /// Number of contributing distinct pairs for each histogram channel.
  std::vector<Real> pair_counts_;
  int d_aa_id_;

};

} // namespace qmcplusplus

#endif
