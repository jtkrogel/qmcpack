//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
//
// Copyright (c) 2022 QMCPACK developers.
//
// File developed by: Peter Doak, doakpw@ornl.gov, Oak Ridge National Laboratory
//
// File refactored from: EstimatorManagerBase.cpp
//////////////////////////////////////////////////////////////////////////////////////

#include "EstimatorManagerCrowd.h"
#include <limits>
#include "CPU/math.hpp"

namespace qmcplusplus
{
EstimatorManagerCrowd::EstimatorManagerCrowd(EstimatorManagerNew& em)
{
  main_estimator_ = UPtr<ScalarEstimatorBase>(em.main_estimator_->clone());
  for (const auto& est : em.scalar_ests_)
    scalar_estimators_.emplace_back(est->clone());
  for (const auto& upeb : em.operator_ests_)
    operator_ests_.emplace_back(upeb->spawnCrowdClone());
}

void EstimatorManagerCrowd::accumulate(const RefVector<MCPWalker>& walkers,
                                       const RefVector<ParticleSet>& psets,
                                       const RefVector<TrialWaveFunction>& wfns,
                                       const RefVector<QMCHamiltonian>& hams,
                                       RandomBase<FullPrecRealType>& rng)
{
  if ((!psets.empty() && psets.size() != walkers.size()) || (!wfns.empty() && wfns.size() != walkers.size()) ||
      (!hams.empty() && hams.size() != walkers.size()))
    throw std::runtime_error("EstimatorManagerCrowd: inconsistent walker-dependent input sizes");
  if (walkers.size() > std::numeric_limits<std::uint64_t>::max() - block_num_samples_)
    throw std::runtime_error("EstimatorManagerCrowd: block sample count exceeds uint64 range");
  FullPrecRealType batch_weight = 0;
  bool contains_zero            = false;
  for (const MCPWalker& walker : walkers)
  {
    if (!qmcplusplus::isfinite(walker.Weight) || walker.Weight < 0)
      throw std::runtime_error("EstimatorManagerCrowd: walker weight must be finite and nonnegative");
    batch_weight += walker.Weight;
    contains_zero = contains_zero || walker.Weight == 0;
  }
  if (!qmcplusplus::isfinite(block_weight_ + batch_weight))
    throw std::runtime_error("EstimatorManagerCrowd: block weight exceeds accumulation range");
  // Scalar estimators may multiply an undefined local energy by the weight.
  // Retain all samples in the integer count, but omit zero-weight states from
  // scalar evaluation. The usual positive-weight path needs no filtered list.
  if (contains_zero)
  {
    positive_walkers_.clear();
    positive_walkers_.reserve(walkers.size());
    for (MCPWalker& walker : walkers)
      if (walker.Weight != 0)
        positive_walkers_.emplace_back(walker);
  }
  const auto& scalar_walkers = contains_zero ? positive_walkers_ : walkers;
  block_num_samples_ += walkers.size();
  block_weight_ += batch_weight;
  main_estimator_->accumulate(scalar_walkers);
  int num_scalar_estimators = scalar_estimators_.size();
  for (int i = 0; i < num_scalar_estimators; ++i)
    scalar_estimators_[i]->accumulate(scalar_walkers);
  for (int i = 0; i < operator_ests_.size(); ++i)
    operator_ests_[i]->accumulate(walkers, psets, wfns, hams, rng);
}

void EstimatorManagerCrowd::registerListeners(const RefVectorWithLeader<QMCHamiltonian>& ham_list)
{
  for (auto& estimator : operator_ests_)
    if (estimator->isListenerRequired())
      estimator->registerListeners(ham_list.getLeader());
}

void EstimatorManagerCrowd::startBlock(int steps)
{
  for (auto& uope : operator_ests_)
    uope->startBlock(steps);
  block_num_samples_ = 0;
  block_weight_      = 0.0;
}

void EstimatorManagerCrowd::stopBlock()
{
  for (auto& uope : operator_ests_)
    uope->stopBlock();
}


} // namespace qmcplusplus
