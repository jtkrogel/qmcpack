//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
//
// Copyright (c) 2024 QMCPACK developers.
//
// File developed by: Jaron T. Krogel, krogeljt@ornl.gov, Oak Ridge National Laboratory
//
//////////////////////////////////////////////////////////////////////////////////////

#ifndef QMCPLUSPLUS_SHOVERLAP_H
#define QMCPLUSPLUS_SHOVERLAP_H
#include <vector>

#include "Configuration.h"
#include "OperatorEstBase.h"
#include "QMCWaveFunctions/Fermion/MultiSlaterDetBase.h"
#include "Containers/OhmmsPETE/TinyVector.h"

#include "SelfHealingOverlapInput.h"


namespace qmcplusplus
{
/** Class that collects MSD coefficient values via the Self-Healing overlap
 *  
 */
class SelfHealingOverlap : public OperatorEstBase
{
public:
  using RealType    = QMCTraits::RealType;
  using ComplexType = QMCTraits::ComplexType;
  using ValueType   = QMCTraits::ValueType;
  using PosType     = QMCTraits::PosType;


  //data members set only during construction
  const SelfHealingOverlapInput input_;

  /** @ingroup SelfHealingOverlap mutable data members
   */
  Vector<ValueType> det_ratios;

  /// use direct parameter derivative for MSD or not
  const bool use_param_deriv;


public:
  /// Select the single CI expansion and retain its determinant ordering for output.
  SelfHealingOverlap(SelfHealingOverlapInput&& inp,
                     const TrialWaveFunction& wfn,
                     DataLocality dl = DataLocality::crowd);

  SelfHealingOverlap(const SelfHealingOverlap& sh, DataLocality dl);

  void startBlock(int steps) override;

  std::unique_ptr<OperatorEstBase> spawnCrowdClone() const override;

  /// Accumulate weighted overlaps in CI order using the walker wavefunction components.
  void accumulate(const RefVector<MCPWalker>& walkers,
                  const RefVector<ParticleSet>& psets,
                  const RefVector<TrialWaveFunction>& wfns,
                  const RefVector<QMCHamiltonian>& hams,
                  RandomBase<FullPrecRealType>& rng) override;

  void collect(const RefVector<OperatorEstBase>& operator_estimators) override;


  /// Record source indices alongside the coefficient history when available.
  void registerOperatorEstimator(hdf_archive& file) override;

private:
  SelfHealingOverlap(const SelfHealingOverlap& md) = default;
  std::size_t msd_index_ = 0;
  std::size_t component_count_ = 0;
  std::vector<std::size_t> correlation_indices_;
  /// Full-precision staging prevents a bad later coefficient from poisoning a sample.
  Data contributions_;
  std::shared_ptr<const MultiSlaterDetBase::DeterminantSource> determinant_source_;
};

} // namespace qmcplusplus

#endif /* QMCPLUSPLUS_SHOVERLAP_H */
