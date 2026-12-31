//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
//
// Copyright (c) 2025 QMCPACK developers.
//
// File developed by: Jaron T. Krogel, krogeljt@ornl.gov, Oak Ridge National Laboratory
//                    Mark A. Berrill, berrillma@ornl.gov, Oak Ridge National Laboratory
//                    Peter W. Doak, doakpw@ornl.gov, Oak Ridge National Laboratory
//
// Some code refactored from: QMCHamiltonian/EnergyDensityEstimator.h (removed)
//////////////////////////////////////////////////////////////////////////////////////

#ifndef QMCPLUSPLUS_ESTIMATOR_ENERGY_DENSITY_H
#define QMCPLUSPLUS_ESTIMATOR_ENERGY_DENSITY_H
#include "OperatorEstBase.h"
#include "EnergyDensityInput.h"
#include "RectilinearGrid.h"
#include <ParticleSetPool.h>
#include <array>

namespace qmcplusplus
{
namespace testing
{
class EnergyDensityAccess;
}

/** CPU energy density on a single Cartesian histogram. Each dynamic species
 *  has contiguous weight, kinetic and potential arrays, each with an outside bin. Fixed-site
 *  potential energies retain one element per particle.
 */
class NEEnergyDensityEstimator : public OperatorEstBase
{
public:
  using Real         = QMCTraits::RealType;
  using FullPrecReal = QMCTraits::FullPrecRealType;
  using PSPool       = ParticleSetPool::PoolType;

  /// Borrow dynamic and fixed particle sets from the pool for the lifetime of all clones.
  NEEnergyDensityEstimator(const EnergyDensityInput& input,
                           const PSPool& pool,
                           DataLocality locality = DataLocality::crowd);
  NEEnergyDensityEstimator(const EnergyDensityInput& input, const PSPool& pool, const QMCHamiltonian& hamiltonian);
  NEEnergyDensityEstimator(const NEEnergyDensityEstimator& other, DataLocality locality);

  void registerListeners(QMCHamiltonian& leader) override;

  /// Bind reports to crowd-local storage indexed by Hamiltonian term and walker.
  ListenerVector<Real>::ReportingFunction getListener(CrowdEnergyValues<Real>& values);

  void accumulate(const RefVector<MCPWalker>& walkers,
                  const RefVector<ParticleSet>& psets,
                  const RefVector<TrialWaveFunction>& wfns,
                  const RefVector<QMCHamiltonian>& hams,
                  RandomBase<FullPrecReal>& rng) override;
  void collect(const RefVector<OperatorEstBase>& estimators) override;

  /// Reduce sample count and term presence independently of weighted observables.
  std::size_t getCounterDataSize() const override { return 1 + term_presence_.size(); }
  void packCounters(Counters& values) const override;
  void unpackCounters(const Counters& values) override;
  std::uint64_t getSampleCount() const { return sample_count_; }

  UPtr<OperatorEstBase> spawnCrowdClone() const override;
  void startBlock(int) override {}

  void registerOperatorEstimator(hdf_archive& file) override;
  void write(hdf_archive& file) override;
  void resumeOutput(hdf_archive& file) override;

  using OperatorEstBase::zero;
  void zero() override;

private:
  static const ParticleSet& getParticleSet(const PSPool& pool, const std::string& name);

  static void combineActiveReports(const CrowdEnergyValues<Real>& reports,
                                   std::vector<Vector<FullPrecReal>>& result,
                                   const RefVector<MCPWalker>& walkers,
                                   std::size_t particles);

  void writeEnergyMetadata(hdf_archive& file, bool continuing);
  void recordActiveTerms(const CrowdEnergyValues<Real>& reports, std::size_t active, std::size_t field);
  void evaluate(const ParticleSet& particles,
                FullPrecReal weight,
                std::size_t walker,
                const RectilinearGrid::Bounds& bounds);

  /// Fixed-site potential energies follow the dynamic species arrays.
  std::size_t ionOffset() const { return dynamic_.groups() * species_stride_; }

  static constexpr std::array<const char*, 3> field_names{"weight", "kinetic", "potential"};
  static constexpr std::array<const char*, 3> term_fields{"dynamic_kinetic", "dynamic_potential", "fixed_potential"};

  EnergyDensityInput input_;
  const ParticleSet& dynamic_;
  const ParticleSet* fixed_;
  RectilinearGrid geometry_;

  const std::size_t field_stride_; // Number of voxels plus the outside bin.
  const std::size_t species_stride_;
  const std::size_t ion_count_;

  std::size_t sample_cursor_  = 0;
  std::uint64_t sample_count_ = 0;

  // Index the flags by Hamiltonian term, then by listener field. Presence resets
  // each block, while written flags persist across blocks.
  std::vector<std::string> term_names_, ion_report_names_;
  Counters term_presence_;
  std::vector<bool> written_terms_;

  // Listener rows are grouped by component and walker. The reduced arrays hold
  // one sum per walker and particle.
  CrowdEnergyValues<Real> kinetic_values_, local_pot_values_, local_ion_pot_values_;
  std::vector<Vector<FullPrecReal>> reduced_kinetic_, reduced_potential_, reduced_ion_potential_;

  friend class testing::EnergyDensityAccess;
};
} // namespace qmcplusplus
#endif
