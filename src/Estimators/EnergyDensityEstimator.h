//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
// Copyright (c) 2026 QMCPACK developers.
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
template<typename T> class NESpaceGrid;
namespace testing { class EnergyDensityAccess; }

/** CPU energy-density consumer. Direct grids use plain affine geometry and
 * contiguous W/T/V block arrays. Legacy input is isolated in LegacyBackend.
 */
class NEEnergyDensityEstimator : public OperatorEstBase
{
public:
  using Real = QMCTraits::RealType; // Hamiltonian listener evaluation precision
  using FullPrecReal = QMCTraits::FullPrecRealType;
  using ParticlePos = ParticleSet::ParticlePos;
  using PSPool = ParticleSetPool::PoolType;
  NEEnergyDensityEstimator(const EnergyDensityInput& input, const PSPool& pool,
                           DataLocality locality = DataLocality::crowd);
  NEEnergyDensityEstimator(const NEEnergyDensityEstimator& other, DataLocality locality);
  ~NEEnergyDensityEstimator() override;
  void registerListeners(QMCHamiltonian& leader) override;
  ListenerVector<Real>::ReportingFunction getListener(CrowdEnergyValues<Real>& values);
  void accumulate(const RefVector<MCPWalker>& walkers, const RefVector<ParticleSet>& psets,
                  const RefVector<TrialWaveFunction>& wfns, const RefVector<QMCHamiltonian>& hams,
                  RandomBase<FullPrecReal>& rng) override;
  void evaluate(ParticleSet& particles, const MCPWalker& walker, int walker_index);
  void collect(const RefVector<OperatorEstBase>& estimators) override;
  void normalize(FullPrecReal inverse_weight) override;
  std::size_t getFullDataSize() const override;
  void packData(PooledData<FullPrecReal>& buffer) const override;
  void unpackData(PooledData<FullPrecReal>& buffer) override;
  std::size_t getCounterDataSize() const override { return 1; }
  void packCounters(Counters& values) const override { values[0] = sample_count_; }
  void unpackCounters(const Counters& values) override { sample_count_ = values[0]; }
  std::uint64_t getSampleCount() const { return sample_count_; }
  UPtr<OperatorEstBase> spawnCrowdClone() const override;
  void startBlock(int) override {}
  void registerOperatorEstimator(hdf_archive& file) override;
  void write(hdf_archive& file) override;
  void resumeOutput(hdf_archive& file) override;
  using OperatorEstBase::zero;
  void zero() override;
  RefVector<NESpaceGrid<FullPrecReal>> getSpaceGrids();

private:
  struct LegacyBackend;
  struct DirectGrid
  {
    std::string name;
    RectilinearGrid geometry;
    Matrix<FullPrecReal> values;
    Vector<FullPrecReal> outside;
    RectilinearGrid::Bounds bounds;
    std::vector<std::optional<std::size_t>> ion_bins;
    std::array<std::size_t, 2> append{};
    DirectGrid(const SpinDensityInput& input, const Lattice& simulation)
        : name(input.get_name()), geometry(input, simulation), outside(3) {}
    DirectGrid(const DirectGrid& other)
        : name(other.name), geometry(other.geometry), values(other.values.rows(), other.values.cols()), outside(other.outside.size()) {}
  };
  static const ParticleSet& getParticleSet(const PSPool& pool, const std::string& name);
  void constructBackend();
  void prepareGrids();
  void deposit(const RectilinearGrid::Position& position, const std::array<FullPrecReal, 3>& values,
               std::optional<int> static_ion = std::nullopt, int species = -1);
  static void combineActiveReports(const CrowdEnergyValues<Real>& reports,
                                  std::vector<Vector<FullPrecReal>>& result,
                                  const RefVector<MCPWalker>& walkers, std::size_t particles);
  EnergyDensityInput input_;
  ParticleSet pset_dynamic_;
  std::optional<ParticleSet> pset_static_;
  int nfields_ = 3;
  std::size_t dynamic_count_;
  std::size_t ion_count_ = 0;
  std::unique_ptr<LegacyBackend> legacy_;
  std::vector<DirectGrid> direct_grids_;
  Vector<FullPrecReal> outside_union_;
  Matrix<FullPrecReal> ion_values_;
  std::array<std::size_t, 3> append_positions_{};
  std::uint64_t sample_count_ = 0;
  bool ion_bins_valid_ = false;
  Tensor<FullPrecReal, 3> cached_simulation_cell_;
  std::array<int, 3> cached_boundary_axes_{};
  int cached_boundary_mode_ = 0;
  CrowdEnergyValues<Real> kinetic_values_, local_pot_values_, local_ion_pot_values_;
  std::vector<Vector<FullPrecReal>> reduced_kinetic_, reduced_potential_, reduced_ion_potential_;
  friend class testing::EnergyDensityAccess;
};
} // namespace qmcplusplus
#endif
