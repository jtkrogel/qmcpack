//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
//
// Copyright (c) 2023 QMCPACK developers.
//
// File developed by: Raymond Clay, rclay@sandia.gov, Sandia National Laboratories
//
// File created by: Raymond Clay, rclay@sandia.gov, Sandia National Laboratories
//////////////////////////////////////////////////////////////////////////////////////

#ifndef QMCPLUSPLUS_MAGNETIZATION_DENSITY_H
#define QMCPLUSPLUS_MAGNETIZATION_DENSITY_H

#include "Estimators/OperatorEstBase.h"
#include "Estimators/MagnetizationDensityInput.h"
#include "Estimators/RectilinearGrid.h"
#include "Particle/VirtualParticleSet.h"
#include "CPU/math.hpp"

namespace qmcplusplus
{
namespace testing
{
class MagnetizationDensityTests;
}

/** Weighted voxel integrals of Pauli x,y,z, with normalized auxiliary-spin
 * measure ds/(2*pi). Output is interleaved [voxel0_x,y,z,voxel1_x,y,z,...].
 */
class MagnetizationDensity : public OperatorEstBase
{
public:
  using Value              = QMCTraits::ValueType;
  using FullPrecValue      = QMCTraits::FullPrecValueType;
  using Real               = QMCTraits::RealType;
  using FullPrecReal       = QMCTraits::FullPrecRealType;
  using Position           = QMCTraits::PosType;
  using Integrator         = MagnetizationDensityInput::Integrator;
  static constexpr int DIM = QMCTraits::DIM;

  /// Measure the three Pauli components of a spinor particle set as voxel integrals.
  MagnetizationDensity(MagnetizationDensityInput&& input, const ParticleSet& particles);
  // Geometry-only construction cannot check spinor context until accumulation.
  MagnetizationDensity(MagnetizationDensityInput&& input, const Lattice& lattice);
  MagnetizationDensity(const MagnetizationDensity& other, DataLocality locality);
  void startBlock(int) override {}
  void accumulate(const RefVector<MCPWalker>& walkers,
                  const RefVector<ParticleSet>& psets,
                  const RefVector<TrialWaveFunction>& wfns,
                  const RefVector<QMCHamiltonian>& hams,
                  RandomBase<FullPrecReal>& rng) override;
  void collect(const RefVector<OperatorEstBase>& estimators) override;
  size_t getFullDataSize() const override { return geometry_.parameters().npoints * DIM; }
  std::unique_ptr<OperatorEstBase> spawnCrowdClone() const override;
  void registerOperatorEstimator(hdf_archive& file) override;

  /// Apply the quadrature weights for the current spin nodes, including the spin measure.
  template<class T>
  FullPrecValue integrateMagnetizationDensity(const std::vector<T>& values) const
  {
    if (values.size() != nsamples_)
      throw std::runtime_error("MagnetizationDensity: integral array does not match the configured sample count");
    FullPrecValue sum = 0;
    for (size_t s = 0; s < values.size(); ++s)
      sum += FullPrecValue(values[s]) * quadrature_weights_[s];
    return sum;
  }

private:
  MagnetizationDensity(const MagnetizationDensity& other);
  /// Integrate virtual spin moves at a fixed spatial position for one particle.
  TinyVector<FullPrecReal, 3> spinIntegral(ParticleSet& particles,
                                           TrialWaveFunction& psi,
                                           VirtualParticleSet& virtuals,
                                           int particle,
                                           RandomBase<FullPrecReal>& rng);
  void prepareNodes(RandomBase<FullPrecReal>* rng = nullptr);
  template<class T>
  FullPrecValue integrateBySimpsonsRule(const std::vector<T>& values, FullPrecReal spacing) const
  {
    if (values.size() < 3 || values.size() % 2 == 0 || !qmcplusplus::isfinite(spacing) || spacing <= 0)
      throw std::runtime_error("MagnetizationDensity: invalid Simpson grid or spacing");
    FullPrecValue sum = FullPrecValue(values.front()) + FullPrecValue(values.back());
    for (size_t s = 1; s + 1 < values.size(); ++s)
      sum += (s % 2 ? FullPrecReal(4) : FullPrecReal(2)) * FullPrecValue(values[s]);
    return sum * (spacing / 3);
  }
  void generateUniformGrid(std::vector<Real>& nodes, Real start, Real stop) const;
  void generateRandomGrid(std::vector<Real>& nodes, RandomBase<FullPrecReal>& rng, Real start, Real stop) const;
  size_t computeBin(const Position& position, unsigned int component) const;

  MagnetizationDensityInput input_;
  Integrator integrator_;
  Lattice lattice_;
  RectilinearGrid geometry_;
  int nsamples_;
  std::vector<Real> spin_nodes_, spin_displacements_;
  std::vector<Position> position_displacements_;
  std::vector<Value> ratios_;
  std::vector<FullPrecReal> quadrature_weights_, sin_nodes_, cos_nodes_;
  friend class testing::MagnetizationDensityTests;
};
} // namespace qmcplusplus
#endif
