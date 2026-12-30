//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
// Copyright (c) 2026 QMCPACK developers.
//////////////////////////////////////////////////////////////////////////////////////
#ifndef QMCPLUSPLUS_ESTIMATOR_KSPACE_GRID_H
#define QMCPLUSPLUS_ESTIMATOR_KSPACE_GRID_H

#include "Particle/ParticleSet.h"
#include <array>
#include <vector>

namespace qmcplusplus
{
/** Estimator-owned reciprocal vectors, without Coulomb cutoff or singleton state.
 * Integer vectors label G; Cartesian vectors are G+twist. Callers choose the twist
 * (zero for density transfers) and which lattice directions to enumerate.
 */
class EstimatorKSpaceGrid
{
public:
  using Real          = QMCTraits::FullPrecRealType;
  using IntegerVector = TinyVector<int, OHMMS_DIM>;
  using Position      = TinyVector<Real, OHMMS_DIM>;
  static_assert(OHMMS_DIM == 3, "Estimator reciprocal enumeration requires three spatial coordinates");

  std::vector<IntegerVector> integers;
  std::vector<Position> cartesian;

  static EstimatorKSpaceGrid spherical(const Lattice& lattice,
                                       Real cutoff,
                                       const Position& twist          = {},
                                       bool include_zero              = false,
                                       std::array<bool, 3> directions = {{true, true, true}});

  // Directional cutoffs bound coefficients along the reciprocal cell axes:
  // |n_d+twist_d| |b_d| <= cutoff_d. This is a parallelepiped, not a Cartesian box.
  static EstimatorKSpaceGrid reciprocalBox(const Lattice& lattice, const Position& cutoffs, const Position& twist = {});

  // Explicit points preserve the user's ordering, including any explicitly listed zero.
  static EstimatorKSpaceGrid explicitPoints(const Lattice& lattice,
                                            const std::vector<IntegerVector>& points,
                                            const Position& twist = {});

private:
  static void validate(const Lattice& lattice, const Position& twist);
};
} // namespace qmcplusplus
#endif
