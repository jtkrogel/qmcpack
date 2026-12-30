//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
// Copyright (c) 2026 QMCPACK developers.
//////////////////////////////////////////////////////////////////////////////////////
#ifndef QMCPLUSPLUS_ESTIMATOR_KSPACE_GRID_H
#define QMCPLUSPLUS_ESTIMATOR_KSPACE_GRID_H

#include "Particle/ParticleSet.h"
#include "CPU/math.hpp"
#include "Message/UniformCommunicateError.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <set>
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
                                       std::array<bool, 3> directions = {{true, true, true}})
  {
    validate(lattice, twist);
    if (!qmcplusplus::isfinite(cutoff) || cutoff <= 0 || !qmcplusplus::isfinite(cutoff * cutoff))
      throw UniformCommunicateError("Estimator k grid: cutoff must be finite, positive and representable");
    std::array<std::int64_t, 3> lower, upper;
    std::size_t candidates = 1;
    for (int d = 0; d < 3; ++d)
    {
      // |n_d+twist_d| = |a_d.k|/(2*pi) <= |a_d|*cutoff/(2*pi).
      const Real bound  = std::sqrt(dot(lattice.Rv[d], lattice.Rv[d])) * cutoff / (2 * M_PI);
      const Real margin = 16 * std::numeric_limits<Real>::epsilon() * std::max(Real(1), bound);
      const Real lo     = directions[d] ? std::ceil(-bound - twist[d] - margin) : 0;
      const Real hi     = directions[d] ? std::floor(bound - twist[d] + margin) : 0;
      if (!qmcplusplus::isfinite(lo) || !qmcplusplus::isfinite(hi) || lo < std::numeric_limits<int>::min() ||
          hi > std::numeric_limits<int>::max())
        throw UniformCommunicateError("Estimator k grid: integer extent is not representable");
      if (hi < lo)
        return {};
      lower[d]               = static_cast<std::int64_t>(lo);
      upper[d]               = static_cast<std::int64_t>(hi);
      const std::size_t span = upper[d] - lower[d] + 1;
      if (span > static_cast<std::size_t>(std::numeric_limits<int>::max()) / candidates)
        throw UniformCommunicateError("Estimator k grid: candidate count exceeds supported integer range");
      candidates *= span;
    }
    struct Entry
    {
      IntegerVector n;
      Position k;
      Real k2;
    };
    std::vector<Entry> entries;
    const Real cutoff2   = cutoff * cutoff;
    const Real tolerance = 32 * std::numeric_limits<Real>::epsilon() * cutoff2;
    for (std::int64_t i = lower[0]; i <= upper[0]; ++i)
      for (std::int64_t j = lower[1]; j <= upper[1]; ++j)
        for (std::int64_t k = lower[2]; k <= upper[2]; ++k)
        {
          const IntegerVector n{static_cast<int>(i), static_cast<int>(j), static_cast<int>(k)};
          const Position q = lattice.k_cart(Position(n) + twist);
          const Real q2    = dot(q, q);
          if (q2 <= cutoff2 + tolerance && (include_zero || q2 != 0))
            entries.push_back({n, q, q2});
        }
    std::sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) {
      if (a.k2 != b.k2)
        return a.k2 < b.k2;
      for (int d = 0; d < 3; ++d)
        if (a.n[d] != b.n[d])
          return a.n[d] < b.n[d];
      return false;
    });
    EstimatorKSpaceGrid grid;
    grid.integers.reserve(entries.size());
    grid.cartesian.reserve(entries.size());
    for (const auto& entry : entries)
    {
      grid.integers.push_back(entry.n);
      grid.cartesian.push_back(entry.k);
    }
    return grid;
  }

  // Directional cutoffs bound coefficients along the reciprocal cell axes:
  // |n_d+twist_d| |b_d| <= cutoff_d. This is a parallelepiped, not a Cartesian box.
  static EstimatorKSpaceGrid reciprocalBox(const Lattice& lattice, const Position& cutoffs, const Position& twist = {})
  {
    validate(lattice, twist);
    std::array<std::int64_t, 3> lower, upper;
    std::size_t candidates = 1;
    for (int d = 0; d < 3; ++d)
    {
      if (!qmcplusplus::isfinite(cutoffs[d]) || cutoffs[d] < 0)
        throw UniformCommunicateError("Estimator k grid: directional cutoffs must be finite and nonnegative");
      const Real reciprocal_length = 2 * M_PI * std::sqrt(dot(lattice.Gv[d], lattice.Gv[d]));
      const Real bound             = cutoffs[d] / reciprocal_length;
      const Real margin            = 16 * std::numeric_limits<Real>::epsilon() * std::max(Real(1), bound);
      const Real lo                = std::ceil(-bound - twist[d] - margin);
      const Real hi                = std::floor(bound - twist[d] + margin);
      if (!qmcplusplus::isfinite(lo) || !qmcplusplus::isfinite(hi) || lo < std::numeric_limits<int>::min() ||
          hi > std::numeric_limits<int>::max())
        throw UniformCommunicateError("Estimator k grid: directional integer extent is not representable");
      if (hi < lo)
        return {};
      lower[d]               = static_cast<std::int64_t>(lo);
      upper[d]               = static_cast<std::int64_t>(hi);
      const std::size_t span = upper[d] - lower[d] + 1;
      if (span > static_cast<std::size_t>(std::numeric_limits<int>::max()) / candidates)
        throw UniformCommunicateError("Estimator k grid: directional candidate count exceeds supported integer range");
      candidates *= span;
    }
    EstimatorKSpaceGrid grid;
    grid.integers.reserve(candidates);
    grid.cartesian.reserve(candidates);
    for (std::int64_t i = lower[0]; i <= upper[0]; ++i)
      for (std::int64_t j = lower[1]; j <= upper[1]; ++j)
        for (std::int64_t k = lower[2]; k <= upper[2]; ++k)
        {
          const IntegerVector n{static_cast<int>(i), static_cast<int>(j), static_cast<int>(k)};
          const Position q = lattice.k_cart(Position(n) + twist);
          if (!qmcplusplus::isfinite(dot(q, q)))
            throw UniformCommunicateError("Estimator k grid: directional Cartesian vector is not representable");
          grid.integers.push_back(n);
          grid.cartesian.push_back(q);
        }
    return grid;
  }

  // Explicit points preserve the user's ordering, including any explicitly listed zero.
  static EstimatorKSpaceGrid explicitPoints(const Lattice& lattice,
                                            const std::vector<IntegerVector>& points,
                                            const Position& twist = {})
  {
    validate(lattice, twist);
    if (points.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
      throw UniformCommunicateError("Estimator k grid: too many explicit points");
    EstimatorKSpaceGrid grid;
    std::set<std::array<int, 3>> seen;
    grid.integers.reserve(points.size());
    grid.cartesian.reserve(points.size());
    for (const auto& point : points)
    {
      if (!seen.insert({point[0], point[1], point[2]}).second)
        throw UniformCommunicateError("Estimator k grid: duplicate reciprocal integer vector");
      grid.integers.push_back(point);
      const auto cartesian = lattice.k_cart(Position(point) + twist);
      if (!qmcplusplus::isfinite(dot(cartesian, cartesian)))
        throw UniformCommunicateError("Estimator k grid: Cartesian vector is not representable");
      grid.cartesian.push_back(cartesian);
    }
    return grid;
  }

private:
  static void validate(const Lattice& lattice, const Position& twist)
  {
    if (!qmcplusplus::isfinite(lattice.Volume) || lattice.Volume <= 0)
      throw UniformCommunicateError("Estimator k grid: cell must have a finite positive volume");
    for (int d = 0; d < 3; ++d)
    {
      if (!qmcplusplus::isfinite(twist[d]))
        throw UniformCommunicateError("Estimator k grid: twist must be finite");
      for (int j = 0; j < 3; ++j)
        if (!qmcplusplus::isfinite(lattice.Rv[d][j]) || !qmcplusplus::isfinite(lattice.Gv[d][j]))
          throw UniformCommunicateError("Estimator k grid: cell vectors must be finite");
    }
  }
};
} // namespace qmcplusplus
#endif
