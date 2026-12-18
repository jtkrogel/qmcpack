//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
// Copyright (c) 2026 QMCPACK developers.
//////////////////////////////////////////////////////////////////////////////////////
#ifndef QMCPLUSPLUS_RECTILINEAR_GRID_H
#define QMCPLUSPLUS_RECTILINEAR_GRID_H
#include "SpinDensityInput.h"
#include "CPU/math.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <optional>

namespace qmcplusplus
{
/** Direct affine cell and integer histogram geometry, without SpaceGrid machinery.
 * A point is measured once. Nonfolded custom cells select one periodic image;
 * folded cells sum the population of all supercell images into a primitive cell.
 * Implicit cells follow the simulation lattice, with finite [0,1) bounds on
 * nonperiodic axes. Explicit nonfolded cells stay fixed in Cartesian space.
 */
class RectilinearGrid
{
public:
  using Real = QMCTraits::FullPrecRealType;
  using Position = TinyVector<Real, 3>;
  using Parameters = SpinDensityInput::DerivedParameters;
  struct Bounds { Position lo, hi; };

  RectilinearGrid(const SpinDensityInput& input, const Lattice& simulation)
      : simulation_(simulation), custom_(input.hasCustomCell() ? std::optional<Lattice>(input.get_cell()) : std::nullopt),
        folding_(input.hasFolding()), parameters_(validatedParameters(input, custom_ ? *custom_ : simulation)),
        corner_u_(simulation.toUnit(parameters_.corner))
  {
    validateCell(simulation);
    if (custom_)
      validateCell(*custom_);
    if (!custom_ && simulation.SuperCellEnum == SUPERCELL_OPEN)
      throw UniformCommunicateError("Rectilinear grid: open simulations require an explicit measurement cell");
    if (folding_)
    {
      if (!custom_ || simulation.SuperCellEnum != SUPERCELL_BULK)
        throw UniformCommunicateError("Rectilinear grid: folding requires a custom cell and fully periodic simulation");
      Tensor<Real, 3> rounded;
      for (int i = 0; i < 3; ++i)
      {
        const auto axis = custom_->toUnit(simulation.Rv[i]);
        for (int j = 0; j < 3; ++j)
        {
          const Real nearest = std::round(axis[j]);
          // Cell matrices and their transforms use full precision even when
          // particle coordinates are float. Bound the dot-product roundoff,
          // including cancellation, rather than admitting a native-epsilon gap.
          Real operation_scale = 0;
          for (int d = 0; d < 3; ++d)
            operation_scale += std::abs(simulation.Rv[i][d] * custom_->G(d, j));
          const Real tolerance = 64 * std::numeric_limits<Real>::epsilon() *
              std::max(Real(1), operation_scale + std::abs(nearest));
          if (!qmcplusplus::isfinite(axis[j]) || !qmcplusplus::isfinite(operation_scale) ||
              std::abs(axis[j] - nearest) > tolerance)
            throw UniformCommunicateError("Rectilinear grid: folding requires commensurate cells");
          rounded(i, j) = nearest;
        }
      }
      if (!qmcplusplus::isfinite(det(rounded)) || det(rounded) == 0)
        throw UniformCommunicateError("Rectilinear grid: singular folding transformation");
      folded_u_.emplace();
      for (int i = 0; i < 3; ++i)
      {
        const auto axis = simulation.toUnit(custom_->Rv[i]);
        for (int j = 0; j < 3; ++j)
          folded_u_->R(i, j) = axis[j];
      }
      folded_u_->reset();
    }
    // Validate image enumeration before any histogram allocation.
    makeBounds();
  }

  // Rebind the simulation reference while retaining the original reduced frame.
  // Useful for an estimator whose crowd clone owns its lattice snapshot.
  RectilinearGrid(const RectilinearGrid& other, const Lattice& simulation)
      : simulation_(simulation), custom_(other.custom_), folding_(other.folding_),
        parameters_(other.parameters_), corner_u_(other.corner_u_), folded_u_(other.folded_u_)
  { validateCell(simulation); }

  const Parameters& parameters() const { return parameters_; }
  bool isFolded() const { return folding_; }
  bool hasCustomCell() const { return bool(custom_); }
  Position corner() const { return custom_ && !folding_ ? parameters_.corner : simulation_.toCart(corner_u_); }
  Lattice lattice() const
  {
    if (!custom_)
      return simulation_;
    if (!folding_)
      return *custom_;
    Lattice result;
    for (int i = 0; i < 3; ++i)
    {
      const auto axis = simulation_.toCart(folded_u_->Rv[i]);
      for (int j = 0; j < 3; ++j)
        result.R(i, j) = axis[j];
    }
    result.reset();
    return result;
  }

  Bounds makeBounds() const
  {
    Bounds bounds;
    if (!custom_ || folding_ || simulation_.SuperCellEnum == SUPERCELL_OPEN)
      return bounds;
    bounds.lo = simulation_.toUnit(parameters_.corner);
    bounds.hi = bounds.lo;
    for (int i = 0; i < 3; ++i)
    {
      const auto axis = simulation_.toUnit(custom_->Rv[i]);
      for (int d = 0; d < 3; ++d)
        (axis[d] < 0 ? bounds.lo[d] : bounds.hi[d]) += axis[d];
    }
    std::size_t candidates = 1;
    for (int d = 0; d < 3; ++d)
      if (simulation_.BoxBConds[d])
      {
        const Real span = std::ceil(bounds.hi[d] - bounds.lo[d]) + 2;
        if (!qmcplusplus::isfinite(bounds.lo[d]) || !qmcplusplus::isfinite(bounds.hi[d]) ||
            bounds.lo[d] < std::numeric_limits<int>::min() + Real(2) ||
            bounds.hi[d] > std::numeric_limits<int>::max() - Real(2) ||
            span > static_cast<Real>(std::numeric_limits<int>::max()) / candidates)
          throw UniformCommunicateError("Rectilinear grid: periodic image enumeration exceeds supported range");
        candidates *= static_cast<std::size_t>(span);
      }
    return bounds;
  }

  std::optional<std::size_t> index(const Position& position, const Bounds& bounds) const
  {
    if (!custom_)
    {
      auto u = simulation_.toUnit(position) - corner_u_;
      for (int d = 0; d < 3; ++d)
      {
        if (!qmcplusplus::isfinite(u[d]))
          return std::nullopt;
        if (simulation_.BoxBConds[d])
          u[d] = wrapped(u[d]);
        else if (u[d] < 0 || u[d] >= 1)
          return std::nullopt;
      }
      return flatten(u);
    }
    if (folding_)
    {
      auto u = folded_u_->toUnit(simulation_.toUnit(position) - corner_u_);
      std::size_t point = 0;
      std::optional<Lattice> precise_frame;
      for (int d = 0; d < 3; ++d)
      {
        if (!qmcplusplus::isfinite(u[d]))
          return std::nullopt;
        int bin;
        const Real nearest = std::nearbyint(u[d]);
        const Real uncertainty = 64 * std::numeric_limits<Real>::epsilon() * std::max(Real(1), std::abs(u[d]));
        if (std::abs(u[d] - nearest) <= uncertainty)
        {
          // Resolve transform-rounding ambiguity using the stored Cartesian
          // coordinates and cell. This is a precision fallback, not a wrap band.
          if (!precise_frame) precise_frame.emplace(lattice());
          bin = foldedBoundaryBin(*precise_frame, position, corner(), d, parameters_.grid[d]);
        }
        else
          bin = std::min(static_cast<int>(parameters_.grid[d] * wrapped(u[d])), parameters_.grid[d] - 1);
        point += static_cast<std::size_t>(parameters_.gdims[d]) * bin;
      }
      return point;
    }
    if (simulation_.SuperCellEnum == SUPERCELL_OPEN)
      return customIndex(position);
    auto primary_u = simulation_.toUnit(position);
    std::array<std::int64_t, 3> lo{}, hi{};
    for (int d = 0; d < 3; ++d)
    {
      if (!qmcplusplus::isfinite(primary_u[d]))
        return std::nullopt;
      if (simulation_.BoxBConds[d])
      {
        primary_u[d] = wrapped(primary_u[d]);
        lo[d] = static_cast<std::int64_t>(std::ceil(bounds.lo[d] - primary_u[d]));
        hi[d] = static_cast<std::int64_t>(std::floor(bounds.hi[d] - primary_u[d]));
      }
    }
    const auto primary = simulation_.toCart(primary_u);
    for (auto i = lo[0]; i <= hi[0]; ++i)
      for (auto j = lo[1]; j <= hi[1]; ++j)
        for (auto k = lo[2]; k <= hi[2]; ++k)
          if (auto point = customIndex(primary + Real(i) * simulation_.Rv[0] +
                                        Real(j) * simulation_.Rv[1] + Real(k) * simulation_.Rv[2]))
            return point;
    return std::nullopt;
  }

private:
  // Out of line so exact arithmetic stays off the ordinary particle path.
  static int foldedBoundaryBin(const Lattice& cell, const Position& position, const Position& origin,
                               int axis, int bins);
  static Parameters validatedParameters(const SpinDensityInput& input, const Lattice& lattice)
  {
    validateCell(lattice);
    return input.calculateDerivedParameters(lattice);
  }
  static void validateCell(const Lattice& lattice)
  {
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j)
        if (!qmcplusplus::isfinite(lattice.R(i, j)))
          throw UniformCommunicateError("Rectilinear grid: cell vectors must be finite");
    if (!qmcplusplus::isfinite(det(lattice.R)) || det(lattice.R) == 0)
      throw UniformCommunicateError("Rectilinear grid: cell must be finite and nonsingular");
  }
  static Real wrapped(Real u)
  {
    const Real value = u - std::floor(u);
    // A noninteger negative coordinate can round up to one during subtraction.
    // It approaches the face from below and belongs to the final voxel. Exact
    // integer coordinates already have zero remainder and belong to voxel zero.
    return value >= 1 ? std::nextafter(Real(1), Real(0)) : value;
  }
  std::size_t flatten(const Position& u) const
  {
    std::size_t point = 0;
    for (int d = 0; d < 3; ++d)
      point += static_cast<std::size_t>(parameters_.gdims[d]) *
               std::min(static_cast<int>(parameters_.grid[d] * u[d]), parameters_.grid[d] - 1);
    return point;
  }
  std::optional<std::size_t> customIndex(const Position& position) const
  {
    const auto u = custom_->toUnit(position - parameters_.corner);
    for (int d = 0; d < 3; ++d)
      if (!qmcplusplus::isfinite(u[d]) || u[d] < 0 || u[d] >= 1)
        return std::nullopt;
    return flatten(u);
  }
  const Lattice& simulation_;
  std::optional<Lattice> custom_;
  bool folding_;
  Parameters parameters_;
  Position corner_u_;
  std::optional<Lattice> folded_u_;
};
} // namespace qmcplusplus
#endif
