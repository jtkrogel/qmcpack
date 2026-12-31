//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
// Copyright (c) 2026 QMCPACK developers.
//////////////////////////////////////////////////////////////////////////////////////
#ifndef QMCPLUSPLUS_RECTILINEAR_GRID_H
#define QMCPLUSPLUS_RECTILINEAR_GRID_H
#include "RectilinearGridInput.h"
#include "CPU/math.hpp"
#include "CPU/finite.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>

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
  using Real       = QMCTraits::FullPrecRealType;
  using Position   = TinyVector<Real, 3>;
  using Parameters = RectilinearGridInput::DerivedParameters;
  struct Bounds
  {
    Position lo, hi, origin, image_error_scale, inverse_column_norm;
    Real inverse_error = 0, image_inverse_error = 0, image_transformed_scale = 0;
    bool precise_only = false;
    Tensor<Real, 3> cell, inverse_cell;
    std::array<bool, 3> wrap_axes{};
    bool direct_map = false;
  };

  RectilinearGrid(const RectilinearGridInput& input, const Lattice& simulation)
      : simulation_(simulation),
        custom_(input.hasCustomCell() ? std::optional<Lattice>(input.get_cell()) : std::nullopt),
        folding_(input.hasFolding()),
        parameters_(validatedParameters(input, simulation, custom_)),
        corner_u_(simulation.toUnit(parameters_.corner))
  {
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
          const Real tolerance =
              64 * std::numeric_limits<Real>::epsilon() * std::max(Real(1), operation_scale + std::abs(nearest));
          if (!qmcplusplus::isfinite(axis[j]) || !qmcplusplus::isfinite(operation_scale) ||
              std::abs(axis[j] - nearest) > tolerance)
            throw UniformCommunicateError("Rectilinear grid: folding requires commensurate cells");
          rounded(i, j) = nearest;
        }
      }
      if (!qmcplusplus::isfinite(det(rounded)) || det(rounded) == 0)
        throw UniformCommunicateError("Rectilinear grid: singular folding transformation");

      // Store the folded axes in simulation cell coordinates so they follow changes to the lattice.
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
      : simulation_(simulation),
        custom_(other.custom_),
        folding_(other.folding_),
        parameters_(other.parameters_),
        corner_u_(other.corner_u_),
        folded_u_(other.folded_u_)
  {
    validateCell(simulation);
  }

  void writeMetadata(hdf_archive& file) const;
  void validateMetadata(hdf_archive& file, const std::string& name, const std::string& type) const;
  std::vector<std::string> boundaryConditions() const;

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
    result.R = cellTensor();
    result.reset();
    return result;
  }

  Bounds measurementBounds() const;

  Bounds makeBounds() const
  {
    validateCell(simulation_);
    if (folding_ && simulation_.SuperCellEnum != SUPERCELL_BULK)
      throw UniformCommunicateError("Rectilinear grid: folding requires a fully periodic simulation");
    if (!custom_ && simulation_.SuperCellEnum == SUPERCELL_OPEN)
      throw UniformCommunicateError("Rectilinear grid: open simulations require an explicit measurement cell");

    Bounds bounds;
    bounds.cell         = cellTensor();
    bounds.inverse_cell = !custom_ ? simulation_.G : folding_ ? inverse(bounds.cell) : custom_->G;
    bounds.origin       = corner();

    // Bound the error of the stored inverse through its residual, rather than
    // assuming a well-conditioned cell. The particle-side bound also includes
    // absolute products, so cancellation cannot hide a bin-face ambiguity.
    Real residual_norm = 0;
    for (int j = 0; j < 3; ++j)
    {
      bounds.inverse_column_norm[j] = 0;
      Real column_residual          = 0;
      for (int i = 0; i < 3; ++i)
      {
        bounds.inverse_column_norm[j] += std::abs(bounds.inverse_cell(i, j));
        Real product = 0, scale = 0;
        for (int k = 0; k < 3; ++k)
        {
          product += bounds.cell(i, k) * bounds.inverse_cell(k, j);
          scale += std::abs(bounds.cell(i, k) * bounds.inverse_cell(k, j));
        }
        column_residual += std::abs(Real(i == j) - product) + 64 * std::numeric_limits<Real>::epsilon() * scale;
      }
      if (!qmcplusplus::isfinite(column_residual) || column_residual >= Real(0.5))
        bounds.precise_only = true;
      residual_norm = std::max(residual_norm, column_residual);
    }

    if (!bounds.precise_only)
      bounds.inverse_error = residual_norm / (1 - residual_norm);

    // A grid with the simulation axes can wrap individual coordinates directly, even with a shifted origin.
    bool same_axes = custom_.has_value() && !folding_;
    if (same_axes)
      for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
          same_axes = same_axes && custom_->R(i, j) == simulation_.R(i, j);
    bounds.direct_map = !custom_ || folding_ || same_axes || simulation_.SuperCellEnum == SUPERCELL_OPEN;
    for (int d = 0; d < 3; ++d)
      bounds.wrap_axes[d] = folding_ || ((!custom_ || same_axes) && simulation_.BoxBConds[d]);

    if (!custom_ || folding_ || simulation_.SuperCellEnum == SUPERCELL_OPEN)
      return bounds;

    // Retain these conservative image bounds even for the full-cell fast path,
    // so callers can compare it directly with the general image-search oracle.
    bounds.lo                = simulation_.toUnit(parameters_.corner);
    bounds.hi                = bounds.lo;
    Real simulation_residual = 0;
    for (int j = 0; j < 3; ++j)
    {
      Real column_residual = 0;
      for (int i = 0; i < 3; ++i)
      {
        Real product = 0, scale = 0;
        for (int k = 0; k < 3; ++k)
        {
          product += simulation_.R(i, k) * simulation_.G(k, j);
          scale += std::abs(simulation_.R(i, k) * simulation_.G(k, j));
        }
        column_residual += std::abs(Real(i == j) - product) + 64 * std::numeric_limits<Real>::epsilon() * scale;
      }
      simulation_residual = std::max(simulation_residual, column_residual);
      if (!qmcplusplus::isfinite(column_residual) || column_residual >= Real(0.5))
        throw UniformCommunicateError("Rectilinear grid: simulation inverse cannot bound periodic images precisely");
    }

    bounds.image_inverse_error     = simulation_residual / (1 - simulation_residual);
    bounds.image_transformed_scale = std::max({std::abs(bounds.lo[0]), std::abs(bounds.lo[1]), std::abs(bounds.lo[2])});
    for (int d = 0; d < 3; ++d)
    {
      bounds.image_error_scale[d] = 1;
      for (int c = 0; c < 3; ++c)
        bounds.image_error_scale[d] += std::abs(parameters_.corner[c] * simulation_.G(c, d));
    }

    // Project each grid edge onto the simulation axes. Its sign selects which end of the bounding box grows.
    for (int i = 0; i < 3; ++i)
    {
      const auto axis = simulation_.toUnit(custom_->Rv[i]);
      bounds.image_transformed_scale += std::max({std::abs(axis[0]), std::abs(axis[1]), std::abs(axis[2])});
      for (int d = 0; d < 3; ++d)
      {
        (axis[d] < 0 ? bounds.lo[d] : bounds.hi[d]) += axis[d];
        for (int c = 0; c < 3; ++c)
          bounds.image_error_scale[d] += std::abs(custom_->Rv[i][c] * simulation_.G(c, d));
      }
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
    if (bounds.direct_map)
      return affineIndex(position, bounds);

    // For a custom cell, enumerate only simulation images whose reduced coordinates can enter its bounding box.
    const auto simulation_u = simulation_.toUnit(position);
    std::array<std::int64_t, 3> lo{}, hi{};
    for (int d = 0; d < 3; ++d)
    {
      if (!qmcplusplus::isfinite(simulation_u[d]))
        return std::nullopt;
      if (simulation_.BoxBConds[d])
      {
        Real scale = bounds.image_error_scale[d];
        for (int c = 0; c < 3; ++c)
          scale += std::abs(position[c] * simulation_.G(c, d));
        const Real padding = 128 * std::numeric_limits<Real>::epsilon() * scale +
            bounds.image_inverse_error *
                (bounds.image_transformed_scale +
                 std::max({std::abs(simulation_u[0]), std::abs(simulation_u[1]), std::abs(simulation_u[2])}));

        // Larger uncertainty makes integer image enumeration unreliable. This
        // check also bounds the conversions below well within int64 range.
        if (!qmcplusplus::isfinite(padding) || padding > Real(0.25))
          throw std::runtime_error("Rectilinear grid: coordinates exceed precise periodic-image range");

        const Real lower = std::ceil(bounds.lo[d] - simulation_u[d] - padding);
        const Real upper = std::floor(bounds.hi[d] - simulation_u[d] + padding);
        if (lower < Real(std::numeric_limits<std::int64_t>::min()) ||
            upper >= Real(std::numeric_limits<std::int64_t>::max()))
          throw std::runtime_error("Rectilinear grid: periodic image offset exceeds int64 range");
        lo[d] = static_cast<std::int64_t>(lower);
        hi[d] = static_cast<std::int64_t>(upper);
        if (lo[d] > hi[d])
          return std::nullopt;
      }
    }

    // Translate the stored Cartesian position directly. Canonicalizing through
    // u-floor(u) first can erase a small negative coordinate before clipping.
    for (auto i = lo[0]; i <= hi[0]; ++i)
      for (auto j = lo[1]; j <= hi[1]; ++j)
        for (auto k = lo[2]; k <= hi[2]; ++k)
        {
          const std::array<std::int64_t, 3> images{i, j, k};
          Real translation_scale = 0;
          for (int axis = 0; axis < 3; ++axis)
            for (int component = 0; component < 3; ++component)
              translation_scale += std::abs(Real(images[axis]) * simulation_.R(axis, component));

          if (auto point = affineIndex(position + Real(i) * simulation_.Rv[0] + Real(j) * simulation_.Rv[1] +
                                           Real(k) * simulation_.Rv[2],
                                       bounds, &position, &images, translation_scale))
            return point;
        }
    return std::nullopt;
  }

private:
  // Out of line so exact arithmetic stays off the ordinary particle path.
  static std::optional<int> preciseBin(const Tensor<Real, 3>& cell,
                                       const Position& position,
                                       const Position& origin,
                                       int axis,
                                       int bins,
                                       bool periodic,
                                       const Tensor<Real, 3>* image_cell         = nullptr,
                                       const std::array<std::int64_t, 3>* images = nullptr);

  Tensor<Real, 3> cellTensor() const
  {
    if (!custom_)
      return simulation_.R;
    if (!folding_)
      return custom_->R;

    Tensor<Real, 3> cell;
    for (int i = 0; i < 3; ++i)
    {
      const auto axis = simulation_.toCart(folded_u_->Rv[i]);
      for (int j = 0; j < 3; ++j)
        cell(i, j) = axis[j];
    }
    return cell;
  }

  static Parameters validatedParameters(const RectilinearGridInput& input,
                                        const Lattice& simulation,
                                        const std::optional<Lattice>& custom)
  {
    validateCell(simulation);
    if (custom)
      validateCell(*custom);
    return input.calculateDerivedParameters(custom ? *custom : simulation);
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

  std::optional<std::size_t> affineIndex(const Position& position,
                                         const Bounds& bounds,
                                         const Position* original                  = nullptr,
                                         const std::array<std::int64_t, 3>* images = nullptr,
                                         Real translation_scale                    = 0) const
  {
    const auto& stored    = original ? *original : position;
    Real coordinate_scale = translation_scale;
    for (int d = 0; d < 3; ++d)
    {
      coordinate_scale += std::abs(position[d]) + std::abs(bounds.origin[d]);
    }

    const auto u                   = dot(position - bounds.origin, bounds.inverse_cell);
    const Real inverse_uncertainty = bounds.inverse_error * std::max({std::abs(u[0]), std::abs(u[1]), std::abs(u[2])});
    const Real roundoff_scale      = 64 * std::numeric_limits<Real>::epsilon() * std::max(Real(1), coordinate_scale);
    const Position uncertainty     = roundoff_scale * bounds.inverse_column_norm + Position(inverse_uncertainty);

    // One bulk bit classification avoids nine scalar runtime calls in the
    // ordinary particle path while remaining valid under fast-math.
    const std::array<Real, 9> values{stored[0], stored[1],      stored[2],      u[0],          u[1],
                                     u[2],      uncertainty[0], uncertainty[1], uncertainty[2]};
    const bool finite = qmcplusplus::allFinite(values.data(), values.size());
    if (!finite && !qmcplusplus::allFinite(stored.data(), 3))
      return std::nullopt;
    const bool precise_all = bounds.precise_only || !finite;
    std::size_t point      = 0;
    for (int d = 0; d < 3; ++d)
    {
      bool precise = precise_all;
      int bin;
      if (!precise)
      {
        const bool outside = !bounds.wrap_axes[d] && (u[d] < 0 || u[d] >= 1);
        if (outside && std::abs(u[d] - (u[d] < 0 ? 0 : 1)) > uncertainty[d])
          return std::nullopt;

        // Accept a bin only if the coordinate uncertainty cannot reach a bin edge.
        const Real fraction = bounds.wrap_axes[d] ? wrapped(u[d]) : u[d];
        const Real scaled   = parameters_.grid[d] * fraction;
        precise = outside || std::abs(scaled - std::nearbyint(scaled)) <= parameters_.grid[d] * uncertainty[d];
        if (!precise)
          bin = std::min(static_cast<int>(scaled), parameters_.grid[d] - 1);
      }

      if (precise)
      {
        const auto result = preciseBin(bounds.cell, stored, bounds.origin, d, parameters_.grid[d], bounds.wrap_axes[d],
                                       original ? &simulation_.R : nullptr, images);
        if (!result)
          return std::nullopt;
        bin = *result;
      }
      point += static_cast<std::size_t>(parameters_.gdims[d]) * bin;
    }
    return point;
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
