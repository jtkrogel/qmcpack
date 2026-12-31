//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
//
// Copyright (c) 2020-2026 QMCPACK developers.
//
// File developed by: Peter Doak, doakpw@ornl.gov, Oak Ridge National Laboratory
//
// Grid input extracted from SpinDensityInput.
//////////////////////////////////////////////////////////////////////////////////////
#include "RectilinearGridInput.h"
#include "EstimatorInput.h"
#include "CPU/math.hpp"
#include <cmath>
#include <limits>

namespace qmcplusplus
{
RectilinearGridInput::RectilinearGridInput(std::string_view type)
{
  section_name = type;
  parameters   = {"dr", "grid", "corner", "center", "cell", "folding"};
  bools        = {"folding"};
  positions    = {"dr", "grid", "corner", "center"};
  multi_reals  = {"cell"};
}

void RectilinearGridInput::checkParticularValidity()
{
  const std::string context = section_name + " input: ";
  if (has("corner") && has("center"))
    throw UniformCommunicateError(context + "cannot define both center and corner");
  if (has("dr") == has("grid"))
    throw UniformCommunicateError(context + "provide exactly one of dr or grid");

  if (has("grid"))
  {
    const auto counts = get<Position>("grid");
    for (int d = 0; d < DIM; ++d)
    {
      const Real count = counts[d];
      if (!qmcplusplus::isfinite(count) || count < 1 || count > std::numeric_limits<int>::max() ||
          count != std::trunc(count))
        throw UniformCommunicateError(context + "grid dimensions must be positive representable integers");
      grid_[d] = static_cast<int>(count);
    }
    recordEffective("grid", grid_);
  }

  for (const auto& tag : {"corner", "center", "dr"})
    if (has(tag))
      for (Real value : get<Position>(tag))
        if (!qmcplusplus::isfinite(value) || (std::string_view(tag) == "dr" && value <= 0))
          throw UniformCommunicateError(context + tag + " must be finite; spacing must be positive");

  setIfInInput(folding_, "folding");
  if (folding_ && !hasCustomCell())
    throw UniformCommunicateError(context + "folding requires an explicit cell");

  if (hasCustomCell())
  {
    const auto values = get<std::vector<Real>>("cell");
    if (values.size() != DIM * DIM)
      throw UniformCommunicateError(context + "cell must contain a 3 by 3 matrix");

    Tensor<Real, DIM> axes;
    for (int i = 0; i < DIM; ++i)
      for (int j = 0; j < DIM; ++j)
      {
        const Real value = values[i * DIM + j];
        if (!qmcplusplus::isfinite(value))
          throw UniformCommunicateError(context + "cell vectors must be finite");
        axes(i, j) = value;
      }

    const Real volume = det(axes);
    if (!qmcplusplus::isfinite(volume) || volume == 0)
      throw UniformCommunicateError(context + "cell must have finite nonzero volume");
    if (!has("corner") && !has("center"))
      throw UniformCommunicateError(context + "an explicit cell requires corner or center");
    cell_.set(axes);
  }
}

RectilinearGridInput::DerivedParameters RectilinearGridInput::calculateDerivedParameters(const Lattice& lattice) const
{
  const Position corner = has("center") ? get<Position>("center") - lattice.Center : get_corner();

  TinyVector<int, DIM> grid = grid_;
  if (has("dr"))
  {
    const auto dr = get<Position>("dr");
    for (int d = 0; d < DIM; ++d)
      grid[d] = estimatorinput::uniformBinCount(std::sqrt(dot(lattice.Rv[d], lattice.Rv[d])), dr[d]);
  }

  std::size_t npoints = 1;
  for (int d = 0; d < DIM; ++d)
  {
    if (static_cast<std::size_t>(grid[d]) > static_cast<std::size_t>(std::numeric_limits<int>::max()) / npoints)
      throw UniformCommunicateError("Rectilinear grid: voxel count exceeds supported output dimensions");
    npoints *= grid[d];
  }

  // Flatten (i,j,k) with the last index varying fastest.
  TinyVector<int, DIM> gdims;
  gdims[0] = npoints / grid[0];
  for (int d = 1; d < DIM; ++d)
    gdims[d] = gdims[d - 1] / grid[d];

  return {corner, grid, gdims, npoints};
}

} // namespace qmcplusplus
