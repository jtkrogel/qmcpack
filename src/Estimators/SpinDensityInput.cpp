//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
//
// Copyright (c) 2020 QMCPACK developers.
//
// File developed by: Peter Doak, doakpw@ornl.gov, Oak Ridge National Laboratory
//
// Some code refactored from: SpinDensity.cpp
//////////////////////////////////////////////////////////////////////////////////////
#include "SpinDensityInput.h"

#include <cmath>
#include <limits>

#include "EstimatorInput.h"
#include <CPU/math.hpp>

namespace qmcplusplus
{

SpinDensityInput::SpinDensityInput(xmlNodePtr cur)
{
  input_section_.readXML(cur);
  readSpinResolved(input_section_);
  input_section_.setIfInInput(name_, "name");
  readGeometry(input_section_);
}

SpinDensityInput::SpinDensityInput(const InputSection& geometry, const std::string& name) : name_(name)
{
  validateParameters(geometry, "Rectilinear grid input: ");
  readGeometry(geometry);
}

void SpinDensityInput::readGeometry(const InputSection& input)
{
  auto set = [&](auto& value, const std::string& key) {
    if (!input.has(key))
      return false;
    value = input.get<std::decay_t<decltype(value)>>(key);
    input_section_.recordBorrowed(input, key, value);
    return true;
  };
  set(write_report_, "report");
  set(save_memory_, "save_memory");
  set(folding_, "folding");
  input_section_.recordEffective("name", name_);
  input_section_.recordEffective("report", write_report_);
  input_section_.recordEffective("save_memory", save_memory_);
  input_section_.recordEffective("folding", folding_);
  have_dr_ = set(dr_, "dr");
  have_corner_ = set(corner_, "corner");
  have_center_ = set(center_, "center");
  PosType counts;
  have_grid_ = set(counts, "grid");
  if (have_grid_)
    for (int d = 0; d < DIM; ++d)
      grid_[d] = static_cast<int>(counts[d]);
  if (have_grid_) input_section_.recordEffective("grid", grid_);
  have_cell_ = input.has("cell");
  if (have_cell_)
  {
    const auto values = input.get<std::vector<Real>>("cell");
    input_section_.recordBorrowed(input, "cell", values);
    Tensor<Real, DIM> axes;
    for (int i = 0; i < DIM; ++i)
      for (int j = 0; j < DIM; ++j)
        axes(i, j) = values[i * DIM + j];
    cell_.set(axes);
  }
}

void SpinDensityInput::SpinDensityInputSection::checkParticularValidity()
{
  SpinDensityInput::validateParameters(*this, "SpinDensity input: ");
}

void SpinDensityInput::validateParameters(const InputSection& input, const std::string& context)
{
  if (input.has("corner") && input.has("center"))
    throw UniformCommunicateError(context + "cannot define both center and corner");
  if (input.has("dr") == input.has("grid"))
    throw UniformCommunicateError(context + "provide exactly one of dr or grid");
  if (input.has("grid"))
    for (Real count : input.get<PosType>("grid"))
      if (!qmcplusplus::isfinite(count) || count < 1 || count > std::numeric_limits<int>::max() || count != std::trunc(count))
        throw UniformCommunicateError(context + "grid dimensions must be positive representable integers");
  for (const auto& tag : {"corner", "center", "dr"})
    if (input.has(tag))
      for (Real value : input.get<PosType>(tag))
        if (!qmcplusplus::isfinite(value) || (std::string_view(tag) == "dr" && value <= 0))
          throw UniformCommunicateError(context + tag + " must be finite; spacing must be positive");
  if (input.has("folding") && input.get<bool>("folding") && !input.has("cell"))
    throw UniformCommunicateError(context + "folding requires an explicit cell");
  if (input.has("cell"))
  {
    const auto values = input.get<std::vector<Real>>("cell");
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
    if (!qmcplusplus::isfinite(det(axes)) || det(axes) == 0)
      throw UniformCommunicateError(context + "cell must have finite nonzero volume");
    if (!input.has("corner") && !input.has("center"))
      throw UniformCommunicateError(context + "an explicit cell requires corner or center");
  }
}

SpinDensityInput::DerivedParameters SpinDensityInput::calculateDerivedParameters(const Lattice& lattice) const
{
  PosType corner = 0.0;
  if (have_center_)
    corner = center_ - lattice.Center;
  else if (have_corner_)
    corner = corner_;

  TinyVector<int, DIM> grid;
  if (have_dr_)
    for (int d = 0; d < DIM; ++d)
    {
      const Real count = std::ceil(std::sqrt(dot(lattice.Rv[d], lattice.Rv[d])) / dr_[d]);
      if (!qmcplusplus::isfinite(count) || count < 1 || count > std::numeric_limits<int>::max())
        throw UniformCommunicateError("Rectilinear grid: spacing produces unrepresentable dimensions");
      grid[d] = static_cast<int>(count);
    }
  else
    grid = grid_;

  std::size_t npoints = 1;
  for (int d = 0; d < DIM; ++d)
  {
    if (static_cast<std::size_t>(grid[d]) > static_cast<std::size_t>(std::numeric_limits<int>::max()) / npoints)
      throw UniformCommunicateError("Rectilinear grid: voxel count exceeds supported output dimensions");
    npoints *= grid[d];
  }

  TinyVector<int, DIM> gdims;
  gdims[0] = npoints / grid[0];
  for (int d = 1; d < DIM; ++d)
    gdims[d] = gdims[d - 1] / grid[d];

  return {corner, grid, gdims, npoints};
}

} // namespace qmcplusplus
