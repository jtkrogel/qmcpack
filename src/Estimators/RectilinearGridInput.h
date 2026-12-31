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
#ifndef QMCPLUSPLUS_RECTILINEAR_GRID_INPUT_H
#define QMCPLUSPLUS_RECTILINEAR_GRID_INPUT_H

#include "InputSection.h"
#include <string_view>

namespace qmcplusplus
{
/// Common grid parameters in a density estimator's XML and HDF input section.
class RectilinearGridInput : public InputSection
{
public:
  static constexpr int DIM = QMCTraits::DIM;

  struct DerivedParameters
  {
    Position corner;
    TinyVector<int, DIM> grid;
    TinyVector<int, DIM> gdims;
    std::size_t npoints;
  };

  bool hasCustomCell() const { return has("cell"); }
  bool hasFolding() const { return folding_; }
  const Lattice& get_cell() const { return cell_; }
  TinyVector<int, DIM> get_grid() const { return grid_; }
  Position get_corner() const { return has("corner") ? get<Position>("corner") : Position(0); }

  /// Resolve the origin, voxel counts and strides for the measurement cell.
  DerivedParameters calculateDerivedParameters(const Lattice& lattice) const;

protected:
  explicit RectilinearGridInput(std::string_view type);
  void checkParticularValidity() override;

private:
  Lattice cell_;
  TinyVector<int, DIM> grid_ = 0;
  bool folding_              = false;
};

} // namespace qmcplusplus
#endif
