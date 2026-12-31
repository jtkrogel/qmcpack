//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
//
// Copyright (c) 2022 QMCPACK developers.
//
// File developed by: Peter Doak, doakpw@ornl.gov, Oak Ridge National Laboratory
//
// Some code refactored from: SpinDensity.h
//////////////////////////////////////////////////////////////////////////////////////
#ifndef QMCPLUSPLUS_SPINDENSITYINPUT_H
#define QMCPLUSPLUS_SPINDENSITYINPUT_H

#include "RectilinearGridInput.h"

namespace qmcplusplus
{

class SpinDensityNew;

/// Species density on a rectilinear grid.
class SpinDensityInput
{
public:
  static constexpr std::string_view type_tag{"SpinDensity"};
  using Real               = QMCTraits::FullPrecRealType;
  using PosType            = TinyVector<Real, QMCTraits::DIM>;
  using Consumer           = SpinDensityNew;
  using DerivedParameters  = RectilinearGridInput::DerivedParameters;
  static constexpr int DIM = QMCTraits::DIM;

  class SpinDensityInputSection : public RectilinearGridInput
  {
  public:
    SpinDensityInputSection() : RectilinearGridInput(type_tag)
    {
      section_name_alternates = {"measurement_grid"};
      attributes              = {"name", "report", "save_memory"};
      strings                 = {"name"};
      bools.insert({"report", "save_memory"});
    }
  };

  SpinDensityInput(xmlNodePtr node);
  void writeHDF(hdf_archive& file, bool include_name = true) const { input_section_.writeHDF(file, include_name); }
  const std::string& get_name() const { return name_; }
  bool get_write_report() const { return write_report_; }
  bool get_save_memory() const { return save_memory_; }
  const RectilinearGridInput& get_geometry() const { return input_section_; }

  Lattice get_cell() const { return input_section_.get_cell(); }
  bool hasCustomCell() const { return input_section_.hasCustomCell(); }
  bool hasFolding() const { return input_section_.hasFolding(); }
  PosType get_corner() const { return input_section_.get_corner(); }
  TinyVector<int, DIM> get_grid() const { return input_section_.get_grid(); }
  DerivedParameters calculateDerivedParameters(const Lattice& lattice) const
  {
    return input_section_.calculateDerivedParameters(lattice);
  }

private:
  SpinDensityInputSection input_section_;
  std::string name_{type_tag};
  bool write_report_ = false;
  bool save_memory_  = false;
};

} // namespace qmcplusplus
#endif /* SPINDENSITYINPUT_H */
