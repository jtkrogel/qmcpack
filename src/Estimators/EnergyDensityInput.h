//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
//
// Copyright (c) 2025 QMCPACK developers.
//
// File developed by: Peter Doak, doakpw@ornl.gov, Oak Ridge National Laboratory
//
// Some code refactored from: QMCHamiltonian/EnergyDensityEstimator.h (removed)
//////////////////////////////////////////////////////////////////////////////////////

#ifndef QMCPLUSPLUS_ENERGY_DENSITY_INPUT_H
#define QMCPLUSPLUS_ENERGY_DENSITY_INPUT_H

#include "RectilinearGridInput.h"

namespace qmcplusplus
{
class NEEnergyDensityEstimator;

/// Dynamic and fixed particles for one Cartesian energy histogram.
class EnergyDensityInput
{
public:
  using Consumer = NEEnergyDensityEstimator;
  using Real     = QMCTraits::FullPrecRealType;
  static constexpr std::string_view type_tag{"EnergyDensity"};

  class EnergyDensityInputSection : public RectilinearGridInput
  {
  public:
    EnergyDensityInputSection() : RectilinearGridInput(type_tag)
    {
      attributes = {"name", "dynamic", "static"};
      strings    = {"name", "dynamic", "static"};
    }
  };

  EnergyDensityInput(xmlNodePtr node);
  void writeHDF(hdf_archive& file, bool include_name = true) const { input_section_.writeHDF(file, include_name); }
  const std::string& get_name() const { return name_; }
  const std::string& get_dynamic() const { return dynamic_; }
  const std::string& get_static() const { return static_; }
  const RectilinearGridInput& get_geometry() const { return input_section_; }

private:
  std::string name_{type_tag};
  std::string dynamic_{"e"};
  std::string static_;
  EnergyDensityInputSection input_section_;
};

} // namespace qmcplusplus
#endif
