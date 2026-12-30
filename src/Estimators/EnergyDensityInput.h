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

#include "InputSection.h"
#include "SpinDensityInput.h"
#include <optional>

namespace qmcplusplus
{
class NEEnergyDensityEstimator;

/// One Cartesian histogram using the SpinDensity geometry inputs.
class EnergyDensityInput
{
public:
  using Consumer = NEEnergyDensityEstimator;
  using Real     = QMCTraits::FullPrecRealType;
  static constexpr std::string_view type_tag{"EnergyDensity"};

  class EnergyDensityInputSection : public InputSection
  {
  public:
    EnergyDensityInputSection()
    {
      section_name = type_tag;
      attributes   = {"name", "dynamic", "static"};
      parameters   = {"grid", "dr", "cell", "corner", "center", "folding"};
      strings      = {"name", "dynamic", "static"};
      bools        = {"folding"};
      positions    = {"grid", "dr", "corner", "center"};
      multi_reals  = {"cell"};
    }

    void checkParticularValidity() override;
  };

  EnergyDensityInput(xmlNodePtr node);
  void writeHDF(hdf_archive& file, bool include_name = true) const { input_section_.writeHDF(file, include_name); }
  const std::string& get_name() const { return name_; }
  const std::string& get_dynamic() const { return dynamic_; }
  const std::string& get_static() const { return static_; }
  const SpinDensityInput& get_geometry() const { return *geometry_; }

private:
  std::string name_{type_tag};
  std::string dynamic_{"e"};
  std::string static_;
  EnergyDensityInputSection input_section_;
  std::optional<SpinDensityInput> geometry_;
};

} // namespace qmcplusplus
#endif
