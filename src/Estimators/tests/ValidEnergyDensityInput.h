//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
//
// Copyright (c) 2024 QMCPACK developers.
//
// File developed by: Peter Doak, doakpw@ornl.gov, Oak Ridge National Lab
//
// File created by: Peter Doak, doakpw@ornl.gov, Oak Ridge National Lab
//////////////////////////////////////////////////////////////////////////////////////

#ifndef QMCPLUSPLUS_VALID_ENERGYDENSITY_INPUT_H
#define QMCPLUSPLUS_VALID_ENERGYDENSITY_INPUT_H

#include <array>
#include <string_view>

namespace qmcplusplus
{
namespace testing
{

class EnergyDensityInputs
{
public:
  enum class valid
  {
    CELL = 0,
    ION
  };

  static std::string_view getXml(valid val) { return xml[static_cast<std::size_t>(val)]; }
  auto begin() { return xml.begin(); }
  auto end() {return xml.end(); }

private:
  static constexpr std::array<std::string_view, 2> xml{
      R"XML(
<estimator type="EnergyDensity" name="EDcell" dynamic="e" static="ion">
  <parameter name="grid">40 20 20</parameter>
</estimator>
      )XML",
      R"XML(
<estimator type="EnergyDensity" name="EDatom" dynamic="e" static="ion">
  <parameter name="cell">4 0 0 0 4 0 0 0 4</parameter>
  <parameter name="center">0 0 0</parameter>
  <parameter name="dr">0.5 0.5 0.5</parameter>
</estimator>
)XML"};
};

class InvalidEnergyDensityInput
{
public:
  enum class invalid
  {
    BADNAME = 0,
  };

  static std::string_view getXml(invalid val) { return xml[static_cast<std::size_t>(val)]; }
  auto begin() { return xml.begin(); }
  auto end() {return xml.end(); }

private:
  static constexpr std::array<std::string_view, 1> xml{
      R"XML(
<estimator type="EnergyDensity" name="EDcell" dynamic="e" static="ion0">
</estimator>
      )XML"};
};

} // namespace testing
} // namespace qmcplusplus

#endif
