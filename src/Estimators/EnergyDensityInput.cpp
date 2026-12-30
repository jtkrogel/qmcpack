//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
//
// Copyright (c) 2025 QMCPACK developers.
//
// File developed by: Peter Doak, doakpw@ornl.gov, Oak Ridge National Laboratory
//
// Some code refactored from: QMCHamiltonian/EnergyDensityEstimator.cpp (removed)
//////////////////////////////////////////////////////////////////////////////////////

#include "EnergyDensityInput.h"
#include "EstimatorInput.h"
#include <set>

namespace qmcplusplus
{
void EnergyDensityInput::EnergyDensityInputSection::checkParticularValidity()
{
  SpinDensityInput::validateParameters(*this, "EnergyDensity input: ");
}

EnergyDensityInput::EnergyDensityInput(xmlNodePtr node)
{
  input_section_.readXML(node);
  input_section_.setIfInInput(name_, "name");
  input_section_.setIfInInput(dynamic_, "dynamic");
  input_section_.setIfInInput(static_, "static");
  if (dynamic_.empty() || dynamic_ == static_)
    throw UniformCommunicateError("EnergyDensity: dynamic and fixed particle sets must be distinct");
  geometry_.emplace(input_section_, name_);
  input_section_.recordEffective("dynamic", dynamic_);
  input_section_.recordEffective("folding", geometry_->hasFolding());
  if (input_section_.has("grid"))
    input_section_.recordEffective("grid", geometry_->get_grid());
}
} // namespace qmcplusplus
