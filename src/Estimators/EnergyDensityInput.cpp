//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
// Copyright (c) 2026 QMCPACK developers.
//////////////////////////////////////////////////////////////////////////////////////
#include "EnergyDensityInput.h"
#include "EstimatorInput.h"
#include <set>

namespace qmcplusplus
{
std::any makeMeasurementGridInput(xmlNodePtr node, std::string& value_label)
{
  xmlChar* raw_name = xmlGetProp(node, BAD_CAST "name");
  const std::string name = raw_name ? reinterpret_cast<const char*>(raw_name) : "";
  xmlFree(raw_name);
  if (name.empty() || name == "." || name == ".." || name.find('/') != std::string::npos)
    throw UniformCommunicateError("EnergyDensity: measurement_grid requires a nonempty ordinary HDF group name without slashes");
  value_label = "measurement_grid";
  SpinDensityInput geometry(node);
  if (geometry.has_spin_resolved())
    throw UniformCommunicateError("EnergyDensity: spin_resolved belongs on the estimator, not measurement_grid");
  return geometry;
}

void EnergyDensityInput::EnergyDensityInputSection::checkParticularValidity()
{
  bool top_level_geometry = false;
  for (const auto& key : {"grid", "dr", "cell", "corner", "center", "folding"})
    top_level_geometry = top_level_geometry || has(key);
  const bool children = has("measurement_grid");
  const bool legacy = has("spacegrid");
  if (legacy && (top_level_geometry || children))
    throw UniformCommunicateError("EnergyDensity: cannot mix direct measurement grids with legacy spacegrid input");
  if (top_level_geometry && children)
    throw UniformCommunicateError("EnergyDensity: use top-level geometry or named measurement_grid children");
  if (!legacy && !top_level_geometry && !children)
    throw UniformCommunicateError("EnergyDensity: a measurement grid is required");
  if ((top_level_geometry || children) && has("reference_points"))
    throw UniformCommunicateError("EnergyDensity: reference_points belongs only to legacy spacegrid input");
  if (top_level_geometry)
    SpinDensityInput::validateParameters(*this, "EnergyDensity grid input: ");
}

EnergyDensityInput::EnergyDensityInput(xmlNodePtr node)
{
  input_section_.readXML(node);
  readSpinResolved(input_section_);
  auto setIfInInput = LAMBDA_setIfInInput;
  setIfInInput(name_, "name");
  setIfInInput(dynamic_, "dynamic");
  setIfInInput(static_, "static");
  setIfInInput(ion_points_, "ion_points");
  setIfInInput(ref_points_input_, "reference_points");
  if (name_.empty() || dynamic_.empty())
    throw UniformCommunicateError("EnergyDensity: estimator and dynamic particle-set names must be nonempty");
  if (ion_points_ && static_.empty())
    throw UniformCommunicateError("EnergyDensity: ion_points requires a static particle set");
  if (!static_.empty() && static_ == dynamic_)
    throw UniformCommunicateError("EnergyDensity: dynamic and static particle sets must differ");
  if (input_section_.has("measurement_grid"))
  {
    std::set<std::string> names;
    for (const auto& boxed : input_section_.get<std::vector<std::any>>("measurement_grid"))
    {
      auto grid = std::any_cast<SpinDensityInput>(boxed);
      if (!names.insert(grid.get_name()).second)
        throw UniformCommunicateError("EnergyDensity: duplicate measurement_grid name");
      measurement_grids_.push_back(std::move(grid));
    }
  }
  else if (!input_section_.has("spacegrid"))
    measurement_grids_.emplace_back(input_section_, "grid");
}

std::vector<SpaceGridInput> EnergyDensityInput::get_space_grid_inputs() const
{
  std::vector<SpaceGridInput> grids;
  if (input_section_.has("spacegrid"))
    for (const auto& boxed : input_section_.get<std::vector<std::any>>("spacegrid"))
      grids.push_back(std::any_cast<SpaceGridInput>(boxed));
  return grids;
}
} // namespace qmcplusplus
