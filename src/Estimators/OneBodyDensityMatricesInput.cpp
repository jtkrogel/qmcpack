//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
//
// Copyright (c) 2023 QMCPACK developers.
//
// File developed by: Peter Doak, doakpw@ornl.gov, Oak Ridge National Laboratory
//
// Some code refactored from: DensityMatrices1b.cpp
//////////////////////////////////////////////////////////////////////////////////////

#include "string_utils.h"
#include "CPU/math.hpp"
#include "EstimatorInput.h"
#include "OneBodyDensityMatricesInput.h"

namespace qmcplusplus
{

template bool InputSection::setIfInInput<qmcplusplus::OneBodyDensityMatricesInput::Integrator>(
    qmcplusplus::OneBodyDensityMatricesInput::Integrator& var,
    const std::string& tag);


std::any makeDensityMatrixBasisInput(xmlNodePtr node, std::string& value_label)
{
  if (!xmlHasProp(node, BAD_CAST "species") && !xmlHasProp(node, BAD_CAST "sposets"))
  {
    std::istringstream stream(XMLNodeString{node});
    std::vector<std::string> names;
    for (std::string name; stream >> name;)
      names.push_back(name);
    value_label = "basis";
    return names;
  }
  class BasisSection : public InputSection
  {
  public:
    BasisSection()
    {
      section_name = "basis";
      attributes = {"species", "sposets"};
      strings = {"species"};
      multi_strings = {"sposets"};
      required = {"species", "sposets"};
    }
  } section;
  section.readXML(node);
  const auto species = section.get<std::string>("species");
  const auto names = section.get<std::vector<std::string>>("sposets");
  if (species.empty() || names.empty())
    throw UniformCommunicateError("OneBodyDensityMatrices: basis requires species and at least one sposet");
  value_label = "species_basis";
  return std::make_pair(species, names);
}

OneBodyDensityMatricesInput::OneBodyDensityMatricesInput(xmlNodePtr cur)
{
  // This results in checkParticularValidity being called on OneBodyDensityMatrixInputSection
  input_section_.readXML(cur);
  auto setIfInInput = LAMBDA_setIfInInput;
  setIfInInput(name_, "name");
  explicit_spin_summed_ = setIfInInput(spin_summed_, "spin_summed");
  setIfInInput(use_drift_, "use_drift");
  setIfInInput(normalized_, "normalized");
  setIfInInput(volume_normalized_, "volume_normed");
  setIfInInput(rstats_, "rstats");
  setIfInInput(write_acceptance_ratio_, "acceptance_ratio");
  setIfInInput(integrator_, "integrator");
  setIfInInput(evaluator_, "evaluator");
  // The matrix evaluator implements both legacy input spellings.
  evaluator_ = Evaluator::MATRIX;
  input_section_.recordEffective("evaluator", evaluator_);
  setIfInInput(scale_, "scale");
  center_defined_ = setIfInInput(center_, "center");
  corner_defined_ = setIfInInput(corner_, "corner");
  setIfInInput(timestep_, "timestep");
  setIfInInput(density_fraction_, "density_fraction");
  setIfInInput(points_, "points");
  setIfInInput(samples_, "samples");
  setIfInInput(warmup_samples_, "warmup");
  setIfInInput(normalization_points_, "normalization_points");
  setIfInInput(basis_sets_, "basis");
  if (input_section_.has("species_basis"))
    for (const auto& boxed : input_section_.get<std::vector<std::any>>("species_basis"))
    {
      const auto entry = std::any_cast<std::pair<std::string, std::vector<std::string>>>(boxed);
      if (!species_basis_sets_.insert(entry).second)
        throw UniformCommunicateError("OneBodyDensityMatrices: duplicate species basis " + entry.first);
    }
}

void OneBodyDensityMatricesInput::OneBodyDensityMatricesInputSection::checkParticularValidity()
{
  using namespace estimatorinput;
  const std::string error_tag{"OneBodyDensityMatrices input: "};
  checkCenterCorner(*this, error_tag);
  if (has("scale"))
  {
    const Real scale = get<Real>("scale");
    if (!qmcplusplus::isfinite(scale) || scale <= 0 || scale > 1)
      throw UniformCommunicateError(error_tag + "scale must be finite and in (0,1]");
  }
  if (has("density_fraction"))
  {
    const Real fraction = get<Real>("density_fraction");
    if (!qmcplusplus::isfinite(fraction) || fraction < 0 || fraction > 1)
      throw UniformCommunicateError(error_tag + "density_fraction must be finite and in [0,1]");
  }
  for (const auto& name : {"points", "samples", "normalization_points"})
    if (has(name) && get<int>(name) <= 0)
      throw UniformCommunicateError(error_tag + name + " must be positive");
  if (has("warmup") && get<int>("warmup") < 0)
    throw UniformCommunicateError(error_tag + "warmup must be nonnegative");
  if (has("timestep"))
  {
    const Real timestep = get<Real>("timestep");
    if (!qmcplusplus::isfinite(timestep) || timestep <= 0)
      throw UniformCommunicateError(error_tag + "timestep must be finite and positive");
  }
  if (has("evaluator"))
    get<Evaluator>("evaluator");
  const Integrator integrator = has("integrator") ? get<Integrator>("integrator") : Integrator::UNIFORM_GRID;
  if (has("basis") == has("species_basis"))
    throw UniformCommunicateError(error_tag + "supply a shared basis or species basis children");
  if (has("spin_summed") && get<bool>("spin_summed") && !has("basis"))
    throw UniformCommunicateError(error_tag + "spin_summed=yes requires an explicitly shared basis parameter");
  if (has("basis") && get<std::vector<std::string>>("basis").empty())
    throw UniformCommunicateError(error_tag + "basis must have at least one sposet");
  // An example of how to do specific validation of input.
  if (integrator != Integrator::DENSITY)
  {
    if (has("acceptance_ratio") && get<bool>("acceptance_ratio") == true)
      throw UniformCommunicateError(error_tag + "acceptance_ratio can only be true for density integrator");
  }
  if (integrator == Integrator::UNIFORM_GRID)
  {
    if (has("samples"))
      throw UniformCommunicateError(error_tag +
                                    "samples are set from points for uniform_grid integrator and are invalid input");
  }
}

std::any OneBodyDensityMatricesInput::OneBodyDensityMatricesInputSection::assignAnyEnum(const std::string& name) const
{
  return lookupAnyEnum(name, get<std::string>(name), lookup_input_enum_value);
}

} // namespace qmcplusplus
