//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
//
// Copyright (c) 2025 QMCPACK developers.
//
// File developed by: Raymond Clay, rclay@sandia.gov, Sandia National Laboratories
//
// File created by: Raymond Clay, rclay@sandia.gov, Sandia National Laboratories
//////////////////////////////////////////////////////////////////////////////////////
#include "MagnetizationDensityInput.h"
#include "hdf/hdf_archive.h"

#include <cmath>

#include "OhmmsData/AttributeSet.h"
#include "Message/UniformCommunicateError.h"
#include "EstimatorInput.h"
namespace qmcplusplus
{
void MagnetizationDensityInput::MagnetizationDensityInputSection::writeCustomValue(hdf_archive& file,
                                                                                   const std::string& key,
                                                                                   const std::any& value) const
{
  if (const auto* mode = std::any_cast<Integrator>(&value))
    file.write(enumValueName(*mode, lookup_input_enum_value), key);
  else
    InputSection::writeCustomValue(file, key, value);
}

template bool InputSection::setIfInInput<qmcplusplus::MagnetizationDensityInput::Integrator>(
    qmcplusplus::MagnetizationDensityInput::Integrator& var,
    const std::string& tag);

MagnetizationDensityInput::MagnetizationDensityInput(xmlNodePtr cur)
{
  input_section_.readXML(cur);
  auto setIfInInput = LAMBDA_setIfInInput;
  setIfInInput(nsamples_, "samples");
  setIfInInput(name_, "name");
  setIfInInput(integrator_, "integrator");
  setIfInInput(write_report_, "report");
  setIfInInput(save_memory_, "save_memory");
  geometry_.emplace(input_section_, name_);
  input_section_.recordEffective("folding", geometry_->hasFolding());
  have_center_ = setIfInInput(center_, "center");
  have_corner_ = setIfInInput(corner_, "corner");
  have_grid_   = setIfInInput(grid_real_, "grid");
  have_dr_     = setIfInInput(dr_, "dr");
}

MagnetizationDensityInput::DerivedParameters MagnetizationDensityInput::calculateDerivedParameters(
    const Lattice& lattice) const
{
  const auto& geometry = get_geometry();
  return geometry.calculateDerivedParameters(geometry.hasCustomCell() ? geometry.get_cell() : lattice);
}

std::any MagnetizationDensityInput::MagnetizationDensityInputSection::assignAnyEnum(const std::string& name) const
{
  return lookupAnyEnum(name, get<std::string>(name), lookup_input_enum_value);
}

void MagnetizationDensityInput::MagnetizationDensityInputSection::checkParticularValidity()
{
  const std::string context = "MagnetizationDensity input: ";
  SpinDensityInput::validateParameters(*this, context);
  const int samples           = has("samples") ? get<int>("samples") : 9;
  const Integrator integrator = has("integrator") ? get<Integrator>("integrator") : Integrator::SIMPSONS;
  if (samples < 1)
    throw UniformCommunicateError(context + "samples must be positive");
  if (integrator == Integrator::SIMPSONS && (samples < 3 || samples % 2 == 0))
    throw UniformCommunicateError(context + "Simpson quadrature requires an odd number of points, at least three");
  if (has("save_memory") && get<bool>("save_memory"))
    throw UniformCommunicateError(context + "save_memory is not implemented for magnetization");
}
} // namespace qmcplusplus
