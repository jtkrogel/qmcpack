//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
//
// Copyright (c) 2024 QMCPACK developers.
//
// File developed by: Peter W. Doak, doakpw@ornl.gov, Oak Ridge National Laboratory
//
// Some code refactored from: SkEstimator, SkAllEstimator
//////////////////////////////////////////////////////////////////////////////////////

#include "StructureFactorInput.h"
#include "hdf/hdf_archive.h"
#include "CPU/math.hpp"
#include <set>
#include <array>

namespace qmcplusplus
{
void StructureFactorInput::StructureFactorInputSection::writeCustomValue(hdf_archive& file,
                                                                         const std::string& key,
                                                                         const std::any& value) const
{
  if (const auto* vectors = std::any_cast<std::vector<IntegerVector>>(&value))
  {
    Matrix<int> points(vectors->size(), OHMMS_DIM);
    for (std::size_t i = 0; i < vectors->size(); ++i)
      for (int d = 0; d < OHMMS_DIM; ++d)
        points(i, d) = (*vectors)[i][d];
    file.write(points, key);
  }
  else
    InputSection::writeCustomValue(file, key, value);
}


StructureFactorInput::StructureFactorInput(xmlNodePtr cur)
{
  // This results in checkParticularValidity being called on StructureFactorInput
  input_section_.readXML(cur);

  auto setIfInInput = [&](auto& var, const std::string& tag) -> bool { return input_section_.setIfInInput(var, tag); };
  setIfInInput(name_, "name");
  setIfInInput(write_hdf5_, "hdf5");
  setIfInInput(write_rho_, "writerho");
  setIfInInput(write_ion_ion_, "writeionion");
  setIfInInput(source_, "source");
  setIfInInput(target_, "target");
  setIfInInput(include_k0_, "include_k0");
  have_kmax_    = setIfInInput(kmax_, "kmax");
  have_kpoints_ = setIfInInput(kpoints_, "kpoints");
}

void StructureFactorInput::StructureFactorInputSection::setFromStreamCustom(const std::string&,
                                                                            const std::string& name,
                                                                            std::istringstream& stream)
{
  if (has(name))
    throw UniformCommunicateError("StructureFactor input: duplicate kpoints parameter");

  std::vector<IntegerVector> points;
  std::set<std::array<int, 3>> seen;
  stream >> std::ws;
  while (!stream.eof())
  {
    IntegerVector point;
    if (!(stream >> point[0] >> point[1] >> point[2]))
      throw UniformCommunicateError("StructureFactor input: kpoints must contain complete integer triples");
    if (!seen.insert({point[0], point[1], point[2]}).second)
      throw UniformCommunicateError("StructureFactor input: duplicate reciprocal vector");
    points.push_back(point);
    stream >> std::ws;
  }

  if (points.empty())
    throw UniformCommunicateError("StructureFactor input: kpoints cannot be empty");
  values_[name] = std::move(points);
}

void StructureFactorInput::StructureFactorInputSection::checkParticularValidity()
{
  const std::string error_tag{"StructureFactor input: "};
  if (has("hdf5") && !get<bool>("hdf5"))
    throw UniformCommunicateError(error_tag + "the batched estimator requires HDF5 output");
  if (has("writeionion") && get<bool>("writeionion") && (!has("source") || get<std::string>("source").empty()))
    throw UniformCommunicateError(error_tag + "writeionion requires a static source particle set");

  if (has("kmax") && has("kpoints"))
    throw UniformCommunicateError(error_tag + "kmax and kpoints are mutually exclusive");
  if (has("include_k0") && !has("kmax"))
    throw UniformCommunicateError(error_tag + "include_k0 requires kmax; explicit kpoints specify zero directly");
  if (has("kmax"))
  {
    const Real cutoff = get<Real>("kmax");
    if (!qmcplusplus::isfinite(cutoff) || cutoff <= 0 || !qmcplusplus::isfinite(cutoff * cutoff))
      throw UniformCommunicateError(error_tag + "kmax must be finite, positive and representable");
  }

  for (const auto& tag : {"name", "target"})
    if (has(tag) && get<std::string>(tag).empty())
      throw UniformCommunicateError(error_tag + tag + " cannot be empty");
}

} // namespace qmcplusplus
