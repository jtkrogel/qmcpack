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


#ifndef QMCPLUSPLUS_MAGNETIZATION_DENSITY_INPUT_H
#define QMCPLUSPLUS_MAGNETIZATION_DENSITY_INPUT_H

#include "RectilinearGridInput.h"

namespace qmcplusplus
{
class MagnetizationDensity;

class MagnetizationDensityInput
{
public:
  void writeHDF(hdf_archive& file, bool include_name = true) const { input_section_.writeHDF(file, include_name); }

  static constexpr std::string_view type_tag{"MagnetizationDensity"};

  enum class Integrator
  {
    SIMPSONS,
    MONTECARLO
  };

  // Weird clang format issues with the following.  Disable clang-format for now.
  // clang-format off
  inline static const std::unordered_map<std::string, std::any>
      lookup_input_enum_value{{"integrator-simpsons", Integrator::SIMPSONS},
                              {"integrator-montecarlo", Integrator::MONTECARLO}};
  // clang-format on
  using Real               = QMCTraits::FullPrecRealType;
  using PosType            = TinyVector<Real, OHMMS_DIM>;
  using Consumer           = MagnetizationDensity;
  using DerivedParameters  = RectilinearGridInput::DerivedParameters;
  static constexpr int DIM = QMCTraits::DIM;

  MagnetizationDensityInput(xmlNodePtr node);
  const std::string& get_name() const { return name_; }
  const RectilinearGridInput& get_geometry() const { return input_section_; }
  PosType get_corner() const { return input_section_.get_corner(); }
  PosType get_center() const { return get_center_defined() ? input_section_.get<PosType>("center") : PosType(0); }
  PosType get_grid() const { return input_section_.has("grid") ? input_section_.get<PosType>("grid") : PosType(10); }
  PosType get_dr() const { return input_section_.has("dr") ? input_section_.get<PosType>("dr") : PosType(0.1); }
  bool get_corner_defined() const { return input_section_.has("corner"); }
  bool get_center_defined() const { return input_section_.has("center"); }
  int get_nsamples() const { return nsamples_; }
  Integrator get_integrator() const { return integrator_; }
  bool get_write_report() const { return write_report_; }
  bool get_save_memory() const { return save_memory_; }

  DerivedParameters calculateDerivedParameters(const Lattice& lattice) const;

  class MagnetizationDensityInputSection : public RectilinearGridInput
  {
  public:
    MagnetizationDensityInputSection() : RectilinearGridInput(type_tag)
    {
      attributes = {"name", "report", "save_memory"};
      strings    = {"name"};
      enums      = {"integrator"};
      integers   = {"samples"};
      parameters.insert({"integrator", "samples"});
      bools.insert({"report", "save_memory"});
    }
    std::any assignAnyEnum(const std::string& name) const override;
    void writeCustomValue(hdf_archive& file, const std::string& key, const std::any& value) const override;
    void checkParticularValidity() override;
  };

private:
  MagnetizationDensityInputSection input_section_;
  std::string name_{type_tag};
  Integrator integrator_ = Integrator::SIMPSONS;
  int nsamples_          = 9;
  bool write_report_     = false;
  bool save_memory_      = false;
};

extern template bool InputSection::setIfInInput<qmcplusplus::MagnetizationDensityInput::Integrator>(
    qmcplusplus::MagnetizationDensityInput::Integrator& var,
    const std::string& tag);

} // namespace qmcplusplus
#endif /* QMCPLUSPLUS_MAGNETIZATION_DENSITY_INPUT_H */
