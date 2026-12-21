//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
//
// Copyright (c) 2025 QMCPACK developers.
//
// File developed by: Peter Doak, doakpw@ornl.gov, Oak Ridge National Laboratory
//
// Some code refactored from: QMCHamiltonian/EnergyDensityEstimator.h
//////////////////////////////////////////////////////////////////////////////////////

#ifndef QMCPLUSPLUS_ENERGY_DENSITY_INPUT_H
#define QMCPLUSPLUS_ENERGY_DENSITY_INPUT_H

#include "InputSection.h"
#include "SpinResolvedInput.h"
#include "ReferencePointsInput.h"
#include "SpaceGridInput.h"
#include "SpinDensityInput.h"

namespace qmcplusplus
{
class NEEnergyDensityEstimator;
std::any makeMeasurementGridInput(xmlNodePtr node, std::string& value_label);
template<typename REAL>
class NESpaceGrid;

/** EnergyDensity has two other XML input reading objects that it delegates to.
 *  I don't think these need to be handled with a variant vector because there
 *  is no expectation it be expanded and they in general occur together and not as options.
 */
// using EnergyDensityDelegate =
//     std::variant<std::monostate, ReferencePointsInput, SpaceGridInput >;
// using EnergyDensityDelegates = std::vector<EnergyDensityDelegate>;

/** Native representation for DensityMatrices1B Estimator's inputs
 */
class EnergyDensityInput : public SpinResolvedInput
{
public:
  void writeHDF(hdf_archive& file) const
  {
    if (input_section_.has("grid") && !measurement_grids_.empty())
      input_section_.recordEffective("grid", measurement_grids_.front().get_grid());
    if (!usesDirectGrids()) input_section_.recordEffective("reference_points", ref_points_input_);
    input_section_.recordEffective("spin_resolved", get_spin_resolved());
    input_section_.writeHDF(file);
  }

  using Consumer = NEEnergyDensityEstimator;

  static constexpr std::string_view type_tag{"EnergyDensity"};
  class EnergyDensityInputSection : public InputSection
  {
  public:
    EnergyDensityInputSection()
    {
      section_name = type_tag;
      attributes   = {"spin_resolved", "name", "dynamic", "static", "ion_points"};
      parameters   = {"spin_resolved", "reference_points", "spacegrid", "measurement_grid", "grid", "dr", "cell", "corner", "center", "folding"};
      strings      = {"name", "dynamic", "static"};
      bools        = {"spin_resolved", "ion_points", "folding"};
      positions    = {"grid", "dr", "corner", "center"};
      multi_reals  = {"cell"};
      delegates    = {"reference_points", "spacegrid", "measurement_grid"};
      multiple     = {"spacegrid", "measurement_grid"};
      registerDelegate("reference_points", makeReferencePointsInput);
      registerDelegate("spacegrid", makeSpaceGridInput);
      registerDelegate("measurement_grid", makeMeasurementGridInput);
    }
    void checkParticularValidity() override;
    /** Here the delegate input object is registered */
    EnergyDensityInputSection(const EnergyDensityInputSection&) = default;
  };

  using Real = QMCTraits::FullPrecRealType;

  EnergyDensityInput(const EnergyDensityInput&) = default;
  EnergyDensityInput(xmlNodePtr cur);

  const std::string& get_name() const { return name_; }
  const std::string& get_dynamic() const { return dynamic_; }
  const std::string& get_static() const { return static_; }
  ReferencePointsInput get_ref_points_input() const { return ref_points_input_; }
  std::vector<SpaceGridInput> get_space_grid_inputs() const;
  const bool& get_ion_points() const { return ion_points_; }
  const std::vector<SpinDensityInput>& get_measurement_grids() const { return measurement_grids_; }
  bool usesDirectGrids() const { return !measurement_grids_.empty(); }

private:
  std::string name_{type_tag};
  std::string dynamic_{"e"};
  std::string static_{}; // There can't be a default for this since
                         // some systems, heg namely don't
                         // have static psets
  bool ion_points_{false};
  EnergyDensityInputSection input_section_;
  ReferencePointsInput ref_points_input_;
  std::vector<SpinDensityInput> measurement_grids_;
};

} // namespace qmcplusplus

#endif
