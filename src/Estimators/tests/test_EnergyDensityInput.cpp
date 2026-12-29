//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
//
// Copyright (c) 2025 QMCPACK developers.
//
// File developed by: Peter Doak, doakpw@ornl.gov, Oak Ridge National Lab
//
// File created by: Peter Doak, doakpw@ornl.gov, Oak Ridge National Lab
//////////////////////////////////////////////////////////////////////////////////////
#include <catch2/catch_test_macros.hpp>
#include "Utilities/for_testing/Catch2Approx.h"

#include "EnergyDensityInput.h"
#include "EstimatorTesting.h"
#include "ValidEnergyDensityInput.h"
#include <iostream>
#include "OhmmsData/Libxml2Doc.h"

namespace qmcplusplus
{
using Input = testing::EnergyDensityInputs;

TEST_CASE("EnergyDensityInput::parseXML::valid", "[estimators]")
{
  Input input;
  int test_num = 0;
  for (auto input_xml : input)
  {
    app_log() << "input number: " << test_num++ << '\n';
    Libxml2Document doc;
    REQUIRE(doc.parseFromString(input_xml));
    xmlNodePtr node = doc.getRoot();
    EnergyDensityInput edi(node);
  }
}

TEST_CASE("EnergyDensityInput::parseXML::invalid", "[estimators]")
{
  using InvalidInput = qmcplusplus::testing::InvalidEnergyDensityInput;
  InvalidInput input;
  for (auto input_xml : input)
  {
    Libxml2Document doc;
    REQUIRE(doc.parseFromString(input_xml));
    xmlNodePtr node                     = doc.getRoot();
    auto constructBadEnergyDensityInput = [](xmlNodePtr cur) { EnergyDensityInput edi(cur); };
    CHECK_THROWS_AS(constructBadEnergyDensityInput(node), UniformCommunicateError);
  }
}

TEST_CASE("EnergyDensityInput::copy_construction", "[estimators]")
{
  Libxml2Document doc;
  REQUIRE(doc.parseFromString(Input::getXml(Input::valid::CELL)));
  xmlNodePtr node = doc.getRoot();
  EnergyDensityInput edi(node);

  static_assert(std::is_copy_constructible_v<EnergyDensityInput>);

  EnergyDensityInput edi2(edi);
}


TEST_CASE("EnergyDensity direct input is distinct from legacy geometry", "[estimators][energy_direct]")
{
  Libxml2Document doc;
  REQUIRE(doc.parseFromString("<estimator type='EnergyDensity'><parameter name='grid'>2 3 4</parameter></estimator>"));
  EnergyDensityInput top(doc.getRoot());
  CHECK(top.get_geometry().get_grid() == TinyVector<int, 3>{2, 3, 4});
  for (const auto children : {
      "<measurement_grid><parameter name='grid'>2 2 2</parameter></measurement_grid>",
      "<spacegrid coord='cartesian'/>",
      "<parameter name='grid'>2 2 2</parameter><measurement_grid name='a'><parameter name='grid'>2 2 2</parameter></measurement_grid>",
      "<parameter name='dr'>0 1 1</parameter>"})
  {
    REQUIRE(doc.parseFromString(std::string("<estimator type='EnergyDensity'>") + children + "</estimator>"));
    CHECK_THROWS_AS(EnergyDensityInput(doc.getRoot()), UniformCommunicateError);
  }
}

} // namespace qmcplusplus
