//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
//
// Copyright (c) 2021 QMCPACK developers.
//
// File developed by: Peter Doak, doakpw@ornl.gov, Oak Ridge National Lab
//
// File created by: Peter Doak, doakpw@ornl.gov, Oak Ridge National Lab
//////////////////////////////////////////////////////////////////////////////////////
#include <catch2/catch_test_macros.hpp>
#include "Utilities/for_testing/Catch2Approx.h"

#include "OneBodyDensityMatricesInput.h"
#include "ValidOneBodyDensityMatricesInput.h"
#include "InvalidOneBodyDensityMatricesInput.h"
#include "EstimatorTesting.h"
#include "ParticleSet.h"
#include "OhmmsData/Libxml2Doc.h"
#include "Message/UniformCommunicateError.h"

#include <iostream>
#include <string_view>

namespace qmcplusplus
{
TEST_CASE("OneBodyDensityMatricesInput::from_xml", "[estimators]")
{
  using Input = testing::ValidOneBodyDensityMatricesInput;
  Input valid_input;
  for (auto input_xml : valid_input)
  {
    Libxml2Document doc;
    REQUIRE(doc.parseFromString(input_xml));
    xmlNodePtr node = doc.getRoot();
    OneBodyDensityMatricesInput obdmi(node);
  }

  using invalid_input = testing::InvalidOneBodyDensityMatricesInput;
  for (auto input_xml : invalid_input::xml)
  {
    Libxml2Document doc;
    REQUIRE(doc.parseFromString(input_xml));
    xmlNodePtr node = doc.getRoot();

    CHECK_THROWS_AS(OneBodyDensityMatricesInput(node), UniformCommunicateError);
  }
}

TEST_CASE("OneBodyDensityMatricesInput::copy_construction", "[estimators]")
{
  using Input = testing::ValidOneBodyDensityMatricesInput;
  Libxml2Document doc;
  REQUIRE(doc.parseFromString(Input::getXml(Input::valid::SCALE)));
  xmlNodePtr node = doc.getRoot();
  OneBodyDensityMatricesInput obdmi(node);
  static_assert(std::is_copy_constructible_v<OneBodyDensityMatricesInput>);
}

TEST_CASE("OneBodyDensityMatricesInput::volume_normed", "[estimators]")
{
  constexpr std::string_view input_xml = R"XML(
<estimator type="OneBodyDensityMatrices" name="OneBodyDensityMatrices">
  <parameter name="basis">spo_ud</parameter>
  <parameter name="integrator">uniform</parameter>
  <parameter name="volume_normed">no</parameter>
</estimator>
)XML";

  Libxml2Document doc;
  REQUIRE(doc.parseFromString(input_xml));
  OneBodyDensityMatricesInput obdmi(doc.getRoot());
  CHECK_FALSE(obdmi.get_volume_normalized());
}


TEST_CASE("OneBodyDensityMatricesInput defaults and legacy evaluator", "[estimators][obdm_input_contract]")
{
  Libxml2Document doc;
  REQUIRE(doc.parseFromString(R"(<estimator type="OneBodyDensityMatrices" name="rdm"><parameter name="basis">spo</parameter></estimator>)"));
  OneBodyDensityMatricesInput defaults(doc.getRoot());
  CHECK(defaults.get_integrator() == OneBodyDensityMatricesInput::Integrator::UNIFORM_GRID);
  CHECK(defaults.get_evaluator() == OneBodyDensityMatricesInput::Evaluator::MATRIX);
  REQUIRE(doc.parseFromString(R"(<estimator type="OneBodyDensityMatrices" name="rdm"><parameter name="basis">spo</parameter><parameter name="integrator">density</parameter><parameter name="evaluator">loop</parameter><parameter name="warmup">7</parameter></estimator>)"));
  OneBodyDensityMatricesInput legacy(doc.getRoot());
  CHECK(legacy.get_warmup_samples() == 7);
  CHECK(legacy.get_evaluator() == OneBodyDensityMatricesInput::Evaluator::MATRIX);
}

TEST_CASE("OneBodyDensityMatricesInput rejects invalid numerical controls", "[estimators][obdm_input_contract]")
{
  for (const auto& name : {"samples", "points", "warmup", "timestep", "scale"})
    for (const auto& value : {"0", "-1"})
    {
      const std::string xml = std::string("<estimator type=\"OneBodyDensityMatrices\" name=\"rdm\"><parameter name=\"basis\">spo</parameter><parameter name=\"integrator\">density</parameter><parameter name=\"") + name + "\">" + value + "</parameter></estimator>";
      CAPTURE(name, value);
      Libxml2Document doc;
      REQUIRE(doc.parseFromString(xml));
      if (std::string(name) == "warmup" && std::string(value) == "0")
        CHECK_NOTHROW(OneBodyDensityMatricesInput(doc.getRoot()));
      else
        CHECK_THROWS_AS(OneBodyDensityMatricesInput(doc.getRoot()), UniformCommunicateError);
    }
}


TEST_CASE("1RDM species basis input rejects conflicting or incomplete definitions", "[estimators][obdm_input_contract]")
{
  Libxml2Document doc;
  for (const auto& body : {"<basis species='u' sposets='a b'/><basis species='d' sposets='c'/>",
                           "<basis>shared</basis>"})
  {
    REQUIRE(doc.parseFromString(std::string("<estimator type='OneBodyDensityMatrices' name='rdm'>") + body + "</estimator>"));
    CHECK_NOTHROW(OneBodyDensityMatricesInput(doc.getRoot()));
  }
  for (const auto& body : {"<basis species='u' sposets='a'/><basis species='u' sposets='b'/>",
                           "<basis species='u'/>", "<basis sposets='a'/>", "<basis species='u' sposets=''/>",
                           "<parameter name='basis'>shared</parameter><basis species='u' sposets='a'/>",
                           "<parameter name='normalization_points'>0</parameter><parameter name='basis'>a</parameter>"})
  {
    REQUIRE(doc.parseFromString(std::string("<estimator type='OneBodyDensityMatrices' name='rdm'>") + body + "</estimator>"));
    CHECK_THROWS_AS(OneBodyDensityMatricesInput(doc.getRoot()), UniformCommunicateError);
  }
}
} // namespace qmcplusplus
