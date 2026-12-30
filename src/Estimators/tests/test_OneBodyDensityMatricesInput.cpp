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
#include "Message/Communicate.h"
#include "io/hdf/hdf_archive.h"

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
  for (const auto& body : {"<species_basis species='u' sposets='a b'/><species_basis species='d' sposets='c'/>",
                           "<parameter name='basis'>shared</parameter>"})
  {
    REQUIRE(doc.parseFromString(std::string("<estimator type='OneBodyDensityMatrices' name='rdm'>") + body + "</estimator>"));
    CHECK_NOTHROW(OneBodyDensityMatricesInput(doc.getRoot()));
  }
  for (const auto& body : {"<species_basis species='u' sposets='a'/><species_basis species='u' sposets='b'/>",
                           "<basis>shared</basis>", "<basis species='u' sposets='a'/>",
                           "<parameter name='species_summed'>yes</parameter><species_basis species='u' sposets='a'/>",
                           "<species_basis species='u'/>", "<species_basis sposets='a'/>",
                           "<species_basis species='u' sposets=''/>",
                           "<parameter name='basis'>shared</parameter><species_basis species='u' sposets='a'/>",
                           "<parameter name='normalization_points'>0</parameter><parameter name='basis'>a</parameter>"})
  {
    REQUIRE(doc.parseFromString(std::string("<estimator type='OneBodyDensityMatrices' name='rdm'>") + body + "</estimator>"));
    CHECK_THROWS_AS(OneBodyDensityMatricesInput(doc.getRoot()), UniformCommunicateError);
  }
}

TEST_CASE("1RDM density mixture accepts endpoints and rejects invalid fractions", "[estimators][obdm_input_contract]")
{
  Libxml2Document document;
  REQUIRE(document.parseFromString("<estimator type='OneBodyDensityMatrices'><parameter name='basis'>spo</parameter></estimator>"));
  CHECK(OneBodyDensityMatricesInput(document.getRoot()).get_density_fraction()==Approx(.95));
  for(const std::string value:{"0","0.35","1","-0.01","1.01","nan","inf"})
  {
    CAPTURE(value);
    const std::string xml="<estimator type='OneBodyDensityMatrices'><parameter name='basis'>spo</parameter>"
        "<parameter name='integrator'>density</parameter><parameter name='density_fraction'>"+value+"</parameter></estimator>";
    REQUIRE(document.parseFromString(xml));
    if(value=="0" || value=="0.35" || value=="1")
    {
      OneBodyDensityMatricesInput input(document.getRoot());
      CHECK(input.get_density_fraction()==Approx(std::stod(value)));
      auto copy=input;CHECK(copy.get_density_fraction()==input.get_density_fraction());
    }
    else CHECK_THROWS_AS(OneBodyDensityMatricesInput(document.getRoot()),UniformCommunicateError);
  }
}


TEST_CASE("1RDM density fraction metadata retains effective value and supplied status", "[estimators][obdm_input_contract]")
{
  if(OHMMS::Controller->rank()!=0)return;
  for(bool supplied:{false,true})
  {
    const std::string xml="<estimator type='OneBodyDensityMatrices'><parameter name='basis'>spo</parameter>"+
        std::string(supplied ? "<parameter name='density_fraction'>.35</parameter>" : "")+"</estimator>";
    Libxml2Document document;REQUIRE(document.parseFromString(xml));
    OneBodyDensityMatricesInput input(document.getRoot());
    hdf_archive file;REQUIRE(file.create("rdm_density_fraction_metadata.h5"));
    file.push("input");input.writeHDF(file);file.pop();file.close();
    REQUIRE(file.open("rdm_density_fraction_metadata.h5"));
    double value=-1;bool recorded=false;
    REQUIRE(file.readEntry(value,"input/density_fraction"));
    REQUIRE(file.readEntry(recorded,"input/_provenance/density_fraction"));
    CHECK(value==Approx(supplied ? .35 : .95));CHECK(recorded==supplied);
  }
}

} // namespace qmcplusplus

namespace qmcplusplus
{
TEST_CASE("1RDM spin sum input preserves absence and blocks explicit spinor selections", "[estimators][spin_contract]")
{
  for (const std::string option : {"", "yes", "no"})
    for (bool parameter : {false, true})
    {
      Libxml2Document doc;
      const auto attribute = option.empty() || parameter ? "" : " species_summed='"+option+"'";
      const auto child = option.empty() || !parameter ? "" : "<parameter name='species_summed'>"+option+"</parameter>";
      REQUIRE(doc.parseFromString("<estimator type='OneBodyDensityMatrices'"+attribute+"><parameter name='basis'>a b</parameter>"+child+"</estimator>"));
      OneBodyDensityMatricesInput input(doc.getRoot());
      CHECK(input.get_species_summed()==(option=="yes"));
      CHECK(input.has_species_summed()==!option.empty());
      input.resolveSpin(false,"rdm");
      CHECK(input.separateSpeciesChannels()==(option!="yes"));
      if (option.empty())
      {
        input.resolveSpin(true,"rdm");
        CHECK(input.separateSpeciesChannels());
        CHECK(input.is_automatic_spinor());
      }
      else CHECK_THROWS_AS(input.resolveSpin(true,"rdm"),UniformCommunicateError);
    }
}
}

namespace qmcplusplus
{
TEST_CASE("1RDM normalization controls default and legacy precedence", "[estimators][obdm_normalization_input]")
{
  using Mode=OneBodyDensityMatricesInput::Normalization;
  for (const std::string old : {"", "yes", "no"})
    for (const std::string mode : {"", "source", "numerical"})
    {
      Libxml2Document doc;
      const auto legacy=old.empty() ? "" : "<parameter name='normalized'>"+old+"</parameter>";
      const auto selected=mode.empty() ? "" : "<parameter name='normalization'>"+mode+"</parameter>";
      REQUIRE(doc.parseFromString("<estimator type='OneBodyDensityMatrices'><parameter name='basis'>spo</parameter>"+legacy+selected+"</estimator>"));
      OneBodyDensityMatricesInput input(doc.getRoot());
      const bool numerical=mode=="numerical" || (mode.empty() && old=="no");
      CHECK(input.get_normalization()==(numerical ? Mode::NUMERICAL : Mode::SOURCE));
      CHECK_FALSE(input.get_check_normalization());
      OneBodyDensityMatricesInput copy(input);
      CHECK(copy.get_normalization()==input.get_normalization());
    }
  for (const std::string tolerance : {"0", "-1", "nan", "inf", "1"})
  {
    Libxml2Document doc;
    REQUIRE(doc.parseFromString("<estimator type='OneBodyDensityMatrices'><parameter name='basis'>spo</parameter>"
      "<parameter name='normalization_tolerance'>"+tolerance+"</parameter></estimator>"));
    CHECK_THROWS_AS(OneBodyDensityMatricesInput(doc.getRoot()),UniformCommunicateError);
  }
}
}
