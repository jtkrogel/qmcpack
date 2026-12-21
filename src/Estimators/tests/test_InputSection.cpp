//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
//
// Copyright (c) 2023 QMCPACK developers.
//
// File developed by: Jaron T. Krogel, krogeljt@ornl.gov, Oak Ridge National Lab
//                    Peter W.  Doak, doakpw@ornl.gov, Oak Ridge National Lab
//
// File created by: Jaron T. Krogel, krogeljt@ornl.gov, Oak Ridge National Lab
//////////////////////////////////////////////////////////////////////////////////////
#include <catch2/catch_test_macros.hpp>
#include "Utilities/for_testing/Catch2Approx.h"

#include "InputSection.h"
#include "Message/Communicate.h"
#include "OhmmsData/Libxml2Doc.h"
#include "Utilities/string_utils.h"
#include "Utilities/ModernStringUtils.hpp"
#include "EstimatorInput.h"
#include "StructureFactorInput.h"
#include "EnergyDensityInput.h"
#include "MomentumDistributionInput.h"
#include "MagnetizationDensityInput.h"
#include "OneBodyDensityMatricesInput.h"

#include <stdio.h>
#include <sstream>
#include <map>
#include <filesystem>
#include <cstdlib>

namespace qmcplusplus
{
// Take note that all input is done at full precision.
using Real = QMCTraits::FullPrecRealType;

enum class TestEnum1
{
  VALUE1,
  VALUE2
};

enum class TestEnum2
{
  VALUE1,
  VALUE2
};

std::unordered_map<std::string, std::any> lookup_input_enum_value{{"testenum1-value1", TestEnum1::VALUE1},
                                                                  {"testenum1-value2", TestEnum1::VALUE2},
                                                                  {"testenum2-value1", TestEnum2::VALUE1},
                                                                  {"testenum2-value2", TestEnum2::VALUE2}};

// clang-format: off
class TestInputSection : public InputSection
{
public:
  TestInputSection()
  {
    section_name   = "Test";
    attributes     = {"name", "samples", "kmax", "full", "width::type"};
    parameters     = {"label",     "count",   "width",  "rational", "testenum1",
                      "testenum2", "sposets", "center", "density",  "target"};
    required       = {"count", "full"};
    strings        = {"name", "label", "width::type"};
    multi_strings  = {"sposets"};
    multi_reals    = {"density"};
    multiple       = {"target"};
    integers       = {"samples", "count"};
    reals          = {"kmax", "width"};
    positions      = {"center", "target"};
    bools          = {"full", "rational"};
    enums          = {"testenum1", "testenum2"};
    default_values = {{"name", std::string("demo")},
                      {"samples", int(20)},
                      {"width", Real(1.0)},
                      {"rational", bool(false)}};
  };
  // clang-format: on

  std::any assignAnyEnum(const std::string& name) const override
  {
    return lookupAnyEnum(name, get<std::string>(name), lookup_input_enum_value);
  }

  void report(std::ostream& ostr)
  { //InputSection::report(ostr);
  }
};

class TestAssignAnyEnum : public InputSection
{
public:
  TestAssignAnyEnum()
  {
    section_name = "unknown";
    enums        = {"testenum"};
  }
};


TEST_CASE("InputSection::InputSection", "[estimators]")
{
  // empty input section
  TestInputSection ti;
  // no values assigned yet
  CHECK(!ti.has("name"));
  CHECK(!ti.has("samples"));
  CHECK(!ti.has("kmax"));
  CHECK(!ti.has("full"));
  CHECK(!ti.has("label"));
  CHECK(!ti.has("count"));
  CHECK(!ti.has("width"));
  CHECK(!ti.has("rational"));
  CHECK(!ti.has("sposets"));
}

TEST_CASE("InputSection::assignAnyEnum", "[estimators]")
{
  enum class SomeEnum
  {
    VALUE1,
    VALUE2
  };

  TestAssignAnyEnum taae;
  CHECK_THROWS_AS(taae.get<SomeEnum>("testenum"), UniformCommunicateError);
}

TEST_CASE("InputSection::readXML", "[estimators]")
{
  SECTION("minimum required attributes and parameters")
  {
    // clang-format: off
    const char* xml = R"(
<test full="no">
  <parameter name="count"> 15 </parameter>
</test>
)";
    // clang-format: on

    // parse xml doc
    Libxml2Document doc;
    REQUIRE(doc.parseFromString(xml));
    xmlNodePtr cur = doc.getRoot();

    // read xml
    TestInputSection ti;
    ti.readXML(cur);

    ti.report(app_log());

    // assigned from xml
    CHECK(ti.has("full"));
    CHECK(ti.has("count"));
    // assigned from defaults
    CHECK(ti.has("name"));
    CHECK(ti.has("samples"));
    CHECK(ti.has("width"));
    CHECK(ti.has("rational"));
    // unassigned
    CHECK(!ti.has("kmax"));
    CHECK(!ti.has("label"));
    CHECK(!ti.has("sposets"));
    CHECK(!ti.has("center"));
    // check value correctness
    CHECK(ti.get<bool>("full") == false);
    CHECK(ti.get<int>("count") == 15);
    CHECK(ti.get<std::string>("name") == "demo");
    CHECK(ti.get<int>("samples") == 20);
    CHECK(ti.get<Real>("width") == Approx(1.0));
    CHECK(ti.get<bool>("rational") == false);
  }

  SECTION("complete attributes and parameters")
  {
    // clang-format: off
    const char* xml = R"(
<test name="alice" samples="10" kmax="3.0" full="no">
  <parameter name="label"   >  relative  </parameter>
  <parameter name="count"   >  15        </parameter>
  <parameter name="width" type="super">  2.5       </parameter>
  <parameter name="rational">  yes       </parameter>
  <parameter name="testenum1"> Value1 </parameter>
  <parameter name="testenum2"> Value2 </parameter>
  <parameter name="sposets"> spo1 spo2 </parameter>
  <density> 10.0 20.0 30.0 </density>
  <target> 0.0 0.2 0.3 </target>
  <target> 0.1 0.3 0.5 </target>
  <parameter name="center"> 0.0 0.0 0.1 </parameter>
</test>
)";
    // clang-format: on

    // parse xml doc
    Libxml2Document doc;
    REQUIRE(doc.parseFromString(xml));
    xmlNodePtr cur = doc.getRoot();

    // read xml
    TestInputSection ti;
    ti.readXML(cur);

    ti.report(app_log());
    // assigned from xml
    CHECK(ti.has("name"));
    CHECK(ti.has("samples"));
    CHECK(ti.has("kmax"));
    CHECK(ti.has("full"));
    CHECK(ti.has("label"));
    CHECK(ti.has("count"));
    CHECK(ti.has("width"));
    CHECK(ti.has("width::type"));
    CHECK(ti.has("rational"));
    CHECK(ti.has("sposets"));
    // check value correctness
    CHECK(ti.get<std::string>("name") == "alice");
    CHECK(ti.get<int>("samples") == 10);
    CHECK(ti.get<Real>("kmax") == Approx(3.0));
    CHECK(ti.get<bool>("full") == false);
    CHECK(ti.get<std::string>("label") == "relative");
    CHECK(ti.get<int>("count") == 15);
    CHECK(ti.get<Real>("width") == Approx(2.5));
    CHECK(ti.get<std::string>("width::type") == "super");
    CHECK(ti.get<bool>("rational") == true);
    CHECK(ti.get<std::vector<Real>>("density") == std::vector<Real>{10.0, 20.0, 30.0});
    CHECK(ti.get<TestEnum1>("testenum1") == TestEnum1::VALUE1);
    CHECK(ti.get<TestEnum2>("testenum2") == TestEnum2::VALUE2);
    CHECK(ti.get<std::vector<std::string>>("sposets") == std::vector<std::string>{"spo1", "spo2"});
  }


  SECTION("invalid inputs")
  {
    //   cases that should result in thrown exception:
    //     required attribute/parameter is missing
    //     unrecognized attribute/parameter encountered

    std::map<std::string, std::string_view> invalid_inputs =
        {{"missing_attribute", R"(
<test>
  <parameter name="count"> 15 </parameter>
</test>
)"},
         {"missing_parameter", R"(
<test full="no"/>
)"},
         {"foreign_attribute", R"(
<test full="no" area="51">
  <parameter name="count"> 15 </parameter>
</test>
)"},
         {"foreign_parameter", R"(
<test full="no">
  <parameter name="count"> 15 </parameter>
  <parameter name="area" > 51 </parameter>
</test>
)"},
         {"invalid_section_name", R"(<not_test><parameter name="nothing"></parameter></not_test>)"}};

    app_log() << "really going to try bad sections\n" << std::endl;
    for (auto& [label, xml] : invalid_inputs)
    {
      // parse xml doc
      Libxml2Document doc;
      REQUIRE(doc.parseFromString(xml));
      xmlNodePtr cur = doc.getRoot();

      // read xml
      TestInputSection ti;
      CHECK_THROWS_AS(ti.readXML(cur), UniformCommunicateError);
    }
  }
}

TEST_CASE("InputSection rejects invalid numeric XML values", "[estimators]")
{
  const std::pair<std::string_view, std::string_view> invalid_values[] = {{"count", ""},
                                                                          {"count", "999999999999999999999"},
                                                                          {"count", "8junk"},
                                                                          {"width", "1.5 extra"},
                                                                          {"width", "1e9999"},
                                                                          {"center", "1 2"},
                                                                          {"center", "1 2 3 4"},
                                                                          {"density", "1 2 invalid"},
                                                                          {"density", "1 1e9999"}};
  for (const auto& [name, value] : invalid_values)
  {
    CAPTURE(name, value);
    std::ostringstream xml;
    xml << "<test full=\"no\">";
    if (name != "count")
      xml << "<count>15</count>";
    xml << '<' << name << '>' << value << "</" << name << "></test>";

    Libxml2Document doc;
    REQUIRE(doc.parseFromString(xml.str()));
    TestInputSection input;
    CHECK_THROWS_AS(input.readXML(doc.getRoot()), UniformCommunicateError);
  }
}

TEST_CASE("InputSection requires whitespace between numeric components", "[estimators]")
{
  const char* invalid_xml[] = {
      R"(<test full="no"><count>15</count><center>1+2+3</center></test>)",
      R"(<test full="no"><count>15</count><density>1.2.3</density></test>)"};
  for (const char* xml : invalid_xml)
  {
    CAPTURE(xml);
    Libxml2Document doc;
    REQUIRE(doc.parseFromString(xml));
    TestInputSection input;
    CHECK_THROWS_AS(input.readXML(doc.getRoot()), UniformCommunicateError);
  }
}

TEST_CASE("InputSection::InvalidElement", "[estimators]")
{
  std::string invalid_element{R"(<test> &lt; </test>)"};
  Libxml2Document doc;
  REQUIRE(doc.parseFromString(invalid_element));
  xmlNodePtr cur = doc.getRoot();
  TestInputSection ti;
  CHECK_THROWS_AS(ti.readXML(cur), UniformCommunicateError);
}

TEST_CASE("InputSection::init", "[estimators]")
{
  SECTION("bad type handling")
  {
    TestInputSection ti;
    CHECK_THROWS_AS(ti.init({{"full", bool(false)}, {"count", int(15)}, {"width", int(10)}}), UniformCommunicateError);
  }
  SECTION("minimum required attributes and parameters")
  {
    // initialize
    TestInputSection ti;
    ti.init({{"full", bool(false)}, {"count", int(15)}});

    ti.report(app_log());

    // assigned from initializer-list
    CHECK(ti.has("full"));
    CHECK(ti.has("count"));
    // assigned from defaults
    CHECK(ti.has("name"));
    CHECK(ti.has("samples"));
    CHECK(ti.has("width"));
    CHECK(ti.has("rational"));
    // unassigned
    CHECK(!ti.has("kmax"));
    CHECK(!ti.has("label"));
    // check value correctness
    CHECK(ti.get<bool>("full") == false);
    CHECK(ti.get<int>("count") == 15);
    CHECK(ti.get<std::string>("name") == "demo");
    CHECK(ti.get<int>("samples") == 20);
    CHECK(ti.get<Real>("width") == Approx(1.0));
    CHECK(ti.get<bool>("rational") == false);
  }


  SECTION("complete attributes and parameters")
  {
    // initialize
    TestInputSection ti;
    ti.init({{"name", std::string("alice")},
             {"samples", int(10)},
             {"kmax", Real(3.0)},
             {"full", bool(false)},
             {"label", std::string("relative")},
             {"count", int(15)},
             {"width", Real(2.5)},
             {"rational", bool(true)},
             {"sposets", std::vector<std::string>{"spo1", "spo2"}},
             {"center", InputSection::Position(0.0, 0.0, 0.1)}});

    ti.report(app_log());
    // assigned from initializer-list
    CHECK(ti.has("name"));
    CHECK(ti.has("samples"));
    CHECK(ti.has("kmax"));
    CHECK(ti.has("full"));
    CHECK(ti.has("label"));
    CHECK(ti.has("count"));
    CHECK(ti.has("width"));
    CHECK(ti.has("rational"));
    // check value correctness
    CHECK(ti.get<std::string>("name") == "alice");
    CHECK(ti.get<int>("samples") == 10);
    CHECK(ti.get<Real>("kmax") == Approx(3.0));
    CHECK(ti.get<bool>("full") == false);
    CHECK(ti.get<std::string>("label") == "relative");
    CHECK(ti.get<int>("count") == 15);
    CHECK(ti.get<Real>("width") == Approx(2.5));
    CHECK(ti.get<bool>("rational") == true);
    CHECK(ti.get<std::vector<std::string>>("sposets") == std::vector<std::string>{"spo1", "spo2"});
    CHECK(ti.get<InputSection::Position>("center") == InputSection::Position(0.0, 0.0, 0.1));
  }


  SECTION("invalid type assignment")
  {
    TestInputSection ti;
    CHECK_THROWS_AS(ti.init({{"full", bool(false)}, {"count", Real(15.)}}), UniformCommunicateError);
  }
}

TEST_CASE("InputSection::get", "[estimators]")
{
  TestInputSection ti;
  ti.init({{"name", std::string("alice")},
           {"samples", int(10)},
           {"kmax", Real(3.0)},
           {"full", bool(false)},
           {"label", std::string("relative")},
           {"count", int(15)},
           {"width", Real(2.5)},
           {"rational", bool(true)},
           {"sposets", std::vector<std::string>{"spo1", "spo2"}},
           {"center", InputSection::Position(0.0, 0.0, 0.1)}});

  // invalid type access results in thrown exception
  CHECK_THROWS_AS(ti.get<int>("name"), UniformCommunicateError);
  CHECK_THROWS_AS(ti.get<Real>("samples"), UniformCommunicateError);
  CHECK_THROWS_AS(ti.get<bool>("kmax"), UniformCommunicateError);
  CHECK_THROWS_AS(ti.get<std::string>("full"), UniformCommunicateError);
  CHECK_THROWS_AS(ti.get<Real>("label"), UniformCommunicateError);
  CHECK_THROWS_AS(ti.get<bool>("count"), UniformCommunicateError);
  CHECK_THROWS_AS(ti.get<std::string>("width"), UniformCommunicateError);
  CHECK_THROWS_AS(ti.get<int>("rational"), UniformCommunicateError);
  CHECK_THROWS_AS(ti.get<std::string>("sposets"), UniformCommunicateError);
  CHECK_THROWS_AS(ti.get<Real>("center"), UniformCommunicateError);
}

class CustomTestInput : public InputSection
{
public:
  struct WeirdStuff
  {
    std::string letters;
    std::array<int, 3> numbers;
  };
  using Repeater = std::vector<std::pair<std::string, std::string>>;
  CustomTestInput()
  {
    section_name = "Test";
    attributes   = {"name", "samples", "kmax", "full", "custom_attribute", "with_custom::custom_attribute"};
    parameters   = {"label", "count", "width", "with_custom"};
    strings      = {"name", "label", "with_custom"};
    reals        = {"kmax"};
    integers     = {"samples", "count"};
    bools        = {"full"};
    custom       = {"weird_stuff", "repeater", "custom_attribute"};
  }
  void setFromStreamCustom(const std::string& ename, const std::string& name, std::istringstream& svalue) override
  {
    if (ename == "weird_stuff")
    {
      WeirdStuff ws;
      svalue >> ws.letters;
      svalue >> ws.numbers[0];
      svalue >> ws.numbers[1];
      svalue >> ws.numbers[2];
      values_[name] = ws;
    }
    else if (ename == "repeater")
    {
      std::string compound;
      svalue >> compound;
      auto split_vstrv = split(compound, ":");
      if (has(name))
        std::any_cast<Repeater>(&(values_[name]))->emplace_back(split_vstrv[0], split_vstrv[1]);
      else
        values_[name] = Repeater{{split_vstrv[0], split_vstrv[1]}};
    }
    else if (name == "custom_attribute" || name == "with_custom::custom_attribute")
    {
      std::string cus_at;
      std::getline(svalue, cus_at);
      values_[name] = cus_at;
    }
    else
      throw std::runtime_error("bad name passed: " + name +
                               " or custom setFromStream not implemented in derived class.");
  }

  void report(std::ostream& ostr) { InputSection::report(ostr); }
};

class FailCustomTestInput : public InputSection
{
public:
  struct WeirdStuff
  {
    std::string letters;
    std::array<int, 3> numbers;
  };
  using Repeater = std::vector<std::pair<std::string, std::string>>;
  FailCustomTestInput()
  {
    section_name = "Test";
    attributes   = {"name", "samples", "kmax", "full", "custom_attribute", "with_custom::custom_attribute"};
    parameters   = {"label", "count", "width", "with_custom"};
    strings      = {"name", "label"};
    reals        = {"kmax"};
    integers     = {"samples", "count"};
    bools        = {"full"};
    custom       = {"weird_stuff", "repeater", "custom_attribute"};
  }
};

TEST_CASE("InputSection::custom", "[estimators]")
{
  std::string_view xml = R"XML(
<test name="alice" samples="10" kmax="3.0" full="no" custom_attribute="for the section">
  <parameter name="label"   >  relative  </parameter>
  <parameter name="count"   >  15        </parameter>
  <weird_stuff name="weird"> XQ 10 20 10 </weird_stuff>
  <Repeater> first:something </Repeater>
  <Repeater> second:else </Repeater>
  <parameter name="with_custom" custom_attribute="This is a custom attribute."/>
</test>
)XML";

  Libxml2Document doc;
  REQUIRE(doc.parseFromString(xml));
  xmlNodePtr cur = doc.getRoot();
  CustomTestInput cti;
  cti.readXML(cur);

  auto ws = cti.get<decltype(cti)::WeirdStuff>("weird");
  CHECK(ws.letters == "XQ");
  std::array<int, 3> exp_numbers{10, 20, 10};
  CHECK(ws.numbers == exp_numbers);

  cti.report(app_log());
  std::string custom_attribute = cti.get<std::string>("with_custom::custom_attribute");
  CHECK(custom_attribute == "This is a custom attribute.");
  custom_attribute = cti.get<std::string>("custom_attribute");
  CHECK(custom_attribute == "for the section");

  auto repeater = cti.get<decltype(cti)::Repeater>("repeater");
  decltype(cti)::Repeater exp_repeater{{"first", "something"}, {"second", "else"}};
  CHECK(repeater == exp_repeater);

  FailCustomTestInput fcti;
  CHECK_THROWS_AS(fcti.readXML(cur), std::runtime_error);
}

/** Generic delgate input class.
 *  This feature is targeted at supporting things like ReferencePointsInput, SpaceGridInput etc.
 *
 *  The delegate input requires:
 *  A constructor that takes an xmlNodePtr
 *  A factoryFunction that matches the signature discussed in InputSection::DelegateHandler
 */

class AnotherInput
{
public:
  class AnotherInputSection : public InputSection
  {
  public:
    AnotherInputSection()
    {
      section_name            = "AnotherInput";
      section_name_alternates = {"ainput"};
      attributes              = {"name", "optional"};
      strings                 = {"name", "optional"};
    }
  };

  AnotherInput(xmlNodePtr cur)
  {
    input_section_.readXML(cur);
    auto setIfInInput = LAMBDA_setIfInInput;
    setIfInInput(name_, "name");
    setIfInInput(optional_, "optional");
    input_str_ = XMLNodeString{cur};
  }

  std::vector<std::string_view> getTokens() const { return modernstrutil::split(input_str_, " "); }
  const std::string& get_name() const { return name_; };

private:
  std::string name_ = "AnotherInputSection";
  AnotherInputSection input_section_;
  std::string input_str_;
  std::string optional_;
  std::vector<std::string_view> tokens_;
};

std::any makeAnotherInput(xmlNodePtr cur, std::string& value_label)
{
  AnotherInput another_input{cur};
  value_label = another_input.get_name();
  return another_input;
}

/** Generic input section delegating some inputs to other input classes.
 *  an example would be EnergyDensityInput
 */
class DelegatingInput
{
  class DelegatingInputSection : public InputSection
  {
  public:
    DelegatingInputSection()
    {
      section_name = "DelegateTest";
      attributes   = {"name", "full"};
      parameters   = {"label", "count", "width"};
      strings      = {"name", "label"};
      integers     = {"count"};
      bools        = {"full"};
      delegates    = {"anotherinput"};
      InputSection::registerDelegate("anotherinput", makeAnotherInput);
    }
  };

public:
  DelegatingInput(xmlNodePtr cur) { dins_.readXML(cur); }

  // rather than write a real input class we just pass through InputSection for this test.
  bool has(const std::string& name) const { return dins_.has(name); }
  template<typename T>
  T get(const std::string& name) const
  {
    return dins_.get<T>(name);
  }

private:
  std::string name_ = "DelegatingInput";
  DelegatingInputSection dins_;
};

TEST_CASE("InputSection::Delegate", "[estimators]")
{
  std::string_view xml = R"XML(
<delegatetest name="alice" full="no">
  <parameter name="label"   >  relative  </parameter>
  <parameter name="count"   >  15        </parameter>
  <AnotherInput name="ainput"> XQ 10 20 10 </AnotherInput>
</delegatetest>
)XML";

  Libxml2Document doc;
  REQUIRE(doc.parseFromString(xml));
  xmlNodePtr cur = doc.getRoot();

  DelegatingInput dti(cur);

  CHECK(dti.has("ainput"));
  AnotherInput ai(dti.get<AnotherInput>("ainput"));
  std::vector<std::string_view> ref_tokens{"XQ", "10", "20", "10"};
  CHECK(ai.getTokens() == ref_tokens);


  std::string_view xml_duplicate_delegate_name = R"XML(
<test name="alice" full="no">
  <parameter name="label"   >  relative  </parameter>
  <parameter name="count"   >  15        </parameter>
  <AnotherInput name="ainput"> XQ 10 20 10 </AnotherInput>
  <AnotherInput name="ainput"> XQ 10 20 10 </AnotherInput>
</test>
)XML";

  REQUIRE(doc.parseFromString(xml_duplicate_delegate_name));
  cur = doc.getRoot();

  CHECK_THROWS_AS(dti = DelegatingInput(cur), UniformCommunicateError);
}


// Export fixtures with the Nexus test_batched_estimator_inputs.py suite, then
// explicitly run this hidden cross-language schema test with the same directory.
TEST_CASE("Nexus native estimator XML is accepted by C++ inputs", "[.][native_input_roundtrip]")
{
  const char* directory = std::getenv("QMCPACK_ESTIMATOR_XML_CASES");
  REQUIRE(directory != nullptr);
  for (const auto& label : {"structure", "energy_top", "energy_multi", "momentum", "magnetization", "rdm_shared", "rdm_species"})
  {
    const auto path = std::filesystem::path(directory) / (std::string(label) + ".xml");
    CAPTURE(path);
    Libxml2Document doc;
    REQUIRE(doc.parse(path.string()));
    const auto node = doc.getRoot();
    if (std::string(label) == "structure")
    {
      StructureFactorInput input(node);
      REQUIRE(input.get_spin_resolved());
      REQUIRE(input.get_kpoints().size() == 3);
      CHECK(input.get_kpoints()[0][0] == 3);
      CHECK(input.get_kpoints()[2][2] == -2);
    }
    else if (std::string(label).find("energy") == 0)
    {
      EnergyDensityInput input(node);
      CHECK(input.usesDirectGrids());
      CHECK(input.get_measurement_grids().size() == (std::string(label) == "energy_top" ? 1 : 2));
    }
    else if (std::string(label) == "magnetization")
    {
      MagnetizationDensityInput input(node);
      CHECK(input.get_nsamples() == 8);
      CHECK(input.get_integrator() == MagnetizationDensityInput::Integrator::MONTECARLO);
    }
    else if (std::string(label) == "momentum")
    {
      MomentumDistributionInput input(node);
      CHECK(input.get_spin_resolved());
      CHECK(input.get_samples() == 8);
    }
    else
    {
      OneBodyDensityMatricesInput input(node);
      if (std::string(label) == "rdm_shared")
      {
        CHECK(input.get_basis_sets().size() == 2);
        CHECK(input.get_warmup_samples() == 0);
      }
      else
      {
        CHECK(input.get_species_basis_sets().size() == 2);
        CHECK(input.get_normalization_points() == 16);
      }
    }
  }
}
} // namespace qmcplusplus

#include "SelfHealingOverlapInput.h"
#include "EstimatorInputDelegates.h"
#include "PairCorrelationInput.h"
#include "ValidEnergyDensityInput.h"
#include "hdf/hdf_archive.h"

namespace qmcplusplus
{
TEST_CASE("Effective estimator input snapshots retain defaults and presence", "[estimators][metadata]")
{
  if (OHMMS::Controller->rank() != 0)
    return;
  Libxml2Document document;
  REQUIRE(document.parseFromString(R"(<estimator type="MomentumDistribution" name="first" samples="7"/>)"));
  MomentumDistributionInput input(document.getRoot());
  hdf_archive archive;
  REQUIRE(archive.create("effective_input.h5"));
  archive.push("first", true);
  input.writeHDF(archive);
  archive.pop();
  REQUIRE(document.parseFromString(R"(<estimator type="MomentumDistribution" name="second" spin_resolved="no"/>)"));
  MomentumDistributionInput second(document.getRoot());
  archive.push("second", true);
  second.writeHDF(archive);
  archive.pop();
  archive.close();
  REQUIRE(archive.open("effective_input.h5"));
  int samples = 0;
  bool supplied = false;
  bool resolved = true;
  std::string name;
  archive.read(samples, "first/samples");
  archive.read(name, "first/name");
  CHECK(samples == input.get_samples());
  CHECK(name == input.get_name());
  archive.read(supplied, "first/_provenance/samples");
  CHECK(supplied);
  archive.read(supplied, "first/_provenance/spin_resolved");
  CHECK_FALSE(supplied);
  archive.read(resolved, "first/spin_resolved");
  CHECK(resolved == input.get_spin_resolved());
  archive.read(supplied, "second/_provenance/spin_resolved");
  CHECK(supplied);
  archive.read(samples, "second/samples");
  CHECK(samples == second.get_samples());
}

TEST_CASE("Nested estimator inputs serialize actual typed delegates", "[estimators][metadata]")
{
  if (OHMMS::Controller->rank() != 0)
    return;
  Libxml2Document document;
  hdf_archive archive;
  REQUIRE(archive.create("nested_effective_input.h5"));
  int i = 0;
  for (auto xml : testing::EnergyDensityInputs{})
  {
    REQUIRE(document.parseFromString(std::string(xml)));
    EnergyDensityInput input(document.getRoot());
    archive.push("ed" + std::to_string(i++), true);
    REQUIRE_NOTHROW(input.writeHDF(archive));
    archive.pop();
  }
  REQUIRE(document.parseFromString(R"(<estimator type="OneBodyDensityMatrices" name="rdm"><basis species="u" sposets="a b"/><basis species="d" sposets="c"/></estimator>)"));
  OneBodyDensityMatricesInput rdm(document.getRoot());
  archive.push("rdm", true);
  REQUIRE_NOTHROW(rdm.writeHDF(archive));
  archive.pop();
  archive.close();
  REQUIRE(archive.open("nested_effective_input.h5"));
  double scale = 0;
  std::string reference;
  archive.read(scale, "ed0/spacegrid/0/axis/0/scale");
  CHECK(scale == Approx(0.5));
  archive.read(reference, "ed0/spacegrid/0/axis/0/p2");
  CHECK(reference == "zero");
  archive.read(reference, "rdm/species_basis/0/species");
  CHECK(reference == "u");
  archive.read(reference, "rdm/integrator");
  CHECK(reference == "uniform_grid");
}
}

namespace qmcplusplus
{
TEST_CASE("All public batched estimator inputs produce typed snapshots", "[estimators][metadata]")
{
  if (OHMMS::Controller->rank() != 0)
    return;
  const std::vector<std::string> inputs{
    R"(<estimator type="SpinDensity" name="density"><parameter name="grid">2 3 4</parameter></estimator>)",
    R"(<estimator type="MagnetizationDensity"><parameter name="grid">2 3 4</parameter></estimator>)",
    R"(<estimator type="StructureFactor" name="structure"><parameter name="kpoints">0 0 0 1 0 0</parameter></estimator>)",
    R"(<estimator type="MomentumDistribution" name="momentum"/>)",
    R"(<estimator type="PairCorrelation" name="pairs"/>)",
    R"(<estimator type="OneBodyDensityMatrices"><parameter name="basis">a</parameter></estimator>)",
    R"(<estimator type="EnergyDensity" name="energy" dynamic="e"><measurement_grid name="small"><parameter name="grid">2 3 4</parameter></measurement_grid></estimator>)",
    R"(<estimator type="SelfHealingOverlap" name="coefficients"/>)"};
  hdf_archive archive;
  REQUIRE(archive.create("all_estimator_inputs.h5"));
  for (const auto& xml : inputs)
  {
    Libxml2Document document;
    REQUIRE(document.parseFromString(xml));
    EstimatorManagerInput manager(document.getRoot());
    REQUIRE(manager.get_estimator_inputs().size() == 1);
    std::visit([&](const auto& input) {
      using T = std::decay_t<decltype(input)>;
      if constexpr (!std::is_same_v<T, std::monostate> && !std::is_same_v<T, PerParticleHamiltonianLoggerInput>)
      {
        archive.push(input.get_name(), true);
        REQUIRE_NOTHROW(input.writeHDF(archive));
        int count = 0;
        bool flag = false;
        if constexpr (std::is_same_v<T, MagnetizationDensityInput> || std::is_same_v<T, OneBodyDensityMatricesInput>)
        {
          std::string resolved_name;
          archive.read(resolved_name, "name");
          CHECK(resolved_name == input.get_name());
          archive.read(flag, "_provenance/name");
          CHECK_FALSE(flag);
        }
        if constexpr (std::is_same_v<T, SpinDensityInput>)
        {
          archive.read(flag, "report");
          CHECK(flag == input.get_write_report());
          TinyVector<int, OHMMS_DIM> grid;
          archive.read(grid, "grid");
          CHECK(grid == input.get_grid());
        }
        else if constexpr (std::is_same_v<T, MagnetizationDensityInput>)
        {
          archive.read(count, "samples");
          CHECK(count == input.get_nsamples());
        }
        else if constexpr (std::is_same_v<T, StructureFactorInput>)
        {
          archive.read(flag, "spin_resolved");
          CHECK(flag == input.get_spin_resolved());
          Matrix<int> points;
          REQUIRE(archive.readEntry(points, "kpoints"));
          CHECK(points.rows() == 2);
          CHECK(points.cols() == OHMMS_DIM);
          CHECK(points(1, 0) == 1);
        }
        else if constexpr (std::is_same_v<T, PairCorrelationInput>)
        {
          archive.read(count, "num_bin");
          CHECK(count == input.get_nbins());
        }
        else if constexpr (std::is_same_v<T, EnergyDensityInput>)
        {
          archive.read(flag, "ion_points");
          CHECK(flag == input.get_ion_points());
        }
        else if constexpr (std::is_same_v<T, OneBodyDensityMatricesInput>)
        {
          archive.read(flag, "normalized");
          CHECK(flag == input.get_normalized());
        }
        else if constexpr (std::is_same_v<T, SelfHealingOverlapInput>)
        {
          archive.read(flag, "param_deriv");
          CHECK(flag == input.get_param_deriv());
        }
        archive.pop();
      }
    }, manager.get_estimator_inputs()[0]);
  }
}
}
