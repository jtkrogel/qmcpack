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

#include "StructureFactorInput.h"
#include "ValidStructureFactorInput.h"
#include "OhmmsData/Libxml2Doc.h"
#include <iostream>

namespace qmcplusplus
{
using Input = testing::ValidStructureFactorInput;

TEST_CASE("StructureFactorInput::parseXML::valid", "[estimators]")
{
  Input input;
  for (auto input_xml : input)
  {
    Libxml2Document doc;
    REQUIRE(doc.parseFromString(input_xml));
    xmlNodePtr node = doc.getRoot();
    StructureFactorInput sfi(node);
  }
}

using InvalidInput = testing::InvalidStructureFactorInput;

TEST_CASE("StructureFactorInput::parseXML::invalid", "[estimators]")
{
  InvalidInput input;
  for (auto input_xml : input)
  {
    Libxml2Document doc;
    REQUIRE(doc.parseFromString(input_xml));
    xmlNodePtr node                       = doc.getRoot();
    auto constructBadStructureFactorInput = [](xmlNodePtr cur) { StructureFactorInput sfi(cur); };
    CHECK_THROWS_AS(constructBadStructureFactorInput(node), UniformCommunicateError);
  }
}

TEST_CASE("StructureFactor input independent grids and channel controls", "[estimators][sfgrid]")
{
  Libxml2Document doc;
  REQUIRE(doc.parseFromString(R"(<estimator type="StructureFactor" spin_resolved="yes" writerho="yes">
    <parameter name="kmax">3.5</parameter><parameter name="include_k0">yes</parameter></estimator>)"));
  StructureFactorInput input(doc.getRoot());
  CHECK(input.get_target() == "e");
  CHECK(input.get_write_hdf5());
  CHECK(input.get_spin_resolved());
  CHECK(input.get_include_k0());
  CHECK(input.has_kmax());
  CHECK(input.get_kmax() == Approx(3.5));
  CHECK_FALSE(input.has_kpoints());
  for (const auto& parameters : {
      "<parameter name='kmax'>-1</parameter>",
      "<parameter name='kpoints'>1 0</parameter>",
      "<parameter name='kpoints'>1.5 0 0</parameter>",
      "<parameter name='kpoints'>0 0 0 0 0 0</parameter>",
      "<parameter name='kpoints'></parameter>",
      "<parameter name='include_k0'>yes</parameter>",
      "<parameter name='kmax'>2</parameter><parameter name='kpoints'>1 0 0</parameter>"})
  {
    REQUIRE(doc.parseFromString(std::string("<estimator type='StructureFactor'>") + parameters + "</estimator>"));
    CHECK_THROWS_AS(StructureFactorInput(doc.getRoot()), UniformCommunicateError);
  }
}

} // namespace qmcplusplus
