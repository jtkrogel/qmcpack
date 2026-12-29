
//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
//
// Copyright (c) 2023 QMCPACK developers.
//
// File developed by: Raymond Clay, rclay@sandia.gov, Sandia National Laboratories
//
// File created by:  Raymond Clay, rclay@sandia.gov, Sandia National Laboratories
//////////////////////////////////////////////////////////////////////////////////////
#include <catch2/catch_test_macros.hpp>
#include "Utilities/for_testing/Catch2Approx.h"

#include "MagnetizationDensityInput.h"
#include "MagnetizationDensity.h"
#include "ValidMagnetizationDensityInput.h"
#include "InvalidMagnetizationDensityInput.h"
#include "EstimatorTesting.h"
#include "ParticleSet.h"
#include "OhmmsData/Libxml2Doc.h"
#include "Message/UniformCommunicateError.h"

#include <iostream>

namespace qmcplusplus
{
TEST_CASE("MagnetizationDensityInput::from_xml", "[estimators]")
{
  using PosType = QMCTraits::PosType;
  using namespace testing::magdensity;

  Lattice lattice = testing::makeTestLattice();

  for (auto input_xml : valid_mag_density_input_sections)
  {
    Libxml2Document doc;
    REQUIRE(doc.parseFromString(input_xml));
    xmlNodePtr node = doc.getRoot();
    MagnetizationDensityInput magdens(node);
    MagnetizationDensityInput::DerivedParameters dev_par = magdens.calculateDerivedParameters(lattice);
  }

  for (auto input_xml : testing::invalid_mag_density_input_sections)
  {
    Libxml2Document doc;
    REQUIRE(doc.parseFromString(input_xml));
    xmlNodePtr node = doc.getRoot();

    CHECK_THROWS(MagnetizationDensityInput(node));
  }

  //Lastly, going to check the state variables are consistent with the input.
  //We'll take the magdensity::Inputs::valid_magdensity_input test case for
  //thorough checking.
  {
    Libxml2Document doc;
    auto input_xml = valid_mag_density_input_sections[Inputs::valid_magdensity_input];
    REQUIRE(doc.parseFromString(input_xml));
    xmlNodePtr node = doc.getRoot();
    MagnetizationDensityInput magdens(node);
    int nsamples   = magdens.get_nsamples();
    int integrator = int(magdens.get_integrator());
    PosType grid   = magdens.get_grid();
    PosType dr     = magdens.get_dr();
    PosType corner = magdens.get_corner();


    app_log() << "NSAMPLES = " << nsamples << std::endl;
    app_log() << "INTEGRATOR = " << integrator << std::endl;
    app_log() << "CORNER = " << corner << std::endl;
    app_log() << "GRID = " << grid << std::endl;
    app_log() << "DR   = " << dr << std::endl;

    CHECK(nsamples == 65);
    CHECK(integrator == 0);
    CHECK(grid[0] == Approx(4));
    CHECK(grid[1] == Approx(3));
    CHECK(grid[2] == Approx(2));
    CHECK(corner[0] == Approx(0.0));
    CHECK(corner[1] == Approx(0.0));
    CHECK(corner[2] == Approx(0.0));
    CHECK(dr[0] == Approx(0.1));
    CHECK(dr[1] == Approx(0.1));
    CHECK(dr[2] == Approx(0.1));
  }
}


TEST_CASE("Magnetization quadrature and direct geometry inputs are checked", "[estimators][magnetization_contract]")
{
  Libxml2Document doc;
  for (int samples : {0, 1, 2, 4, 64, 128})
  {
    const auto xml = "<estimator type='MagnetizationDensity' name='m'><parameter name='grid'>2 2 2</parameter>"
        "<parameter name='samples'>" + std::to_string(samples) + "</parameter></estimator>";
    REQUIRE(doc.parseFromString(xml));
    CHECK_THROWS_AS(MagnetizationDensityInput(doc.getRoot()), UniformCommunicateError);
  }
  for (const auto& body : {"<parameter name='grid'>1.5 2 2</parameter>",
                           "<parameter name='dr'>0 1 1</parameter>",
                           "<parameter name='grid'>2 2 2</parameter><parameter name='cell'>1 0 0 0 0 0 0 0 1</parameter>"})
  {
    REQUIRE(doc.parseFromString(std::string("<estimator type='MagnetizationDensity' name='m'>") + body + "</estimator>"));
    CHECK_THROWS_AS(MagnetizationDensityInput(doc.getRoot()), UniformCommunicateError);
  }
  REQUIRE(doc.parseFromString("<estimator type='MagnetizationDensity' name='m'><parameter name='grid'>2 2 2</parameter>"
      "<parameter name='samples'>1</parameter><parameter name='integrator'>montecarlo</parameter></estimator>"));
  CHECK_NOTHROW(MagnetizationDensityInput(doc.getRoot()));
  Lattice open;
  open.R.diagonal(2);
  open.reset();
  CHECK_THROWS_AS(MagnetizationDensity(MagnetizationDensityInput(doc.getRoot()), open), UniformCommunicateError);
  REQUIRE(doc.parseFromString("<estimator type='MagnetizationDensity' name='m'><parameter name='grid'>2 2 2</parameter>"
      "<parameter name='cell'>2 0 0 0 2 0 0 0 2</parameter><parameter name='corner'>0 0 0</parameter></estimator>"));
  CHECK_NOTHROW(MagnetizationDensity(MagnetizationDensityInput(doc.getRoot()), open));
}

TEST_CASE("Magnetization named output resets descriptors in a new file", "[estimators][magnetization_contract]")
{
  Libxml2Document doc;
  REQUIRE(doc.parseFromString("<estimator type='MagnetizationDensity' name='m'><parameter name='grid'>1 1 1</parameter></estimator>"));
  MagnetizationDensity estimator(MagnetizationDensityInput(doc.getRoot()), testing::makeTestLattice());
  estimator.get_data() = {1, 2, 3};
  hdf_archive file;
  REQUIRE(file.create("magnetization_blocks.h5"));
  file.push("parent", true);
  estimator.registerOperatorEstimator(file);
  estimator.write(file);
  estimator.write(file);
  CHECK(file.group_path_as_string() == "parent");
  file.close();
  REQUIRE(file.open("magnetization_blocks.h5"));
  std::vector<double> values;
  REQUIRE_NOTHROW(file.readSlabReshaped(values, std::array<size_t, 3>{{2, 1, 3}}, "parent/m/species/0/value"));
  CHECK(values == std::vector<double>{1, 2, 3, 1, 2, 3});
  file.close();
  REQUIRE(file.create("magnetization_blocks_second.h5"));
  estimator.registerOperatorEstimator(file);
  estimator.write(file);
  file.close();
  REQUIRE(file.open("magnetization_blocks_second.h5"));
  values.clear();
  REQUIRE_NOTHROW(file.readSlabReshaped(values, std::array<size_t, 3>{{1, 1, 3}}, "m/species/0/value"));
  CHECK(values == std::vector<double>{1, 2, 3});
  auto clone = estimator.spawnCrowdClone();
  CHECK(clone->get_walkers_weight() == 0);
  CHECK(std::all_of(clone->get_data().begin(), clone->get_data().end(), [](double v) { return v == 0; }));
}
} // namespace qmcplusplus
