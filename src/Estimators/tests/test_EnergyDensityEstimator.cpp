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


#include "MockGoldWalkerElements.h"
#include <catch2/catch_test_macros.hpp>
#include "Utilities/for_testing/Catch2Approx.h"

#include "EnergyDensityEstimator.h"
#include <iostream>
#include <numeric>
#include "EstimatorTesting.h"
#include "EnergyDensityTest.h"
#include "PerParticleHamiltonianLogger.h"
#include "ValidEnergyDensityInput.h"
#include "Particle/Walker.h"
#include <MinimalParticlePool.h>
#include <MinimalWaveFunctionPool.h>
#include <MinimalHamiltonianPool.h>
#include "Utilities/for_testing/NativeInitializerPrint.hpp"

constexpr bool generate_test_data = false;

namespace qmcplusplus
{

TEST_CASE("NEEnergyDensityEstimator::Constructor", "[estimators]")
{
  Communicate& comm(*OHMMS::Controller);

  ParticleSetPool particle_pool{MinimalParticlePool::make_diamondC_1x1x1(comm)};

  ParticleSet pset_elec{*(particle_pool.getParticleSet("e"))};
  ParticleSet pset_ions{*(particle_pool.getParticleSet("ion"))};

  pset_elec.R =
      ParticleSet::ParticlePos{{1.451870349, 1.381521229, 1.165202269}, {1.244515371, 1.382273176, 1.21105285},
                               {0.000459944, 1.329603408, 1.265030556}, {0.748660329, 1.63420622, 1.393637791},
                               {0.033228526, 1.391869137, 0.654413566}, {1.114198787, 1.654334594, 0.231075822},
                               {1.657151589, 0.883870516, 1.201243939}, {0.97317591, 1.245644974, 0.284564732}};

  Libxml2Document doc;
  using Input = testing::EnergyDensityInputs;
  REQUIRE(doc.parseFromString(Input::getXml(Input::valid::CELL)));
  xmlNodePtr node = doc.getRoot();
  EnergyDensityInput edein{node};
  {
    NEEnergyDensityEstimator e_den_est(edein, particle_pool.getPool());
    PooledData<QMCTraits::FullPrecRealType> buffer;
    e_den_est.packData(buffer);
    REQUIRE(buffer.size() == e_den_est.getFullDataSize());
    CHECK(e_den_est.getSampleCount() == 0);
  }
}

TEST_CASE("NEEnergyDensityEstimator::spawnCrowdClone", "[estimators]")
{
  Communicate& comm(*OHMMS::Controller);

  ParticleSetPool particle_pool{MinimalParticlePool::make_diamondC_1x1x1(comm)};

  ParticleSet pset_elec{*(particle_pool.getParticleSet("e"))};
  ParticleSet pset_ions{*(particle_pool.getParticleSet("ion"))};

  pset_elec.R =
      ParticleSet::ParticlePos{{1.451870349, 1.381521229, 1.165202269}, {1.244515371, 1.382273176, 1.21105285},
                               {0.000459944, 1.329603408, 1.265030556}, {0.748660329, 1.63420622, 1.393637791},
                               {0.033228526, 1.391869137, 0.654413566}, {1.114198787, 1.654334594, 0.231075822},
                               {1.657151589, 0.883870516, 1.201243939}, {0.97317591, 1.245644974, 0.284564732}};

  Libxml2Document doc;
  using Input = testing::EnergyDensityInputs;
  REQUIRE(doc.parseFromString(Input::getXml(Input::valid::CELL)));
  xmlNodePtr node = doc.getRoot();
  EnergyDensityInput edein{node};
  {
    NEEnergyDensityEstimator original_e_den_est(edein, particle_pool.getPool());

    auto clone = original_e_den_est.spawnCrowdClone();
    REQUIRE(clone != nullptr);
    REQUIRE(clone.get() != &original_e_den_est);
    auto* clone_e_den_est = dynamic_cast<decltype(&original_e_den_est)>(clone.get());
    REQUIRE(clone_e_den_est != nullptr);

    PooledData<QMCTraits::FullPrecRealType> buffer;
    clone_e_den_est->packData(buffer);
    REQUIRE(buffer.size() == clone_e_den_est->getFullDataSize());
    CHECK(clone_e_den_est->getSampleCount() == 0);
  }
}

TEST_CASE("NEEnergyDensityEstimator::AccumulateIntegration", "[estimators]")
{
  Communicate& comm(*OHMMS::Controller);

#ifndef ENABLE_OFFLOAD
  auto make_gold = [](Communicate& comm, RuntimeOptions options) {
    return testing::MockGoldWalkerElements(comm, options, MinimalWaveFunctionPool::make_diamondC_1x1x1,
                                          MinimalHamiltonianPool::makeHamWithEEEIII);
  };
  testing::EnergyDensityTest eden_test(comm, 4 /*num_walkers*/, make_gold, generate_test_data);
#else
  testing::EnergyDensityTest eden_test(comm, 4 /*num_walkers*/, &testing::makeGoldWalkerElementsWithEI,
                                       generate_test_data);
#endif
  auto ham_list    = eden_test.getHamList();
  auto& ham_leader = ham_list.getLeader();
  auto ham_lock    = ResourceCollectionTeamLock(eden_test.getHamRes(), ham_list);
  eden_test.getEnergyDensityEstimator().registerListeners(ham_leader);

  PerParticleHamiltonianLogger pph_logger({}, 0);
  pph_logger.registerListeners(ham_leader);

  auto pset_list = eden_test.getPSetList();
  auto pset_lock = ResourceCollectionTeamLock(eden_test.getPSetRes(), pset_list);

  ParticleSet::mw_update(pset_list);

  auto twf_list = eden_test.getTwfList();
  auto twf_lock = ResourceCollectionTeamLock(eden_test.getTwfRes(), twf_list);
  TrialWaveFunction::mw_evaluateLog(twf_list, pset_list);
  QMCHamiltonian::mw_evaluate(ham_list, twf_list, pset_list);

  hdf_archive hd;
  std::string test_file{"ede_test.hdf"};
  bool okay = hd.create(test_file);
  REQUIRE(okay);
  std::vector<ObservableHelper> h5desc;

  auto& e_den_est = eden_test.getEnergyDensityEstimator();
  e_den_est.registerOperatorEstimator(hd);

  StdRandom<double> rng;
  rng.init(101);

  e_den_est.accumulate(eden_test.getWalkerList(), pset_list, twf_list, ham_list, rng);
  const double summed_grid = testing::sumEnergyDensity(e_den_est, eden_test.getGoldElements());

  using namespace std::string_literals;
  auto expected_sum = pph_logger.sumOverSome({"local_potential"s, "kinetic_energy"s, "ion_potential"s});
  //Here we check the sum of logged energies against the total energy in the grid.
  CHECK(summed_grid == Approx(expected_sum));

  e_den_est.write(hd);

  // Check that the fixed-site share is written separately from the grid.
  const std::size_t nions = eden_test.getGoldElements().pset_ions.getTotalNum();
  std::vector<double> ion_energies;
  hd.readSlabReshaped(ion_energies, std::array<std::size_t, 2>{1, nions}, "EDcell/fixed_species/0/potential/value");
  const double expected_ions = pph_logger.sumOverSome({"ion_potential"s});
  REQUIRE(std::abs(expected_ions) > 0.01);
  CHECK(std::accumulate(ion_energies.begin(), ion_energies.end(), 0.0) == Approx(expected_ions));

  PooledData<QMCTraits::FullPrecRealType> buffer;
  e_den_est.packData(buffer);
  REQUIRE(buffer.size() == e_den_est.getFullDataSize());
  CHECK(e_den_est.getSampleCount() == 4);

  e_den_est.zero();
  buffer.clear();
  e_den_est.packData(buffer);
  CHECK(e_den_est.getSampleCount() == 0);
  app_log() << "wrote success\n";
}

TEST_CASE("NEEnergyDensityEstimator::Collect", "[estimators]")
{
  Communicate& comm(*OHMMS::Controller);

#ifndef ENABLE_OFFLOAD
  testing::EnergyDensityTest eden_test(comm, 4 /*num_walkers*/, generate_test_data);
#else
  testing::EnergyDensityTest eden_test(comm, 4 /*num_walkers*/, &testing::makeGoldWalkerElementsWithEI,
                                       generate_test_data);
#endif

  auto ham_list    = eden_test.getHamList();
  auto& ham_leader = ham_list.getLeader();
  auto ham_lock    = ResourceCollectionTeamLock(eden_test.getHamRes(), ham_list);
  eden_test.getEnergyDensityEstimator().registerListeners(ham_leader);

  PerParticleHamiltonianLogger pph_logger({}, 0);
  pph_logger.registerListeners(ham_leader);

  auto pset_list = eden_test.getPSetList();
  auto pset_lock = ResourceCollectionTeamLock(eden_test.getPSetRes(), pset_list);

  ParticleSet::mw_update(pset_list);

  auto twf_list = eden_test.getTwfList();
  auto twf_lock = ResourceCollectionTeamLock(eden_test.getTwfRes(), twf_list);
  TrialWaveFunction::mw_evaluateLog(twf_list, pset_list);
  QMCHamiltonian::mw_evaluate(ham_list, twf_list, pset_list);

  hdf_archive hd;
  std::string test_file{"ede_test.hdf"};
  bool okay = hd.create(test_file);
  REQUIRE(okay);
  std::vector<ObservableHelper> h5desc;

  auto& e_den_est = eden_test.getEnergyDensityEstimator();
  e_den_est.registerOperatorEstimator(hd);

  StdRandom<double> rng;
  rng.init(101);

  e_den_est.accumulate(eden_test.getWalkerList(), pset_list, twf_list, ham_list, rng);
  const double summed_grid = testing::sumEnergyDensity(e_den_est, eden_test.getGoldElements());

  using namespace std::string_literals;
  auto expected_sum = pph_logger.sumOverSome({"local_potential"s, "kinetic_energy"s, "ion_potential"s});
  //Here we check the sum of logged energies against the total energy in the grid.
  CHECK(summed_grid == Approx(expected_sum));

  e_den_est.write(hd);
  app_log() << "wrote success\n";
}

} // namespace qmcplusplus
