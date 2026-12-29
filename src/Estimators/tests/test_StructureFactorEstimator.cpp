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
#include "test_StructureFactorEstimator.h"
#include "StructureFactorInput.h"
#include "ValidStructureFactorInput.h"
#include <MinimalParticlePool.h>
#include <MinimalWaveFunctionPool.h>
#include <MinimalHamiltonianPool.h>
#include "RandomForTest.h"
#include "GenerateRandomParticleSets.h"
#include "Utilities/ProjectData.h"
#include "Utilities/for_testing/NativeInitializerPrint.hpp"
#include "Utilities/for_testing/checkVector.hpp"
#include "type_traits/complex_help.hpp"
#include <iostream>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include "FakeRandom.h"
#include "EstimatorAppendTest.h"

namespace qmcplusplus
{

constexpr bool generate_test_data = false;

using Value = QMCTraits::ValueType;
using Real  = StructureFactorEstimator::Real;

TEST_CASE("StructureFactorEstimator::StructureFactorEstimator", "[estimators]")
{
  using Input = qmcplusplus::testing::ValidStructureFactorInput;
  Communicate& comm(*OHMMS::Controller);

  ParticleSetPool particle_pool{MinimalParticlePool::make_diamondC_1x1x1(comm)};

  ParticleSet pset_elec{*(particle_pool.getParticleSet("e"))};
  ParticleSet pset_ions{*(particle_pool.getParticleSet("ion"))};

  // NOLINTBEGIN(cppcoreguidelines-avoid-magic-numbers)
  pset_elec.R =
      ParticleSet::ParticlePos{{1.451870349, 1.381521229, 1.165202269}, {1.244515371, 1.382273176, 1.21105285},
                               {0.000459944, 1.329603408, 1.265030556}, {0.748660329, 1.63420622, 1.393637791},
                               {0.033228526, 1.391869137, 0.654413566}, {1.114198787, 1.654334594, 0.231075822},
                               {1.657151589, 0.883870516, 1.201243939}, {0.97317591, 1.245644974, 0.284564732}};
  // NOLINTEND(cppcoreguidelines-avoid-magic-numbers)

  Libxml2Document doc;
  REQUIRE(doc.parseFromString(Input::getXml(Input::valid::SKALL)));
  xmlNodePtr node = doc.getRoot();
  UPtr<StructureFactorInput> sf_in;
  sf_in = std::make_unique<StructureFactorInput>(node);
  StructureFactorEstimator sfe{
      testing::StructureFactorAccess::makeStructureFactorEstimator(*sf_in, pset_ions, pset_elec)};
  CHECK(sfe.getMyName() == "sk1");
  REQUIRE(doc.parseFromString(Input::getXml(Input::valid::SK)));
  StructureFactorEstimator default_target(StructureFactorInput(doc.getRoot()), particle_pool.getPool());
  CHECK(default_target.getNumKPoints() == sfe.getNumKPoints());
}

TEST_CASE("StructureFactorEstimator::Accumulate", "[estimators]")
{
  using Input = qmcplusplus::testing::ValidStructureFactorInput;
  Communicate& comm(*OHMMS::Controller);

  Libxml2Document doc;
  REQUIRE(doc.parseFromString(Input::getXml(Input::valid::SKALL)));
  xmlNodePtr node = doc.getRoot();
  UPtr<StructureFactorInput> sf_in;
  sf_in = std::make_unique<StructureFactorInput>(node);

  ParticleSetPool particle_pool{MinimalParticlePool::make_diamondC_1x1x1(comm)};

  ParticleSet pset_elec{*(particle_pool.getParticleSet("e"))};
  ParticleSet pset_ions{*(particle_pool.getParticleSet("ion"))};

  StructureFactorEstimator sfe{
      testing::StructureFactorAccess::makeStructureFactorEstimator(*sf_in, pset_ions, pset_elec)};

  std::vector<OperatorEstBase::MCPWalker> walkers;
  int nwalkers = 3;
  for (int iw = 0; iw < nwalkers; ++iw)
    walkers.emplace_back(8);

  // NOLINTBEGIN(cppcoreguidelines-avoid-magic-numbers)
  std::vector<ParticleSet::ParticlePos> deterministic_rs = {
      {
          {-0.5864843726, 0.7036851048, -0.3468246162},
          {-0.3687131703, -0.0850731656, 1.026543021},
          {1.690787077, 2.543056011, 2.725890636},
          {1.656631947, 1.702485442, 2.588883162},
          {0.741176188, 0.2260864824, 0.9869101048},
          {-2.001264095, 0.5528662801, 1.449588537},
          {1.242099285, 1.414998293, 2.616523981},
          {0.2022707462, 0.9160885215, 1.679067254},
      },
      {
          {0.4825870097, 2.534951687, -1.179359913},
          {0.1491553783, -0.5051442981, -2.215370893},
          {1.080871463, -1.095661044, 2.88787508},
          {4.592846394, 3.424248695, 1.041036963},
          {0.4105701745, 1.359683633, -0.3659555912},
          {0.939719677, -2.190648556, -1.105555773},
          {-0.5726982355, 1.292797208, 2.216959},
          {0.5649974346, 1.815114617, 2.27428937},
      },
      {
          {0.2357321531, -0.3780939579, -0.05520464852},
          {0.247727558, 1.035735369, 1.439867616},
          {0.5015376806, 0.2596193552, 1.314096689},
          {2.564687729, 4.015676022, 1.641964436},
          {-0.7450796366, -1.681605577, 0.8863996863},
          {-0.1126421094, -0.4667637348, 1.119995475},
          {2.070413589, -0.4000400305, 2.256533146},
          {3.036986828, 1.300868988, 1.215788841},
      },
  };
  // NOLINTEND(cppcoreguidelines-avoid-magic-numbers)

  std::vector<ParticleSet> psets =
      testing::generateRandomParticleSets(pset_elec, pset_ions, deterministic_rs, nwalkers, generate_test_data);

  auto ref_walkers = makeRefVector<OperatorEstBase::MCPWalker>(walkers);
  RefVectorWithLeader<OperatorEstBase::MCPWalker> rvwl_walkers(ref_walkers[0], ref_walkers);
  auto ref_psets = makeRefVector<ParticleSet>(psets);
  RefVectorWithLeader<ParticleSet> rvwl_psets(ref_psets[0], ref_psets);

  ProjectData test_project;

  auto wavefunction_pool =
      MinimalWaveFunctionPool::make_diamondC_1x1x1(test_project.getRuntimeOptions(), comm, particle_pool);

  TrialWaveFunction& psi(wavefunction_pool.getWaveFunction().value());
  std::vector<UPtr<TrialWaveFunction>> twfcs(nwalkers);
  for (int iw = 0; iw < nwalkers; ++iw)
    twfcs[iw] = psi.makeClone(psets[iw]);

  auto ref_wfns = convertUPtrToRefVector(twfcs);

  // These hamiltomians are just pro forma arguments needed to hold off UBSan,
  // StructureFactorEstimator never accesses into them.
  auto hamiltonian_pool = MinimalHamiltonianPool::makeHamWithEEEI(comm, particle_pool, wavefunction_pool);
  QMCHamiltonian& gold_hamiltonian(hamiltonian_pool.getHamiltonian().value());
  std::vector<UPtr<QMCHamiltonian>> hams(nwalkers);
  for (int iw = 0; iw < nwalkers; ++iw)
    hams[iw] = gold_hamiltonian.makeClone(psets[iw], ref_wfns[iw]);

  auto ref_hams = convertUPtrToRefVector(hams);
  RefVectorWithLeader<QMCHamiltonian> rvwl_hams(ref_hams[0], ref_hams);

  using QMCT = OperatorEstBase::QMCT;
  std::vector<QMCT::RealType> rng_reals(nwalkers * QMCT::DIM * 2);

  if (generate_test_data)
  {
    testing::RandomForTest<QMCT::RealType> rft;
    rft.fillVecRng(rng_reals);
    // this is not an app_log() because generate_test_data should
    // never be true for merged production code. It is only for
    // developer use when the test data must be regenerated.
    app_log() << "rng_reals = " << NativePrint(rng_reals) << '\n';
  }
  else
  {
    // NOLINTBEGIN(cppcoreguidelines-avoid-magic-numbers)
    rng_reals = {
        0.6121701598,  0.120757781,  0.1690697521, 0.3017894626, 0.4360590279, 0.8539064527,
        0.7692624927,  0.2977159917, 0.295325309,  0.3778624535, 0.149162963,  0.2090236992,
        0.02247832529, 0.6495640278, 0.4202244878, 0.6017025113, 0.2386821359, 0.7122730613,
    };
  }
  // NOLINTEND(cppcoreguidelines-avoid-magic-numbers)

  auto it_rng_reals = rng_reals.begin();

  for (ParticleSet& pset : psets)
  {
    // gcc will evaluate these iterators in the opposite of the order explicitly imposed if we naively
    // increment the iterators after each value.
    pset.R[0] = ParticleSet::PosType(*it_rng_reals, *(it_rng_reals + 1), *(it_rng_reals + 2));
    it_rng_reals += 3;
    pset.R[1] = ParticleSet::PosType(*it_rng_reals, *(it_rng_reals + 1), *(it_rng_reals + 2));
    it_rng_reals += 3;
  }


  psets[0].mw_update(rvwl_psets, false);
  // for (int iw = 0; iw < nwalkers; ++iw)
  //   updateWalker(walkers[iw], psets[iw], *(twfcs[iw]));

  CHECK(sfe.getNumKPoints() == 608);


  // NOLINTBEGIN(cppcoreguidelines-avoid-magic-numbers)
  std::remove_cv_t<std::remove_reference_t<decltype(KContainer().getKpts())>> kpoint_lists = {
      {-1, -1, -1}, {-1, 0, 0},   {0, -1, 0},   {0, 0, -1},   {0, 0, 1},    {0, 1, 0},    {1, 0, 0},    {1, 1, 1},
      {-1, -1, 0},  {-1, 0, -1},  {0, -1, -1},  {0, 1, 1},    {1, 0, 1},    {1, 1, 0},    {-2, -1, -1}, {-1, -2, -1},
      {-1, -1, -2}, {-1, 0, 1},   {-1, 1, 0},   {0, -1, 1},   {0, 1, -1},   {1, -1, 0},   {1, 0, -1},   {1, 1, 2},
      {1, 2, 1},    {2, 1, 1},    {-2, -2, -1}, {-2, -1, -2}, {-2, -1, 0},  {-2, 0, -1},  {-1, -2, -2}, {-1, -2, 0},
      {-1, -1, 1},  {-1, 0, -2},  {-1, 1, -1},  {-1, 1, 1},   {0, -2, -1},  {0, -1, -2},  {0, 1, 2},    {0, 2, 1},
      {1, -1, -1},  {1, -1, 1},   {1, 0, 2},    {1, 1, -1},   {1, 2, 0},    {1, 2, 2},    {2, 0, 1},    {2, 1, 0},
      {2, 1, 2},    {2, 2, 1},    {-2, -2, -2}, {-2, 0, 0},   {0, -2, 0},   {0, 0, -2},   {0, 0, 2},    {0, 2, 0},
      {2, 0, 0},    {2, 2, 2},    {-2, -2, 0},  {-2, 0, -2},  {0, -2, -2},  {0, 2, 2},    {2, 0, 2},    {2, 2, 0},
      {-3, -2, -2}, {-3, -1, -1}, {-2, -3, -2}, {-2, -2, -3}, {-2, 0, 1},   {-2, 1, 0},   {-1, -3, -1}, {-1, -1, -3},
      {-1, 0, 2},   {-1, 2, 0},   {0, -2, 1},   {0, -1, 2},   {0, 1, -2},   {0, 2, -1},   {1, -2, 0},   {1, 0, -2},
      {1, 1, 3},    {1, 3, 1},    {2, -1, 0},   {2, 0, -1},   {2, 2, 3},    {2, 3, 2},    {3, 1, 1},    {3, 2, 2},
      {-3, -2, -1}, {-3, -1, -2}, {-2, -3, -1}, {-2, -1, -3}, {-2, -1, 1},  {-2, 1, -1},  {-1, -3, -2}, {-1, -2, -3},
      {-1, -2, 1},  {-1, 1, -2},  {-1, 1, 2},   {-1, 2, 1},   {1, -2, -1},  {1, -1, -2},  {1, -1, 2},   {1, 2, -1},
      {1, 2, 3},    {1, 3, 2},    {2, -1, 1},   {2, 1, -1},   {2, 1, 3},    {2, 3, 1},    {3, 1, 2},    {3, 2, 1},
      {-3, -3, -2}, {-3, -2, -3}, {-3, -1, 0},  {-3, 0, -1},  {-2, -3, -3}, {-2, 1, 1},   {-1, -3, 0},  {-1, -1, 2},
      {-1, 0, -3},  {-1, 2, -1},  {0, -3, -1},  {0, -1, -3},  {0, 1, 3},    {0, 3, 1},    {1, -2, 1},   {1, 0, 3},
      {1, 1, -2},   {1, 3, 0},    {2, -1, -1},  {2, 3, 3},    {3, 0, 1},    {3, 1, 0},    {3, 2, 3},    {3, 3, 2},
      {-3, -3, -3}, {-3, -3, -1}, {-3, -2, 0},  {-3, -1, -3}, {-3, 0, -2},  {-3, 0, 0},   {-2, -3, 0},  {-2, -2, 1},
      {-2, 0, -3},  {-2, 1, -2},  {-1, -3, -3}, {-1, 2, 2},   {0, -3, -2},  {0, -3, 0},   {0, -2, -3},  {0, 0, -3},
      {0, 0, 3},    {0, 2, 3},    {0, 3, 0},    {0, 3, 2},    {1, -2, -2},  {1, 3, 3},    {2, -1, 2},   {2, 0, 3},
      {2, 2, -1},   {2, 3, 0},    {3, 0, 0},    {3, 0, 2},    {3, 1, 3},    {3, 2, 0},    {3, 3, 1},    {3, 3, 3},
      {-4, -2, -2}, {-2, -4, -2}, {-2, -2, -4}, {-2, 0, 2},   {-2, 2, 0},   {0, -2, 2},   {0, 2, -2},   {2, -2, 0},
      {2, 0, -2},   {2, 2, 4},    {2, 4, 2},    {4, 2, 2},    {-4, -3, -2}, {-4, -2, -3}, {-4, -2, -1}, {-4, -1, -2},
      {-3, -4, -2}, {-3, -2, -4}, {-3, -1, 1},  {-3, 1, -1},  {-2, -4, -3}, {-2, -4, -1}, {-2, -3, -4}, {-2, -1, -4},
      {-2, -1, 2},  {-2, 1, 2},   {-2, 2, -1},  {-2, 2, 1},   {-1, -4, -2}, {-1, -3, 1},  {-1, -2, -4}, {-1, -2, 2},
      {-1, 1, -3},  {-1, 1, 3},   {-1, 2, -2},  {-1, 3, 1},   {1, -3, -1},  {1, -2, 2},   {1, -1, -3},  {1, -1, 3},
      {1, 2, -2},   {1, 2, 4},    {1, 3, -1},   {1, 4, 2},    {2, -2, -1},  {2, -2, 1},   {2, -1, -2},  {2, 1, -2},
      {2, 1, 4},    {2, 3, 4},    {2, 4, 1},    {2, 4, 3},    {3, -1, 1},   {3, 1, -1},   {3, 2, 4},    {3, 4, 2},
      {4, 1, 2},    {4, 2, 1},    {4, 2, 3},    {4, 3, 2},    {-4, -3, -3}, {-4, -1, -1}, {-3, -4, -3}, {-3, -3, -4},
      {-3, -3, 0},  {-3, 0, -3},  {-3, 0, 1},   {-3, 1, 0},   {-1, -4, -1}, {-1, -1, -4}, {-1, 0, 3},   {-1, 3, 0},
      {0, -3, -3},  {0, -3, 1},   {0, -1, 3},   {0, 1, -3},   {0, 3, -1},   {0, 3, 3},    {1, -3, 0},   {1, 0, -3},
      {1, 1, 4},    {1, 4, 1},    {3, -1, 0},   {3, 0, -1},   {3, 0, 3},    {3, 3, 0},    {3, 3, 4},    {3, 4, 3},
      {4, 1, 1},    {4, 3, 3},    {-4, -3, -1}, {-4, -1, -3}, {-3, -4, -1}, {-3, -2, 1},  {-3, -1, -4}, {-3, 1, -2},
      {-2, -3, 1},  {-2, 1, -3},  {-1, -4, -3}, {-1, -3, -4}, {-1, 2, 3},   {-1, 3, 2},   {1, -3, -2},  {1, -2, -3},
      {1, 3, 4},    {1, 4, 3},    {2, -1, 3},   {2, 3, -1},   {3, -1, 2},   {3, 1, 4},    {3, 2, -1},   {3, 4, 1},
      {4, 1, 3},    {4, 3, 1},    {-4, -4, -3}, {-4, -3, -4}, {-4, -1, 0},  {-4, 0, -1},  {-3, -4, -4}, {-3, 1, 1},
      {-1, -4, 0},  {-1, -1, 3},  {-1, 0, -4},  {-1, 3, -1},  {0, -4, -1},  {0, -1, -4},  {0, 1, 4},    {0, 4, 1},
      {1, -3, 1},   {1, 0, 4},    {1, 1, -3},   {1, 4, 0},    {3, -1, -1},  {3, 4, 4},    {4, 0, 1},    {4, 1, 0},
      {4, 3, 4},    {4, 4, 3},    {-4, -4, -2}, {-4, -2, -4}, {-4, -2, 0},  {-4, 0, -2},  {-2, -4, -4}, {-2, -4, 0},
      {-2, -2, 2},  {-2, 0, -4},  {-2, 2, -2},  {-2, 2, 2},   {0, -4, -2},  {0, -2, -4},  {0, 2, 4},    {0, 4, 2},
      {2, -2, -2},  {2, -2, 2},   {2, 0, 4},    {2, 2, -2},   {2, 4, 0},    {2, 4, 4},    {4, 0, 2},    {4, 2, 0},
      {4, 2, 4},    {4, 4, 2},    {-4, -4, -4}, {-4, 0, 0},   {0, -4, 0},   {0, 0, -4},   {0, 0, 4},    {0, 4, 0},
      {4, 0, 0},    {4, 4, 4},    {-5, -3, -3}, {-5, -2, -2}, {-4, -4, -1}, {-4, -3, 0},  {-4, -1, -4}, {-4, 0, -3},
      {-3, -5, -3}, {-3, -4, 0},  {-3, -3, -5}, {-3, -3, 1},  {-3, 0, -4},  {-3, 0, 2},   {-3, 1, -3},  {-3, 2, 0},
      {-2, -5, -2}, {-2, -2, -5}, {-2, 0, 3},   {-2, 3, 0},   {-1, -4, -4}, {-1, 3, 3},   {0, -4, -3},  {0, -3, -4},
      {0, -3, 2},   {0, -2, 3},   {0, 2, -3},   {0, 3, -2},   {0, 3, 4},    {0, 4, 3},    {1, -3, -3},  {1, 4, 4},
      {2, -3, 0},   {2, 0, -3},   {2, 2, 5},    {2, 5, 2},    {3, -2, 0},   {3, -1, 3},   {3, 0, -2},   {3, 0, 4},
      {3, 3, -1},   {3, 3, 5},    {3, 4, 0},    {3, 5, 3},    {4, 0, 3},    {4, 1, 4},    {4, 3, 0},    {4, 4, 1},
      {5, 2, 2},    {5, 3, 3},    {-5, -3, -2}, {-5, -2, -3}, {-3, -5, -2}, {-3, -2, -5}, {-3, -1, 2},  {-3, 2, -1},
      {-2, -5, -3}, {-2, -3, -5}, {-2, 1, 3},   {-2, 3, 1},   {-1, -3, 2},  {-1, 2, -3},  {1, -2, 3},   {1, 3, -2},
      {2, -3, -1},  {2, -1, -3},  {2, 3, 5},    {2, 5, 3},    {3, -2, 1},   {3, 1, -2},   {3, 2, 5},    {3, 5, 2},
      {5, 2, 3},    {5, 3, 2},    {-5, -4, -3}, {-5, -3, -4}, {-5, -2, -1}, {-5, -1, -2}, {-4, -5, -3}, {-4, -3, -5},
      {-4, -1, 1},  {-4, 1, -1},  {-3, -5, -4}, {-3, -4, -5}, {-3, 1, 2},   {-3, 2, 1},   {-2, -5, -1}, {-2, -1, -5},
      {-2, -1, 3},  {-2, 3, -1},  {-1, -5, -2}, {-1, -4, 1},  {-1, -2, -5}, {-1, -2, 3},  {-1, 1, -4},  {-1, 1, 4},
      {-1, 3, -2},  {-1, 4, 1},   {1, -4, -1},  {1, -3, 2},   {1, -1, -4},  {1, -1, 4},   {1, 2, -3},   {1, 2, 5},
      {1, 4, -1},   {1, 5, 2},    {2, -3, 1},   {2, 1, -3},   {2, 1, 5},    {2, 5, 1},    {3, -2, -1},  {3, -1, -2},
      {3, 4, 5},    {3, 5, 4},    {4, -1, 1},   {4, 1, -1},   {4, 3, 5},    {4, 5, 3},    {5, 1, 2},    {5, 2, 1},
      {5, 3, 4},    {5, 4, 3},    {-5, -4, -4}, {-5, -4, -2}, {-5, -3, -1}, {-5, -2, -4}, {-5, -1, -3}, {-5, -1, -1},
      {-4, -5, -4}, {-4, -5, -2}, {-4, -4, -5}, {-4, -2, -5}, {-4, -2, 1},  {-4, 0, 1},   {-4, 1, -2},  {-4, 1, 0},
      {-3, -5, -1}, {-3, -2, 2},  {-3, -1, -5}, {-3, 2, -2},  {-2, -5, -4}, {-2, -4, -5}, {-2, -4, 1},  {-2, -3, 2},
      {-2, 1, -4},  {-2, 2, -3},  {-2, 2, 3},   {-2, 3, 2},   {-1, -5, -3}, {-1, -5, -1}, {-1, -3, -5}, {-1, -1, -5},
      {-1, 0, 4},   {-1, 2, 4},   {-1, 4, 0},   {-1, 4, 2},   {0, -4, 1},   {0, -1, 4},   {0, 1, -4},   {0, 4, -1},
      {1, -4, -2},  {1, -4, 0},   {1, -2, -4},  {1, 0, -4},   {1, 1, 5},    {1, 3, 5},    {1, 5, 1},    {1, 5, 3},
      {2, -3, -2},  {2, -2, -3},  {2, -2, 3},   {2, -1, 4},   {2, 3, -2},   {2, 4, -1},   {2, 4, 5},    {2, 5, 4},
      {3, -2, 2},   {3, 1, 5},    {3, 2, -2},   {3, 5, 1},    {4, -1, 0},   {4, -1, 2},   {4, 0, -1},   {4, 2, -1},
      {4, 2, 5},    {4, 4, 5},    {4, 5, 2},    {4, 5, 4},    {5, 1, 1},    {5, 1, 3},    {5, 2, 4},    {5, 3, 1},
      {5, 4, 2},    {5, 4, 4},    {-4, -4, 0},  {-4, 0, -4},  {0, -4, -4},  {0, 4, 4},    {4, 0, 4},    {4, 4, 0},
      {-5, -5, -3}, {-5, -3, -5}, {-5, -2, 0},  {-5, 0, -2},  {-3, -5, -5}, {-3, 2, 2},   {-2, -5, 0},  {-2, -2, 3},
      {-2, 0, -5},  {-2, 3, -2},  {0, -5, -2},  {0, -2, -5},  {0, 2, 5},    {0, 5, 2},    {2, -3, 2},   {2, 0, 5},
      {2, 2, -3},   {2, 5, 0},    {3, -2, -2},  {3, 5, 5},    {5, 0, 2},    {5, 2, 0},    {5, 3, 5},    {5, 5, 3},
      {-5, -5, -4}, {-5, -4, -5}, {-5, -4, -1}, {-5, -1, -4}, {-5, -1, 0},  {-5, 0, -1},  {-4, -5, -5}, {-4, -5, -1},
      {-4, -3, 1},  {-4, -1, -5}, {-4, 1, -3},  {-4, 1, 1},   {-3, -4, 1},  {-3, 1, -4},  {-1, -5, -4}, {-1, -5, 0},
      {-1, -4, -5}, {-1, -1, 4},  {-1, 0, -5},  {-1, 3, 4},   {-1, 4, -1},  {-1, 4, 3},   {0, -5, -1},  {0, -1, -5},
      {0, 1, 5},    {0, 5, 1},    {1, -4, -3},  {1, -4, 1},   {1, -3, -4},  {1, 0, 5},    {1, 1, -4},   {1, 4, 5},
      {1, 5, 0},    {1, 5, 4},    {3, -1, 4},   {3, 4, -1},   {4, -1, -1},  {4, -1, 3},   {4, 1, 5},    {4, 3, -1},
      {4, 5, 1},    {4, 5, 5},    {5, 0, 1},    {5, 1, 0},    {5, 1, 4},    {5, 4, 1},    {5, 4, 5},    {5, 5, 4},
  };
  // NOLINTEND(cppcoreguidelines-avoid-magic-numbers)

  //app_log() << "kpoint_lists = " << NativePrint(sfe.getKLists().kpts) << '\n';

  double tolerance = 0.1;
  {
    INFO("Checking kpoint_lists");
    auto check = checkVector(sfe.getKLists().getKpts(), kpoint_lists, true);
    CHECKED_ELSE(check.result) { FAIL(check.result_message); }
  }

  FakeRandom<OHMMS_PRECISION_FULL> rng;

  sfe.accumulate(ref_walkers, ref_psets, ref_wfns, ref_hams, rng);

  const auto nk = sfe.getNumKPoints();
  const auto& data = sfe.get_data();
  REQUIRE(data.size() == 8 * nk);
  Vector<Real> sfk_e_e(nk);
  Vector<std::complex<Real>> rhok_e(nk);
  const auto unpack_components = [&] {
    for (std::size_t k = 0; k < nk; ++k)
    {
      sfk_e_e[k] = data[k] + 2 * data[nk + 2 * k] + data[3 * nk + k];
      rhok_e[k] = {data[4 * nk + 2 * k] + data[6 * nk + 2 * k],
                   data[4 * nk + 2 * k + 1] + data[6 * nk + 2 * k + 1]};
    }
  };
  unpack_components();

  if constexpr (generate_test_data)
  {
    app_log() << "sfk_e_e_expected = ";
    app_log() << NativePrint(sfk_e_e) << '\n';
    app_log() << "rhok_e_expected = ";
    app_log() << NativePrint(rhok_e) << '\n';
    //    FAIL_CHECK("Test always fails when generating new test reference data.");
  }

  auto sfk_e_e_expected = StructureFactorTests::getSKElecElec<Value>();
  auto rhok_e_expected  = StructureFactorTests::getRhoKElec<Value>();

  tolerance = 1e-6;
  // With this wider tolerance we can test mixed precision against full precision.
  // 2e-6 is possible if we keep separate sets of mixed test values.
  if constexpr (std::is_same_v<RealAlias<QMCTraits::ValueType>, float>)
    tolerance = 3e-5;
  {
    INFO("In sfk_e_e test");
    auto check = checkVector(sfk_e_e_expected, sfk_e_e, true, tolerance);
    CHECKED_ELSE(check.result) { FAIL_CHECK(check.result_message); }
  }
  {
    INFO("In rhok_e test");
    auto check = checkVector(rhok_e_expected, rhok_e, true, tolerance);
    CHECKED_ELSE(check.result) { FAIL_CHECK(check.result_message); }
  }

  PooledData<Real> buffer;

  sfe.packData(buffer);

  buffer.rewind();
  Real scale_by = 2.0;
  buffer *= decltype(buffer)::value_type{scale_by};
  sfe.unpackData(buffer);

  unpack_components();
  Vector<Real> sfk_e_e_expected_scaled{sfk_e_e_expected};
  sfk_e_e_expected_scaled *= scale_by;
  Vector<std::complex<Real>> rhok_e_expected_scaled{rhok_e_expected};
  rhok_e_expected_scaled *= scale_by;
  {
    INFO("In sfk_e_e pack unpack test");
    auto check = checkVector(sfk_e_e_expected_scaled, sfk_e_e, true, tolerance);
    CHECKED_ELSE(check.result) { FAIL_CHECK(check.result_message); }
  }
  {
    INFO("In rhok_e pack unpack test");
    auto check = checkVector(rhok_e_expected_scaled, rhok_e, true, tolerance);
    CHECKED_ELSE(check.result) { FAIL_CHECK(check.result_message); }
  }
  // A reset must clear weights on crowds and non-root ranks, which are never normalized.
  for (int block = 0; block < 3; ++block)
  {
    sfe.zero();
    REQUIRE(sfe.get_walkers_weight() == 0);
    sfe.accumulate(ref_walkers, ref_psets, ref_wfns, ref_hams, rng);
    sfe.normalize(1.0 / sfe.get_walkers_weight());
    unpack_components();
    for (std::size_t k = 0; k < nk; ++k)
      CHECK(sfk_e_e[k] == Approx(sfk_e_e_expected[k] / nwalkers).epsilon(tolerance).margin(tolerance));
  }

}


TEST_CASE("StructureFactor independent Fourier moments and species cross terms", "[estimators][sfgrid][estimator_append]")
{
  if (OHMMS::Controller->rank() != 0) return;
  Lattice lattice;
  lattice.R.diagonal(2 * M_PI);
  lattice.BoxBConds = 1;
  lattice.reset();
  SimulationCell cell(lattice);
  ParticleSet particles(cell);
  particles.setName("e");
  particles.setTwist({0.25, -0.125, 0});
  particles.getSpeciesSet().addSpecies("u");
  particles.getSpeciesSet().addSpecies("d");
  particles.create({2, 1});
  particles.R = {{0, 0, 0}, {0.7, 0.2, -0.1}, {1.4, -0.3, 0.8}};
  FakeRandom<OHMMS_PRECISION_FULL> rng;
  for (const auto& parameters : {
      "<parameter name='kmax'>1.1</parameter><parameter name='include_k0'>yes</parameter>",
      "<parameter name='kpoints'>0 0 0 1 0 0 -1 0 0 9999 -1 2</parameter>"})
  {
    Libxml2Document doc;
    REQUIRE(doc.parseFromString(std::string("<estimator type='StructureFactor' name='spin_sk' writerho='yes'>") +
                               parameters + "</estimator>"));
    StructureFactorInput input(doc.getRoot());
    auto estimator = testing::StructureFactorAccess::makeStructureFactorEstimator(input, particles, particles);
    CHECK_FALSE(particles.hasSK());
    const auto nk = estimator.getNumKPoints();
    std::vector<std::array<std::complex<double>, 2>> reference(nk);
    std::vector<double> total(nk, 0);
    std::vector<std::array<std::complex<double>, 3>> pairs(nk);
    for (int block = 0; block < 3; ++block)
    {
      estimator.zero();
      for (int sample = 0; sample < 2; ++sample)
      {
        particles.R[0][0] = sample * 0.31;
        OperatorEstBase::MCPWalker walker(3);
        walker.Weight = sample ? 3.25 : 0.75;
        estimator.accumulate({walker}, {particles}, {}, {}, rng);
        if (block == 0)
        {
          for (std::size_t k = 0; k < nk; ++k)
          {
            std::array<std::complex<double>, 2> rho{};
            for (int species = 0; species < 2; ++species)
              for (int p = particles.first(species); p < particles.last(species); ++p)
              {
                const double phase = dot(estimator.getGrid().cartesian[k], StructureFactorEstimator::KPt(particles.R[p]));
                rho[species] += std::polar(1.0, phase);
              }
            reference[k][0] += walker.Weight * rho[0];
            reference[k][1] += walker.Weight * rho[1];
            total[k] += walker.Weight * std::norm(rho[0] + rho[1]);
            pairs[k][0] += walker.Weight * std::norm(rho[0]);
            pairs[k][1] += walker.Weight * std::conj(rho[0]) * rho[1];
            pairs[k][2] += walker.Weight * std::norm(rho[1]);
          }
        }
      }
      REQUIRE(estimator.get_walkers_weight() == Approx(4));
      estimator.normalize(0.25);
      const auto& data = estimator.get_data();
      REQUIRE(data.size() == 8 * nk);
      for (std::size_t k = 0; k < nk; ++k)
      {
        CHECK(data[k] == Approx(pairs[k][0].real() / 4).margin(1e-10));
        CHECK(data[nk + 2 * k] == Approx(pairs[k][1].real() / 4).margin(1e-10));
        CHECK(data[nk + 2 * k + 1] == Approx(pairs[k][1].imag() / 4).margin(1e-10));
        CHECK(data[3 * nk + k] == Approx(pairs[k][2].real() / 4).margin(1e-10));
        CHECK(data[k] + 2 * data[nk + 2 * k] + data[3 * nk + k] == Approx(total[k] / 4).margin(1e-10));
        for (int species = 0; species < 2; ++species)
        {
          const auto real = (4 + 2 * species) * nk + 2 * k;
          CHECK(std::complex<double>(data[real], data[real + 1]) ==
                ComplexApprox(reference[k][species] / 4.0).epsilon(1e-10));
        }
      }
      auto clone = estimator.spawnCrowdClone();
      CHECK(clone->get_walkers_weight() == 0);
      CHECK(clone->get_data()[0] == 0);
      CHECK(clone->get_data().data() != data.data());
      PooledData<double> packet;
      estimator.packData(packet);
      REQUIRE(packet.size() == estimator.getFullDataSize());
      packet.rewind();
      clone->unpackData(packet);
      CHECK(clone->get_data() == data);
    }
    hdf_archive file;
    REQUIRE(file.create("structure_factor_species.h5"));
    file.push("parent", true);
    const auto parent = file.group_path_as_string();
    estimator.registerOperatorEstimator(file);
    CHECK(file.group_path_as_string() == parent);
    estimator.write(file);
    estimator.write(file);
    CHECK(file.group_path_as_string() == parent);
    CHECK(file.is_dataset("spin_sk/output_metadata/kpoints"));
    const std::string version_path = "spin_sk/output_metadata/schema_version";
    const std::string twist_path = "spin_sk/output_metadata/twist";
    int version = -1;
    REQUIRE(file.readEntry(version, version_path));
    CHECK(version == 1);
    REQUIRE(file.is_dataset_of_type<double>(twist_path));
    TinyVector<double, 3> twist;
    REQUIRE(file.readEntry(twist, twist_path));
    CHECK(twist == TinyVector<double, 3>(particles.getTwist()));

    // Exercise continuation of both a new file and a version-0 mixed-precision file.
    const bool old_schema = input.has_kmax();
    if (old_schema)
    {
      file.write(0, version_path);
      REQUIRE(H5Ldelete(file.top(), twist_path.c_str(), H5P_DEFAULT) >= 0);
      file.write(TinyVector<float, 3>(particles.getTwist()), twist_path);
    }
    testing::checkCustomOutputAppend(estimator, file, {"spin_sk/species/0/0/value", "spin_sk/species/0/1/value",
        "spin_sk/species/1/1/value", "spin_sk/rho/species/0/value", "spin_sk/rho/species/1/value"});
    REQUIRE(file.readEntry(version, version_path));
    CHECK(version == (old_schema ? 0 : 1));
    const bool expected_twist_type =
        old_schema ? file.is_dataset_of_type<float>(twist_path) : file.is_dataset_of_type<double>(twist_path);
    CHECK(expected_twist_type);
    CHECK_FALSE(file.is_group("spin_sk/sofk"));
    file.pop();
    file.close();
    REQUIRE(file.open("structure_factor_species.h5"));
    const auto [power_shape, power] = testing::readAppendHistory(file, "parent/spin_sk/species/0/0/value");
    const auto [pair_shape, cross] = testing::readAppendHistory(file, "parent/spin_sk/species/0/1/value");
    const auto [rho_shape, rho] = testing::readAppendHistory(file, "parent/spin_sk/rho/species/0/value");
    CHECK(power_shape == std::vector<int>{3, static_cast<int>(nk)});
    CHECK(pair_shape == std::vector<int>{3, static_cast<int>(nk), 2});
    CHECK(rho_shape == pair_shape);
    CHECK(power[0] == Approx(pairs[0][0].real() / 4));
    CHECK(power[nk] == Approx(power[0]));
    CHECK(cross[3] == Approx(pairs[1][1].imag() / 4));
    CHECK(rho[0] == Approx(reference[0][0].real() / 4));
    CHECK(rho[2 * nk] == Approx(rho[0]));
  }
}

TEST_CASE("StructureFactor optional density and empty species do not require fixed sites or SK caches", "[estimators][sfgrid][estimator_append]")
{
  if (OHMMS::Controller->rank() != 0) return;
  Lattice lattice;
  lattice.R.diagonal(2 * M_PI);
  lattice.BoxBConds = 1;
  lattice.reset();
  SimulationCell cell(lattice);
  ParticleSet particles(cell);
  particles.getSpeciesSet().addSpecies("u");
  particles.getSpeciesSet().addSpecies("d");
  particles.create({1, 0});
  particles.R[0] = {0.2, 0.4, 0.6};
  FakeRandom<OHMMS_PRECISION_FULL> rng;
  for (const bool write_rho : {false, true})
  {
    Libxml2Document doc;
    REQUIRE(doc.parseFromString(std::string("<estimator type='StructureFactor' name='optional_sk' writerho='") +
        (write_rho ? "yes" : "no") + "'><parameter name='kpoints'>0 0 0 2 0 0</parameter></estimator>"));
    auto estimator = testing::StructureFactorAccess::makeStructureFactorEstimator(StructureFactorInput(doc.getRoot()), particles, particles);
    OperatorEstBase::MCPWalker walker(1);
    walker.Weight = 1.75;
    estimator.accumulate({walker}, {particles}, {}, {}, rng);
    estimator.normalize(1 / walker.Weight);
    const auto& data = estimator.get_data();
    REQUIRE(data.size() == (write_rho ? 16 : 8));
    CHECK(data[0] == Approx(1));
    CHECK(data[1] == Approx(1));
    CHECK(data[6] == 0);
    hdf_archive file;
    REQUIRE(file.create("structure_factor_optional_append.h5"));
    estimator.registerOperatorEstimator(file);
    estimator.write(file);
    std::vector<std::string> paths{"optional_sk/species/0/0/value", "optional_sk/species/0/1/value",
                                   "optional_sk/species/1/1/value"};
    CHECK(file.is_group("optional_sk/rho") == write_rho);
    if (write_rho)
      paths.insert(paths.end(), {"optional_sk/rho/species/0/value", "optional_sk/rho/species/1/value"});
    testing::checkCustomOutputAppend(estimator, file, paths);
  }
}

TEST_CASE("StructureFactor rejects changed lattice or species metadata", "[estimators][sfgrid]")
{
  Lattice lattice;
  lattice.R.diagonal(2 * M_PI);
  lattice.BoxBConds = 1;
  lattice.reset();
  SimulationCell cell(lattice);
  ParticleSet particles(cell), different_partition(cell);
  particles.getSpeciesSet().addSpecies("u");
  particles.getSpeciesSet().addSpecies("d");
  particles.create({2, 1});
  different_partition.create({1, 2});
  Libxml2Document doc;
  REQUIRE(doc.parseFromString("<estimator type='StructureFactor'><parameter name='kpoints'>0 0 0 1 0 0</parameter></estimator>"));
  auto estimator = testing::StructureFactorAccess::makeStructureFactorEstimator(StructureFactorInput(doc.getRoot()), particles, particles);
  OperatorEstBase::MCPWalker walker(3);
  FakeRandom<OHMMS_PRECISION_FULL> rng;
  CHECK_THROWS_AS(estimator.accumulate({walker}, {different_partition}, {}, {}, rng), std::runtime_error);
  cell.getLattice().R *= 2;
  cell.getLattice().reset();
  CHECK_THROWS_AS(estimator.accumulate({walker}, {particles}, {}, {}, rng), std::runtime_error);
}


TEST_CASE("StructureFactor independent-grid recurrence versus direct phases", "[.][structure_benchmark]")
{
  const std::array<int, 4> populations{{8, 64, 256, 1024}};
  const std::array<double, 4> cutoffs{{2, 4, 6.1, 8.1}};
  const bool verify_only = std::getenv("QMC_ESTIMATOR_BENCH_VERIFY_ONLY") != nullptr;
  for (size_t shape = 0; shape < populations.size(); ++shape)
  for (const bool species : {false, true})
  {
    const int np = populations[shape];
    Lattice lattice;
    lattice.BoxBConds = true;
    lattice.R.diagonal(2 * M_PI);
    lattice.reset();
    ParticleSetPool pool(*OHMMS::Controller);
    pool.createSimulationCellByLattice(lattice);
    auto owner = std::make_unique<ParticleSet>(pool.getSimulationCell());
    auto& particles = *owner;
    particles.setName("e");
    particles.create(species ? std::vector<int>{np / 2, np - np / 2} : std::vector<int>{np});
    auto& names = particles.getSpeciesSet();
    names.addSpecies("u");
    if (species)
      names.addSpecies("d");
    const int mass = names.addAttribute("mass");
    for (int group = 0; group < names.size(); ++group)
      names(mass, group) = 1;
    particles.resetGroups();
    for (int p = 0; p < np; ++p)
      particles.R[p] = {QMCTraits::RealType(std::fmod(0.137 * (p + 1), 1.0) * 2 * M_PI),
                         QMCTraits::RealType(std::fmod(0.237 * (p + 1), 1.0) * 2 * M_PI),
                         QMCTraits::RealType(std::fmod(0.337 * (p + 1), 1.0) * 2 * M_PI)};
    particles.update();
    pool.addParticleSet(std::move(owner));
    Libxml2Document doc;
    const std::string xml = std::string("<estimator type='StructureFactor' name='structure_benchmark' target='e' ") +
        "writerho='yes' writeionion='no'>"
        "<parameter name='kmax'>" + std::to_string(cutoffs[shape]) + "</parameter>"
        "<parameter name='include_k0'>yes</parameter></estimator>";
    REQUIRE(doc.parseFromString(xml));
    const StructureFactorInput input(doc.getRoot());
    StructureFactorEstimator direct(input, pool.getPool()), recurrence(input, pool.getPool());
    testing::StructureFactorAccess::directPhases(direct);
    OperatorEstBase::MCPWalker walker(np);
    walker.Weight = 1.25;
    FakeRandom<double> rng;
    const auto evaluate = [&](StructureFactorEstimator& estimator) {
      estimator.zero();
      estimator.accumulate({walker}, {particles}, {}, {}, rng);
    };
    evaluate(direct);
    evaluate(recurrence);
    PooledData<double> reference, measured;
    direct.packData(reference);
    recurrence.packData(measured);
    REQUIRE(reference.size() == measured.size());
    for (size_t element = 0; element < reference.size(); ++element)
      CHECK(measured[element] == Approx(reference[element]).epsilon(2e-11).margin(2e-8));
    if (verify_only)
      continue;
    const bool reverse = std::getenv("QMC_ESTIMATOR_BENCH_REVERSE") != nullptr;
    for (const bool first : {true, false})
    {
      const bool naive = first != reverse;
      auto& estimator = naive ? direct : recurrence;
      std::vector<double> times;
      for (int repeat = 0; repeat < 7; ++repeat)
      {
        const auto start = std::chrono::steady_clock::now();
        evaluate(estimator);
        times.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
      }
      std::sort(times.begin(), times.end());
      std::cout << "STRUCTURE_BENCH," << np << ',' << estimator.getNumKPoints() << ',' << (species ? 2 : 1) << ','
                << (naive ? "direct_trig" : "bounded_recurrence") << ',' << std::setprecision(9)
                << times.front() << ',' << times[3] << ',' << times.back() << '\n';
    }
  }
}

} // namespace qmcplusplus
