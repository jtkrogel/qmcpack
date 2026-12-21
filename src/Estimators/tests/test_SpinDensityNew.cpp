//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
//
// Copyright (c) 2024 QMCPACK developers.
//
// File developed by: Peter Doak, doakpw@ornl.gov, Oak Ridge National Lab
//
// File created by: Peter Doak, doakpw@ornl.gov, Oak Ridge National Lab
//////////////////////////////////////////////////////////////////////////////////////
#include <catch2/catch_test_macros.hpp>
#include "EstimatorBenchmark.h"
#include "Concurrency/OpenMP.h"
#include "Utilities/for_testing/Catch2Approx.h"

#include "SpinDensityInput.h"
#include "ValidSpinDensityInput.h"
#include "SpinDensityNew.h"
#include <boost/multiprecision/cpp_int.hpp>
#include <cfenv>
#include "RandomForTest.h"
#include "ParticleSet.h"
#include "TrialWaveFunction.h"
#include "EstimatorTesting.h"
#include "Message/UniformCommunicateError.h"

#include "OhmmsData/Libxml2Doc.h"

#include <stdio.h>
#include <sstream>

namespace qmcplusplus
{

using QMCT = QMCTraits;

namespace testing
{
/** class to preserve access control in MomentumDistribution
 */
class SpinDensityNewTests
{
public:
  static std::size_t allocatedBytes(const SpinDensityNew& estimator)
  { return estimator.data_.capacity() * sizeof(double) + estimator.queue_.capacity() * sizeof(SpinDensityNew::Entry); }
  static bool isDense(const SpinDensityNew& estimator)
  { return estimator.data_locality_ == DataLocality::crowd || estimator.dense_queue_; }

  void testCopyConstructor(const SpinDensityNew& sdn)
  {
    SpinDensityNew sdn2(sdn);

    CHECK(sdn.species_size_ == sdn2.species_size_);
    CHECK(sdn.data_ != sdn2.data_);
  }
};
} // namespace testing


void accumulateFromPsets(int ncrowds, SpinDensityNew& sdn, UPtrVector<OperatorEstBase>& crowd_sdns)
{
  const SimulationCell simulation_cell(testing::makeTestLattice());
  for (int iops = 0; iops < ncrowds; ++iops)
  {
    std::vector<OperatorEstBase::MCPWalker> walkers;
    int nwalkers = 4;
    for (int iw = 0; iw < nwalkers; ++iw)
      walkers.emplace_back(2);

    std::vector<ParticleSet> psets;

    crowd_sdns.emplace_back(sdn.spawnCrowdClone());
    SpinDensityNew& crowd_sdn = dynamic_cast<SpinDensityNew&>(*(crowd_sdns.back()));

    for (int iw = 0; iw < nwalkers; ++iw)
    {
      psets.emplace_back(simulation_cell);
      ParticleSet& pset = psets.back();
      pset.create({1, 1});
      pset.R[0] = ParticleSet::PosType(0.00000000, 0.00000000, 0.00000000);
      pset.R[1] = ParticleSet::PosType(0.68658058, 0.68658058, 0.68658058);
    }

    std::vector<TrialWaveFunction> wfns;
    std::vector<QMCHamiltonian> hams;

    auto ref_walkers = makeRefVector<OperatorEstBase::MCPWalker>(walkers);
    auto ref_psets   = makeRefVector<ParticleSet>(psets);
    auto ref_wfns    = makeRefVector<TrialWaveFunction>(wfns);
    auto ref_hams    = makeRefVector<QMCHamiltonian>(hams);

    FakeRandom<OHMMS_PRECISION_FULL> rng;

    crowd_sdn.accumulate(ref_walkers, ref_psets, ref_wfns, ref_hams, rng);
  }
}

void randomUpdateAccumulate(testing::RandomForTest<QMCT::RealType>& rft, UPtrVector<OperatorEstBase>& crowd_sdns)
{
  const SimulationCell simulation_cell(testing::makeTestLattice());
  for (auto& uptr_crowd_sdn : crowd_sdns)
  {
    std::vector<OperatorEstBase::MCPWalker> walkers;
    int nwalkers = 4;
    for (int iw = 0; iw < nwalkers; ++iw)
      walkers.emplace_back(2);

    std::vector<ParticleSet> psets;

    SpinDensityNew& crowd_sdn = dynamic_cast<SpinDensityNew&>(*(uptr_crowd_sdn));

    std::vector<QMCT::RealType> rng_reals(nwalkers * QMCT::DIM * 2);
    rft.fillVecRng(rng_reals);
    auto it_rng_reals = rng_reals.begin();
    for (int iw = 0; iw < nwalkers; ++iw)
    {
      psets.emplace_back(simulation_cell);
      ParticleSet& pset = psets.back();
      pset.create({1, 1});
      pset.R[0] = ParticleSet::PosType(*it_rng_reals, *(it_rng_reals + 1), *(it_rng_reals + 2));
      it_rng_reals += 3;
      pset.R[1] = ParticleSet::PosType(*it_rng_reals, *(it_rng_reals + 1), *(it_rng_reals + 2));
      it_rng_reals += 3;
    }

    std::vector<TrialWaveFunction> wfns;
    std::vector<QMCHamiltonian> hams;
    auto ref_walkers = makeRefVector<OperatorEstBase::MCPWalker>(walkers);
    auto ref_psets   = makeRefVector<ParticleSet>(psets);
    auto ref_wfns    = makeRefVector<TrialWaveFunction>(wfns);
    auto ref_hams    = makeRefVector<QMCHamiltonian>(hams);

    FakeRandom<OHMMS_PRECISION_FULL> rng;

    crowd_sdn.accumulate(ref_walkers, ref_psets, ref_wfns, ref_hams, rng);
  }
}

TEST_CASE("SpinDensityNew::SpinDensityNew(SPInput, Lattice, SpeciesSet)", "[estimators]")
{
  Libxml2Document doc;
  using input = testing::SpinDensityInputs;
  REQUIRE(doc.parseFromString(input::getXml(input::valid::NOCELL)));
  xmlNodePtr node = doc.getRoot();
  SpinDensityInput sdi(node);
  SpeciesSet species_set;
  int ispecies                      = species_set.addSpecies("C");
  int iattribute                    = species_set.addAttribute("membersize");
  species_set(iattribute, ispecies) = 2;
  auto lattice                      = testing::makeTestLattice();
  SpinDensityNew sdn(std::move(sdi), lattice, species_set);
  // make sure there is something in obdm's data
  using namespace testing;
  OEBAccessor oeba(sdn);
  oeba[0] = 1.0;
  SpinDensityNewTests sdnt;
  sdnt.testCopyConstructor(sdn);
}

TEST_CASE("SpinDensityNew::spawnCrowdClone()", "[estimators]")
{
  Libxml2Document doc;
  using input = testing::SpinDensityInputs;
  REQUIRE(doc.parseFromString(input::getXml(input::valid::NOCELL)));
  xmlNodePtr node = doc.getRoot();
  SpinDensityInput sdi(node);
  SpeciesSet species_set;
  int ispecies                      = species_set.addSpecies("C");
  int iattribute                    = species_set.addAttribute("membersize");
  species_set(iattribute, ispecies) = 2;
  auto lattice                      = testing::makeTestLattice();
  SpinDensityNew original(std::move(sdi), lattice, species_set);
  auto clone = original.spawnCrowdClone();
  REQUIRE(clone != nullptr);
  REQUIRE(clone.get() != &original);
  REQUIRE(dynamic_cast<decltype(&original)>(clone.get()) != nullptr);
}

TEST_CASE("SpinDensityNew::accumulate", "[estimators]")
{
  using MCPWalker = OperatorEstBase::MCPWalker;
  using QMCT      = QMCTraits;

  Libxml2Document doc;
  using input = testing::SpinDensityInputs;
  REQUIRE(doc.parseFromString(input::getXml(input::valid::GRID)));
  xmlNodePtr node = doc.getRoot();
  SpinDensityInput sdi(node);
  SpeciesSet species_set;
  int ispecies = species_set.addSpecies("u");
  ispecies     = species_set.addSpecies("d");
  CHECK(ispecies == 1);
  int iattribute             = species_set.addAttribute("membersize");
  species_set(iattribute, 0) = 1;
  species_set(iattribute, 1) = 1;

  const auto lattice = testing::makeTestLattice();
  SpinDensityNew sdn(std::move(sdi), lattice, species_set);
  std::vector<MCPWalker> walkers;
  int nwalkers = 4;
  for (int iw = 0; iw < nwalkers; ++iw)
    walkers.emplace_back(2);

  std::vector<ParticleSet> psets;

  const SimulationCell simulation_cell(lattice);
  for (int iw = 0; iw < nwalkers; ++iw)
  {
    psets.emplace_back(simulation_cell);
    ParticleSet& pset = psets.back();
    pset.create({1, 1});
    pset.R[0] = ParticleSet::PosType(0.00000000, 0.00000000, 0.00000000);
    pset.R[1] = ParticleSet::PosType(1.68658058, 1.68658058, 1.68658058);
  }

  std::vector<TrialWaveFunction> wfns;
  std::vector<QMCHamiltonian> hams;

  auto ref_walkers = makeRefVector<MCPWalker>(walkers);
  auto ref_psets   = makeRefVector<ParticleSet>(psets);
  auto ref_wfns    = makeRefVector<TrialWaveFunction>(wfns);
  auto ref_hams    = makeRefVector<QMCHamiltonian>(hams);

  FakeRandom<OHMMS_PRECISION_FULL> rng;

  sdn.accumulate(ref_walkers, ref_psets, ref_wfns, ref_hams, rng);

  auto& data_ref = sdn.get_data();
  // There should be a check that the discretization of particle locations expressed in lattice coords
  // is correct.  This just checks it hasn't changed from how it was in SpinDensity which lacked testing.
  CHECK(data_ref[555] == 4);
  CHECK(data_ref[1777] == 4);
}

TEST_CASE("SpinDensityNew rejects implicit open cell", "[estimators]")
{
  Libxml2Document doc;
  REQUIRE(doc.parseFromString(R"XML(
<estimator type="spindensity">
  <parameter name="grid">2 2 2</parameter>
  <parameter name="corner">0 0 0</parameter>
</estimator>
)XML"));
  SpinDensityInput sdi(doc.getRoot());
  SpeciesSet species_set;
  const int ispecies                = species_set.addSpecies("u");
  const int iattribute              = species_set.addAttribute("membersize");
  species_set(iattribute, ispecies) = 1;

  Lattice simulation_lattice;
  simulation_lattice.BoxBConds = false;
  simulation_lattice.R         = ParticleSet::Tensor_t(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0);
  simulation_lattice.reset();
  CHECK_THROWS_AS(SpinDensityNew(std::move(sdi), simulation_lattice, species_set), UniformCommunicateError);
}

TEST_CASE("SpinDensityNew::accumulate implicit grid follows simulation lattice", "[estimators]")
{
  using MCPWalker = OperatorEstBase::MCPWalker;

  Libxml2Document doc;
  REQUIRE(doc.parseFromString(R"XML(
<estimator type="spindensity">
  <parameter name="grid">2 2 2</parameter>
  <parameter name="corner">0.5 0 0</parameter>
</estimator>
)XML"));
  SpinDensityInput sdi(doc.getRoot());
  SpeciesSet species_set;
  const int ispecies                = species_set.addSpecies("u");
  const int iattribute              = species_set.addAttribute("membersize");
  species_set(iattribute, ispecies) = 1;

  Lattice simulation_lattice;
  simulation_lattice.BoxBConds = true;
  simulation_lattice.R         = ParticleSet::Tensor_t(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0);
  simulation_lattice.reset();
  SpinDensityNew sdn(std::move(sdi), simulation_lattice, species_set);

  std::vector<MCPWalker> walkers(1, MCPWalker(1));
  const SimulationCell simulation_cell(simulation_lattice);
  std::vector<ParticleSet> psets;
  psets.emplace_back(simulation_cell);
  psets.back().create({1});
  psets.back().R[0] = ParticleSet::PosType(0.625, 0.0, 0.0);
  std::vector<TrialWaveFunction> wfns;
  std::vector<QMCHamiltonian> hams;
  auto ref_walkers = makeRefVector<MCPWalker>(walkers);
  auto ref_psets   = makeRefVector<ParticleSet>(psets);
  auto ref_wfns    = makeRefVector<TrialWaveFunction>(wfns);
  auto ref_hams    = makeRefVector<QMCHamiltonian>(hams);
  FakeRandom<OHMMS_PRECISION_FULL> rng;

  sdn.accumulate(ref_walkers, ref_psets, ref_wfns, ref_hams, rng);

  simulation_lattice.R = ParticleSet::Tensor_t(2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0);
  simulation_lattice.reset();
  psets.back().R[0] = ParticleSet::PosType(1.25, 0.0, 0.0);
  sdn.accumulate(ref_walkers, ref_psets, ref_wfns, ref_hams, rng);

  const auto& data = sdn.get_data();
  CHECK(data[0] == 2.0);
  CHECK(std::accumulate(data.begin(), data.end(), 0.0) == 4.0);
}

TEST_CASE("SpinDensityNew::accumulate partial cell", "[estimators]")
{
  using MCPWalker = OperatorEstBase::MCPWalker;

  Libxml2Document doc;
  REQUIRE(doc.parseFromString(R"XML(
<estimator type="spindensity">
  <parameter name="grid">2 2 2</parameter>
  <parameter name="corner">0.75 0 0</parameter>
  <parameter name="cell">0.5 0 0 0 1 0 0 0 1</parameter>
</estimator>
)XML"));
  SpinDensityInput sdi(doc.getRoot());
  SpeciesSet species_set;
  const int ispecies                = species_set.addSpecies("u");
  const int iattribute              = species_set.addAttribute("membersize");
  species_set(iattribute, ispecies) = 2;

  std::vector<MCPWalker> walkers;
  walkers.emplace_back(2);
  walkers.emplace_back(2);
  walkers[0].Weight = 2.0;
  walkers[1].Weight = 3.0;

  Lattice simulation_lattice;
  simulation_lattice.BoxBConds = true;
  simulation_lattice.R         = ParticleSet::Tensor_t(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0);
  simulation_lattice.reset();
  const SimulationCell simulation_cell(simulation_lattice);
  std::vector<ParticleSet> psets;
  for (int iw = 0; iw < walkers.size(); ++iw)
  {
    psets.emplace_back(simulation_cell);
    psets.back().create({2});
  }
  psets[0].R[0] = ParticleSet::PosType(0.9, 0.25, 0.25);
  psets[0].R[1] = ParticleSet::PosType(0.1, 0.25, 0.25);
  psets[1].R[0] = ParticleSet::PosType(0.5, 0.25, 0.25);
  psets[1].R[1] = ParticleSet::PosType(1.5, 0.25, 0.25);

  std::vector<TrialWaveFunction> wfns;
  std::vector<QMCHamiltonian> hams;
  auto ref_walkers = makeRefVector<MCPWalker>(walkers);
  auto ref_psets   = makeRefVector<ParticleSet>(psets);
  auto ref_wfns    = makeRefVector<TrialWaveFunction>(wfns);
  auto ref_hams    = makeRefVector<QMCHamiltonian>(hams);
  FakeRandom<OHMMS_PRECISION_FULL> rng;

  SpinDensityNew crowd_sdn(std::move(sdi), simulation_lattice, species_set);
  crowd_sdn.accumulate(ref_walkers, ref_psets, ref_wfns, ref_hams, rng);
  const auto& crowd_data = crowd_sdn.get_data();
  CHECK(crowd_data[0] == 2.0);
  CHECK(crowd_data[4] == 2.0);
  CHECK(std::accumulate(crowd_data.begin(), crowd_data.end(), 0.0) == 8.0);
  CHECK(crowd_sdn.get_walkers_weight() == 5.0);
  crowd_sdn.normalize(1.0 / crowd_sdn.get_walkers_weight());
  CHECK(std::accumulate(crowd_data.begin(), crowd_data.end(), 0.0) == Approx(1.6));
}

TEST_CASE("SpinDensityNew::accumulate custom cell remains Cartesian after simulation lattice change", "[estimators]")
{
  using MCPWalker = OperatorEstBase::MCPWalker;

  Libxml2Document doc;
  REQUIRE(doc.parseFromString(R"XML(
<estimator type="spindensity">
  <parameter name="grid">2 2 2</parameter>
  <parameter name="corner">0.75 0 0</parameter>
  <parameter name="cell">0.5 0 0 0 1 0 0 0 1</parameter>
</estimator>
)XML"));
  SpinDensityInput sdi(doc.getRoot());
  SpeciesSet species_set;
  const int ispecies                = species_set.addSpecies("u");
  const int iattribute              = species_set.addAttribute("membersize");
  species_set(iattribute, ispecies) = 1;

  Lattice simulation_lattice;
  simulation_lattice.BoxBConds = true;
  simulation_lattice.R         = ParticleSet::Tensor_t(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0);
  simulation_lattice.reset();
  SpinDensityNew sdn(std::move(sdi), simulation_lattice, species_set);

  simulation_lattice.R = ParticleSet::Tensor_t(2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0);
  simulation_lattice.reset();
  const SimulationCell simulation_cell(simulation_lattice);
  std::vector<MCPWalker> walkers(1, MCPWalker(1));
  std::vector<ParticleSet> psets;
  psets.emplace_back(simulation_cell);
  psets.back().create({1});
  psets.back().R[0] = ParticleSet::PosType(1.1, 0.25, 0.25);
  std::vector<TrialWaveFunction> wfns;
  std::vector<QMCHamiltonian> hams;
  auto ref_walkers = makeRefVector<MCPWalker>(walkers);
  auto ref_psets   = makeRefVector<ParticleSet>(psets);
  auto ref_wfns    = makeRefVector<TrialWaveFunction>(wfns);
  auto ref_hams    = makeRefVector<QMCHamiltonian>(hams);
  FakeRandom<OHMMS_PRECISION_FULL> rng;

  sdn.accumulate(ref_walkers, ref_psets, ref_wfns, ref_hams, rng);
  const auto& data = sdn.get_data();
  CHECK(data[4] == 1.0);
  CHECK(std::accumulate(data.begin(), data.end(), 0.0) == 2.0);
}

TEST_CASE("SpinDensityNew folds a commensurate supercell", "[estimators]")
{
  using MCPWalker = OperatorEstBase::MCPWalker;

  Libxml2Document doc;
  REQUIRE(doc.parseFromString(R"XML(
<estimator type="spindensity">
  <parameter name="grid">2 2 2</parameter>
  <parameter name="corner">0 0 0</parameter>
  <parameter name="cell">1 0 0 0 1 0 0 0 1</parameter>
  <parameter name="folding">yes</parameter>
</estimator>
)XML"));
  SpinDensityInput sdi(doc.getRoot());
  SpeciesSet species_set;
  const int ispecies                = species_set.addSpecies("u");
  const int iattribute              = species_set.addAttribute("membersize");
  species_set(iattribute, ispecies) = 8;

  Lattice simulation_lattice;
  simulation_lattice.BoxBConds = true;
  simulation_lattice.R         = ParticleSet::Tensor_t(2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 1.0);
  simulation_lattice.reset();
  SpinDensityNew sdn(std::move(sdi), simulation_lattice, species_set);

  std::vector<MCPWalker> walkers(1, MCPWalker(8));
  walkers[0].Weight = 1.25;
  const SimulationCell simulation_cell(simulation_lattice);
  std::vector<ParticleSet> psets;
  psets.emplace_back(simulation_cell);
  psets.back().create({8});
  psets.back().R[0] = ParticleSet::PosType(0.75, 0.25, 0.25);
  psets.back().R[1] = ParticleSet::PosType(1.75, 0.25, 0.25);
  psets.back().R[2] = ParticleSet::PosType(0.75, 1.25, 0.25);
  psets.back().R[3] = ParticleSet::PosType(1.75, 1.25, 0.25);
  psets.back().R[4] = ParticleSet::PosType(0.0, 0.5, 0.5);
  psets.back().R[5] = ParticleSet::PosType(1.0, 0.5, 0.5);
  psets.back().R[6] = ParticleSet::PosType(0.0, 1.5, 0.5);
  psets.back().R[7] = ParticleSet::PosType(1.0, 1.5, 0.5);

  std::vector<TrialWaveFunction> wfns;
  std::vector<QMCHamiltonian> hams;
  auto ref_walkers = makeRefVector<MCPWalker>(walkers);
  auto ref_psets   = makeRefVector<ParticleSet>(psets);
  auto ref_wfns    = makeRefVector<TrialWaveFunction>(wfns);
  auto ref_hams    = makeRefVector<QMCHamiltonian>(hams);
  FakeRandom<OHMMS_PRECISION_FULL> rng;

  sdn.accumulate(ref_walkers, ref_psets, ref_wfns, ref_hams, rng);
  const auto& data = sdn.get_data();
  CHECK(data[3] == Approx(5.0));
  CHECK(data[4] == Approx(5.0));
  CHECK(std::accumulate(data.begin(), data.end(), 0.0) == Approx(20.0));

  std::vector<QMCT::PosType> reduced_positions;
  for (const ParticleSet& pset : psets)
    for (const QMCT::PosType& position : pset.R)
      reduced_positions.push_back(simulation_lattice.toUnit(position));

  simulation_lattice.R = ParticleSet::Tensor_t(4.0, 0.0, 0.0, 1.0, 3.0, 0.0, 0.0, 0.0, 1.0);
  simulation_lattice.reset();
  for (int p = 0; p < psets.back().getTotalNum(); ++p)
    psets.back().R[p] = simulation_lattice.toCart(reduced_positions[p]);

  sdn.accumulate(ref_walkers, ref_psets, ref_wfns, ref_hams, rng);
  CHECK(data[3] == Approx(10.0));
  CHECK(data[4] == Approx(10.0));
  CHECK(std::accumulate(data.begin(), data.end(), 0.0) == Approx(40.0));
}

TEST_CASE("SpinDensityNew folds custom-cell boundaries", "[estimators]")
{
  using MCPWalker = OperatorEstBase::MCPWalker;

  Libxml2Document doc;
  REQUIRE(doc.parseFromString(R"XML(
<estimator type="spindensity">
  <parameter name="grid">2 2 2</parameter>
  <parameter name="corner">0 0 0</parameter>
  <parameter name="cell">0.7 0 0 0 1 0 0 0 1</parameter>
  <parameter name="folding">yes</parameter>
</estimator>
)XML"));
  SpinDensityInput sdi(doc.getRoot());
  SpeciesSet species_set;
  const int ispecies                = species_set.addSpecies("u");
  const int iattribute              = species_set.addAttribute("membersize");
  species_set(iattribute, ispecies) = 2;

  Lattice simulation_lattice;
  simulation_lattice.BoxBConds = true;
  simulation_lattice.R         = Lattice::Tensor_t(1.4, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0);
  simulation_lattice.reset();
  SpinDensityNew sdn(std::move(sdi), simulation_lattice, species_set);

  std::vector<MCPWalker> walkers(1, MCPWalker(2));
  const SimulationCell simulation_cell(simulation_lattice);
  std::vector<ParticleSet> psets;
  psets.emplace_back(simulation_cell);
  psets.back().create({2});
  psets.back().R[0] = ParticleSet::PosType(0.7, 0.25, 0.25);
  psets.back().R[1] = ParticleSet::PosType(0.6999, 0.25, 0.25);
  std::vector<TrialWaveFunction> wfns;
  std::vector<QMCHamiltonian> hams;
  auto ref_walkers = makeRefVector<MCPWalker>(walkers);
  auto ref_psets   = makeRefVector<ParticleSet>(psets);
  auto ref_wfns    = makeRefVector<TrialWaveFunction>(wfns);
  auto ref_hams    = makeRefVector<QMCHamiltonian>(hams);
  FakeRandom<OHMMS_PRECISION_FULL> rng;

  sdn.accumulate(ref_walkers, ref_psets, ref_wfns, ref_hams, rng);
  const auto& data = sdn.get_data();
  // In mixed precision float(0.7) lies below the full-double face at 0.7.
  // Classification follows the stored coordinate, without a fuzzy wrap band.
  const double on_or_above = double(psets.back().R[0][0]) >= 0.7 ? 1 : 0;
  CHECK(data[0] == on_or_above);
  CHECK(data[4] == 2 - on_or_above);
  CHECK(std::accumulate(data.begin(), data.end(), 0.0) == 4.0);
}

TEST_CASE("SpinDensityNew rejects invalid folding geometries", "[estimators]")
{
  const std::string folding_input = R"XML(
<estimator type="spindensity">
  <parameter name="grid">2 2 2</parameter>
  <parameter name="corner">0 0 0</parameter>
  <parameter name="cell">1 0 0 0 1 0 0 0 1</parameter>
  <parameter name="folding">yes</parameter>
</estimator>
)XML";

  SpeciesSet species_set;
  const int ispecies                = species_set.addSpecies("u");
  const int iattribute              = species_set.addAttribute("membersize");
  species_set(iattribute, ispecies) = 1;

  SECTION("noncommensurate simulation cell")
  {
    Libxml2Document doc;
    REQUIRE(doc.parseFromString(folding_input));
    SpinDensityInput sdi(doc.getRoot());
    Lattice simulation_lattice;
    simulation_lattice.BoxBConds = true;
    simulation_lattice.R         = ParticleSet::Tensor_t(1.5, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0);
    simulation_lattice.reset();
    CHECK_THROWS_AS(SpinDensityNew(std::move(sdi), simulation_lattice, species_set), UniformCommunicateError);
  }

  SECTION("open simulation cell")
  {
    Libxml2Document doc;
    REQUIRE(doc.parseFromString(folding_input));
    SpinDensityInput sdi(doc.getRoot());
    Lattice simulation_lattice;
    simulation_lattice.BoxBConds = false;
    simulation_lattice.R         = ParticleSet::Tensor_t(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0);
    simulation_lattice.reset();
    CHECK_THROWS_AS(SpinDensityNew(std::move(sdi), simulation_lattice, species_set), UniformCommunicateError);
  }
}

TEST_CASE("SpinDensityNew::accumulate open finite cell", "[estimators]")
{
  using MCPWalker = OperatorEstBase::MCPWalker;

  Libxml2Document doc;
  REQUIRE(doc.parseFromString(R"XML(
<estimator type="spindensity">
  <parameter name="grid">2 2 2</parameter>
  <parameter name="corner">0 0 0</parameter>
  <parameter name="cell">0.5 0 0 0 0.5 0 0 0 0.5</parameter>
</estimator>
)XML"));
  SpinDensityInput sdi(doc.getRoot());
  SpeciesSet species_set;
  const int ispecies                = species_set.addSpecies("u");
  const int iattribute              = species_set.addAttribute("membersize");
  species_set(iattribute, ispecies) = 2;

  Lattice simulation_lattice;
  simulation_lattice.BoxBConds = false;
  simulation_lattice.R         = ParticleSet::Tensor_t(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0);
  simulation_lattice.reset();
  SpinDensityNew sdn(std::move(sdi), simulation_lattice, species_set);

  std::vector<MCPWalker> walkers;
  walkers.emplace_back(2);
  walkers[0].Weight = 2.0;
  const SimulationCell simulation_cell(simulation_lattice);
  std::vector<ParticleSet> psets;
  psets.emplace_back(simulation_cell);
  psets.back().create({2});
  psets[0].R[0] = ParticleSet::PosType(0.25, 0.25, 0.25);
  psets[0].R[1] = ParticleSet::PosType(1.25, 0.25, 0.25);

  std::vector<TrialWaveFunction> wfns;
  std::vector<QMCHamiltonian> hams;
  auto ref_walkers = makeRefVector<MCPWalker>(walkers);
  auto ref_psets   = makeRefVector<ParticleSet>(psets);
  auto ref_wfns    = makeRefVector<TrialWaveFunction>(wfns);
  auto ref_hams    = makeRefVector<QMCHamiltonian>(hams);
  FakeRandom<OHMMS_PRECISION_FULL> rng;

  sdn.accumulate(ref_walkers, ref_psets, ref_wfns, ref_hams, rng);
  const auto& data = sdn.get_data();
  CHECK(data[7] == 2.0);
  CHECK(std::accumulate(data.begin(), data.end(), 0.0) == 4.0);
  CHECK(sdn.get_walkers_weight() == 2.0);
  sdn.normalize(1.0 / sdn.get_walkers_weight());
  CHECK(std::accumulate(data.begin(), data.end(), 0.0) == 2.0);
}

TEST_CASE("SpinDensityNew::collect(DataLocality::crowd)", "[estimators]")
{
  {
    using MCPWalker = OperatorEstBase::MCPWalker;
    using QMCT      = QMCTraits;

    Libxml2Document doc;
    using input = testing::SpinDensityInputs;
    REQUIRE(doc.parseFromString(input::getXml(input::valid::GRID)));
    xmlNodePtr node = doc.getRoot();
    SpinDensityInput sdi(node);
    SpeciesSet species_set;
    int ispecies = species_set.addSpecies("u");
    ispecies     = species_set.addSpecies("d");
    CHECK(ispecies == 1);
    int iattribute             = species_set.addAttribute("membersize");
    species_set(iattribute, 0) = 1;
    species_set(iattribute, 1) = 1;

    const auto lattice = testing::makeTestLattice();
    SpinDensityNew sdn(std::move(sdi), lattice, species_set);

    UPtrVector<OperatorEstBase> crowd_sdns;
    int ncrowds = 2;

    accumulateFromPsets(ncrowds, sdn, crowd_sdns);

    RefVector<OperatorEstBase> crowd_oeb_refs = convertUPtrToRefVector(crowd_sdns);
    sdn.collect(crowd_oeb_refs);

    auto& data_ref = sdn.get_data();
    // There should be a check that the discretization of particle locations expressed in lattice coords
    // is correct.  This just checks it hasn't changed from how it was in SpinDensity which lacked testing.
    CHECK(data_ref[555] == 4 * ncrowds);
    CHECK(data_ref[1666] == 4 * ncrowds);
  }
}

TEST_CASE("SpinDensityNew::collect(DataLocality::rank)", "[estimators]")
{
  {
    using MCPWalker = OperatorEstBase::MCPWalker;
    using QMCT      = QMCTraits;

    Libxml2Document doc;
    using input = testing::SpinDensityInputs;
    REQUIRE(doc.parseFromString(input::getXml(input::valid::GRID)));
    xmlNodePtr node = doc.getRoot();
    SpinDensityInput sdi(node);
    SpeciesSet species_set;
    int ispecies = species_set.addSpecies("u");
    ispecies     = species_set.addSpecies("d");
    CHECK(ispecies == 1);
    int iattribute             = species_set.addAttribute("membersize");
    species_set(iattribute, 0) = 1;
    species_set(iattribute, 1) = 1;

    auto lattice = testing::makeTestLattice();
    SpinDensityNew sdn(std::move(sdi), lattice, species_set, DataLocality::rank);

    UPtrVector<OperatorEstBase> crowd_sdns;
    int ncrowds = 2;

    accumulateFromPsets(ncrowds, sdn, crowd_sdns);

    RefVector<OperatorEstBase> crowd_oeb_refs = convertUPtrToRefVector(crowd_sdns);
    sdn.collect(crowd_oeb_refs);

    auto& data_ref = sdn.get_data();
    // There should be a check that the discretization of particle locations expressed in lattice coords
    // is correct.  This just checks it hasn't changed from how it was in SpinDensity which lacked testing.
    CHECK(data_ref[555] == 4 * ncrowds);
    CHECK(data_ref[1666] == 4 * ncrowds);
  }
}

TEST_CASE("SpinDensityNew algorithm comparison", "[estimators]")
{
  using MCPWalker = OperatorEstBase::MCPWalker;
  using QMCT      = QMCTraits;

  Libxml2Document doc;
  using input = testing::SpinDensityInputs;
  REQUIRE(doc.parseFromString(input::getXml(input::valid::GRID)));
  xmlNodePtr node = doc.getRoot();
  SpinDensityInput sdi(node);
  SpeciesSet species_set;
  int ispecies = species_set.addSpecies("u");
  ispecies     = species_set.addSpecies("d");
  CHECK(ispecies == 1);
  int iattribute             = species_set.addAttribute("membersize");
  species_set(iattribute, 0) = 1;
  species_set(iattribute, 1) = 1;

  SpinDensityInput sdi_copy = sdi;

  int ncrowds = 3;
  int nsteps  = 4;

  const auto lattice = testing::makeTestLattice();
  SpinDensityNew sdn_rank(std::move(sdi), lattice, species_set, DataLocality::rank);
  UPtrVector<OperatorEstBase> crowd_sdns_rank;
  accumulateFromPsets(ncrowds, sdn_rank, crowd_sdns_rank);
  testing::RandomForTest<QMCT::RealType> rng_for_test_rank;
  for (int i = 0; i < nsteps; ++i)
    randomUpdateAccumulate(rng_for_test_rank, crowd_sdns_rank);
  RefVector<OperatorEstBase> crowd_oeb_refs_rank = convertUPtrToRefVector(crowd_sdns_rank);
  sdn_rank.collect(crowd_oeb_refs_rank);
  auto& data_ref_rank = sdn_rank.get_data();

  SpinDensityNew sdn_crowd(std::move(sdi), lattice, species_set, DataLocality::crowd);
  UPtrVector<OperatorEstBase> crowd_sdns_crowd;
  accumulateFromPsets(ncrowds, sdn_crowd, crowd_sdns_crowd);
  testing::RandomForTest<QMCT::RealType> rng_for_test_crowd;
  for (int i = 0; i < nsteps; ++i)
    randomUpdateAccumulate(rng_for_test_crowd, crowd_sdns_crowd);
  RefVector<OperatorEstBase> crowd_oeb_refs_crowd = convertUPtrToRefVector(crowd_sdns_crowd);
  sdn_crowd.collect(crowd_oeb_refs_crowd);
  auto& data_ref_crowd = sdn_crowd.get_data();

  for (size_t i = 0; i < data_ref_rank.size(); ++i)
  {
    if (data_ref_crowd[i] != data_ref_rank[i])
      FAIL_CHECK("crowd local " << data_ref_crowd[i] << " != rank local " << data_ref_rank[i] << " at index " << i);
  }
}


TEST_CASE("SpinDensity sparse crowds preserve walker normalization and bound queue memory", "[estimators][rectilinear]")
{
  Lattice lattice;
  lattice.R.diagonal(1);
  lattice.BoxBConds = 0;
  lattice.reset();
  SimulationCell cell(lattice);
  ParticleSet particles(cell);
  particles.create({2});
  SpeciesSet species;
  species.addSpecies("u");
  species(species.addAttribute("membersize"), 0) = 2;
  FakeRandom<OHMMS_PRECISION_FULL> rng;
  for (const auto grid : {"2 2 2", "20 20 20"})
  {
    Libxml2Document doc;
    REQUIRE(doc.parseFromString(std::string("<estimator type='spindensity' save_memory='yes'><parameter name='grid'>") +
          grid + "</parameter><parameter name='cell'>1 0 0 0 1 0 0 0 1</parameter>"
          "<parameter name='corner'>0 0 0</parameter></estimator>"));
    SpinDensityNew rank(SpinDensityInput(doc.getRoot()), lattice, species);
    REQUIRE(rank.get_data_locality() == DataLocality::rank);
    auto crowd = rank.spawnCrowdClone();
    REQUIRE(crowd->get_data_locality() == DataLocality::queue);
    RefVector<OperatorEstBase> refs{*crowd};
    OperatorEstBase::MCPWalker walker(2);
    for (int block = 0; block < 3; ++block)
    {
      crowd->startBlock(8);
      for (int sample = 0; sample < 8; ++sample)
      {
        walker.Weight = 2;
        particles.R[0] = {0.25, 0.25, 0.25};
        particles.R[1] = {0.75, 0.75, 0.75};
        crowd->accumulate({walker}, {particles}, {}, {}, rng);
      }
      walker.Weight = 3;
      particles.R[0] = {2, 2, 2};
      particles.R[1] = {-1, -1, -1};
      crowd->accumulate({walker}, {particles}, {}, {}, rng);
      rank.collect(refs);
      rank.zero(refs);
      CHECK(rank.get_walkers_weight() == Approx(19));
      rank.normalize(1.0 / rank.get_walkers_weight());
      CHECK(std::accumulate(rank.get_data().begin(), rank.get_data().end(), 0.0) == Approx(64.0 / 19));
      CHECK(crowd->get_walkers_weight() == 0);
      rank.zero();
    }
  }
}

TEST_CASE("Rectilinear implicit cells wrap only periodic axes and avoid upper-bin overflow", "[estimators][rectilinear]")
{
  Libxml2Document doc;
  REQUIRE(doc.parseFromString("<estimator type='spindensity'><parameter name='grid'>2 2 2</parameter></estimator>"));
  Lattice lattice;
  lattice.R.diagonal(1);
  lattice.BoxBConds = {1, 1, 0};
  lattice.reset();
  RectilinearGrid grid(SpinDensityInput(doc.getRoot()), lattice);
  const auto bounds = grid.makeBounds();
  CHECK(grid.index({-1e-30, 0.25, 0.25}, bounds) == std::optional<std::size_t>(4));
  CHECK(grid.index({2.75, 0.25, 0.25}, bounds) == std::optional<std::size_t>(4));
  CHECK_FALSE(grid.index({0.25, 0.25, 1.25}, bounds));
  CHECK_FALSE(grid.index({0.25, 0.25, -1e-10}, bounds));
}

TEST_CASE("SpinDensity rejects a same-size change in species partition", "[estimators][rectilinear]")
{
  Lattice lattice;
  lattice.R.diagonal(1);
  lattice.BoxBConds = 1;
  lattice.reset();
  SimulationCell cell(lattice);
  ParticleSet particles(cell);
  particles.create({1, 2});
  SpeciesSet species;
  species.addSpecies("u");
  species.addSpecies("d");
  const int members = species.addAttribute("membersize");
  species(members, 0) = 2;
  species(members, 1) = 1;
  Libxml2Document doc;
  REQUIRE(doc.parseFromString("<estimator type='spindensity'><parameter name='grid'>2 2 2</parameter></estimator>"));
  SpinDensityNew estimator(SpinDensityInput(doc.getRoot()), lattice, species);
  OperatorEstBase::MCPWalker walker(3);
  FakeRandom<OHMMS_PRECISION_FULL> rng;
  CHECK_THROWS_AS(estimator.accumulate({walker}, {particles}, {}, {}, rng), std::runtime_error);
}


TEST_CASE("SpinDensity dense and bounded queues first growth and steady state", "[.][spin_benchmark]")
{
  namespace bench = testing::benchmark;
  const std::array<std::array<int, 4>, 3> shapes{{{{8, 4, 64, 1}}, {{64, 32, 16, 8}}, {{256, 32, 32, 16}}}};
  const int threads = omp_get_max_threads();
  REQUIRE(threads >= 1);
  for (int shape = 0; shape < shapes.size(); ++shape)
  {
    if (bench::selectedCase() >= 0 && shape != bench::selectedCase()) continue;
    const auto [np, nw, grid, steps] = shapes[shape];
    Lattice lattice;
    lattice.BoxBConds = false;
    lattice.R.diagonal(1);
    lattice.reset();
    const SimulationCell cell(lattice);
    ParticleSet particles(cell);
    particles.setName("e");
    particles.create({np / 2, np - np / 2});
    auto& species = particles.getSpeciesSet();
    species.addSpecies("u"); species.addSpecies("d");
    std::vector<double> reference(3 * grid * grid * grid);
    for (int p = 0; p < np; ++p)
    {
      const int ix = (7 * p + 1) % grid, iy = (3 * p + 2) % grid, iz = (5 * p + 3) % grid;
      particles.R[p] = {(ix + 0.5) / grid, (iy + 0.5) / grid, (iz + 0.5) / grid};
      if (p % 13 == 0) particles.R[p][0] = -0.25;
      else
      {
        reference[(p >= np / 2 ? grid * grid * grid : 0) + ix * grid * grid + iy * grid + iz] += 1;
        reference[2 * grid * grid * grid + ix * grid * grid + iy * grid + iz] += 1;
      }
    }
    particles.resetGroups();
    particles.update();
    std::vector<OperatorEstBase::MCPWalker> walkers;
    RefVector<ParticleSet> states;
    double weight = 0;
    for (int w = 0; w < nw; ++w)
    {
      walkers.emplace_back(np); walkers.back().Weight = 1 + 0.25 * (w % 5);
      weight += walkers.back().Weight; states.emplace_back(particles);
    }
    auto walker_refs = makeRefVector<OperatorEstBase::MCPWalker>(walkers);
    Libxml2Document doc;
    REQUIRE(doc.parseFromString("<estimator type='SpinDensity' name='bench'><parameter name='grid'>" +
        std::to_string(grid) + " " + std::to_string(grid) + " " + std::to_string(grid) + "</parameter><parameter name='cell'>1 0 0 0 1 0 0 0 1</parameter>"
        "<parameter name='corner'>0 0 0</parameter></estimator>"));
    for (const bool first : {true, false})
    {
      const bool sparse = first != bench::reverse();
      const std::string path = sparse ? "queue" : "dense";
      if (bench::mode() != "both" && bench::mode() != path) continue;
      SpinDensityNew rank(SpinDensityInput(doc.getRoot()), lattice, species,
                          sparse ? DataLocality::rank : DataLocality::crowd);
      UPtrVector<OperatorEstBase> crowds;
      RefVector<OperatorEstBase> refs;
      std::vector<int> observed(threads, -1);
      auto fresh = [&]() {
        refs.clear(); crowds.clear();
        for (int t = 0; t < threads; ++t) { crowds.push_back(rank.spawnCrowdClone()); refs.emplace_back(*crowds.back()); }
      };
      auto accumulate = [&]() {
#pragma omp parallel num_threads(threads)
        {
          const int t = omp_get_thread_num();
          observed[t] = t;
          FakeRandom<double> rng;
#pragma omp barrier
          for (int step = 0; step < steps; ++step)
            crowds[t]->accumulate(walker_refs, states, {}, {}, rng);
        }
      };
      auto check = [&]() {
        rank.zero(); rank.collect(refs);
        CHECK(rank.get_walkers_weight() == weight * steps * threads);
        REQUIRE(rank.get_data().size() == reference.size());
        for (size_t point = 0; point < reference.size(); ++point)
          if (rank.get_data()[point] != reference[point] * weight * steps * threads)
            FAIL_CHECK("Spin benchmark scalar occupancy mismatch at " << point);
        for (int t = 0; t < threads; ++t) CHECK(observed[t] == t);
      };
      const auto growth = bench::measure(fresh, [&]() { for (auto& crowd : crowds) crowd->startBlock(steps); accumulate(); });
      check();
      auto clear = [&]() { rank.zero(); for (auto& crowd : crowds) { crowd->zero(); crowd->startBlock(steps); } };
      const auto steady = bench::measure(clear, accumulate);
      check();
      const auto collect = bench::measure([&]() { clear(); accumulate(); }, [&]() {
        rank.zero(); rank.collect(refs); rank.zero(refs);
      });
      CHECK(rank.get_walkers_weight() == weight * steps * threads);
      for (const OperatorEstBase& crowd : refs) CHECK(crowd.get_walkers_weight() == 0);
      std::size_t allocated = 0;
      bool converted = false;
      for (const auto& erased : crowds)
      {
        const auto& crowd = dynamic_cast<const SpinDensityNew&>(*erased);
        allocated += testing::SpinDensityNewTests::allocatedBytes(crowd);
        converted = converted || testing::SpinDensityNewTests::isDense(crowd);
      }
      bench::print("SPIN_BENCH", shape, path + "_first_start_accumulate", growth, allocated);
      bench::print("SPIN_BENCH", shape, path + "_steady_accumulate", steady, allocated);
      bench::print("SPIN_BENCH", shape, path + "_collect_reset", collect, allocated);
      if (!bench::verifyOnly()) std::cout << "SPIN_SHAPE," << shape << ',' << np << ',' << nw << ',' << grid
          << ',' << steps << ',' << threads << ',' << path << ',' << converted << ',' << reference.size() * sizeof(double) << '\n';
    }
  }
}


TEST_CASE("Folded rectilinear cells preserve adjacent native coordinates at half-open faces", "[estimators][rectilinear][rectilinear_faces]")
{
  using Native = QMCTraits::RealType;
  for (const bool skew : {false, true})
  for (const bool shifted : {false, true})
  {
    CAPTURE(skew, shifted);
    Lattice primitive;
    primitive.BoxBConds = true;
    primitive.R = Lattice::Tensor_t(1, skew ? 0.25 : 0, 0, 0, 1, skew ? 0.25 : 0, 0, 0, 1);
    primitive.reset();
    Lattice simulation;
    simulation.BoxBConds = true; simulation.R = 2 * primitive.R; simulation.reset();
    const RectilinearGrid::Position corner = shifted ? RectilinearGrid::Position(0.25, 0.125, 0.25) : RectilinearGrid::Position(0);
    Libxml2Document doc;
    REQUIRE(doc.parseFromString(std::string("<estimator type='SpinDensity'><parameter name='grid'>4 4 4</parameter>") +
        "<parameter name='cell'>" + (skew ? "1 .25 0 0 1 .25 0 0 1" : "1 0 0 0 1 0 0 0 1") +
        "</parameter><parameter name='corner'>" + (shifted ? ".25 .125 .25" : "0 0 0") +
        "</parameter><parameter name='folding'>yes</parameter></estimator>"));
    RectilinearGrid grid(SpinDensityInput(doc.getRoot()), simulation);
    const auto bounds = grid.makeBounds();
    for (const int image : {-1, 0, 1, 2})
    {
      auto point = corner + RectilinearGrid::Position(primitive.toCart(RectilinearGrid::Position(double(image), 0.375, 0.375)));
      const Native face = point[0];
      CHECK(grid.index(point, bounds) == std::optional<std::size_t>(5));
      // At zero use the explicit 1e-30 displacements below; the smallest
      // subnormal can underflow in an intermediate lattice transformation.
      if (face == 0) continue;
      point[0] = std::nextafter(face, -qmcplusplus::numeric_limits<Native>::infinity());
      CHECK(grid.index(point, bounds) == std::optional<std::size_t>(53));
      point[0] = std::nextafter(face, qmcplusplus::numeric_limits<Native>::infinity());
      CHECK(grid.index(point, bounds) == std::optional<std::size_t>(5));
    }
    // A representable negative displacement is below the face even when
    // adding one to its fractional remainder would round to exactly one.
    if (!shifted)
    {
      auto point = RectilinearGrid::Position(primitive.toCart(RectilinearGrid::Position(0, 0.375, 0.375)));
      point[0] = Native(-1e-30);
      CHECK(grid.index(point, bounds) == std::optional<std::size_t>(53));
      point[0] = Native(1e-30);
      CHECK(grid.index(point, bounds) == std::optional<std::size_t>(5));
    }
  }
}

TEST_CASE("Folding commensurability uses full-precision cell arithmetic", "[estimators][rectilinear][rectilinear_faces]")
{
  Libxml2Document doc;
  REQUIRE(doc.parseFromString("<estimator type='SpinDensity'><parameter name='grid'>2 2 2</parameter>"
      "<parameter name='cell'>1 0 0 0 1 0 0 0 1</parameter><parameter name='corner'>0 0 0</parameter>"
      "<parameter name='folding'>yes</parameter></estimator>"));
  for (const double mismatch : {1e-6, 1e-10})
  {
    Lattice simulation;
    simulation.BoxBConds = true; simulation.R.diagonal(2); simulation.R(0, 0) += mismatch; simulation.reset();
    CHECK_THROWS_AS(RectilinearGrid(SpinDensityInput(doc.getRoot()), simulation), UniformCommunicateError);
  }
  Lattice primitive;
  primitive.BoxBConds = true;
  primitive.R = Lattice::Tensor_t(0.7, 0.13, 0.04, 0.1, 0.9, -0.05, 0.02, 0.11, 1.2);
  primitive.reset();
  Lattice simulation;
  simulation.BoxBConds = true;
  simulation.R = dot(Lattice::Tensor_t(2, 1, 0, 0, 3, 1, 0, 0, 2), primitive.R); simulation.reset();
  REQUIRE(doc.parseFromString("<estimator type='SpinDensity'><parameter name='grid'>2 2 2</parameter>"
      "<parameter name='cell'>.7 .13 .04 .1 .9 -.05 .02 .11 1.2</parameter><parameter name='corner'>0 0 0</parameter>"
      "<parameter name='folding'>yes</parameter></estimator>"));
  CHECK_NOTHROW(RectilinearGrid(SpinDensityInput(doc.getRoot()), simulation));
}


TEST_CASE("Folded face precision scratch is independent across actual threads", "[estimators][rectilinear_faces][operator_contract]")
{
  Lattice lattice; lattice.BoxBConds = true; lattice.R.diagonal(2); lattice.reset();
  Libxml2Document doc;
  REQUIRE(doc.parseFromString("<estimator type='SpinDensity'><parameter name='grid'>4 4 4</parameter>"
      "<parameter name='cell'>1 0 0 0 1 0 0 0 1</parameter><parameter name='corner'>.25 .125 .25</parameter>"
      "<parameter name='folding'>yes</parameter></estimator>"));
  RectilinearGrid grid(SpinDensityInput(doc.getRoot()), lattice);
  const auto bounds = grid.makeBounds();
  const int threads = omp_get_max_threads(), count = std::max(64, 2 * threads);
  std::vector<int> observed(threads, -1);
  std::vector<std::optional<std::size_t>> bins(count);
#pragma omp parallel for num_threads(threads)
  for (int i = 0; i < count; ++i)
  {
    observed[omp_get_thread_num()] = omp_get_thread_num();
    const QMCTraits::RealType face = 1.25;
    const auto x = i % 3 == 0 ? std::nextafter(face, QMCTraits::RealType(0)) :
                   i % 3 == 1 ? face : std::nextafter(face, QMCTraits::RealType(2));
    bins[i] = grid.index({double(x), 0.5, 0.625}, bounds);
  }
  for (int i = 0; i < count; ++i)
    CHECK(bins[i] == std::optional<std::size_t>(i % 3 == 0 ? 53 : 5));
  for (int t = 0; t < threads; ++t) CHECK(observed[t] == t);
}

TEST_CASE("Folded geometry ordinary mapping and precise face costs", "[.][rectilinear_benchmark]")
{
  namespace bench = testing::benchmark;
  const std::array<int, 3> sizes{{128, 4096, 65536}};
  for (int shape = 0; shape < sizes.size(); ++shape)
  {
    if (bench::selectedCase() >= 0 && shape != bench::selectedCase()) continue;
    Lattice simulation; simulation.BoxBConds = true; simulation.R.diagonal(2); simulation.reset();
    Lattice reduced_cell; reduced_cell.R.diagonal(0.5); reduced_cell.reset();
    const RectilinearGrid::Position corner{0.25, 0.125, 0.25}, corner_u = simulation.toUnit(corner);
    Libxml2Document doc;
    REQUIRE(doc.parseFromString("<estimator type='SpinDensity'><parameter name='grid'>16 16 16</parameter>"
        "<parameter name='cell'>1 0 0 0 1 0 0 0 1</parameter><parameter name='corner'>.25 .125 .25</parameter>"
        "<parameter name='folding'>yes</parameter></estimator>"));
    RectilinearGrid grid(SpinDensityInput(doc.getRoot()), simulation);
    const auto bounds = grid.makeBounds();
    std::vector<RectilinearGrid::Position> positions(sizes[shape]);
    std::vector<std::size_t> reference(positions.size()), actual(positions.size());
    for (int p = 0; p < positions.size(); ++p)
    {
      const int x = p % 16, y = (p / 16) % 16, z = (p / 256) % 16;
      positions[p] = corner + RectilinearGrid::Position((x + 0.5) / 16, (y + 0.5) / 16, (z + 0.5) / 16);
      reference[p] = 256 * x + 16 * y + z;
    }
    auto control = [&]() {
      for (int p = 0; p < positions.size(); ++p)
      {
        auto u = reduced_cell.toUnit(simulation.toUnit(positions[p]) - corner_u);
        std::size_t point = 0;
        for (int d = 0; d < 3; ++d)
        {
          if (!qmcplusplus::isfinite(u[d])) throw std::runtime_error("bad benchmark coordinate");
          u[d] -= std::floor(u[d]);
          point += (d == 0 ? 256 : d == 1 ? 16 : 1) * std::min(int(16 * u[d]), 15);
        }
        actual[p] = point;
      }
    };
    auto adaptive = [&]() { for (int p = 0; p < positions.size(); ++p) actual[p] = grid.index(positions[p], bounds).value(); };
    for (const bool first : {true, false})
    {
      const bool original = first != bench::reverse();
      const auto times = original ? bench::measure([]() {}, control) : bench::measure([]() {}, adaptive);
      CHECK(actual == reference);
      bench::print("RECTILINEAR_BENCH", shape, original ? "corrected_two_transform_interior" : "adaptive_interior", times);
    }
    positions.resize(128); actual.resize(128); reference.resize(128);
    for (int p = 0; p < positions.size(); ++p)
    {
      const QMCTraits::RealType face = 1.25;
      const auto x = p % 3 == 0 ? std::nextafter(face, QMCTraits::RealType(0)) :
                     p % 3 == 1 ? face : std::nextafter(face, QMCTraits::RealType(2));
      positions[p] = {double(x), 0.5, 0.625}; reference[p] = (p % 3 == 0 ? 15 * 256 : 0) + 6 * 16 + 6;
    }
    const auto boundary = bench::measure([]() {}, adaptive);
    CHECK(actual == reference);
    bench::print("RECTILINEAR_BENCH", shape, "adaptive_128_boundary_points", boundary);
    if (!bench::verifyOnly()) std::cout << "RECTILINEAR_SHAPE," << shape << ',' << sizes[shape] << ",128,16x16x16\n";
  }
}

TEST_CASE("Partial periodic grids retain stored coordinates before image search", "[estimators][rectilinear][affine_cache]")
{
  Lattice lattice; lattice.BoxBConds = true; lattice.R.diagonal(1); lattice.reset();
  Libxml2Document doc;
  REQUIRE(doc.parseFromString("<estimator type='SpinDensity'><parameter name='grid'>2 1 1</parameter>"
      "<parameter name='cell'>.000001 0 0 0 1 0 0 0 1</parameter>"
      "<parameter name='corner'>-.00000100000000000001 0 0</parameter></estimator>"));
  RectilinearGrid grid(SpinDensityInput(doc.getRoot()), lattice);
  const auto bounds = grid.makeBounds();
  // This actual point is above the finite cell. Replacing its negative
  // coordinate with a rounded unit-cell image incorrectly moves it inside.
  CHECK_FALSE(grid.index({QMCTraits::RealType(-1e-30), 0.25, 0.25}, bounds));
  CHECK(grid.index({-0.00000025, 0.25, 0.25}, bounds) == std::optional<std::size_t>(1));
}

TEST_CASE("Cached full-cell maps match explicit images and half-open boundaries", "[estimators][rectilinear][affine_cache]")
{
  for (const bool skew : {false, true})
  for (const std::array<int, 3> periodic : {std::array<int, 3>{1, 1, 1}, {1, 0, 1}, {0, 0, 0}})
  {
    Lattice simulation;
    for (int d = 0; d < 3; ++d) simulation.BoxBConds[d] = periodic[d];
    simulation.R = Lattice::Tensor_t(1, skew ? 0.25 : 0, 0, 0, 1, skew ? 0.25 : 0, 0, 0, 1);
    simulation.reset();
    const RectilinearGrid::Position corner{0.25, 0.125, 0.25};
    Libxml2Document doc;
    REQUIRE(doc.parseFromString(std::string("<estimator type='SpinDensity'><parameter name='grid'>4 4 4</parameter>") +
        "<parameter name='cell'>" + (skew ? "1 .25 0 0 1 .25 0 0 1" : "1 0 0 0 1 0 0 0 1") +
        "</parameter><parameter name='corner'>.25 .125 .25</parameter></estimator>"));
    RectilinearGrid grid(SpinDensityInput(doc.getRoot()), simulation);
    const auto fast = grid.makeBounds();
    auto general = fast; general.direct_map = false; general.wrap_axes.fill(false);
    for (const RectilinearGrid::Position local : {RectilinearGrid::Position(0.125, 0.375, 0.625),
         {1.125, 0.375, 0.625}, {0.125, 1.375, 0.625}, {0.125, 0.375, -0.375},
         {2.125, -1.625, 0.625}, {1, 0.375, 0.375}, {0, 0.375, 0.375}})
    {
      const auto point = corner + RectilinearGrid::Position(simulation.toCart(local));
      bool inside = true; std::size_t expected = 0;
      for (int d = 0; d < 3; ++d)
      {
        double coordinate = local[d];
        if (periodic[d]) coordinate -= std::floor(coordinate);
        else if (coordinate < 0 || coordinate >= 1) inside = false;
        if (inside) expected += (d == 0 ? 16 : d == 1 ? 4 : 1) * int(4 * coordinate);
      }
      const auto reference = inside ? std::optional<std::size_t>(expected) : std::nullopt;
      CHECK(grid.index(point, fast) == reference);
      CHECK(grid.index(point, general) == reference);
    }
    for (const int side : {-1, 0, 1})
    {
      auto point = corner + RectilinearGrid::Position(simulation.toCart(RectilinearGrid::Position(1, 0.375, 0.375)));
      const QMCTraits::RealType face = point[0];
      point[0] = side < 0 ? std::nextafter(face, QMCTraits::RealType(0)) :
                 side > 0 ? std::nextafter(face, QMCTraits::RealType(2)) : face;
      const auto reference = side < 0 ? std::optional<std::size_t>(53) :
          periodic[0] ? std::optional<std::size_t>(5) : std::nullopt;
      CHECK(grid.index(point, fast) == reference);
      CHECK(grid.index(point, general) == reference);
    }
  }
}

TEST_CASE("Affine bounds refresh current cells and rebound folded frames", "[estimators][rectilinear][affine_cache]")
{
  Lattice simulation; simulation.BoxBConds = true; simulation.R.diagonal(1); simulation.reset();
  Libxml2Document doc;
  REQUIRE(doc.parseFromString("<estimator type='SpinDensity'><parameter name='grid'>4 4 4</parameter>"
      "<parameter name='cell'>1 0 0 0 1 0 0 0 1</parameter><parameter name='corner'>0 0 0</parameter></estimator>"));
  RectilinearGrid fixed(SpinDensityInput(doc.getRoot()), simulation);
  CHECK(fixed.index({1.25, 0.25, 0.25}, fixed.makeBounds()) == std::optional<std::size_t>(21));
  simulation.R.diagonal(2); simulation.reset();
  CHECK_FALSE(fixed.index({1.25, 0.25, 0.25}, fixed.makeBounds()));
  simulation.R.diagonal(1); simulation.BoxBConds[0] = false; simulation.reset();
  CHECK_FALSE(fixed.index({1.25, 0.25, 0.25}, fixed.makeBounds()));
  simulation.BoxBConds = true; simulation.R.diagonal(2); simulation.reset();
  REQUIRE(doc.parseFromString("<estimator type='SpinDensity'><parameter name='grid'>4 4 4</parameter>"
      "<parameter name='cell'>1 0 0 0 1 0 0 0 1</parameter><parameter name='corner'>0 0 0</parameter>"
      "<parameter name='folding'>yes</parameter></estimator>"));
  RectilinearGrid folded(SpinDensityInput(doc.getRoot()), simulation);
  Lattice expanded(simulation); expanded.R.diagonal(4); expanded.reset();
  RectilinearGrid rebound(folded, expanded);
  CHECK(folded.index({1.25, 0.25, 0.25}, folded.makeBounds()) == std::optional<std::size_t>(21));
  CHECK(rebound.index({1.25, 0.25, 0.25}, rebound.makeBounds()) == std::optional<std::size_t>(32));
}


TEST_CASE("Periodic images preserve tiny stored displacements before clipping", "[estimators][rectilinear][affine_precision]")
{
  for (const bool skew : {false, true})
  for (const bool upper : {false, true})
  {
    Lattice simulation; simulation.BoxBConds = true;
    simulation.R = Lattice::Tensor_t(1, skew ? .25 : 0, 0, 0, 1, 0, 0, 0, 1); simulation.reset();
    Libxml2Document doc;
    const std::string cell = skew ? ".5 .125 0 0 1 0 0 0 1" : ".5 0 0 0 1 0 0 0 1";
    const std::string corner = upper ? (skew ? "-1.5 -.375 0" : "-1.5 0 0") :
                                      (skew ? "1 .25 0" : "1 0 0");
    REQUIRE(doc.parseFromString("<estimator type='SpinDensity'><parameter name='grid'>2 1 1</parameter>"
        "<parameter name='cell'>" + cell + "</parameter><parameter name='corner'>" + corner +
        "</parameter></estimator>"));
    RectilinearGrid grid(SpinDensityInput(doc.getRoot()), simulation);
    const auto bounds = grid.makeBounds();
    const double tiny = QMCTraits::RealType(1e-30);
    CHECK_FALSE(grid.index({upper ? tiny : -tiny, .25, .25}, bounds));
    CHECK(grid.index({upper ? -tiny : tiny, .25, .25}, bounds) ==
          std::optional<std::size_t>(upper ? 1 : 0));
  }
}

TEST_CASE("Affine cancellation cannot move an exact internal bin face", "[estimators][rectilinear][affine_precision]")
{
  Lattice simulation; simulation.BoxBConds = false;
  simulation.R = Lattice::Tensor_t(1, 0, 0, -1073741824., 3, 0, 0, 0, 1); simulation.reset();
  Libxml2Document doc;
  REQUIRE(doc.parseFromString("<estimator type='SpinDensity'><parameter name='grid'>12 3 1</parameter>"
      "<parameter name='cell'>1 0 0 -1073741824 3 0 0 0 1</parameter>"
      "<parameter name='corner'>0 0 0</parameter></estimator>"));
  RectilinearGrid grid(SpinDensityInput(doc.getRoot()), simulation);
  const auto bounds = grid.makeBounds();
  // Exactly u=(1/12,1/3,1/2). The computed inverse loses about 2e-8
  // through cancellation although the final coordinate is near zero.
  const RectilinearGrid::Position face{-357913941.25, 1, .5};
  CHECK(grid.index(face, bounds) == std::optional<std::size_t>(4));
  auto below=face, above=face;
  below[0]=std::nextafter(face[0], -std::numeric_limits<double>::infinity());
  above[0]=std::nextafter(face[0], std::numeric_limits<double>::infinity());
  CHECK(grid.index(below, bounds) == std::optional<std::size_t>(1));
  CHECK(grid.index(above, bounds) == std::optional<std::size_t>(4));
}


TEST_CASE("General image bounds include simulation-inverse cancellation", "[estimators][rectilinear][affine_precision]")
{
  Lattice simulation; simulation.BoxBConds = true;
  simulation.R = Lattice::Tensor_t(1, 0, 0, -1073741824., 3, 0, 0, 0, 1); simulation.reset();
  Libxml2Document doc;
  REQUIRE(doc.parseFromString("<estimator type='SpinDensity'><parameter name='grid'>12 3 1</parameter>"
      "<parameter name='cell'>.5 0 0 -536870912 1.5 0 0 0 .5</parameter>"
      "<parameter name='corner'>0 0 0</parameter></estimator>"));
  RectilinearGrid grid(SpinDensityInput(doc.getRoot()), simulation);
  const auto bounds = grid.makeBounds();
  REQUIRE_FALSE(bounds.direct_map);
  // Exact local u=(1/6,2/3,1/2); its left/right Cartesian neighbors
  // must stay on their own sides even though the inverse loses precision.
  const RectilinearGrid::Position face{-357913941.25, 1, .25};
  CHECK(grid.index(face, bounds) == std::optional<std::size_t>(8));
  auto below=face, above=face;
  below[0]=std::nextafter(face[0], -std::numeric_limits<double>::infinity());
  above[0]=std::nextafter(face[0], std::numeric_limits<double>::infinity());
  CHECK(grid.index(below, bounds) == std::optional<std::size_t>(5));
  CHECK(grid.index(above, bounds) == std::optional<std::size_t>(8));
}


TEST_CASE("Diagonal exact predicates agree with rational bins", "[estimators][rectilinear][diagonal_predicate]")
{
  using Rational = boost::multiprecision::cpp_rational;
  using Integer = boost::multiprecision::cpp_int;
  for (const double length : {.7, -.7, .125, -2.0})
  for (const bool periodic : {false, true})
  {
    Lattice simulation; simulation.BoxBConds = periodic;
    simulation.R = Lattice::Tensor_t(length, 0, 0, 0, 1, 0, 0, 0, 1); simulation.reset();
    Libxml2Document doc;
    REQUIRE(doc.parseFromString("<estimator type='SpinDensity'><parameter name='grid'>11 1 1</parameter>"
        "<parameter name='cell'>" + std::to_string(length) + " 0 0 0 1 0 0 0 1</parameter>"
        "<parameter name='corner'>.125 0 0</parameter></estimator>"));
    RectilinearGrid grid(SpinDensityInput(doc.getRoot()), simulation);
    const auto bounds = grid.makeBounds();
    for (int numerator = -22; numerator <= 33; ++numerator)
    for (const int side : {-1, 0, 1})
    {
      const double center = .125 + length * numerator / 11;
      const double x = side == 0 ? center : std::nextafter(center,
          side < 0 ? -std::numeric_limits<double>::infinity() : std::numeric_limits<double>::infinity());
      const Rational coordinate = (Rational(x) - Rational(.125)) / Rational(length);
      std::optional<std::size_t> expected;
      if (periodic || (coordinate >= 0 && coordinate < 1))
      {
        const Integer denominator = boost::multiprecision::denominator(coordinate);
        Integer remainder = boost::multiprecision::numerator(coordinate) % denominator;
        if (remainder < 0) remainder += denominator;
        const Integer bin = remainder * 11 / denominator;
        expected = bin.convert_to<std::size_t>();
      }
      CAPTURE(length, periodic, numerator, side, x);
      CHECK(grid.index({x, .25, .25}, bounds) == expected);
    }
  }
}

TEST_CASE("Exact fallback retains subnormal stored positions", "[estimators][rectilinear][diagonal_predicate]")
{
  Lattice simulation; simulation.BoxBConds = true; simulation.R.diagonal(1); simulation.reset();
  Libxml2Document doc;
  REQUIRE(doc.parseFromString("<estimator type='SpinDensity'><parameter name='grid'>8 1 1</parameter>"
      "<parameter name='cell'>1 0 0 0 1 0 0 0 1</parameter><parameter name='corner'>0 0 0</parameter></estimator>"));
  RectilinearGrid grid(SpinDensityInput(doc.getRoot()), simulation);
  const auto bounds = grid.makeBounds();
  const double tiny = std::numeric_limits<double>::denorm_min();
  CHECK(grid.index({tiny, .25, .25}, bounds) == std::optional<std::size_t>(0));
  CHECK(grid.index({-tiny, .25, .25}, bounds) == std::optional<std::size_t>(7));
}


TEST_CASE("Exact diagonal fallback supports directed rounding modes", "[estimators][rectilinear][diagonal_predicate]")
{
  Lattice simulation; simulation.BoxBConds = true; simulation.R.diagonal(1); simulation.reset();
  Libxml2Document doc;
  REQUIRE(doc.parseFromString("<estimator type='SpinDensity'><parameter name='grid'>2 1 1</parameter>"
      "<parameter name='cell'>.5 0 0 0 1 0 0 0 1</parameter><parameter name='corner'>1 0 0</parameter></estimator>"));
  RectilinearGrid grid(SpinDensityInput(doc.getRoot()), simulation);
  const auto bounds=grid.makeBounds();
  const int original=std::fegetround();
  struct RestoreRounding { int mode; ~RestoreRounding() { std::fesetround(mode); } } restore{original};
  for (const int mode : {FE_TONEAREST, FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO})
  {
    const int status = std::fesetround(mode);
    CHECK(status == 0);
    if (status == 0)
    {
      CHECK_FALSE(grid.index({-1e-30, .25, .25}, bounds));
      CHECK(grid.index({1e-30, .25, .25}, bounds) == std::optional<std::size_t>(0));
    }
  }
}

} // namespace qmcplusplus

namespace qmcplusplus
{
TEST_CASE("SpinDensity total equals species sum and rejects spinor context", "[estimators][spin_contract]")
{
  const SimulationCell cell;
  ParticleSet particles(cell);
  particles.create({1, 2});
  auto& species = particles.getSpeciesSet();
  species.addSpecies("u"); species.addSpecies("d");
  const int members = species.addAttribute("membersize");
  species(members, 0) = 1; species(members, 1) = 2;
  particles.R = {{.2,.2,.2},{.3,.3,.3},{.7,.7,.7}};
  Libxml2Document doc;
  for (const std::string mode : {"", " spin_resolved='yes'", " spin_resolved='no'"})
  {
    REQUIRE(doc.parseFromString("<estimator type='SpinDensity'" + mode + "><parameter name='grid'>1 1 1</parameter>"
        "<parameter name='cell'>1 0 0 0 1 0 0 0 1</parameter><parameter name='corner'>0 0 0</parameter></estimator>"));
    SpinDensityNew estimator(SpinDensityInput(doc.getRoot()), particles);
    OperatorEstBase::MCPWalker walker(3); walker.Weight = 2;
    FakeRandom<QMCTraits::FullPrecRealType> rng;
    estimator.accumulate({walker}, {particles}, {}, {}, rng);
    estimator.normalize(.5);
    const auto& values = estimator.get_data();
    REQUIRE(values.size() == (mode == " spin_resolved='no'" ? 1 : 3));
    CHECK(values.back() == 3);
    if (values.size() == 3) CHECK(values[0] + values[1] == values[2]);
    particles.setSpinor(true);
    CHECK_THROWS_AS(SpinDensityNew(SpinDensityInput(doc.getRoot()), particles), UniformCommunicateError);
    particles.setSpinor(false);
  }
}
}
