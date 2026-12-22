#include "EstimatorAppendTest.h"
//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
//
// Copyright (c) 2022 QMCPACK developers.
//
// File developed by: Peter Doak, doakpw@ornl.gov, Oak Ridge National Lab
//
// File refactored from: Refactored from test_manager.cpp
//////////////////////////////////////////////////////////////////////////////////////
#include <catch2/catch_test_macros.hpp>
#include "Utilities/for_testing/Catch2Approx.h"

#include "Message/Communicate.h"
#include "OhmmsData/Libxml2Doc.h"
#include "QMCHamiltonians/QMCHamiltonian.h"
#include "Estimators/EstimatorManagerNew.h"
#include "Estimators/EstimatorManagerCrowd.h"
#include "Estimators/ScalarEstimatorBase.h"
#include "Estimators/tests/EstimatorManagerNewTest.h"
#include "Estimators/EstimatorInputDelegates.h"
#include "Estimators/PairCorrelationEstimator.h"
#include "Utilities/FakeRandom.h"
#include "EstimatorManagerInputTest.h"
#include <array>
#include "EstimatorBenchmark.h"
#include <limits>
#include <MinimalParticlePool.h>
#include <MinimalHamiltonianPool.h>
#include <MinimalWaveFunctionPool.h>
#include "Utilities/ResourceCollection.h"
#include "Utilities/ProjectData.h"

namespace qmcplusplus
{
namespace testing
{
class PairCorrelationEstimatorAccess
{
public:
  static std::pair<const void*, const void*> scratch(const PairCorrelationEstimator& estimator)
  { return {estimator.aa_distances_.data(), estimator.aa_displacements_.data()}; }
  // Corrected original AA organization: temporary rows and computed pair IDs.
  // Keep current guards, physical normalization, bounds and weights identical.
  static void allocatedRows(PairCorrelationEstimator& estimator,
                            const RefVector<OperatorEstBase::MCPWalker>& walkers,
                            const RefVector<ParticleSet>& particles)
  {
    estimator.validateWeights(walkers);
    if (walkers.size() != particles.size() || !estimator.other_ids_.empty())
      throw std::runtime_error("AA-only PairCorrelation benchmark received incompatible inputs");
    for (const ParticleSet& particle : particles) estimator.validateParticles(particle);
    DistanceTable::DistRow distances(estimator.n_e_);
    DistanceTable::DisplRow displacements(estimator.n_e_);
    for (std::size_t walker = 0; walker < walkers.size(); ++walker)
    {
      const double weight = walkers[walker].get().Weight;
      if (weight == 0) continue;
      const auto& particle = particles[walker].get();
      const auto& table = particle.getDistTableAA(estimator.d_aa_id_);
      for (int i = 1; i < table.centers(); ++i)
      {
        table.evalRow(particle, i, distances, displacements, 0, i);
        for (int j = 0; j < i; ++j)
          if (distances[j] < estimator.rmax_)
          {
            const int bin = std::min(estimator.num_bins_ - 1, int(estimator.delta_inv_ * distances[j]));
            const int pair = estimator.gen_pair_id(particle.GroupID[i], particle.GroupID[j], estimator.num_species_);
            estimator.data_[pair * estimator.num_bins_ + bin] += weight * estimator.norm_factor_(pair, bin);
          }
      }
      estimator.walkers_weight_ += weight;
    }
  }

};
}

TEST_CASE("EstimatorManagerCrowd::EstimatorManagerCrowd", "[estimators]")
{
  ProjectData test_project;
  Communicate& comm(*OHMMS::Controller);

  using namespace testing;
  Libxml2Document estimators_doc = createEstimatorManagerNewInputXML();
  EstimatorManagerInput emi(estimators_doc.getRoot());

  auto particle_pool = MinimalParticlePool::make_diamondC_1x1x1(comm);
  auto wavefunction_pool =
      MinimalWaveFunctionPool::make_diamondC_1x1x1(test_project.getRuntimeOptions(), comm, particle_pool);
  auto& pset            = *(particle_pool.getParticleSet("e"));
  auto hamiltonian_pool = MinimalHamiltonianPool::make_hamWithEE(comm, particle_pool, wavefunction_pool);
  TrialWaveFunction& twf(wavefunction_pool.getWaveFunction().value());
  QMCHamiltonian& ham(hamiltonian_pool.getHamiltonian().value());

  EstimatorManagerNew emn(ham, comm);
  emn.constructEstimators(std::move(emi), pset, twf, ham, particle_pool.getPool());

  CHECK(emn.getNumEstimators() == n_opest_new_input_xml);
  CHECK(emn.getNumScalarEstimators() == 0);

  EstimatorManagerCrowd emc(emn);
}

TEST_CASE("PairCorrelation uses walker weights", "[estimators]")
{
  const SimulationCell cell;
  ParticleSet electrons(cell);
  electrons.setName("e");
  electrons.getSpeciesSet().addSpecies("u");
  electrons.create({2});
  electrons.R[0] = {0, 0, 0};
  electrons.R[1] = {0.5, 0, 0};

  Libxml2Document doc;
  REQUIRE(doc.parseFromString(R"(<estimator type="PairCorrelation" num_bin="2" rmax="2"/>)"));
  PairCorrelationInput input(doc.getRoot());
  PairCorrelationEstimator estimator(input, {}, electrons);
  electrons.update();

  ParticleSet farther(electrons);
  farther.R[1] = {1.5, 0, 0};
  farther.update();

  OperatorEstBase::MCPWalker light(2), heavy(2);
  light.Weight = 1;
  heavy.Weight = 3;
  FakeRandom<QMCTraits::FullPrecRealType> rng;
  estimator.accumulate({light, heavy}, {electrons, farther}, {}, {}, rng);
  estimator.normalize(1.0 / estimator.get_walkers_weight());

  const auto& bins = estimator.get_data();
  REQUIRE(bins.size() == 2);
  const double unit_shell_volume = 4.0 * M_PI / 3;
  CHECK(bins[0] * unit_shell_volume == Approx(0.25));
  CHECK(bins[1] * 7 * unit_shell_volume == Approx(0.75));
}

TEST_CASE("EstimatorManagerCrowd PerParticleHamiltonianLogger integration", "[estimators]")
{
  ProjectData test_project;
  Communicate& comm(*OHMMS::Controller);

  using namespace testing;
  Libxml2Document estimators_doc = createEstimatorManagerNewVMCInputXML();
  EstimatorManagerInput emi(estimators_doc.getRoot());


  auto particle_pool = MinimalParticlePool::make_diamondC_1x1x1(comm);
  auto wavefunction_pool =
      MinimalWaveFunctionPool::make_diamondC_1x1x1(test_project.getRuntimeOptions(), comm, particle_pool);
  auto& pset = *(particle_pool.getParticleSet("e"));
  // This is where the pset properties "properies" gain the different hamiltonian operator values.
  auto hamiltonian_pool = MinimalHamiltonianPool::makeHamWithEI(comm, particle_pool, wavefunction_pool);

  TrialWaveFunction& twf(wavefunction_pool.getWaveFunction().value());
  QMCHamiltonian& ham(hamiltonian_pool.getHamiltonian().value());

  ham.informOperatorsOfListener();

  PerParticleHamiltonianLoggerInput pphli;
  emi.append(std::move(pphli));

  EstimatorManagerNew emn(ham, comm);
  emn.constructEstimators(std::move(emi), pset, twf, ham, particle_pool.getPool());

  CHECK(emn.getNumEstimators() == 4);
  CHECK(emn.getNumScalarEstimators() == 0);

  // We repeat a bunch of test_QMCHamiltonian here to get things set up.

  UPtrVector<QMCHamiltonian> hams;
  UPtrVector<TrialWaveFunction> twfs;
  std::vector<ParticleSet> psets;

  int num_walkers = 4;

  for (int iw = 0; iw < num_walkers; ++iw)
  {
    psets.emplace_back(pset);
    psets.back().randomizeFromSource(*particle_pool.getParticleSet("ion"));
    twfs.emplace_back(twf.makeClone(psets.back()));
    hams.emplace_back(ham.makeClone(psets.back(), *twfs.back()));
  }

  EstimatorManagerCrowd emc(emn);

  using MCPWalker = Walker<QMCTraits, PtclOnLatticeTraits>;

  std::vector<MCPWalker> walkers(num_walkers, MCPWalker(pset.getTotalNum()));

  for (auto& walker : walkers)
  {
    walker.R          = pset.R;
    walker.spins      = pset.spins;
    walker.Properties = pset.Properties;
    walker.registerData();
    walker.DataSet.allocate();
  }

  auto walker_refs = makeRefVector<MCPWalker>(walkers);
  RefVectorWithLeader<MCPWalker> walker_list{walker_refs[0], walker_refs};

  auto p_refs = makeRefVector<ParticleSet>(psets);
  RefVectorWithLeader<ParticleSet> p_list{p_refs[0], p_refs};

  ResourceCollection pset_res("test_pset_res");
  p_list.getLeader().createResource(pset_res);
  ResourceCollectionTeamLock<ParticleSet> pset_lock(pset_res, p_list);

  auto twf_refs = convertUPtrToRefVector(twfs);
  RefVectorWithLeader<TrialWaveFunction> twf_list{twf_refs[0], twf_refs};
  ResourceCollection wfc_res("test_wfc_res");
  twf_list.getLeader().createResource(wfc_res);
  ResourceCollectionTeamLock<TrialWaveFunction> mw_wfc_lock(wfc_res, twf_list);

  auto ham_refs = convertUPtrToRefVector(hams);
  RefVectorWithLeader<QMCHamiltonian> ham_list(ham_refs[0], ham_refs);

  ResourceCollection ham_res("test_ham_res");
  ham_list.getLeader().createResource(ham_res);
  ResourceCollectionTeamLock<QMCHamiltonian> mw_ham_lock(ham_res, ham_list);

  emc.registerListeners(ham_list);

  //   Setup RNG
  FakeRandom<OHMMS_PRECISION_FULL> rng;

  // Without this QMCHamiltonian::mw_evaluate segfaults
  // Because the CoulombPBCAA hamiltonian component has PtclRhoK (StructFact) that is invalid.
  ParticleSet::mw_update(p_list);
  TrialWaveFunction::mw_evaluateLog(twf_list, p_list);
  QMCHamiltonian::mw_evaluate(ham_list, twf_list, p_list);

  auto savePropertiesIntoWalker = [](QMCHamiltonian& ham, MCPWalker& walker) {
    ham.saveProperty(walker.getPropertyBase());
  };
  for (int iw = 0; iw < num_walkers; ++iw)
    savePropertiesIntoWalker(*(hams[iw]), walkers[iw]);

  emc.accumulate(walker_refs, p_refs, twf_refs, ham_refs, rng);
}



TEST_CASE("PairCorrelation source tables and species populations", "[estimators][pair_contract]")
{
  const SimulationCell cell;
  ParticleSet electrons(cell), ions(cell);
  electrons.setName("e");
  electrons.getSpeciesSet().addSpecies("u");
  electrons.create({1});
  electrons.R[0] = {0, 0, 0};
  ions.setName("ion");
  ions.getSpeciesSet().addSpecies("A");
  ions.getSpeciesSet().addSpecies("B");
  ions.create({1, 1});
  ions.R[0] = {0.5, 0, 0};
  ions.R[1] = {1.5, 0, 0};
  ions.update();
  // Put the AB table before the AA table to test actual table-ID handling.
  electrons.addTable(ions);
  Libxml2Document doc;
  REQUIRE(doc.parseFromString(R"(<estimator type="PairCorrelation" name="gofr" sources="ion" num_bin="2" rmax="2"/>)"));
  PairCorrelationEstimator estimator(PairCorrelationInput(doc.getRoot()), {}, electrons);
  electrons.update();
  OperatorEstBase::MCPWalker walker(1);
  FakeRandom<QMCTraits::FullPrecRealType> rng;
  estimator.accumulate({walker}, {electrons}, {}, {}, rng);
  estimator.normalize(1.0 / estimator.get_walkers_weight());
  const auto& bins = estimator.get_data();
  REQUIRE(bins.size() == 6);
  const double volume = 4 * M_PI / 3;
  CHECK(bins[0] == 0);
  CHECK(bins[1] == 0);
  CHECK(bins[2] * volume == Approx(1));
  CHECK(bins[3] == 0);
  CHECK(bins[4] == 0);
  CHECK(bins[5] * volume * 7 == Approx(1));

  // A default EE estimator must ignore existing AB tables safely.
  REQUIRE(doc.parseFromString(R"(<estimator type="PairCorrelation" num_bin="2" rmax="2"/>)"));
  CHECK_NOTHROW(PairCorrelationEstimator(PairCorrelationInput(doc.getRoot()), {}, electrons));
  REQUIRE(doc.parseFromString(R"(<estimator type="PairCorrelation" sources="absent"/>)"));
  CHECK_THROWS_AS(PairCorrelationEstimator(PairCorrelationInput(doc.getRoot()), {}, electrons), UniformCommunicateError);
}

TEST_CASE("PairCorrelation includes a partial final radial bin", "[estimators][pair_contract]")
{
  const SimulationCell cell;
  ParticleSet electrons(cell);
  electrons.setName("e");
  electrons.getSpeciesSet().addSpecies("u");
  electrons.create({2});
  electrons.R[0] = {0, 0, 0};
  electrons.R[1] = {0.95, 0, 0};
  Libxml2Document doc;
  REQUIRE(doc.parseFromString(R"(<estimator type="PairCorrelation" rmax="1" dr="0.3"/>)"));
  PairCorrelationEstimator estimator(PairCorrelationInput(doc.getRoot()), {}, electrons);
  electrons.update();
  OperatorEstBase::MCPWalker walker(2);
  FakeRandom<QMCTraits::FullPrecRealType> rng;
  estimator.accumulate({walker}, {electrons}, {}, {}, rng);
  REQUIRE(estimator.get_data().size() == 4);
  const double shell_volume = 4 * M_PI / 3 * (1 - 0.9 * 0.9 * 0.9);
  CHECK(estimator.get_data()[3] * shell_volume == Approx(1).epsilon(1e-6));
  estimator.zero();
  electrons.R[1] = {1, 0, 0};
  electrons.update();
  estimator.accumulate({walker}, {electrons}, {}, {}, rng);
  for (const auto value : estimator.get_data())
    CHECK(value == 0);
  REQUIRE(doc.parseFromString(R"(<estimator type="PairCorrelation" rmax="1" dr="0.3" num_bin="3"/>)"));
  CHECK_THROWS_AS(PairCorrelationEstimator(PairCorrelationInput(doc.getRoot()), {}, electrons), UniformCommunicateError);
}

TEST_CASE("PairCorrelation appends radial blocks to HDF", "[estimators][pair_contract][estimator_append]")
{
  if (OHMMS::Controller->rank() != 0) return;
  const SimulationCell cell;
  ParticleSet electrons(cell);
  electrons.setName("e");
  electrons.getSpeciesSet().addSpecies("u");
  electrons.create({2});
  electrons.R[0] = {0, 0, 0};
  Libxml2Document doc;
  REQUIRE(doc.parseFromString(R"(<estimator type="PairCorrelation" name="gofr" num_bin="4" rmax="1"/>)"));
  PairCorrelationEstimator estimator(PairCorrelationInput(doc.getRoot()), {}, electrons);
  hdf_archive file;
  REQUIRE(file.create("pair_blocks.h5"));
  estimator.registerOperatorEstimator(file);
  OperatorEstBase::MCPWalker walker(2);
  FakeRandom<QMCTraits::FullPrecRealType> rng;
  for (const double separation : {0.1, 0.8})
  {
    electrons.R[1] = {separation, 0, 0};
    electrons.update();
    estimator.accumulate({walker}, {electrons}, {}, {}, rng);
    estimator.normalize(1.0 / estimator.get_walkers_weight());
    estimator.write(file);
    CHECK(file.group_path_as_string().empty());
    estimator.zero();
  }
  file.close();
  REQUIRE(file.open("pair_blocks.h5"));
  testing::checkCustomOutputAppend(estimator, file, {"gofr/gofr_e_0_0/values", "gofr/gofr_e_total/values"});
  std::vector<double> values;
  std::array<std::size_t, 2> shape{{3, 4}};
  REQUIRE_NOTHROW(file.readSlabReshaped(values, shape, "gofr/gofr_e_0_0/values"));
  REQUIRE(values.size() == 12);
  CHECK(values[0] > 0);
  CHECK(values[3] == 0);
  CHECK(values[4] == 0);
  CHECK(values[7] > 0);
  double pairs = -1, normalization_volume = -1;
  int population = -1;
  std::string species;
  REQUIRE(file.readEntry(pairs, "gofr/gofr_e_0_0/pair_population"));
  REQUIRE(file.readEntry(population, "gofr/gofr_e_0_0/first_population"));
  REQUIRE(file.readEntry(species, "gofr/gofr_e_0_0/first_species"));
  REQUIRE(file.readEntry(normalization_volume, "gofr/gofr_e_0_0/normalization_volume"));
  CHECK(pairs == 1);
  CHECK(population == 2);
  CHECK(species == "u");
  CHECK(normalization_volume == 1);
  std::vector<double> shells;
  REQUIRE(file.readEntry(shells, "gofr/gofr_e_0_0/shell_volumes"));
  REQUIRE(shells.size() == 4);
  CHECK(shells[0] == Approx(4 * M_PI / 3 * 0.25 * 0.25 * 0.25));
}


TEST_CASE("PairCorrelation default source follows the configured target", "[estimators][pair_contract]")
{
  const SimulationCell cell;
  ParticleSet particles(cell);
  particles.setName("electrons");
  particles.getSpeciesSet().addSpecies("up");
  particles.create({2});
  particles.R[0] = {0, 0, 0};
  particles.R[1] = {0.5, 0, 0};
  Libxml2Document doc;
  REQUIRE(doc.parseFromString("<estimator type='PairCorrelation' num_bin='2' rmax='2'/>"));
  std::unique_ptr<PairCorrelationEstimator> estimator;
  REQUIRE_NOTHROW(estimator = std::make_unique<PairCorrelationEstimator>(PairCorrelationInput(doc.getRoot()),
                                                                       ParticleSetPool::PoolType{}, particles));
  particles.update();
  OperatorEstBase::MCPWalker walker(2);
  walker.Weight = 2;
  FakeRandom<double> rng;
  estimator->accumulate({walker}, {particles}, {}, {}, rng);
  CHECK(estimator->get_walkers_weight() == 2);
  CHECK(estimator->get_data()[0] * (4 * M_PI / 3) == Approx(2));
  CHECK(estimator->get_data()[1] == 0);
}

TEST_CASE("PairCorrelation rejects inconsistent batches before accumulation", "[estimators][pair_contract]")
{
  const SimulationCell cell;
  ParticleSet particles(cell);
  particles.setName("e");
  particles.getSpeciesSet().addSpecies("up");
  particles.create({2});
  particles.R[0] = {0, 0, 0};
  particles.R[1] = {0.5, 0, 0};
  Libxml2Document doc;
  REQUIRE(doc.parseFromString("<estimator type='PairCorrelation' num_bin='2' rmax='2'/>"));
  PairCorrelationEstimator estimator(PairCorrelationInput(doc.getRoot()), {}, particles);
  particles.update();
  ParticleSet wrong_name(particles);
  wrong_name.setName("another_target");
  wrong_name.update();
  OperatorEstBase::MCPWalker walker(2);
  walker.Weight = 2;
  FakeRandom<double> rng;
  CHECK_THROWS_AS(estimator.accumulate({walker}, {particles, particles}, {}, {}, rng), std::runtime_error);
  CHECK(estimator.get_walkers_weight() == 0);
  for (auto value : estimator.get_data())
    CHECK(value == 0);
  estimator.zero();
  CHECK_THROWS_AS(estimator.accumulate({walker, walker}, {particles, wrong_name}, {}, {}, rng), std::runtime_error);
  CHECK(estimator.get_walkers_weight() == 0);
  for (auto value : estimator.get_data())
    CHECK(value == 0);
  for (const double weight : {-1., std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
  {
    estimator.zero();
    walker.Weight = weight;
    CHECK_THROWS_AS(estimator.accumulate({walker}, {particles}, {}, {}, rng), std::runtime_error);
    CHECK(estimator.get_walkers_weight() == 0);
    for (auto value : estimator.get_data())
      CHECK(value == 0);
  }
}


TEST_CASE("PairCorrelation validates target tables groups and source layout", "[estimators][pair_contract]")
{
  const SimulationCell cell;
  ParticleSet particles(cell), ions(cell);
  particles.setName("e");
  particles.getSpeciesSet().addSpecies("up");
  particles.create({2});
  particles.R[0] = {0, 0, 0};
  particles.R[1] = {0.5, 0, 0};
  ions.setName("ion");
  ions.getSpeciesSet().addSpecies("A");
  ions.create({1});
  ions.R[0] = {0.25, 0, 0};
  ions.update();
  particles.addTable(ions);
  Libxml2Document doc;
  REQUIRE(doc.parseFromString("<estimator type='PairCorrelation' num_bin='2' rmax='2' sources='ion'/>"));
  PairCorrelationEstimator estimator(PairCorrelationInput(doc.getRoot()), {}, particles);
  particles.update();
  OperatorEstBase::MCPWalker walker(2);
  FakeRandom<double> rng;
  auto reject = [&](ParticleSet& wrong) {
    estimator.zero();
    CHECK_THROWS_AS(estimator.accumulate({walker, walker}, {particles, wrong}, {}, {}, rng), std::runtime_error);
    CHECK(estimator.get_walkers_weight() == 0);
    for (const auto value : estimator.get_data())
      CHECK(value == 0);
  };
  ParticleSet bad_groups(particles);
  bad_groups.update();
  bad_groups.GroupID[1] = 7;
  reject(bad_groups);
  ParticleSet no_tables(cell);
  no_tables.setName("e");
  no_tables.getSpeciesSet().addSpecies("up");
  no_tables.create({2});
  no_tables.R = particles.R;
  no_tables.update();
  reject(no_tables);
  ParticleSet wrong_population(cell);
  wrong_population.setName("e");
  wrong_population.getSpeciesSet().addSpecies("up");
  wrong_population.create({3});
  wrong_population.R = 0;
  wrong_population.update();
  reject(wrong_population);
  Lattice changed_lattice(cell.getLattice());
  changed_lattice.R.diagonal(2);
  changed_lattice.reset();
  SimulationCell changed_cell(changed_lattice);
  ParticleSet changed(changed_cell);
  changed.setName("e");
  changed.getSpeciesSet().addSpecies("up");
  changed.create({2});
  changed.R = particles.R;
  changed.update();
  reject(changed);
  // A source change invalidates the normalization even when the target is unchanged.
  ions.create({2});
  reject(particles);
}

TEST_CASE("PairCorrelation crowd clones retain independent reusable AA rows", "[estimators][pair_contract]")
{
  const SimulationCell cell;
  ParticleSet particles(cell);
  particles.setName("e");
  particles.getSpeciesSet().addSpecies("up");
  particles.create({8});
  for (int p = 0; p < 8; ++p)
    particles.R[p] = {0.125 * p, 0, 0};
  Libxml2Document doc;
  REQUIRE(doc.parseFromString("<estimator type='PairCorrelation' num_bin='4' rmax='2'/>"));
  PairCorrelationEstimator estimator(PairCorrelationInput(doc.getRoot()), {}, particles);
  particles.update();
  auto clone_base = estimator.spawnCrowdClone();
  auto& clone = dynamic_cast<PairCorrelationEstimator&>(*clone_base);
  const auto original_rows = testing::PairCorrelationEstimatorAccess::scratch(estimator);
  const auto cloned_rows = testing::PairCorrelationEstimatorAccess::scratch(clone);
  CHECK(original_rows.first != cloned_rows.first);
  CHECK(original_rows.second != cloned_rows.second);
  OperatorEstBase::MCPWalker walker(8);
  FakeRandom<double> rng;
  for (int block = 0; block < 3; ++block)
  {
    estimator.zero();
    clone.zero();
    estimator.accumulate({walker}, {particles}, {}, {}, rng);
    clone.accumulate({walker}, {particles}, {}, {}, rng);
    CHECK(estimator.get_data() == clone.get_data());
    CHECK(testing::PairCorrelationEstimatorAccess::scratch(estimator) == original_rows);
    CHECK(testing::PairCorrelationEstimatorAccess::scratch(clone) == cloned_rows);
  }
}


TEST_CASE("PairCorrelation diagnoses unrepresentable histogram requests", "[estimators][pair_contract]")
{
  const SimulationCell cell;
  ParticleSet particles(cell);
  particles.setName("e");
  particles.getSpeciesSet().addSpecies("up");
  particles.getSpeciesSet().addSpecies("down");
  particles.create({1, 1});
  Libxml2Document doc;
  REQUIRE(doc.parseFromString("<estimator type='PairCorrelation' num_bin='1000000000' rmax='2'/>"));
  CHECK_THROWS_AS(PairCorrelationEstimator(PairCorrelationInput(doc.getRoot()), {}, particles), UniformCommunicateError);
  REQUIRE(doc.parseFromString("<estimator type='PairCorrelation' num_bin='1' rmax='1e-105'/>"));
  CHECK_THROWS_AS(PairCorrelationEstimator(PairCorrelationInput(doc.getRoot()), {}, particles), UniformCommunicateError);
}

TEST_CASE("PairCorrelation records finite-pair and aggregated source channel definitions", "[estimators][pair_contract]")
{
  const SimulationCell cell;
  ParticleSet particles(cell), ions(cell);
  particles.setName("e");
  particles.getSpeciesSet().addSpecies("up");
  particles.getSpeciesSet().addSpecies("down");
  particles.create({2, 1});
  particles.R = 0;
  ions.setName("ion");
  ions.getSpeciesSet().addSpecies("A");
  ions.getSpeciesSet().addSpecies("B");
  ions.create({2, 1});
  ions.R = 0;
  ions.update();
  particles.addTable(ions);
  Libxml2Document doc;
  REQUIRE(doc.parseFromString("<estimator type='PairCorrelation' name='physical_channels' num_bin='2' rmax='2' sources='ion'/>"));
  PairCorrelationEstimator estimator(PairCorrelationInput(doc.getRoot()), {}, particles);
  particles.update();
  OperatorEstBase::MCPWalker walker(3);
  walker.Weight = 1.25;
  FakeRandom<double> rng;
  estimator.accumulate({walker}, {particles}, {}, {}, rng);
  const std::array<double, 5> populations{1, 2, 0, 6, 3};
  const std::array<int, 5> first_counts{2, 2, 1, 3, 3}, second_counts{2, 1, 1, 2, 1};
  const std::array<std::string, 5> first_species{"up", "up", "down", "all", "all"};
  const std::array<std::string, 5> second_species{"up", "down", "down", "A", "B"};
  const std::array<std::string, 5> paths{"gofr_e_0_0", "gofr_e_0_1", "gofr_e_1_1", "gofr_ion_e_A", "gofr_ion_e_B"};
  hdf_archive file;
  REQUIRE(file.create("pair_physical_channels.h5"));
  estimator.registerOperatorEstimator(file);
  for (int channel = 0; channel < 5; ++channel)
  {
    CAPTURE(channel);
    CHECK(estimator.get_data()[2 * channel] == Approx(populations[channel] > 0 ? walker.Weight / (4 * M_PI / 3) : 0));
    CHECK(estimator.get_data()[2 * channel + 1] == 0);
    const auto path = "physical_channels/" + paths[channel] + "/";
    double pairs = -1;
    int first = -1, second = -1;
    std::string first_name, second_name;
    REQUIRE(file.readEntry(pairs, path + "pair_population"));
    REQUIRE(file.readEntry(first, path + "first_population"));
    REQUIRE(file.readEntry(second, path + "second_population"));
    REQUIRE(file.readEntry(first_name, path + "first_species"));
    REQUIRE(file.readEntry(second_name, path + "second_species"));
    CHECK(pairs == populations[channel]);
    CHECK(first == first_counts[channel]);
    CHECK(second == second_counts[channel]);
    CHECK(first_name == first_species[channel]);
    CHECK(second_name == second_species[channel]);
  }
}


TEST_CASE("PairCorrelation corrected row allocation and pair-map benchmark", "[.][pair_benchmark]")
{
  using namespace testing::benchmark;
  int index = 0;
  for (const int count : {8, 64, 256, 1024})
  {
    if (selectedCase() >= 0 && selectedCase() != index) { ++index; continue; }
    Lattice lattice; lattice.BoxBConds = true; lattice.R.diagonal(10); lattice.reset();
    const SimulationCell cell(lattice);
    ParticleSet particles(cell); particles.setName("e");
    particles.getSpeciesSet().addSpecies("u"); particles.getSpeciesSet().addSpecies("d");
    particles.create({count/2, count/2});
    for (int particle = 0; particle < count; ++particle)
      particles.R[particle] = {10.0 * ((particle * 17 + 3) % 1031) / 1031,
          10.0 * ((particle * 31 + 7) % 1033) / 1033, 10.0 * ((particle * 47 + 11) % 1039) / 1039};
    Libxml2Document doc;
    REQUIRE(doc.parseFromString("<estimator type='PairCorrelation' num_bin='64' rmax='4'/>"));
    PairCorrelationEstimator allocated(PairCorrelationInput(doc.getRoot()), {}, particles);
    PairCorrelationEstimator retained(PairCorrelationInput(doc.getRoot()), {}, particles);
    particles.update();
    OperatorEstBase::MCPWalker walker(count); walker.Weight = 1.75;
    const RefVector<OperatorEstBase::MCPWalker> walkers{walker};
    const RefVector<ParticleSet> psets{particles};
    FakeRandom<double> rng;
    const auto run_allocated = [&] { testing::PairCorrelationEstimatorAccess::allocatedRows(allocated, walkers, psets); };
    const auto run_retained = [&] { retained.accumulate(walkers, psets, {}, {}, rng); };
    run_allocated(); run_retained();
    REQUIRE(allocated.get_data() == retained.get_data());
    REQUIRE(allocated.get_walkers_weight() == retained.get_walkers_weight());
    const auto original_scratch = testing::PairCorrelationEstimatorAccess::scratch(retained);
    const auto benchmark_path = [&](bool reference) {
      const auto times = reference ? measure([&] { allocated.zero(); }, run_allocated) :
                                     measure([&] { retained.zero(); }, run_retained);
      print("PAIR_BENCH", index, reference ? "allocated_rows_dynamic_pair_id" : "retained_rows_pair_id_map", times,
            count * 4 * sizeof(QMCTraits::RealType));
    };
    if (mode() == "both")
    {
      benchmark_path(!reverse()); benchmark_path(reverse());
    }
    else if (mode() == "allocated") benchmark_path(true);
    else if (mode() == "retained") benchmark_path(false);
    else FAIL("Unknown PairCorrelation benchmark mode");
    CHECK(testing::PairCorrelationEstimatorAccess::scratch(retained) == original_scratch);
    ++index;
  }
}

} // namespace qmcplusplus

namespace qmcplusplus
{
TEST_CASE("Unresolved pair counts use total population and spinors select spatial pairs", "[estimators][spin_contract]")
{
  const SimulationCell cell;
  for (const bool spinor : {false, true})
  {
    ParticleSet electrons(cell);
    electrons.setName("e");
    electrons.getSpeciesSet().addSpecies("u");
    electrons.getSpeciesSet().addSpecies("d");
    electrons.create({1, 2});
    electrons.setSpinor(spinor);
    electrons.R = {{.1, 0, 0}, {.4, 0, 0}, {.85, 0, 0}};
    Libxml2Document doc;
    REQUIRE(doc.parseFromString(std::string("<estimator type='PairCorrelation' num_bin='2' rmax='1'") +
        (spinor ? "" : " spin_resolved='no'") + "/>"));
    PairCorrelationEstimator estimator(PairCorrelationInput(doc.getRoot()), {}, electrons);
    electrons.update();
    OperatorEstBase::MCPWalker walker(3); walker.Weight = 2;
    FakeRandom<QMCTraits::FullPrecRealType> rng;
    estimator.accumulate({walker}, {electrons}, {}, {}, rng);
    estimator.normalize(.5);
    REQUIRE(estimator.get_data().size() == 2);
    CHECK(estimator.get_data()[0] * (4 * M_PI / 3) * .125 == Approx(2.0/3));
    CHECK(estimator.get_data()[1] * (4 * M_PI / 3) * .875 == Approx(1.0/3));
    if (!spinor)
    {
      REQUIRE(doc.parseFromString("<estimator type='PairCorrelation' num_bin='2' rmax='1'/>"));
      PairCorrelationEstimator resolved(PairCorrelationInput(doc.getRoot()),{},electrons);
      electrons.update(); resolved.accumulate({walker},{electrons},{},{},rng); resolved.normalize(.5);
      hdf_archive file;
      const auto filename="pair_spin_contract_rank"+std::to_string(OHMMS::Controller->rank())+".h5";
      REQUIRE(file.create(filename)); resolved.registerOperatorEstimator(file); resolved.write(file); file.close();
      REQUIRE(file.open(filename)); std::vector<double> total;
      const std::array<size_t,2> shape{{1,2}};
      REQUIRE_NOTHROW(file.readSlabReshaped(total,shape,"PairCorrelation/gofr_e_total/values"));
      REQUIRE(total.size()==2);
      for (int bin=0;bin<2;++bin) CHECK(total[bin]==Approx(estimator.get_data()[bin]));
    }
  }
}
}
