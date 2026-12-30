//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
//
// Copyright (c) 2024 QMCPACK developers.
//
// File developed by: Peter Doak, doakpw@ornl.gov, Oak Ridge National Lab
//
// File refactored from: Refactored from test_manager.cpp
//////////////////////////////////////////////////////////////////////////////////////


#include "OperatorEstBase.h"
#include <catch2/catch_test_macros.hpp>
#include "Utilities/for_testing/Catch2Approx.h"

#include "Message/Communicate.h"
#include "OhmmsData/Libxml2Doc.h"
#include "QMCHamiltonians/QMCHamiltonian.h"
#include "Estimators/EstimatorManagerNew.h"
#include "Estimators/ScalarEstimatorBase.h"
#include "Estimators/tests/EstimatorManagerNewTest.h"
#include "Estimators/EstimatorInputDelegates.h"
#include "Estimators/PairCorrelationEstimator.h"
#include "Utilities/FakeRandom.h"
#include "EstimatorManagerInputTest.h"
#include <MinimalParticlePool.h>
#include <MinimalHamiltonianPool.h>
#include <MinimalWaveFunctionPool.h>
#include "Utilities/ProjectData.h"
#include <stdio.h>
#include <sstream>
#include "Estimators/LocalEnergyEstimator.h"
#include "EstimatorManagerCrowd.h"
#include "FakeRandom.h"
#include "Concurrency/OpenMP.h"
#include <array>
#include <algorithm>
#include <fstream>
#include <iterator>
#include <filesystem>

namespace qmcplusplus
{

TEST_CASE("EstimatorManagerNew::EstimatorManager(comm)", "[estimators]")
{
  Communicate& c(*OHMMS::Controller);
  using namespace testing;

  QMCHamiltonian ham;
  testing::EstimatorManagerNewTest embt(ham, c, 1);

  // Just checking here that we have an empty estimator manager in embt.

  CHECK(embt.em.getNumEstimators() == 0);
  CHECK(embt.em.getNumScalarEstimators() == 0);
}

TEST_CASE("EstimatorManagerNew::EstimatorManagerNew(EstimatorManagerInput,...)", "[estimators]")
{
  ProjectData test_project;
  Communicate& comm(*OHMMS::Controller);

  using namespace testing;
  Libxml2Document estimators_doc = createEstimatorManagerNewVMCInputXML();
  EstimatorManagerInput emi(estimators_doc.getRoot());

  CHECK(emi.get_estimator_inputs().size() == 3);
  CHECK(emi.get_scalar_estimator_inputs().size() == 1);

  auto particle_pool = MinimalParticlePool::make_diamondC_1x1x1(comm);
  auto wavefunction_pool =
      MinimalWaveFunctionPool::make_diamondC_1x1x1(test_project.getRuntimeOptions(), comm, particle_pool);
  auto& pset            = *(particle_pool.getParticleSet("e"));
  auto hamiltonian_pool = MinimalHamiltonianPool::make_hamWithEE(comm, particle_pool, wavefunction_pool);
  TrialWaveFunction& twf(wavefunction_pool.getWaveFunction().value());
  QMCHamiltonian& ham(hamiltonian_pool.getHamiltonian().value());
  EstimatorManagerNew emn(ham, comm);
  emn.constructEstimators(std::move(emi), pset, twf, ham, particle_pool.getPool());

  CHECK(emn.getNumEstimators() == 3);
  // Because the only scalar estimator becomes the main estimator.
  CHECK(emn.getNumScalarEstimators() == 0);
  EstimatorManagerNewTestAccess emnta(emn);
  CHECK(emnta.getMainEstimator().getName() == "LocalEnergyEstimator");

  // Check behavior when multiple "main" estimators are in the input
  // Each should override the previous main input as this is the behavior of legacy.
  Libxml2Document estimators_doc2 = createEstimatorManagerNewInputXML();
  EstimatorManagerInput emi2(estimators_doc2.getRoot());

  CHECK(emi2.get_estimator_inputs().size() == n_opest_new_input_xml);
  CHECK(emi2.get_scalar_estimator_inputs().size() == 4);

  EstimatorManagerNew emn2(ham, comm);
  emn2.constructEstimators(std::move(emi2), pset, twf, ham, particle_pool.getPool());
  CHECK(emn2.getNumEstimators() == n_opest_new_input_xml);
  // Because the only scalar estimator becomes the main estimator.
  CHECK(emn2.getNumScalarEstimators() == 0);
  EstimatorManagerNewTestAccess emnta2(emn2);
  CHECK(emnta2.getMainEstimator().getName() == "RMCLocalEnergyEstimator");
}

TEST_CASE("EstimatorManagerNew_estimator_naming", "[estimators]")
{
  ProjectData test_project;
  Communicate& comm(*OHMMS::Controller);

  using namespace testing;
  Libxml2Document estimators_doc = createEstimatorManagerNewVMCInputXML();
  EstimatorManagerInput emi_l(estimators_doc.getRoot());
  Libxml2Document estimators_doc2 = createEstimatorNewGlobalOperatorEstInputXML();
  EstimatorManagerInput emi_g(estimators_doc2.getRoot());
  EstimatorManagerInput emi{emi_l, emi_g};

  CHECK(emi.get_estimator_inputs().size() == n_opest_new_vmc_xml + n_opest_new_global_input_xml);

  auto particle_pool = MinimalParticlePool::make_diamondC_1x1x1(comm);
  auto wavefunction_pool =
      MinimalWaveFunctionPool::make_diamondC_1x1x1(test_project.getRuntimeOptions(), comm, particle_pool);
  auto& pset            = *(particle_pool.getParticleSet("e"));
  auto hamiltonian_pool = MinimalHamiltonianPool::make_hamWithEE(comm, particle_pool, wavefunction_pool);
  TrialWaveFunction& twf(wavefunction_pool.getWaveFunction().value());
  QMCHamiltonian& ham(hamiltonian_pool.getHamiltonian().value());
  EstimatorManagerNew emn(ham, comm);
  emn.constructEstimators(std::move(emi), pset, twf, ham, particle_pool.getPool());
  EstimatorManagerNewTestAccess emnta(emn);
  auto operator_estimators = emnta.getOperatorEstimators();
  std::vector<std::string> names{"OneBodyDensityMatrices", "nofk", "EDcell", "sk1"};
  auto it_names = names.begin();
  for (OperatorEstBase& opest : operator_estimators)
  {
    CHECK(opest.getMyName() == *it_names);
    ++it_names;
  }
}

TEST_CASE("PairCorrelation selects only the requested source", "[estimators]")
{
  const SimulationCell cell;
  ParticleSet electrons(cell);
  electrons.setName("e");
  electrons.getSpeciesSet().addSpecies("u");
  electrons.create({2});
  electrons.R[0] = {0, 0, 0};
  electrons.R[1] = {1.25, 0, 0};

  ParticleSet unrequested(cell);
  unrequested.setName("other");
  unrequested.create({1});
  unrequested.R[0] = {4, 0, 0};
  unrequested.update();
  electrons.addTable(unrequested);

  PairCorrelationEstimator::PSPool pool;
  auto selected = std::make_unique<ParticleSet>(cell);
  selected->setName("selected");
  selected->getSpeciesSet().addSpecies("H");
  selected->create({1});
  selected->R[0] = {0.5, 0, 0};
  selected->update();
  pool.emplace("selected", std::move(selected));

  Libxml2Document doc;
  REQUIRE(doc.parseFromString(R"(<estimator type="PairCorrelation" sources="selected" num_bin="2" rmax="2"/>)"));
  PairCorrelationInput input(doc.getRoot());
  PairCorrelationEstimator estimator(input, pool, electrons);
  electrons.update();

  OperatorEstBase::MCPWalker walker(2);
  walker.Weight = 1;
  FakeRandom<QMCTraits::FullPrecRealType> rng;
  estimator.accumulate({walker}, {electrons}, {}, {}, rng);

  const auto& bins = estimator.get_data();
  REQUIRE(bins.size() == 4);
  CHECK(bins[2] == Approx(1.0 / (4.0 * M_PI / 3)));
  CHECK(bins[3] == 0);
}

TEST_CASE("EstimatorManagerNew::collectMainEstimators", "[estimators]")
{
  Communicate& c(*OHMMS::Controller);

  QMCHamiltonian ham;
  testing::EstimatorManagerNewTest embt(ham, c, 1);
  // by design we have done no averaging here
  // the division by total weight happens only when a block is over and the
  // accumulated data has been reduced down.  So here there should just be simple sums.

  REQUIRE(embt.testReplaceMainEstimator());

  embt.fakeMainScalarSamples();
  embt.collectMainEstimators();
  double correct_value = 5.0;
  CHECK(embt.em.get_AverageCache()[0] == Approx(correct_value));
  correct_value = 8.0;
  CHECK(embt.em.get_AverageCache()[1] == Approx(correct_value));
  correct_value = 11.0;
  CHECK(embt.em.get_AverageCache()[2] == Approx(correct_value));
  correct_value = 14.0;
  CHECK(embt.em.get_AverageCache()[3] == Approx(correct_value));
}

TEST_CASE("EstimatorManagerNew::collectScalarEstimators", "[estimators]")
{
  Communicate& c(*OHMMS::Controller);

  QMCHamiltonian ham;
  testing::EstimatorManagerNewTest embt(ham, c, 1);
  // by design we have done no averaging here
  // the division by total weight happens only when a block is over and the
  // accumulated data has been reduced down.  So here there should just be simple sums.

  embt.fakeScalarSamplesAndCollect();
  double correct_value = 11.0;
  CHECK(embt.em.get_AverageCache()[0] == Approx(correct_value));
  correct_value = 20.0;
  CHECK(embt.em.get_AverageCache()[1] == Approx(correct_value));
  correct_value = 29.0;
  CHECK(embt.em.get_AverageCache()[2] == Approx(correct_value));
  correct_value = 38.0;
  CHECK(embt.em.get_AverageCache()[3] == Approx(correct_value));
}

} // namespace qmcplusplus

namespace qmcplusplus
{
TEST_CASE("Pool-based estimators validate measured particle context before construction", "[estimators][spin_contract]")
{
  auto& comm=*OHMMS::Controller;
  auto pool=MinimalParticlePool::make_diamondC_1x1x1(comm);
  auto& particles=*pool.getParticleSet("e");
  RuntimeOptions options; TrialWaveFunction psi(options); QMCHamiltonian hamiltonian;
  for (const bool energy : {false,true})
  {
    for (const bool wrong_target : {false,true})
    {
      const auto target=wrong_target ? "ion0" : "e";
      const auto body=energy ? std::string("<estimator type='EnergyDensity' name='energy' dynamic='")+target+"'><parameter name='grid'>2 2 2</parameter></estimator>" :
          std::string("<estimator type='StructureFactor' name='sk' target='")+target+"'><parameter name='kpoints'>0 0 0</parameter></estimator>";
      Libxml2Document doc; REQUIRE(doc.parseFromString("<estimators>"+body+"</estimators>"));
      EstimatorManagerInput input(doc.getRoot());
      ParticleSet measured(particles); measured.setName("e");
      if (!wrong_target) measured.setSpinor(true);
      EstimatorManagerNew manager(hamiltonian,comm);
      CHECK_THROWS_AS(manager.constructEstimators(std::move(input),measured,psi,hamiltonian,pool.getPool()),UniformCommunicateError);
      CHECK(manager.getNumEstimators()==0);
    }
  }
}
}

namespace qmcplusplus
{
namespace
{
class WeightedObservable : public OperatorEstBase
{
public:
  explicit WeightedObservable(const std::string& name = "observable")
      : OperatorEstBase(DataLocality::crowd, name, "test")
  {
    data_.resize(2);
  }
  WeightedObservable(const WeightedObservable& other) : OperatorEstBase(other) { data_.resize(2); }
  void startBlock(int) override {}
  std::unique_ptr<OperatorEstBase> spawnCrowdClone() const override
  {
    return std::make_unique<WeightedObservable>(*this);
  }
  void registerOperatorEstimator(hdf_archive&) override
  {
    h5desc_.clear();
    h5desc_.emplace_back(hdf_path{getMyName()});
    h5desc_.back().set_dimensions({2}, 0);
  }
  void accumulate(const RefVector<MCPWalker>& walkers,
                  const RefVector<ParticleSet>&,
                  const RefVector<TrialWaveFunction>&,
                  const RefVector<QMCHamiltonian>&,
                  RandomBase<FullPrecRealType>&) override
  {
    for (const MCPWalker& walker : walkers)
    {
      const auto value = walker.Properties(WalkerProperties::Indexes::LOCALENERGY);
      data_[0] += walker.Weight * value;
      data_[1] += walker.Weight * value * value;
      walkers_weight_ += walker.Weight;
    }
  }
};
} // namespace

TEST_CASE("OperatorEstBase weighted blocks and independent crowd clones", "[estimators][operator_contract]")
{
  WeightedObservable rank;
  auto first  = rank.spawnCrowdClone();
  auto second = rank.spawnCrowdClone();
  auto empty  = rank.spawnCrowdClone();
  OperatorEstBase::MCPWalker light(1), heavy(1);
  light.Weight                                             = 1;
  heavy.Weight                                             = 3;
  light.Properties(WalkerProperties::Indexes::LOCALENERGY) = 2;
  heavy.Properties(WalkerProperties::Indexes::LOCALENERGY) = 4;
  FakeRandom<QMCTraits::FullPrecRealType> rng;
  RefVector<OperatorEstBase> crowds{*first, *second, *empty};
  for (int block = 0; block < 3; ++block)
  {
    first->accumulate({light}, {}, {}, {}, rng);
    second->accumulate({heavy}, {}, {}, {}, rng);
    rank.collect(crowds);
    rank.zero(crowds);
    REQUIRE(rank.get_walkers_weight() == 4);
    rank.normalize(1.0 / rank.get_walkers_weight());
    CHECK(rank.get_data()[0] == Approx(3.5));
    CHECK(rank.get_data()[1] == Approx(13));
    CHECK(first->get_walkers_weight() == 0);
    CHECK(second->get_data()[0] == 0);
    rank.zero();
  }
}

TEST_CASE("OperatorEstBase output preserves the caller's HDF group", "[estimators][operator_contract]")
{
  hdf_archive file;
  REQUIRE(file.create("operator_group_contract.h5"));
  file.push("parent");
  const auto parent = file.group_path_as_string();
  WeightedObservable estimator;
  estimator.registerOperatorEstimator(file);
  estimator.write(file);
  CHECK(file.group_path_as_string() == parent);
  CHECK(file.is_group("observable"));
  file.pop();
}

TEST_CASE("EstimatorManagerCrowd retains full precision block weights", "[estimators][operator_contract]")
{
  QMCHamiltonian ham;
  EstimatorManagerNew manager(ham, *OHMMS::Controller);
  EstimatorManagerCrowd crowd(manager);
  crowd.startBlock(1);
  OperatorEstBase::MCPWalker large(1), small(1);
  large.Weight = 16777216;
  small.Weight = 1;
  FakeRandom<QMCTraits::FullPrecRealType> rng;
  crowd.accumulate({large}, {}, {}, {}, rng);
  crowd.accumulate({small}, {}, {}, {}, rng);
  CHECK(crowd.get_block_weight() == 16777217.0);
  CHECK(crowd.get_block_num_samples() == 2);
  crowd.startBlock(1);
  CHECK(crowd.get_block_weight() == 0);
  CHECK(crowd.get_block_num_samples() == 0);
}

TEST_CASE("OperatorEstBase accumulates independent concurrent crowds",
          "[estimators][operator_contract][estimator_crowd_threads]")
{
  WeightedObservable rank;
  std::array<WeightedObservable, 2> crowds;
  std::array<int, 2> threads{{-1, -1}};
#ifdef _OPENMP
  const int requested = std::min(2, omp_get_max_threads());
#else
  const int requested = 1;
#endif
#pragma omp parallel num_threads(requested)
  {
    const int id = omp_get_thread_num();
    threads[id]  = id;
    OperatorEstBase::MCPWalker walker(1);
    walker.Weight                                             = id + 1;
    walker.Properties(WalkerProperties::Indexes::LOCALENERGY) = id + 2;
    FakeRandom<QMCTraits::FullPrecRealType> rng;
#pragma omp barrier
    crowds[id].accumulate({walker}, {}, {}, {}, rng);
  }
  RefVector<OperatorEstBase> refs;
  double expected = 0, weight = 0;
  for (int id = 0; id < requested; ++id)
  {
    REQUIRE(threads[id] == id);
    refs.emplace_back(crowds[id]);
    expected += (id + 1) * (id + 2);
    weight += id + 1;
  }
  rank.collect(refs);
  rank.normalize(1.0 / rank.get_walkers_weight());
  CHECK(rank.get_data()[0] == Approx(expected / weight));
}

TEST_CASE("EstimatorManagerNew ignores zero-payload diagnostics", "[estimators][operator_contract]")
{
  QMCHamiltonian ham;
  EstimatorManagerNew manager(ham, *OHMMS::Controller);
  testing::EstimatorManagerNewTestAccess access(manager);
  auto diagnostic = std::make_unique<WeightedObservable>();
  diagnostic->get_data().clear();
  access.addOperator(std::move(diagnostic));
  CHECK_NOTHROW(access.reduceOperatorEstimators());
}


TEST_CASE("Operator collection rejects every mismatched crowd before accumulating", "[estimators][operator_contract]")
{
  WeightedObservable rank, good, wrong;
  good.get_data()[0] = 7;
  wrong.get_data().resize(1);
  CHECK_THROWS_AS(rank.collect({good, wrong}), std::runtime_error);
  CHECK(rank.get_data()[0] == 0);
  CHECK(good.get_data()[0] == 7);

  QMCHamiltonian ham;
  EstimatorManagerNew manager(ham, *OHMMS::Controller);
  manager.addEstOperator(std::make_unique<WeightedObservable>());
  std::vector<RefVector<OperatorEstBase>> crowds{{good}, {wrong}};
  CHECK_THROWS_AS(manager.collectOperatorEstimators(crowds), std::runtime_error);
  CHECK(good.get_data()[0] == 7);
  WeightedObservable other_name("different");
  crowds = {{good}, {other_name}};
  CHECK_THROWS_AS(manager.collectOperatorEstimators(crowds), std::runtime_error);
  CHECK(good.get_data()[0] == 7);
  testing::EstimatorManagerNewTestAccess access(manager);
  access.prepareBlockStorage();
  manager.get_AverageCache()[0] = 19;
  FakeEstimator invalid_scalar;
  invalid_scalar.scalars.resize(manager.get_AverageCache().size() + 1);
  CHECK_THROWS_AS(manager.collectMainEstimators({invalid_scalar}), std::runtime_error);
  CHECK(manager.get_AverageCache()[0] == 19);
  invalid_scalar.scalars.resize(1);
  invalid_scalar.FirstIndex = -1;
  CHECK_THROWS_AS(manager.collectMainEstimators({invalid_scalar}), std::runtime_error);
  CHECK(manager.get_AverageCache()[0] == 19);
}

TEST_CASE("EstimatorManagerNew rejects unsafe and colliding output names", "[estimators][operator_contract]")
{
  QMCHamiltonian ham;
  EstimatorManagerNew manager(ham, *OHMMS::Controller);
  CHECK_THROWS_AS(manager.addEstOperator(nullptr), UniformCommunicateError);
  for (const auto& name :
       {std::string{}, std::string{"."}, std::string{".."}, std::string{"nested/name"}, std::string{"null\0tail", 9}})
    CHECK_THROWS_AS(manager.addEstOperator(std::make_unique<WeightedObservable>(name)), UniformCommunicateError);
  CHECK(manager.addEstOperator(std::make_unique<WeightedObservable>("first")) == 0);
  CHECK_THROWS_AS(manager.addEstOperator(std::make_unique<WeightedObservable>("first")), UniformCommunicateError);
  CHECK(manager.addEstOperator(std::make_unique<WeightedObservable>("second")) == 1);
  for (const auto& name : {"LocalEnergy", "BlockWeight", "AcceptRatio"})
  {
    EstimatorManagerNew collision(ham, *OHMMS::Controller);
    collision.addEstOperator(std::make_unique<WeightedObservable>(name));
    CHECK_THROWS_AS(collision.startDriverRun("must_not_create_collision"), UniformCommunicateError);
  }
  CHECK_FALSE(std::filesystem::exists("must_not_create_collision.stat.h5"));
}

TEST_CASE("EstimatorManagerNew restarts file records and closes each output", "[estimators][operator_contract]")
{
  QMCHamiltonian ham;
  EstimatorManagerNew manager(ham, *OHMMS::Controller);
  testing::EstimatorManagerNewTestAccess access(manager);
  manager.addEstOperator(std::make_unique<WeightedObservable>());
  auto& observable = access.getOperatorEstimators()[0].get();
  FakeRandom<QMCTraits::FullPrecRealType> rng;
  OperatorEstBase::MCPWalker walker(1);
  walker.Weight                                             = 2;
  walker.Properties(WalkerProperties::Indexes::LOCALENERGY) = 3;
  std::array<std::string, 2> headers;
  for (int run = 0; run < 2; ++run)
  {
    const auto root = "manager_repeated_run_" + std::to_string(run);
    manager.startDriverRun(root);
    double energy = 0, variance = 0;
    CHECK_THROWS_AS(manager.getApproximateEnergyVariance(energy, variance), UniformCommunicateError);
    const int blocks = 2 - run;
    for (int block = 0; block < blocks; ++block)
    {
      manager.startBlock(1);
      manager.collectMainEstimators({});
      observable.accumulate({walker}, {}, {}, {}, rng);
      manager.stopBlock(0, 0, walker.Weight);
      CHECK(access.getAcceptanceRatio() == 0);
      CHECK(observable.get_walkers_weight() == 0);
    }
    manager.stopDriverRun();
    hdf_archive file;
    REQUIRE(file.open(root + ".stat.h5"));
    std::vector<double> values;
    std::array<size_t, 2> shape{{size_t(blocks), 2}};
    REQUIRE_NOTHROW(file.readSlabReshaped(values, shape, "observable/value"));
    REQUIRE(values.size() == 2 * blocks);
    for (int block = 0; block < blocks; ++block)
    {
      CHECK(values[2 * block] == Approx(3));
      CHECK(values[2 * block + 1] == Approx(9));
    }
    std::ifstream scalar(root + ".scalar.dat");
    REQUIRE(std::getline(scalar, headers[run]));
    int index = -1;
    scalar >> index;
    CHECK(index == 0);
  }
  CHECK(headers[0] == headers[1]);
}

TEST_CASE("EstimatorManagerNew appends or replaces scalar and operator histories",
          "[estimators][operator_contract][estimator_append]")
{
  auto& comm             = *OHMMS::Controller;
  const std::string root = "estimator_append_contract";
  QMCHamiltonian ham;
  FakeRandom<QMCTraits::FullPrecRealType> rng;
  const auto configure = [&](EstimatorManagerNew& manager) {
    testing::EstimatorManagerNewTestAccess access(manager);
    access.addOperator(std::make_unique<WeightedObservable>("first_instance"));
    access.addOperator(std::make_unique<WeightedObservable>("second_instance"));
  };
  const auto block = [&](EstimatorManagerNew& manager, double value) {
    manager.startBlock(1);
    testing::EstimatorManagerNewTestAccess access(manager);
    auto operators = access.getOperatorEstimators();
    for (int i = 0; i < operators.size(); ++i)
    {
      OperatorEstBase::MCPWalker walker(1);
      walker.Weight                                             = i + 1;
      walker.Properties(WalkerProperties::Indexes::LOCALENERGY) = value + comm.rank() + 100 * i;
      operators[i].get().accumulate({walker}, {}, {}, {}, rng);
    }
    manager.stopBlock(1, 0, 1);
  };
  {
    EstimatorManagerNew manager(ham, comm);
    configure(manager);
    manager.startDriverRun(root);
    testing::EstimatorManagerNewTestAccess records(manager);
    CHECK(records.getRecordCount() == 0);
    block(manager, 2);
    block(manager, 4);
    CHECK(records.getRecordCount() == 2);
    manager.stopDriverRun();
    // Same-manager continuation must reconstruct its descriptors' cursors.
    manager.startDriverRun(root, true);
    CHECK(records.getRecordCount() == 2);
    block(manager, 7);
    CHECK(records.getRecordCount() == 3);
    manager.stopDriverRun();
  }
  {
    // A fresh manager models an independent restart with unchanged inputs.
    EstimatorManagerNew manager(ham, comm);
    configure(manager);
    manager.startDriverRun(root, true);
    testing::EstimatorManagerNewTestAccess records(manager);
    CHECK(records.getRecordCount() == 3);
    block(manager, 9);
    CHECK(records.getRecordCount() == 4);
    manager.stopDriverRun();
  }
  if (comm.rank() == 0)
  {
    hdf_archive file;
    REQUIRE(file.open(root + ".stat.h5"));
    Matrix<double> energy;
    file.read(energy, "LocalEnergy/value");
    REQUIRE(energy.rows() == 4);
    const std::array<double, 4> values{{2, 4, 7, 9}};
    for (int instance = 0; instance < 2; ++instance)
    {
      Matrix<double> history;
      file.read(history, std::string(instance ? "second_instance" : "first_instance") + "/value");
      REQUIRE(history.rows() == values.size());
      REQUIRE(history.cols() == 2);
      for (int row = 0; row < values.size(); ++row)
      {
        const double offset           = values[row] + 100 * instance;
        const double rank_mean        = (comm.size() - 1) / 2.0;
        const double rank_square_mean = (comm.size() - 1) * (2 * comm.size() - 1) / 6.0;
        CHECK(history(row, 0) == Approx(offset + rank_mean));
        CHECK(history(row, 1) == Approx(offset * offset + 2 * offset * rank_mean + rank_square_mean));
      }
    }
    std::ifstream scalar(root + ".scalar.dat");
    std::string line;
    int headers = 0, rows = 0;
    while (std::getline(scalar, line))
      if (!line.empty() && line.front() == '#')
        ++headers;
      else if (!line.empty())
      {
        std::istringstream fields(line);
        int index = -1;
        fields >> index;
        CHECK(index == rows++);
      }
    CHECK(headers == 1);
    CHECK(rows == 4);
  }

  // Reopening the same series without append must discard both histories.
  {
    EstimatorManagerNew manager(ham, comm);
    configure(manager);
    manager.startDriverRun(root, false);
    testing::EstimatorManagerNewTestAccess records(manager);
    CHECK(records.getRecordCount() == 0);
    block(manager, 11);
    CHECK(records.getRecordCount() == 1);
    manager.stopDriverRun();
  }
  if (comm.rank() == 0)
  {
    hdf_archive file;
    REQUIRE(file.open(root + ".stat.h5"));
    Matrix<double> history;
    file.read(history, "first_instance/value");
    REQUIRE(history.rows() == 1);
    CHECK(history(0, 0) == Approx(11 + (comm.size() - 1) / 2.0));
    file.read(history, "LocalEnergy/value");
    CHECK(history.rows() == 1);
  }
}

namespace
{
void checkAsciiOnlyAppend(int initial_blocks)
{
  auto& comm             = *OHMMS::Controller;
  const std::string root = "ascii_only_append_" + std::to_string(initial_blocks);
  QMCHamiltonian ham;
  const auto block = [](EstimatorManagerNew& manager) {
    manager.startBlock(1);
    manager.stopBlock(1, 0, 1);
  };
  {
    EstimatorManagerNew manager(ham, comm);
    testing::EstimatorManagerNewTestAccess access(manager);
    access.setMainEstimator(std::make_unique<LocalEnergyEstimator>(ham, false));
    manager.startDriverRun(root);
    CHECK(access.getRecordCount() == 0);
    for (int i = 0; i < initial_blocks; ++i)
      block(manager);
    CHECK(access.getRecordCount() == initial_blocks);
    manager.stopDriverRun();
  }
  std::string original;
  if (comm.rank() == 0)
  {
    std::ifstream scalar(root + ".scalar.dat");
    CHECK(scalar.good());
    original.assign(std::istreambuf_iterator<char>(scalar), std::istreambuf_iterator<char>());
    scalar.close();
    if (initial_blocks > 0)
    {
      const auto last      = original.find_last_not_of("\r\n");
      const auto newline   = last == std::string::npos ? std::string::npos : original.rfind('\n', last);
      const auto first     = newline == std::string::npos ? 0 : newline + 1;
      const auto index     = original.find_first_not_of(" \t", first);
      const auto separator = index == std::string::npos ? std::string::npos : original.find_first_of(" \t", index);
      CHECK(separator != std::string::npos);
      if (separator != std::string::npos)
      {
        original.insert(separator, 6000, ' ');
        std::ofstream widened(root + ".scalar.dat", std::ios::trunc);
        CHECK(widened.good());
        widened << original;
        CHECK(widened.good());
      }
    }
  }
  {
    EstimatorManagerNew manager(ham, comm);
    testing::EstimatorManagerNewTestAccess access(manager);
    access.setMainEstimator(std::make_unique<LocalEnergyEstimator>(ham, false));
    manager.startDriverRun(root, true);
    CHECK(access.getRecordCount() == initial_blocks);
    block(manager);
    CHECK(access.getRecordCount() == initial_blocks + 1);
    manager.stopDriverRun();
  }
  // No further collectives follow the root-only archive assertions.
  if (comm.rank() == 0)
  {
    hdf_archive file;
    REQUIRE(file.open(root + ".stat.h5"));
    CHECK_FALSE(file.is_group("LocalEnergy"));
    std::ifstream scalar(root + ".scalar.dat");
    REQUIRE(scalar.good());
    const std::string contents{std::istreambuf_iterator<char>(scalar), std::istreambuf_iterator<char>()};
    CHECK(contents.compare(0, original.size(), original) == 0);
    std::istringstream lines(contents);
    std::string line;
    int headers = 0, rows = 0;
    while (std::getline(lines, line))
      if (!line.empty() && line.front() == '#')
        ++headers;
      else if (!line.empty())
      {
        std::istringstream fields(line);
        int index = -1;
        fields >> index;
        CHECK(index == rows++);
      }
    CHECK(headers == 1);
    CHECK(rows == initial_blocks + 1);
  }
}
} // namespace

TEST_CASE("EstimatorManagerNew ASCII-only append resumes valid history",
          "[estimators][operator_contract][estimator_append]")
{
  for (const int blocks : {0, 2})
  {
    CAPTURE(blocks);
    checkAsciiOnlyAppend(blocks);
  }
}
} // namespace qmcplusplus
