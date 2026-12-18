//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
// Copyright (c) 2026 QMCPACK developers.
//////////////////////////////////////////////////////////////////////////////////////

#include <catch2/catch_test_macros.hpp>
#include "Utilities/for_testing/Catch2Approx.h"
#include "OperatorEstBase.h"
#include "EstimatorManagerCrowd.h"
#include "EstimatorManagerNewTest.h"
#include "FakeRandom.h"
#include "Concurrency/OpenMP.h"
#include <array>
#include <algorithm>
#include <fstream>
#include <filesystem>

namespace qmcplusplus
{
namespace
{
class WeightedObservable : public OperatorEstBase
{
public:
  explicit WeightedObservable(const std::string& name = "observable") : OperatorEstBase(DataLocality::crowd, name, "test") { data_.resize(2); }
  WeightedObservable(const WeightedObservable& other) : OperatorEstBase(other) { data_.resize(2); }
  void startBlock(int) override {}
  std::unique_ptr<OperatorEstBase> spawnCrowdClone() const override
  { return std::make_unique<WeightedObservable>(*this); }
  void registerOperatorEstimator(hdf_archive&) override
  {
    h5desc_.clear();
    h5desc_.emplace_back(hdf_path{getMyName()});
    h5desc_.back().set_dimensions({2}, 0);
  }
  void accumulate(const RefVector<MCPWalker>& walkers, const RefVector<ParticleSet>&,
                  const RefVector<TrialWaveFunction>&, const RefVector<QMCHamiltonian>&,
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
}

TEST_CASE("OperatorEstBase weighted blocks and independent crowd clones", "[estimators][operator_contract]")
{
  WeightedObservable rank;
  auto first = rank.spawnCrowdClone();
  auto second = rank.spawnCrowdClone();
  auto empty = rank.spawnCrowdClone();
  OperatorEstBase::MCPWalker light(1), heavy(1);
  light.Weight = 1;
  heavy.Weight = 3;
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

TEST_CASE("OperatorEstBase accumulates independent concurrent crowds", "[estimators][operator_contract]")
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
    threads[id] = id;
    OperatorEstBase::MCPWalker walker(1);
    walker.Weight = id + 1;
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

TEST_CASE("EstimatorManagerNew full precision operator reduction", "[estimators][operator_contract]")
{
  QMCHamiltonian ham;
  EstimatorManagerNew manager(ham, *OHMMS::Controller);
  testing::EstimatorManagerNewTestAccess access(manager);
  auto estimator = std::make_unique<WeightedObservable>();
  OperatorEstBase::MCPWalker large(1), small(1);
  large.Weight = 16777216;
  small.Weight = 1;
  large.Properties(WalkerProperties::Indexes::LOCALENERGY) = 0;
  small.Properties(WalkerProperties::Indexes::LOCALENERGY) = 1;
  FakeRandom<QMCTraits::FullPrecRealType> rng;
  estimator->accumulate({large, small}, {}, {}, {}, rng);
  access.addOperator(std::move(estimator));
  access.reduceOperatorEstimators();
  const auto operators = access.getOperatorEstimators();
  CHECK(operators[0].get().get_data()[0] == Approx(1.0 / 16777217.0).epsilon(1e-12));
}

TEST_CASE("EstimatorManagerNew rejects an empty weighted operator block", "[estimators][operator_contract]")
{
  QMCHamiltonian ham;
  EstimatorManagerNew manager(ham, *OHMMS::Controller);
  testing::EstimatorManagerNewTestAccess access(manager);
  access.addOperator(std::make_unique<WeightedObservable>());
  CHECK_THROWS_AS(access.reduceOperatorEstimators(), UniformCommunicateError);
  double energy = 0, variance = 0;
  CHECK_THROWS_AS(manager.getApproximateEnergyVariance(energy, variance), UniformCommunicateError);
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
  for (const auto& name : {std::string{}, std::string{"."}, std::string{".."}, std::string{"nested/name"},
                           std::string{"null\0tail", 9}})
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
  walker.Weight = 2;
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

} // namespace qmcplusplus
