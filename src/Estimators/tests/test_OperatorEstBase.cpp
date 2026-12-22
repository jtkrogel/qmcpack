//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
// Copyright (c) 2026 QMCPACK developers.
//////////////////////////////////////////////////////////////////////////////////////

#include <catch2/catch_test_macros.hpp>
#include "Utilities/for_testing/Catch2Approx.h"
#include "OperatorEstBase.h"
#include "Estimators/LocalEnergyEstimator.h"
#include "EstimatorManagerCrowd.h"
#include "EstimatorManagerNewTest.h"
#include "FakeRandom.h"
#include "Concurrency/OpenMP.h"
#include <array>
#include <algorithm>
#include <fstream>
#include <iterator>
#include <filesystem>
#include <sstream>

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

namespace qmcplusplus
{
TEST_CASE("EstimatorManagerNew append preserves existing scalar and operator histories",
          "[estimators][operator_contract][estimator_append]")
{
  auto& comm = *OHMMS::Controller;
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
      walker.Weight = i + 1;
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
        const double offset = values[row] + 100 * instance;
        const double rank_mean = (comm.size() - 1) / 2.0;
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
    file.close();
  }
}

TEST_CASE("EstimatorManagerNew nonappend starts a fresh history",
          "[estimators][operator_contract][estimator_append]")
{
  auto& comm = *OHMMS::Controller;
  const std::string root = "estimator_fresh_history_contract";
  QMCHamiltonian ham;
  FakeRandom<QMCTraits::FullPrecRealType> rng;
  // Finish every collective before any root-only fatal assertion.
  for (const int blocks : {3, 1})
  {
    EstimatorManagerNew manager(ham, comm);
    testing::EstimatorManagerNewTestAccess access(manager);
    access.addOperator(std::make_unique<WeightedObservable>("first_instance"));
    manager.startDriverRun(root, false);
    CHECK(access.getRecordCount() == 0);
    for (int block = 0; block < blocks; ++block)
    {
      manager.startBlock(1);
      OperatorEstBase::MCPWalker walker(1);
      walker.Weight = 1;
      walker.Properties(WalkerProperties::Indexes::LOCALENERGY) = 11 + block + comm.rank();
      access.getOperatorEstimators()[0].get().accumulate({walker}, {}, {}, {}, rng);
      manager.stopBlock(1, 0, 1);
    }
    CHECK(access.getRecordCount() == blocks);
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
  }
}
} // namespace qmcplusplus

namespace qmcplusplus
{
namespace
{
void checkAsciiOnlyAppend(int initial_blocks)
{
  auto& comm = *OHMMS::Controller;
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
      const auto last = original.find_last_not_of("\r\n");
      const auto newline = last == std::string::npos ? std::string::npos : original.rfind('\n', last);
      const auto first = newline == std::string::npos ? 0 : newline + 1;
      const auto index = original.find_first_not_of(" \t", first);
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

TEST_CASE("EstimatorManagerNew ASCII-only append resumes a header-only file",
          "[estimators][operator_contract][estimator_append]")
{
  checkAsciiOnlyAppend(0);
}

TEST_CASE("EstimatorManagerNew ASCII-only append reads a wide final record",
          "[estimators][operator_contract][estimator_append]")
{
  checkAsciiOnlyAppend(2);
}
} // namespace qmcplusplus
