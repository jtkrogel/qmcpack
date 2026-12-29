//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
// Copyright (c) 2026 QMCPACK developers.
//////////////////////////////////////////////////////////////////////////////////////
#include <catch2/catch_test_macros.hpp>
#include <numeric>
#include "Utilities/for_testing/Catch2Approx.h"
#include "OperatorEstBase.h"
#include "EstimatorManagerNewTest.h"
#include "Message/CommOperators.h"
#include "FakeRandom.h"
#include "Concurrency/OpenMP.h"
#include <array>
#include <algorithm>
#include <limits>
#include <filesystem>
#include "EstimatorManagerCrowd.h"

namespace qmcplusplus
{
namespace
{
class ReductionObservable : public OperatorEstBase
{
public:
  ReductionObservable() : OperatorEstBase(DataLocality::crowd, "reduction", "test") { data_.resize(2); }
  ReductionObservable(const ReductionObservable& other) : OperatorEstBase(other) { data_.resize(2); }
  void startBlock(int) override {}
  std::unique_ptr<OperatorEstBase> spawnCrowdClone() const override
  { return std::make_unique<ReductionObservable>(*this); }
  void accumulate(const RefVector<MCPWalker>& walkers, const RefVector<ParticleSet>&,
                  const RefVector<TrialWaveFunction>&, const RefVector<QMCHamiltonian>&,
                  RandomBase<FullPrecRealType>&) override
  {
    for (const MCPWalker& walker : walkers)
    {
      const auto observable = walker.Properties(WalkerProperties::Indexes::LOCALENERGY);
      data_[0] += walker.Weight * observable;
      data_[1] += walker.Weight * observable * observable;
      walkers_weight_ += walker.Weight;
    }
  }
};
class CountingObservable : public ReductionObservable
{
public:
  std::uint64_t count = 0;
  std::size_t getCounterDataSize() const override { return 1; }
  void packCounters(Counters& values) const override { values[0] = count; }
  void unpackCounters(const Counters& values) override { count = values[0]; }
};

}

TEST_CASE("Batched reductions allow empty local ranks and preserve successive blocks", "[batched_reduction]")
{
  Communicate& comm = *OHMMS::Controller;
  QMCHamiltonian ham;
  EstimatorManagerNew manager(ham, comm);
  testing::EstimatorManagerNewTestAccess access(manager);
  access.addOperator(std::make_unique<ReductionObservable>());
  auto estimators = access.getOperatorEstimators();
  auto& estimator = estimators[0].get();
  double expected = 0, expected_weight = 0;
  for (int rank = 0; rank < comm.size(); ++rank)
    if (comm.size() == 1 || rank != 0)
    {
      expected += (rank + 1.25) * (rank + 2);
      expected_weight += rank + 1.25;
    }
  for (int block = 0; block < 2; ++block)
  {
    if (comm.size() == 1 || comm.rank() != 0)
    {
      OperatorEstBase::MCPWalker walker(1);
      walker.Weight = comm.rank() + 1.25;
      walker.Properties(WalkerProperties::Indexes::LOCALENERGY) = comm.rank() + 2;
      FakeRandom<QMCTraits::FullPrecRealType> rng;
      estimator.accumulate({walker}, {}, {}, {}, rng);
    }
    access.reduceOperatorEstimators();
    if (comm.rank() == 0)
      CHECK(estimator.get_data()[0] == Approx(expected / expected_weight).epsilon(1e-12));
    estimator.zero();
    CHECK(estimator.get_walkers_weight() == 0);
  }

  // Only the previously empty rank contributes. Float storage would round
  // away the smaller weight before the global normalization.
  if (comm.rank() == 0)
  {
    OperatorEstBase::MCPWalker large(1), small(1);
    large.Weight = 16777216;
    small.Weight = 1;
    large.Properties(WalkerProperties::Indexes::LOCALENERGY) = 0;
    small.Properties(WalkerProperties::Indexes::LOCALENERGY) = 1;
    FakeRandom<QMCTraits::FullPrecRealType> rng;
    estimator.accumulate({large, small}, {}, {}, {}, rng);
  }
  access.reduceOperatorEstimators();
  if (comm.rank() == 0)
    CHECK(estimator.get_data()[0] == Approx(1.0 / 16777217.0).epsilon(1e-12));
}

TEST_CASE("Batched reductions combine simultaneous crowds across ranks", "[batched_reduction]")
{
  Communicate& comm = *OHMMS::Controller;
  QMCHamiltonian ham;
  EstimatorManagerNew manager(ham, comm);
  testing::EstimatorManagerNewTestAccess access(manager);
  access.addOperator(std::make_unique<ReductionObservable>());
  std::array<ReductionObservable, 4> crowds;
  std::array<int, 4> observed_threads{{-1, -1, -1, -1}};
  const int threads = std::min(4, omp_get_max_threads());
#pragma omp parallel num_threads(threads)
  {
    const int id = omp_get_thread_num();
    observed_threads[id] = id;
    OperatorEstBase::MCPWalker walker(1);
    walker.Weight = id + 0.5;
    walker.Properties(WalkerProperties::Indexes::LOCALENERGY) = comm.rank() + id + 1;
    FakeRandom<QMCTraits::FullPrecRealType> rng;
#pragma omp barrier
    crowds[id].accumulate({walker}, {}, {}, {}, rng);
  }
  RefVector<OperatorEstBase> refs;
  for (int thread = 0; thread < threads; ++thread)
  {
    REQUIRE(observed_threads[thread] == thread);
    refs.emplace_back(crowds[thread]);
  }
  auto estimators = access.getOperatorEstimators();
  estimators[0].get().collect(refs);
  access.reduceOperatorEstimators();
  if (comm.rank() == 0)
  {
    double expected = 0, weight = 0;
    for (int rank = 0; rank < comm.size(); ++rank)
      for (int thread = 0; thread < threads; ++thread)
      {
        expected += (thread + 0.5) * (rank + thread + 1);
        weight += thread + 0.5;
      }
    CHECK(estimators[0].get().get_data()[0] == Approx(expected / weight).epsilon(1e-12));
  }
}

TEST_CASE("Batched reductions reject zero global weight on every rank", "[batched_reduction]")
{
  QMCHamiltonian ham;
  EstimatorManagerNew manager(ham, *OHMMS::Controller);
  testing::EstimatorManagerNewTestAccess access(manager);
  access.addOperator(std::make_unique<ReductionObservable>());
  CHECK_THROWS_AS(access.reduceOperatorEstimators(), UniformCommunicateError);
  double energy = 0, variance = 0;
  CHECK_THROWS_AS(manager.getApproximateEnergyVariance(energy, variance), UniformCommunicateError);
  // A second collective after the exception ensures all ranks left the same path.
  int participants = 1;
  OHMMS::Controller->allreduce(participants);
  CHECK(participants == OHMMS::Controller->size());
}
TEST_CASE("Batched managers collect genuinely absent local crowds", "[batched_reduction]")
{
  Communicate& comm = *OHMMS::Controller;
  QMCHamiltonian ham;
  EstimatorManagerNew manager(ham, comm);
  testing::EstimatorManagerNewTestAccess access(manager);
  manager.addEstOperator(std::make_unique<ReductionObservable>());
  access.prepareBlockStorage();
  std::vector<RefVector<OperatorEstBase>> operators;
  std::vector<RefVector<ScalarEstimatorBase>> scalars;
  RefVector<ScalarEstimatorBase> main;
  std::unique_ptr<EstimatorManagerCrowd> crowd;
  double local_weight = 0;
  if (comm.size() == 1 || comm.rank() > 0)
  {
    crowd = std::make_unique<EstimatorManagerCrowd>(manager);
    crowd->startBlock(1);
    OperatorEstBase::MCPWalker walker(1);
    walker.Weight = comm.rank() + 1.25;
    walker.Properties(WalkerProperties::Indexes::LOCALENERGY) = comm.rank() + 2;
    FakeRandom<QMCTraits::FullPrecRealType> rng;
    crowd->accumulate({walker}, {}, {}, {}, rng);
    local_weight = crowd->get_block_weight();
    main.emplace_back(crowd->get_main_estimator());
    scalars.push_back(crowd->get_scalar_estimators());
    operators.push_back(crowd->get_operator_estimators());
  }
  CHECK_NOTHROW(manager.collectMainEstimators(main));
  CHECK_NOTHROW(manager.collectScalarEstimators(scalars));
  CHECK_NOTHROW(manager.collectOperatorEstimators(operators));
  CHECK_NOTHROW(access.makeBlockAverages(0, 0, local_weight));
  CHECK(access.getAcceptanceRatio() == 0);
  CHECK_NOTHROW(access.reduceOperatorEstimators());
  if (comm.rank() == 0)
  {
    double expected = 0, weight = 0;
    for (int rank = 0; rank < comm.size(); ++rank)
      if (comm.size() == 1 || rank > 0)
      {
        weight += rank + 1.25;
        expected += (rank + 1.25) * (rank + 2);
      }
    CHECK(manager.get_AverageCache()[0] == Approx(expected / weight));
    CHECK(access.getOperatorEstimators()[0].get().get_data()[0] == Approx(expected / weight));
  }
}

TEST_CASE("Batched counters preserve low bits and reject uint64 overflow collectively", "[batched_reduction]")
{
  Communicate& comm = *OHMMS::Controller;
  QMCHamiltonian ham;
  enum class Scenario { low_bits, maximum, overflow };
  constexpr auto large = (std::uint64_t(1) << 53) + 1;
  constexpr auto maximum = std::numeric_limits<std::uint64_t>::max();
  const std::uint64_t ranks = comm.size();
  for (const auto scenario : {Scenario::low_bits, Scenario::maximum, Scenario::overflow})
  {
    const bool overflow = scenario == Scenario::overflow;
    if (overflow && ranks == 1)
      continue;
    CAPTURE(static_cast<int>(scenario));
    EstimatorManagerNew manager(ham, comm);
    testing::EstimatorManagerNewTestAccess access(manager);
    auto observable = std::make_unique<CountingObservable>();
    auto& counter = *observable;
    if (scenario == Scenario::low_bits)
      counter.count = large + comm.rank();
    else
      counter.count = comm.rank() == 0 ? maximum : (overflow && comm.rank() == 1 ? 1 : 0);
    OperatorEstBase::MCPWalker walker(1);
    walker.Weight = 1;
    FakeRandom<QMCTraits::FullPrecRealType> rng;
    counter.accumulate({walker}, {}, {}, {}, rng);
    manager.addEstOperator(std::move(observable));
    if (overflow)
      CHECK_THROWS_AS(access.reduceOperatorEstimators(), UniformCommunicateError);
    else
    {
      CHECK_NOTHROW(access.reduceOperatorEstimators());
      if (comm.rank() == 0)
      {
        const auto expected = scenario == Scenario::low_bits ? ranks * large + ranks * (ranks - 1) / 2 : maximum;
        CHECK(counter.count == expected);
      }
    }
    int participants = 1;
    comm.allreduce(participants);
    CHECK(participants == comm.size());
  }
}

TEST_CASE("Batched acceptance avoids signed and combined-count overflow", "[batched_reduction]")
{
  Communicate& comm = *OHMMS::Controller;
  QMCHamiltonian ham;
  EstimatorManagerNew manager(ham, comm);
  testing::EstimatorManagerNewTestAccess access(manager);
  access.prepareBlockStorage();
  constexpr auto largest = std::numeric_limits<unsigned long>::max();
  const auto accepted = comm.rank() == 0 ? largest : 0;
  const auto rejected = comm.rank() == 0 ? largest / 2 : 0;
  CHECK_NOTHROW(access.makeBlockAverages(accepted, rejected, comm.rank() == 0 ? 1 : 0));
  CHECK(access.getAcceptanceRatio() == Approx(double(largest) / (double(largest) + double(largest / 2))));
  if (comm.size() > 1 && std::numeric_limits<unsigned long>::digits == 64)
  {
    CHECK_THROWS_AS(access.makeBlockAverages(comm.rank() == 0 ? largest : comm.rank() == 1 ? 1 : 0, 0, 1),
                    UniformCommunicateError);
    int participants = 1;
    comm.allreduce(participants);
    CHECK(participants == comm.size());
  }
}

TEST_CASE("Batched manager reports root file creation failure on every rank", "[batched_reduction]")
{
  Communicate& comm = *OHMMS::Controller;
  QMCHamiltonian ham;
  EstimatorManagerNew manager(ham, comm);
  const std::string missing_directory = "estimator_output_missing_directory";
  REQUIRE_FALSE(std::filesystem::exists(missing_directory));
  CHECK_THROWS_AS(manager.startDriverRun(missing_directory + "/output"), UniformCommunicateError);
  int participants = 1;
  comm.allreduce(participants);
  CHECK(participants == comm.size());
  CHECK_NOTHROW(manager.startDriverRun("estimator_output_after_failure"));
  manager.stopDriverRun();
  const std::string blocked_root = "estimator_blocked_hdf";
  if (comm.rank() == 0)
  {
    std::filesystem::remove(blocked_root + ".stat.h5");
    std::filesystem::create_directory(blocked_root + ".stat.h5");
  }
  comm.barrier();
  CHECK_THROWS_AS(manager.startDriverRun(blocked_root), UniformCommunicateError);
  participants = 1;
  comm.allreduce(participants);
  CHECK(participants == comm.size());
  if (comm.rank() == 0)
    std::filesystem::remove(blocked_root + ".stat.h5");
  comm.barrier();
  CHECK_NOTHROW(manager.startDriverRun(blocked_root));
  manager.stopDriverRun();
}



} // namespace qmcplusplus
