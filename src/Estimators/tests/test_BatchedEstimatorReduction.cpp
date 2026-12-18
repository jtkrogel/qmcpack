//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
// Copyright (c) 2026 QMCPACK developers.
//////////////////////////////////////////////////////////////////////////////////////
#include <catch2/catch_test_macros.hpp>
#include "Utilities/for_testing/Catch2Approx.h"
#include "OperatorEstBase.h"
#include "EstimatorManagerNewTest.h"
#include "Message/CommOperators.h"
#include "FakeRandom.h"
#include "Concurrency/OpenMP.h"
#include <array>
#include <algorithm>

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
  for (int block = 0; block < 3; ++block)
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
}

TEST_CASE("Batched reductions combine simultaneous crowds across ranks", "[batched_reduction]")
{
  Communicate& comm = *OHMMS::Controller;
  QMCHamiltonian ham;
  EstimatorManagerNew manager(ham, comm);
  testing::EstimatorManagerNewTestAccess access(manager);
  access.addOperator(std::make_unique<ReductionObservable>());
  std::array<ReductionObservable, 2> crowds;
  std::array<int, 2> observed_threads{{-1, -1}};
  const int threads = std::min(2, omp_get_max_threads());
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
  // A second collective after the exception ensures all ranks left the same path.
  int participants = 1;
  OHMMS::Controller->allreduce(participants);
  CHECK(participants == OHMMS::Controller->size());
}
TEST_CASE("Batched additive counters remain exact above double integer precision", "[batched_reduction]")
{
  Communicate& comm = *OHMMS::Controller;
  QMCHamiltonian ham;
  EstimatorManagerNew manager(ham, comm);
  testing::EstimatorManagerNewTestAccess access(manager);
  auto observable = std::make_unique<CountingObservable>();
  auto& counter = *observable;
  constexpr std::uint64_t large = (std::uint64_t(1) << 53) + 1;
  counter.count = large + comm.rank();
  OperatorEstBase::MCPWalker walker(1);
  walker.Weight = comm.rank() + 1;
  FakeRandom<QMCTraits::FullPrecRealType> rng;
  counter.accumulate({walker}, {}, {}, {}, rng);
  access.addOperator(std::move(observable));
  access.reduceOperatorEstimators();
  if (comm.rank() == 0)
  {
    const std::uint64_t ranks = comm.size();
    CHECK(counter.count == ranks * large + ranks * (ranks - 1) / 2);
  }
}

} // namespace qmcplusplus
