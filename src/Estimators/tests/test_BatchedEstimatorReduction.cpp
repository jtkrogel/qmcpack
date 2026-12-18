//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
// Copyright (c) 2026 QMCPACK developers.
//////////////////////////////////////////////////////////////////////////////////////
#include <catch2/catch_test_macros.hpp>
#include "EstimatorBenchmark.h"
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

TEST_CASE("Batched counters accept the full uint64 range and reject overflow collectively", "[batched_reduction]")
{
  Communicate& comm = *OHMMS::Controller;
  QMCHamiltonian ham;
  for (bool overflow : {false, true})
  {
    if (overflow && comm.size() == 1)
      continue;
    EstimatorManagerNew manager(ham, comm);
    testing::EstimatorManagerNewTestAccess access(manager);
    auto observable = std::make_unique<CountingObservable>();
    auto& counter = *observable;
    counter.count = comm.rank() == 0 ? std::numeric_limits<std::uint64_t>::max() :
        (overflow && comm.rank() == 1 ? 1 : 0);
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
        CHECK(counter.count == std::numeric_limits<std::uint64_t>::max());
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


namespace
{
class BenchmarkReductionObservable : public OperatorEstBase
{
public:
  explicit BenchmarkReductionObservable(std::size_t fields)
      : OperatorEstBase(DataLocality::crowd, "performance", "analytic") { data_.resize(fields); }
  BenchmarkReductionObservable(const BenchmarkReductionObservable& other) : OperatorEstBase(other)
  { data_.resize(other.data_.size()); }
  void startBlock(int) override {}
  std::unique_ptr<OperatorEstBase> spawnCrowdClone() const override
  { return std::make_unique<BenchmarkReductionObservable>(*this); }
  void accumulate(const RefVector<MCPWalker>& walkers, const RefVector<ParticleSet>&,
                  const RefVector<TrialWaveFunction>&, const RefVector<QMCHamiltonian>&,
                  RandomBase<FullPrecRealType>&) override
  {
    double sum = 0, weight = 0;
    for (const MCPWalker& walker : walkers)
    { sum += walker.Weight * walker.Properties(WalkerProperties::LOCALENERGY); weight += walker.Weight; }
    for (std::size_t field = 0; field < data_.size(); ++field) data_[field] += sum * (1 + 0.0625 * (field % 16));
    walkers_weight_ += weight;
    count_ += walkers.size();
  }
  void collect(const RefVector<OperatorEstBase>& crowds) override
  {
    OperatorEstBase::collect(crowds);
    for (const OperatorEstBase& crowd : crowds) count_ += dynamic_cast<const BenchmarkReductionObservable&>(crowd).count_;
  }
  void registerOperatorEstimator(hdf_archive&) override
  {
    h5desc_.clear(); h5desc_.emplace_back(hdf_path(my_name_));
    h5desc_.back().set_dimensions({static_cast<int>(data_.size())}, 0);
  }
  std::size_t getCounterDataSize() const override { return 1; }
  void packCounters(Counters& values) const override { values[0] = count_; }
  void unpackCounters(const Counters& values) override { count_ = values[0]; }
  void zero() override { OperatorEstBase::zero(); count_ = 0; }
private:
  std::uint64_t count_ = 0;
};
}

TEST_CASE("Batched manager stage latency with actual threads and MPI maximum wall time", "[.][manager_benchmark]")
{
  namespace bench = testing::benchmark;
  Communicate& comm = *OHMMS::Controller;
  const int threads = omp_get_max_threads();
#ifdef HAVE_MPI
  int provided = MPI_THREAD_SINGLE;
  MPI_Query_thread(&provided);
  if (threads > 1) REQUIRE(provided >= MPI_THREAD_FUNNELED);
#endif
  const bool empty_rank = std::getenv("QMC_ESTIMATOR_BENCH_EMPTY_RANK") && comm.size() > 1;
  const std::array<int, 3> payloads{{2, 4096, 65536}};
  constexpr int global_walkers = 512, steps = 16;
  double expected_sum = 0, expected_weight = 0;
  for (int g = 0; g < global_walkers; ++g)
  { const double w = 1 + 0.25 * (g % 7); expected_sum += w * (-2 + 0.125 * g); expected_weight += w; }
  for (int shape = 0; shape < payloads.size(); ++shape)
  {
    if (bench::selectedCase() >= 0 && shape != bench::selectedCase()) continue;
    QMCHamiltonian ham;
    EstimatorManagerNew manager(ham, comm);
    testing::EstimatorManagerNewTestAccess access(manager);
    access.addOperator(std::make_unique<BenchmarkReductionObservable>(payloads[shape]));
    const std::string root = "manager_performance_" + std::to_string(shape);
    manager.startDriverRun(root);
    std::vector<std::unique_ptr<EstimatorManagerCrowd>> crowds;
    std::vector<std::vector<OperatorEstBase::MCPWalker>> walkers(threads);
    std::vector<RefVector<OperatorEstBase::MCPWalker>> walker_refs(threads);
    std::vector<RefVector<OperatorEstBase>> operator_refs;
    std::vector<int> observed(threads, -1);
    for (int t = 0; t < threads; ++t)
    {
      crowds.push_back(std::make_unique<EstimatorManagerCrowd>(manager));
      operator_refs.push_back(crowds.back()->get_operator_estimators());
      const int active_workers = (comm.size() - (empty_rank ? 1 : 0)) * threads;
      const int worker = (comm.rank() - (empty_rank ? 1 : 0)) * threads + t;
      const int first = worker < 0 ? 0 : global_walkers * worker / active_workers;
      const int last = worker < 0 ? 0 : global_walkers * (worker + 1) / active_workers;
      for (int g = first; g < last; ++g)
      {
        walkers[t].emplace_back(1);
        walkers[t].back().Weight = 1 + 0.25 * (g % 7);
        walkers[t].back().Properties(WalkerProperties::LOCALENERGY) = -2 + 0.125 * g;
        walkers[t].back().Properties(WalkerProperties::LOCALPOTENTIAL) = 0;
      }
      walker_refs[t] = makeRefVector<OperatorEstBase::MCPWalker>(walkers[t]);
    }
    auto rank_estimators = access.getOperatorEstimators();
    auto clear = [&]() {
      access.zeroOperators();
      for (auto& crowd : crowds)
      { crowd->startBlock(steps); crowd->get_main_estimator().clear(); for (OperatorEstBase& op : crowd->get_operator_estimators()) op.zero(); }
    };
    auto accumulate = [&]() {
#pragma omp parallel num_threads(threads)
      {
        const int t = omp_get_thread_num();
        observed[t] = t;
        FakeRandom<double> rng;
#pragma omp barrier
        for (int step = 0; step < steps; ++step) crowds[t]->accumulate(walker_refs[t], {}, {}, {}, rng);
      }
    };
    auto collect = [&]() { manager.collectOperatorEstimators(operator_refs); };
    auto reduce = [&]() { access.reduceOperatorEstimators(); };
    auto check_reduced = [&]() {
      if (comm.rank() == 0)
      {
        const auto& data = rank_estimators[0].get().get_data();
        for (size_t field = 0; field < data.size(); ++field)
          if (std::abs(data[field] - expected_sum / expected_weight * (1 + 0.0625 * (field % 16))) > 1e-11)
            FAIL_CHECK("Manager benchmark weighted result mismatch at " << field);
        OperatorEstBase::Counters counts(1);
        rank_estimators[0].get().packCounters(counts);
        CHECK(counts[0] == global_walkers * steps);
      }
      for (int t = 0; t < threads; ++t) CHECK(observed[t] == t);
    };
    auto measure_stage = [&](const char* stage, auto setup, auto operation) {
      std::vector<double> times;
      for (int repeat = 0; repeat < (bench::verifyOnly() ? 1 : 7); ++repeat)
      {
        setup(); comm.barrier();
        const auto start = bench::Clock::now(); operation();
        double elapsed = bench::seconds(start), maximum = elapsed;
#ifdef HAVE_MPI
        MPI_Allreduce(&elapsed, &maximum, 1, MPI_DOUBLE, MPI_MAX, comm.getMPI());
#endif
        times.push_back(maximum);
      }
      if (comm.rank() == 0) bench::print("MANAGER_BENCH", shape, stage, bench::summarize(std::move(times)), payloads[shape] * sizeof(double));
    };
    measure_stage("crowd_accumulate", clear, accumulate);
    collect(); reduce(); check_reduced();
    measure_stage("collect_reset", [&]() { clear(); accumulate(); }, collect);
    for (const auto& crowd : crowds)
      for (const OperatorEstBase& op : crowd->get_operator_estimators()) CHECK(op.get_walkers_weight() == 0);
    reduce(); check_reduced();
    measure_stage("pack_MPI_normalize", [&]() { clear(); accumulate(); collect(); }, reduce);
    check_reduced();
    const auto capacity = access.operatorBufferCapacity();
    measure_stage("root_HDF_write_flush", [&]() { clear(); accumulate(); collect(); reduce(); }, [&]() { access.writeOperators(); });
    check_reduced();
    CHECK(access.operatorBufferCapacity() == capacity);
    manager.stopDriverRun(); comm.barrier();
    hdf_archive file;
    REQUIRE(file.open(root + ".stat.h5", H5F_ACC_RDONLY));
    std::vector<double> values;
    const std::array<size_t, 2> dimensions{{bench::verifyOnly() ? 1u : 7u, size_t(payloads[shape])}};
    REQUIRE_NOTHROW(file.readSlabReshaped(values, dimensions, "performance/value"));
    for (size_t block = 0; block < dimensions[0]; ++block)
      for (size_t field = 0; field < dimensions[1]; ++field)
        if (std::abs(values[block * dimensions[1] + field] - expected_sum / expected_weight * (1 + 0.0625 * (field % 16))) > 1e-11)
          FAIL_CHECK("Manager benchmark HDF weighted block mismatch");
    if (comm.rank() == 0 && !bench::verifyOnly()) std::cout << "MANAGER_SHAPE," << shape << ',' << comm.size() << ',' << threads
        << ',' << global_walkers << ',' << steps << ',' << payloads[shape] << ',' << empty_rank << ','
        << std::accumulate(capacity.begin(), capacity.end(), size_t(0)) << '\n';
  }
}

} // namespace qmcplusplus
