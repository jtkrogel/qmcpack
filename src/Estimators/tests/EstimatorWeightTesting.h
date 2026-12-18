// Copyright (c) 2026 QMCPACK developers. Distributed under the UIUC/NCSA license.
#ifndef QMCPLUSPLUS_ESTIMATOR_WEIGHT_TESTING_H
#define QMCPLUSPLUS_ESTIMATOR_WEIGHT_TESTING_H
#include <catch2/catch_test_macros.hpp>
#include "OperatorEstBase.h"
#include "TrialWaveFunction.h"
#include "FakeRandom.h"
#include "CPU/math.hpp"
#include "Message/UniformCommunicateError.h"
#include <cstring>
#include <limits>

namespace qmcplusplus::testing
{
class WeightCountingRandom : public FakeRandom<double>
{
public:
  double operator()() override { ++calls; return 0.137; }
  size_t calls = 0;
};

inline void checkEstimatorWeightErrors(OperatorEstBase& estimator, ParticleSet& particles, TrialWaveFunction& psi)
{
  INFO("estimator=" << estimator.getMyType());
  for (const double invalid : {-0.5, std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
  {
    estimator.zero();
    PooledData<double> before, after;
    estimator.packData(before);
    OperatorEstBase::Counters counters_before(estimator.getCounterDataSize()), counters_after(estimator.getCounterDataSize());
    estimator.packCounters(counters_before);
    OperatorEstBase::MCPWalker first(particles.getTotalNum()), bad(particles.getTotalNum());
    first.Weight = 2;
    bad.Weight = invalid;
    WeightCountingRandom random;
    bool caught = false;
    try
    {
      estimator.accumulate({first, bad}, {particles, particles}, {psi, psi}, {}, random);
    }
    catch (const std::runtime_error& error)
    {
      caught = true;
      // Such a fault may occur on only one rank. Production must take the
      // nonuniform abort path rather than waiting in a communicator barrier.
      CHECK(dynamic_cast<const UniformCommunicateError*>(&error) == nullptr);
    }
    CHECK(caught);
    CHECK(random.calls == 0);
    CHECK(qmcplusplus::isfinite(estimator.get_walkers_weight()));
    CHECK(estimator.get_walkers_weight() == 0);
    estimator.packData(after);
    REQUIRE(before.size() == after.size());
    if (before.size())
      CHECK(std::memcmp(before.data(), after.data(), before.size() * sizeof(double)) == 0);
    estimator.packCounters(counters_after);
    CHECK(counters_before == counters_after);
  }
}

inline void checkZeroWeight(OperatorEstBase& estimator, ParticleSet& particles, TrialWaveFunction& undefined_state,
                            bool count_measurement = false)
{
  INFO("zero estimator=" << estimator.getMyType());
  estimator.zero();
  PooledData<double> before, after;
  estimator.packData(before);
  OperatorEstBase::MCPWalker walker(particles.getTotalNum());
  walker.Weight = 0;
  WeightCountingRandom random;
  CHECK_NOTHROW(estimator.accumulate({walker}, {particles}, {undefined_state}, {}, random));
  CHECK(random.calls == 0);
  CHECK(qmcplusplus::isfinite(estimator.get_walkers_weight()));
  CHECK(estimator.get_walkers_weight() == 0);
  estimator.packData(after);
  REQUIRE(before.size() == after.size());
  if (before.size())
    CHECK(std::memcmp(before.data(), after.data(), before.size() * sizeof(double)) == 0);
  OperatorEstBase::Counters counters(estimator.getCounterDataSize());
  estimator.packCounters(counters);
  for (const auto count : counters)
    CHECK(count == (count_measurement ? 1 : 0));
}
} // namespace qmcplusplus::testing
#endif
