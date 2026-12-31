// Copyright (c) 2026 QMCPACK developers. Distributed under the UIUC/NCSA license.
#ifndef QMCPLUSPLUS_ESTIMATOR_WEIGHT_TESTING_H
#define QMCPLUSPLUS_ESTIMATOR_WEIGHT_TESTING_H
#include <catch2/catch_test_macros.hpp>
#include "OperatorEstBase.h"
#include "TrialWaveFunction.h"
#include "FakeRandom.h"
#include "CPU/math.hpp"
#include <cstring>

namespace qmcplusplus::testing
{
class WeightCountingRandom : public FakeRandom<double>
{
public:
  double operator()() override
  {
    ++calls;
    return 0.137;
  }
  size_t calls = 0;
};

inline void checkZeroWeight(OperatorEstBase& estimator, ParticleSet& particles, TrialWaveFunction& undefined_state)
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
    CHECK(count == 0);
}
} // namespace qmcplusplus::testing
#endif
