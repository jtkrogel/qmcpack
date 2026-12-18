// Copyright (c) 2026 QMCPACK developers. Distributed under the UIUC/NCSA license.
#ifndef QMCPLUSPLUS_ESTIMATOR_BENCHMARK_H
#define QMCPLUSPLUS_ESTIMATOR_BENCHMARK_H
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <vector>
#include <atomic>

namespace qmcplusplus::testing::benchmark
{
using Clock = std::chrono::steady_clock;
inline bool verifyOnly() { return std::getenv("QMC_ESTIMATOR_BENCH_VERIFY_ONLY") != nullptr; }
inline bool reverse() { return std::getenv("QMC_ESTIMATOR_BENCH_REVERSE") != nullptr; }
inline int selectedCase()
{
  const char* value = std::getenv("QMC_ESTIMATOR_BENCH_CASE");
  return value ? std::stoi(value) : -1;
}
inline std::string mode()
{
  const char* value = std::getenv("QMC_ESTIMATOR_BENCH_MODE");
  return value ? value : "both";
}
inline double seconds(Clock::time_point start)
{ return std::chrono::duration<double>(Clock::now() - start).count(); }
inline std::array<double, 3> summarize(std::vector<double> values)
{
  std::sort(values.begin(), values.end());
  return {values.front(), values[values.size() / 2], values.back()};
}
// Setup is deliberately outside the measured interval. Fences prevent moving
// memory work across repetitions; they do not synchronize workers or MPI ranks.
template<class Setup, class Operation>
std::array<double, 3> measure(Setup&& setup, Operation&& operation, int calls = 1)
{
  std::vector<double> times;
  for (int repeat = 0; repeat < (verifyOnly() ? 1 : 7); ++repeat)
  {
    setup();
    const auto start = Clock::now();
    for (int call = 0; call < calls; ++call)
    {
      std::atomic_signal_fence(std::memory_order_seq_cst);
      operation();
    }
    times.push_back(seconds(start) / calls);
  }
  return summarize(std::move(times));
}
inline void print(const std::string& family, int index, const std::string& path,
                  const std::array<double, 3>& times, std::size_t bytes = 0)
{
  if (!verifyOnly())
    std::cout << family << ',' << index << ',' << path << ',' << std::setprecision(10)
              << times[0] << ',' << times[1] << ',' << times[2] << ',' << bytes << '\n';
}
} // namespace qmcplusplus::testing::benchmark
#endif
