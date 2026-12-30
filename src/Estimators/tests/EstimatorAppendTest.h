//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
// Copyright (c) 2026 QMCPACK developers.
//////////////////////////////////////////////////////////////////////////////////////
#ifndef QMCPLUSPLUS_ESTIMATOR_APPEND_TEST_H
#define QMCPLUSPLUS_ESTIMATOR_APPEND_TEST_H
#include <catch2/catch_test_macros.hpp>
#include "OperatorEstBase.h"
#include "hdf/hdf_archive.h"
#include <algorithm>
#include <array>
#include <utility>
#include <vector>
namespace qmcplusplus::testing
{
inline auto readAppendHistory(hdf_archive& file, const std::string& path)
{
  std::vector<int> shape;
  REQUIRE(file.getShape<double>(path, shape));
  std::vector<double> values;
  if (shape.size() == 2)
    file.readSlabReshaped(values, std::array<std::size_t, 2>{{std::size_t(shape[0]), std::size_t(shape[1])}}, path);
  else if (shape.size() == 3)
    file.readSlabReshaped(values,
                          std::array<std::size_t, 3>{
                              {std::size_t(shape[0]), std::size_t(shape[1]), std::size_t(shape[2])}},
                          path);
  else if (shape.size() == 4)
    file.readSlabReshaped(values,
                          std::array<std::size_t, 4>{{std::size_t(shape[0]), std::size_t(shape[1]),
                                                      std::size_t(shape[2]), std::size_t(shape[3])}},
                          path);
  else
    FAIL("Unexpected estimator history rank");
  return std::make_pair(shape, values);
}
// Re-registration resets cursors. Exercise virtual continuation through the base
// interface, then distinguish the appended zero row from the preserved history.
inline void checkCustomOutputAppend(OperatorEstBase& estimator,
                                    hdf_archive& file,
                                    const std::vector<std::string>& paths)
{
  const auto parent = file.group_path_as_string();
  std::vector<std::pair<std::vector<int>, std::vector<double>>> histories;
  for (const auto& path : paths)
    histories.push_back(readAppendHistory(file, path));
  estimator.registerOperatorEstimator(file);
  estimator.resumeOutput(file);
  CHECK(file.group_path_as_string() == parent);
  estimator.zero();
  estimator.write(file);
  CHECK(file.group_path_as_string() == parent);
  bool nonzero_history = false;
  for (std::size_t dataset = 0; dataset < paths.size(); ++dataset)
  {
    INFO(paths[dataset]);
    const auto& [old_shape, old_values] = histories[dataset];
    const auto [shape, values]          = readAppendHistory(file, paths[dataset]);
    auto expected_shape                 = old_shape;
    ++expected_shape[0];
    REQUIRE(shape == expected_shape);
    REQUIRE(values.size() > old_values.size());
    CHECK(std::equal(old_values.begin(), old_values.end(), values.begin()));
    CHECK(std::all_of(values.begin() + old_values.size(), values.end(), [](double v) { return v == 0; }));
    nonzero_history =
        nonzero_history || std::any_of(old_values.begin(), old_values.end(), [](double v) { return v != 0; });
  }
  CHECK(nonzero_history);
}
} // namespace qmcplusplus::testing
#endif
