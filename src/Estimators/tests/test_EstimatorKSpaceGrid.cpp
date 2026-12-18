//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
// Copyright (c) 2026 QMCPACK developers.
//////////////////////////////////////////////////////////////////////////////////////
#include <catch2/catch_test_macros.hpp>
#include "Utilities/for_testing/Catch2Approx.h"
#include "EstimatorKSpaceGrid.h"
#include <limits>

namespace qmcplusplus
{
TEST_CASE("Estimator reciprocal grid has independent cutoff and zero policy", "[estimators][kgrid]")
{
  Lattice lattice;
  lattice.R.diagonal(2 * M_PI);
  lattice.reset();
  const auto shell = EstimatorKSpaceGrid::spherical(lattice, 1);
  REQUIRE(shell.integers.size() == 6);
  for (const auto& k : shell.cartesian)
    CHECK(dot(k, k) == Approx(1));
  const auto with_zero = EstimatorKSpaceGrid::spherical(lattice, 1, {}, true);
  REQUIRE(with_zero.integers.size() == 7);
  CHECK(dot(with_zero.cartesian.front(), with_zero.cartesian.front()) == 0);
  const auto plane = EstimatorKSpaceGrid::spherical(lattice, 1, {}, true, {{true, true, false}});
  CHECK(plane.integers.size() == 5);
}

TEST_CASE("Estimator momentum grid retains shifted integer zero", "[estimators][kgrid]")
{
  Lattice lattice;
  lattice.R.diagonal(2 * M_PI);
  lattice.reset();
  const auto grid = EstimatorKSpaceGrid::spherical(lattice, 0.8, {0.25, 0, 0});
  REQUIRE(grid.integers.size() == 2);
  CHECK(grid.cartesian[0][0] == Approx(0.25));
  CHECK(grid.cartesian[1][0] == Approx(-0.75));
}

TEST_CASE("Estimator reciprocal grid covers a skew-cell sphere", "[estimators][kgrid]")
{
  Lattice lattice;
  lattice.R = Lattice::Tensor_t(2 * M_PI, 0, 0, M_PI, 2 * M_PI, 0, 0, 0, 2 * M_PI);
  lattice.reset();
  const double cutoff = 1.6;
  const auto grid = EstimatorKSpaceGrid::spherical(lattice, cutoff);
  std::set<std::array<int, 3>> actual, expected;
  for (const auto& n : grid.integers)
    actual.insert({n[0], n[1], n[2]});
  // A deliberately larger exhaustive box is an independent membership reference.
  for (int i = -4; i <= 4; ++i)
    for (int j = -4; j <= 4; ++j)
      for (int k = -4; k <= 4; ++k)
      {
        const auto q = lattice.k_cart({double(i), double(j), double(k)});
        if ((i || j || k) && dot(q, q) <= cutoff * cutoff + 1e-12)
          expected.insert({i, j, k});
      }
  CHECK(actual == expected);
}

TEST_CASE("Estimator reciprocal explicit points and invalid requests", "[estimators][kgrid]")
{
  Lattice lattice;
  lattice.R.diagonal(2 * M_PI);
  lattice.reset();
  const auto grid = EstimatorKSpaceGrid::explicitPoints(lattice, {{2, -1, 0}, {0, 0, 0}});
  REQUIRE(grid.integers.size() == 2);
  CHECK(grid.cartesian[0][0] == Approx(2));
  CHECK(grid.cartesian[1][0] == 0);
  CHECK_THROWS_AS(EstimatorKSpaceGrid::explicitPoints(lattice, {{0, 0, 0}, {0, 0, 0}}), UniformCommunicateError);
  for (const double cutoff : {0.0, -1.0, std::numeric_limits<double>::infinity(),
                              std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::max()})
    CHECK_THROWS_AS(EstimatorKSpaceGrid::spherical(lattice, cutoff), UniformCommunicateError);
}

TEST_CASE("Estimator directional reciprocal box covers skew twists", "[estimators][kgrid]")
{
  Lattice lattice;
  lattice.R = Lattice::Tensor_t(2 * M_PI, 0, 0, 0.8 * M_PI, 2 * M_PI, 0, 0.7 * M_PI, 0, 2 * M_PI);
  lattice.reset();
  const EstimatorKSpaceGrid::Position twist{2.25, -1.25, 0.5}, cutoffs{1.5, 0.8, 0.6};
  const auto grid = EstimatorKSpaceGrid::reciprocalBox(lattice, cutoffs, twist);
  std::set<std::array<int, 3>> actual, expected;
  for (const auto& n : grid.integers)
    actual.insert({n[0], n[1], n[2]});
  for (int i = -6; i <= 6; ++i)
    for (int j = -6; j <= 6; ++j)
      for (int k = -6; k <= 6; ++k)
      {
        const EstimatorKSpaceGrid::Position q = EstimatorKSpaceGrid::Position{double(i), double(j), double(k)} + twist;
        bool inside = true;
        for (int d = 0; d < 3; ++d)
          inside &= std::abs(q[d]) * 2 * M_PI * std::sqrt(dot(lattice.Gv[d], lattice.Gv[d])) <= cutoffs[d] + 1e-12;
        if (inside)
          expected.insert({i, j, k});
      }
  REQUIRE_FALSE(expected.empty());
  CHECK(actual == expected);
  CHECK_THROWS_AS(EstimatorKSpaceGrid::reciprocalBox(lattice, {-1, 1, 1}), UniformCommunicateError);
  CHECK_THROWS_AS(EstimatorKSpaceGrid::reciprocalBox(lattice, {std::numeric_limits<double>::max(), 1, 1}), UniformCommunicateError);
}
} // namespace qmcplusplus
