//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
// Copyright (c) 2026 QMCPACK developers.
//////////////////////////////////////////////////////////////////////////////////////
#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>
#include "QMCWaveFunctions/LCAO/GaussianOrbitalMetric.h"
#include "Configuration.h"
#include "QMCWaveFunctions/LCAO/GaussianAngularPolynomial.h"
#include "Numerics/GaussianBasisSet.h"

namespace qmcplusplus
{
using namespace gaussian_metric;
namespace
{
AtomicFunction normalizedCartesian(double exponent, std::array<int, 3> powers, Position center = {0, 0, 0})
{
  double norm = std::pow(2 * exponent / std::acos(-1.), .75);
  for (int power : powers)
  {
    double odd_factorial = 1;
    for (int n = 1; n <= power; ++n)
      odd_factorial *= 2 * n - 1;
    norm *= std::pow(4 * exponent, .5 * power) / std::sqrt(odd_factorial);
  }
  return {center, {{exponent, norm}}, {{powers, 1}}};
}
} // namespace
TEST_CASE("Molecular Gaussian metric matches fresh PySCF source orbitals", "[wavefunction][gaussian_metric]")
{
  // Fresh PySCF 2.10.0 RHF/converter fixture, He with 1s(.7), 2s(.18), 2p(.4).
  // The two s AOs are not orthogonal. Rows below are the exported MO coefficients.
  const MolecularMetric metric({normalizedCartesian(.7, {0, 0, 0}), normalizedCartesian(.18, {0, 0, 0}),
                                normalizedCartesian(.4, {1, 0, 0}), normalizedCartesian(.4, {0, 1, 0}),
                                normalizedCartesian(.4, {0, 0, 1})});
  CHECK(metric(0, 1) == Catch::Approx(.7246009416928816).epsilon(2e-14));
  const std::array<std::array<double, 5>, 5> rows{{{.7823743599812404, .2752762920327027, 0, 0, 0},
                                                   {-1.2220309908525007, 1.4246727149786809, 0, 0, 0},
                                                   {0, 0, 1, 0, 0},
                                                   {0, 0, 0, 1, 0},
                                                   {0, 0, 0, 0, 1}}};
  for (const auto& row : rows)
    CHECK(metric.squaredNorm(row) == Catch::Approx(1).epsilon(2e-14));
  CHECK(std::abs(rows[1][0] * rows[1][0] + rows[1][1] * rows[1][1] - 1) > .1);
  std::vector<std::complex<double>> mixed(5);
  for (int i = 0; i < 5; ++i)
    mixed[i] = (rows[0][i] + std::complex<double>(0, 1) * rows[1][i]) / std::sqrt(2.);
  CHECK(metric.squaredNorm(mixed) == Catch::Approx(1).epsilon(2e-14));
  for (auto& c : mixed)
    c *= std::complex<double>(0, 3);
  CHECK(metric.squaredNorm(mixed) == Catch::Approx(9).epsilon(2e-14));
}
TEST_CASE("Gaussian overlap retains displaced-center signs and polynomial powers", "[wavefunction][gaussian_metric]")
{
  constexpr double a = .7, distance = .83;
  const auto s           = normalizedCartesian(a, {0, 0, 0});
  const auto s_displaced = normalizedCartesian(a, {0, 0, 0}, {distance, 0, 0});
  const auto p           = normalizedCartesian(a, {1, 0, 0});
  const auto p_displaced = normalizedCartesian(a, {1, 0, 0}, {distance, 0, 0});
  const double overlap   = std::exp(-a * distance * distance / 2);
  CHECK(allSpaceOverlap(s, s_displaced) == Catch::Approx(overlap).epsilon(2e-14));
  CHECK(allSpaceOverlap(s, p_displaced) == Catch::Approx(-std::sqrt(a) * distance * overlap).epsilon(2e-14));
  CHECK(allSpaceOverlap(p, s_displaced) == Catch::Approx(std::sqrt(a) * distance * overlap).epsilon(2e-14));
  CHECK(allSpaceOverlap(p, p_displaced) == Catch::Approx((1 - a * distance * distance) * overlap).epsilon(2e-14));
  for (int l = 0; l <= 6; ++l)
    for (int x = 0; x <= l; ++x)
      for (int y = 0; y <= l - x; ++y)
      {
        auto function = normalizedCartesian(a, {x, y, l - x - y});
        CHECK(allSpaceOverlap(function, function) == Catch::Approx(1).epsilon(2e-14));
      }
}
TEST_CASE("Gaussian metric rejects incomplete or invalid construction", "[wavefunction][gaussian_metric]")
{
  const auto s = normalizedCartesian(.7, {0, 0, 0});
  const MolecularMetric metric({s});
  CHECK_THROWS_AS(metric(0, 1), std::out_of_range);
  CHECK_THROWS_AS(metric(1, 0), std::out_of_range);
  CHECK_THROWS_AS(metric.squaredNorm(std::vector<double>{}), std::invalid_argument);
  CHECK_THROWS_AS(metric.squaredNorm(std::vector<double>{std::numeric_limits<double>::quiet_NaN()}),
                  std::invalid_argument);
  auto bad               = s;
  bad.radial[0].exponent = 0;
  CHECK_THROWS_AS(allSpaceOverlap(s, bad), std::invalid_argument);
  bad                      = s;
  bad.angular[0].powers[0] = -1;
  CHECK_THROWS_AS(allSpaceOverlap(s, bad), std::invalid_argument);
  CHECK_THROWS_AS(MolecularMetric(std::vector<AtomicFunction>{}), std::invalid_argument);
}

TEST_CASE("Native spherical Gaussian polynomials have the source overlap metric", "[wavefunction][gaussian_metric]")
{
  for (bool sign : {false, true})
  {
    SoaSphericalTensor<double> angular(6, sign);
    std::vector<AtomicFunction> functions;
    std::vector<double> native(angular.size());
    angular.evaluateV(.83, -.42, .26, native.data());
    for (int index = 0; index < angular.size(); ++index)
    {
      const int l = static_cast<int>(std::sqrt(index));
      GaussianCombo<double> radial(l, false);
      radial.addGaussian(1, .7);
      auto polynomial = angularPolynomial(angular, index);
      CHECK(angular_detail::evaluate(polynomial, {.83, -.42, .26}) == Catch::Approx(native[index]).margin(2e-13));
      const auto& p = radial.gset[0];
      functions.push_back({{0, 0, 0}, {{p.Sigma, p.Coeff}}, polynomial});
    }
    const MolecularMetric metric(functions);
    for (int i = 0; i < metric.size(); ++i)
      for (int j = 0; j <= i; ++j)
        CHECK(metric(i, j) == Catch::Approx(i == j ? 1. : 0.).margin(2e-12));
  }
}
TEST_CASE("Native cartesian Gaussian angular normalization is retained through degree six",
          "[wavefunction][gaussian_metric]")
{
  SoaCartesianTensor<double> angular(6);
  std::vector<AtomicFunction> functions;
  std::vector<double> native(angular.size());
  angular.evaluateV(.83, -.42, .26, native.data());
  for (int index = 0; index < angular.size(); ++index)
  {
    int x, y, z;
    angular.getABC(index, x, y, z);
    GaussianCombo<double> radial(x + y + z, false);
    radial.addGaussian(1, .7);
    const auto& p         = radial.gset[0];
    const auto polynomial = angularPolynomial(angular, index);
    CHECK(angular_detail::evaluate(polynomial, {.83, -.42, .26}) == Catch::Approx(native[index]).margin(2e-13));
    functions.push_back({{0, 0, 0}, {{p.Sigma, p.Coeff}}, polynomial});
    CHECK(allSpaceOverlap(functions.back(), functions.back()) == Catch::Approx(1).epsilon(2e-13));
  }
  // Cartesian xx/yy are normalized but not orthogonal. Do not repair their Gram matrix.
  CHECK(allSpaceOverlap(functions[4], functions[5]) == Catch::Approx(1. / 3).epsilon(2e-13));
}
} // namespace qmcplusplus
