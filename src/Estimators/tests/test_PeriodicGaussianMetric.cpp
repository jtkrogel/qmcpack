//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
// Copyright (c) 2026 QMCPACK developers.
//////////////////////////////////////////////////////////////////////////////////////
#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>
#include "QMCWaveFunctions/LCAO/PeriodicGaussianMetric.h"

namespace qmcplusplus
{
TEST_CASE("Periodic Gaussian metric matches independent Fourier coefficients", "[estimators][obdm_periodic_gaussian]")
{
  using namespace gaussian_metric;
  using Complex = std::complex<double>;
  const orbital_provenance::Cell cell{3.1, 0, 0, .4, 3.7, 0, .2, -.3, 4.2};
  const double volume = 3.1 * 3.7 * 4.2, pi = std::acos(-1.);
  const std::array<Position, 2> centers{{{.23, -.17, .11}, {.77, .31, -.24}}};
  const std::array<double, 2> alpha{.7, .4};
  const std::array<double, 2> normalization{std::pow(2 * .7 / pi, .75), 2 * std::sqrt(.4) * std::pow(2 * .4 / pi, .75)};
  std::vector<AtomicFunction> functions{{centers[0], {{alpha[0], normalization[0]}}, {{{0, 0, 0}, 1}}},
                                        {centers[1], {{alpha[1], normalization[1]}}, {{{1, 0, 0}, 1}}}};
  for (const Position reduced : {Position{0, 0, 0}, Position{.125, .2, -.15}, Position{.5, 0, 0}})
  {
    const auto cartesian = [&](const Position& q) {
      Position p;
      p[0] = 2 * pi * q[0] / 3.1;
      p[1] = (2 * pi * q[1] - .4 * p[0]) / 3.7;
      p[2] = (2 * pi * q[2] - .2 * p[0] + .3 * p[1]) / 4.2;
      return p;
    };
    const auto k = cartesian(reduced);
    orbital_source::PeriodicGaussianMetric metric(functions, cell, k);
    std::array<Complex, 4> reference{};
    const std::array<Complex, 2> coefficients{{{1.2, .3}, {-.4, .7}}};
    double reference_norm = 0;
    for (int x = -8; x <= 8; ++x)
      for (int y = -8; y <= 8; ++y)
        for (int z = -8; z <= 8; ++z)
        {
          const auto p = cartesian({reduced[0] + x, reduced[1] + y, reduced[2] + z});
          double p2    = 0;
          for (double value : p)
            p2 += value * value;
          std::array<Complex, 2> fourier;
          for (int a = 0; a < 2; ++a)
          {
            double phase = 0;
            for (int d = 0; d < 3; ++d)
              phase -= p[d] * centers[a][d];
            fourier[a] = normalization[a] * std::pow(pi / alpha[a], 1.5) * std::exp(-p2 / (4 * alpha[a])) *
                std::polar(1., phase);
          }
          fourier[1] *= Complex(0, -p[0] / (2 * alpha[1])); // Analytic transform of x exp(-alpha r^2).
          for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j)
              reference[2 * i + j] += std::conj(fourier[i]) * fourier[j] / volume;
          reference_norm += std::norm(coefficients[0] * fourier[0] + coefficients[1] * fourier[1]) / volume;
        }
    for (int i = 0; i < 2; ++i)
      for (int j = 0; j < 2; ++j)
        CHECK(std::abs(metric(i, j) - reference[2 * i + j]) < 2e-11);
    CHECK(metric.squaredNorm(coefficients) == Catch::Approx(reference_norm).epsilon(2e-11));
    auto translated = functions;
    for (auto& function : translated)
      for (int d = 0; d < 3; ++d)
        function.center[d] += .19 * (d + 1);
    const orbital_source::PeriodicGaussianMetric shifted(translated, cell, k);
    for (int i = 0; i < 2; ++i)
      for (int j = 0; j < 2; ++j)
        CHECK(std::abs(shifted(i, j) - metric(i, j)) < 2e-12);
    auto sheared_cell = cell;
    for (int d = 0; d < 3; ++d)
      sheared_cell[3 + d] += 32 * cell[d];
    const orbital_source::PeriodicGaussianMetric sheared(functions, sheared_cell, k);
    for (int i = 0; i < 2; ++i)
      for (int j = 0; j < 2; ++j)
        CHECK(std::abs(sheared(i, j) - metric(i, j)) < 2e-11);
    auto separated       = functions;
    double shifted_angle = 0;
    for (int d = 0; d < 3; ++d)
    {
      const double translation = 17 * cell[d] - 9 * cell[3 + d];
      separated[1].center[d] += translation;
      shifted_angle -= k[d] * translation;
    }
    const orbital_source::PeriodicGaussianMetric translated_ao(separated, cell, k);
    const std::array<Complex, 2> phases{Complex(1., 0.), std::polar(1., shifted_angle)};
    for (int i = 0; i < 2; ++i)
      for (int j = 0; j < 2; ++j)
        CHECK(std::abs(translated_ao(i, j) - std::conj(phases[i]) * phases[j] * metric(i, j)) < 2e-11);
    const auto reciprocal = cartesian({1, 0, 0});
    Position equivalent   = k;
    for (int d = 0; d < 3; ++d)
      equivalent[d] += reciprocal[d];
    const orbital_source::PeriodicGaussianMetric same_sector(functions, cell, equivalent);
    CHECK(same_sector.squaredNorm(coefficients) == Catch::Approx(reference_norm).epsilon(2e-11));
  }
  CHECK_THROWS_AS(orbital_source::PeriodicGaussianMetric(functions, cell, {0, 0, 0}, 1e-15, 2), std::runtime_error);
}
} // namespace qmcplusplus
