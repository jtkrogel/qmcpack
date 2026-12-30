//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
// Copyright (c) 2026 QMCPACK developers.
//////////////////////////////////////////////////////////////////////////////////////
#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>
#include "QMCWaveFunctions/FourierOrbitalNorms.h"
using namespace qmcplusplus;
using Index   = std::array<int, 3>;
using Complex = std::complex<double>;
TEST_CASE("Fourier norms retain arbitrary coefficient scaling and real-pair factors", "[orbital_provenance][fourier]")
{
  FourierOrbitalMetric metric(std::vector<Index>{{1, 0, 0}}, {0, 0, 0}, true);
  auto source = metric.evaluate(std::vector<Complex>{{3, 4}});
  CHECK(source.norm_per_volume == 25);
  REQUIRE(source.square_per_volume);
  CHECK(std::abs(*source.square_per_volume) == 0);
  auto split = realOrbitalComponentMetric(source, {0, 1}, 8);
  CHECK(split.real_norm == 100);
  CHECK(split.imaginary_norm == 100);
  CHECK(split.overlap == 0);
}
TEST_CASE("Gamma and half-twist real component norms follow source pairs and phase", "[orbital_provenance][fourier]")
{
  const double s = 1 / std::sqrt(2.0);
  FourierOrbitalMetric half(std::vector<Index>{{0, 0, 0}, {-1, 0, 0}}, {.5, 0, 0}, true);
  auto source = half.evaluate(std::vector<Complex>{s, s});
  CHECK(source.norm_per_volume == Catch::Approx(1));
  CHECK(source.square_per_volume->real() == Catch::Approx(1));
  auto split = realOrbitalComponentMetric(source, {s, -s}, 8);
  CHECK(split.real_norm == Catch::Approx(4));
  CHECK(split.imaginary_norm == Catch::Approx(4));
  CHECK(split.overlap == Catch::Approx(-4)); // collinear helpers, not two orthogonal orbitals
  auto original = realOrbitalComponentMetric(source, {1, 0}, 8);
  CHECK(original.real_norm == Catch::Approx(8));
  CHECK(std::abs(original.imaginary_norm) < 1e-14);
}
TEST_CASE("General real component overlap matches independent direct integration", "[orbital_provenance][fourier]")
{
  const double a = std::sqrt(.75), b = .5 / std::sqrt(2.0), pi = std::acos(-1.0);
  const std::vector<Index> g{{0, 0, 0}, {1, 0, 0}, {-1, 0, 0}};
  FourierOrbitalMetric metric(g, {0, 0, 0}, true);
  auto source         = metric.evaluate(std::vector<Complex>{{a, 0}, {0, b}, {0, b}});
  const Complex phase = std::exp(Complex(0, pi / 4));
  auto predicted      = realOrbitalComponentMetric(source, phase, 1);
  double rr = 0, ii = 0, ri = 0;
  constexpr int n = 128;
  for (int x = 0; x < n; ++x)
  {
    const auto value = phase * Complex(a, .5 * std::sqrt(2.0) * std::cos(2 * pi * (x + .5) / n));
    rr += value.real() * value.real() / n;
    ii += value.imag() * value.imag() / n;
    ri += value.real() * value.imag() / n;
  }
  CHECK(predicted.real_norm == Catch::Approx(rr));
  CHECK(predicted.imaginary_norm == Catch::Approx(ii));
  CHECK(predicted.overlap == Catch::Approx(ri));
  CHECK(predicted.overlap == Catch::Approx(.25));
}
TEST_CASE("Folded non-TRIM norms and unsupported metrics are explicit", "[orbital_provenance][fourier]")
{
  const std::vector<Index> g{{0, 0, 0}};
  FourierOrbitalMetric folded(g, {.25, 0, 0}, true);
  auto split = realOrbitalComponentMetric(folded.evaluate(std::vector<Complex>{{1, 0}}), {1, 0}, 4);
  CHECK(split.real_norm == 2);
  CHECK(split.imaginary_norm == 2);
  FourierOrbitalMetric nonperiodic(g, {.25, 0, 0}, false);
  CHECK_THROWS_AS(realOrbitalComponentMetric(nonperiodic.evaluate(std::vector<Complex>{{1, 0}}), {1, 0}, 1),
                  std::invalid_argument);
  CHECK_THROWS_AS(FourierOrbitalMetric(std::vector<Index>{{0, 0, 0}, {0, 0, 0}}, {0, 0, 0}, true),
                  std::invalid_argument);
  CHECK_THROWS_AS(folded.evaluate(std::vector<Complex>{}), std::invalid_argument);
  CHECK_THROWS_AS(folded.evaluate(std::vector<Complex>{{0, 0}}), std::invalid_argument);
  CHECK_THROWS_AS(folded.evaluate(std::vector<Complex>{{std::numeric_limits<double>::infinity(), 0}}),
                  std::invalid_argument);
}

TEST_CASE("Zero spinor component metrics are representable without normalizing the component",
          "[wavefunction][orbital_provenance]")
{
  FourierOrbitalMetric metric(std::vector<Index>{{0, 0, 0}}, {0, 0, 0}, false);
  const auto zero = metric.evaluate(std::vector<Complex>{{0, 0}}, true);
  CHECK(zero.norm_per_volume == 0);
  qmcplusplus::orbital_provenance::Normalization norm{0,
                                                      qmcplusplus::orbital_provenance::NormDomain::simulation_cell,
                                                      {1, 0, 0, 0, 1, 0, 0, 0, 1},
                                                      "zero component"};
  CHECK_NOTHROW(norm.validate());
  CHECK_THROWS_AS(norm.factor(), std::invalid_argument);
}
