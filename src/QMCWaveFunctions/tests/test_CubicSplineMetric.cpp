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
TEST_CASE("Cubic Nyquist metric includes interpolation and its real self-alias", "[cubic_metric]")
{
  const std::vector<Index> g{{-2, 0, 0}};
  FourierOrbitalMetric metric(g, {0, 0, 0}, true, CubicSplineSpectrum{{4, 4, 4}, true});
  auto value = metric.evaluate(std::vector<Complex>{{1, 0}});
  CHECK(value.norm_per_volume == Catch::Approx(17. / 35).epsilon(1e-13));
  REQUIRE(value.square_per_volume);
  CHECK(value.square_per_volume->real() == Catch::Approx(17. / 35).epsilon(1e-13));
  const double h = std::sqrt(.5);
  auto real      = realOrbitalComponentMetric(value, {h, -h}, 1);
  CHECK(real.real_norm == Catch::Approx(17. / 70).epsilon(1e-13));
}
TEST_CASE("Cubic coefficient metric matches an independent cell-polynomial integral", "[cubic_metric]")
{
  // The native cubic interpolant of a Nyquist sample is 1-6*t^2+4*t^3.
  // Gauss-Legendre integration below is a validation reference, never a production norm path.
  const double nodes[]{-.9602898564975363, -.7966664774136267, -.5255324099163290, -.1834346424956498,
                       .1834346424956498,  .5255324099163290,  .7966664774136267,  .9602898564975363};
  const double weights[]{.1012285362903763, .2223810344533745, .3137066458778873, .3626837833783620,
                         .3626837833783620, .3137066458778873, .2223810344533745, .1012285362903763};
  double reference = 0;
  for (int i = 0; i < 8; ++i)
  {
    const double t = (nodes[i] + 1) / 2, p = 1 - 6 * t * t + 4 * t * t * t;
    reference += weights[i] * p * p / 2;
  }
  FourierOrbitalMetric metric(std::vector<Index>{{-2, 0, 0}}, {0, 0, 0}, false, CubicSplineSpectrum{{4, 4, 4}, false});
  CHECK(metric.evaluate(std::vector<Complex>{{1, 0}}).norm_per_volume == Catch::Approx(reference).epsilon(1e-13));
}
TEST_CASE("Periodic and antiperiodic cubic Bloch constructions preserve coefficient scaling", "[cubic_metric]")
{
  const std::vector<Index> g{{0, 0, 0}, {-1, 0, 0}};
  const std::vector<Complex> c{{.8, 0}, {0, .6}};
  for (bool physical : {false, true})
  {
    FourierOrbitalMetric metric(g, {.5, 0, 0}, true, CubicSplineSpectrum{{4, 4, 4}, physical});
    const auto value = metric.evaluate(c);
    CHECK(value.norm_per_volume > 0);
    REQUIRE(value.square_per_volume);
    CHECK(std::abs(*value.square_per_volume) <= value.norm_per_volume + 1e-13);
    const auto scaled = metric.evaluate(std::vector<Complex>{{1.6, 0}, {0, 1.2}});
    CHECK(scaled.norm_per_volume == Catch::Approx(4 * value.norm_per_volume));
    CHECK(std::abs(*scaled.square_per_volume - 4.0 * (*value.square_per_volume)) < 1e-13);
  }
}

#include "Configuration.h"
#include "einspline/bspline_create.h"
#include "einspline/bspline_eval_d.h"
namespace
{
void compare_native(const std::vector<int>& g, const std::vector<Complex>& c, double twist, bool physical)
{
  constexpr int n     = 4;
  const double pi     = std::acos(-1.0);
  const Complex phase = std::exp(Complex(0, .37));
  std::vector<double> real(n * n * n), imag(real.size());
  for (int x = 0; x < n; ++x)
  {
    Complex value{};
    for (std::size_t j = 0; j < g.size(); ++j)
      value += c[j] * std::exp(Complex(0, 2 * pi * (g[j] + (physical ? twist : 0)) * x / n));
    value *= phase;
    for (int y = 0; y < n; ++y)
      for (int z = 0; z < n; ++z)
      {
        real[(x * n + y) * n + z] = value.real();
        imag[(x * n + y) * n + z] = value.imag();
      }
  }
  Ugrid grid{};
  grid.start = 0;
  grid.end   = 1;
  grid.num   = n;
  BCtype_d periodic{}, xbc{};
  periodic.lCode = periodic.rCode = PERIODIC;
  xbc.lCode = xbc.rCode = (physical && twist == .5) ? ANTIPERIODIC : PERIODIC;
  auto* sr              = create_UBspline_3d_d(grid, grid, grid, xbc, periodic, periodic, real.data());
  auto* si              = create_UBspline_3d_d(grid, grid, grid, xbc, periodic, periodic, imag.data());
  const double nodes[]{-.9602898564975363, -.7966664774136267, -.5255324099163290, -.1834346424956498,
                       .1834346424956498,  .5255324099163290,  .7966664774136267,  .9602898564975363};
  const double weights[]{.1012285362903763, .2223810344533745, .3137066458778873, .3626837833783620,
                         .3626837833783620, .3137066458778873, .2223810344533745, .1012285362903763};
  double rr = 0, ii = 0, ri = 0, a = 0;
  for (int cell = 0; cell < n; ++cell)
    for (int point = 0; point < 8; ++point)
    {
      const double x = (cell + (nodes[point] + 1) / 2) / n, w = weights[point] / (2 * n);
      double vr, vi;
      eval_UBspline_3d_d(sr, x, .31, .17, &vr);
      eval_UBspline_3d_d(si, x, .31, .17, &vi);
      Complex value(vr, vi);
      if (!physical)
        value *= std::exp(Complex(0, 2 * pi * twist * x));
      rr += w * value.real() * value.real();
      ii += w * value.imag() * value.imag();
      ri += w * value.real() * value.imag();
      a += w * std::norm(value);
    }
  std::vector<Index> vectors;
  for (int value : g)
    vectors.push_back({value, 0, 0});
  FourierOrbitalMetric metric(vectors, {twist, 0, 0}, true, CubicSplineSpectrum{{n, n, n}, physical});
  const auto moment    = metric.evaluate(c);
  const auto predicted = realOrbitalComponentMetric(moment, phase, 1);
  INFO("physical=" << physical << ", twist=" << twist);
  CHECK(std::abs(moment.norm_per_volume - a) < 2e-12);
  CHECK(std::abs(predicted.real_norm - rr) < 2e-12);
  CHECK(std::abs(predicted.imaginary_norm - ii) < 2e-12);
  CHECK(std::abs(predicted.overlap - ri) < 2e-12);
  destroy_Bspline(sr);
  destroy_Bspline(si);
}
} // namespace
TEST_CASE("Analytic coefficient metrics match native cubic spline evaluation", "[cubic_metric]")
{
  compare_native({-2}, {{1, 0}}, 0, true);
  compare_native({-2}, {{1, 0}}, 0, false);
  compare_native({0, -1}, {{.8, 0}, {0, .6}}, .5, true);
  compare_native({0, -1}, {{.8, 0}, {0, .6}}, .5, false);
  compare_native({0, 1, -2}, {{.3, .2}, {.7, -.1}, {-.2, .4}}, 0, false);
}
