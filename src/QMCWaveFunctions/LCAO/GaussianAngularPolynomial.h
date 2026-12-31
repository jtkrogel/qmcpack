//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
// Copyright (c) 2026 QMCPACK developers.
//////////////////////////////////////////////////////////////////////////////////////
#ifndef QMCPLUSPLUS_GAUSSIAN_ANGULAR_POLYNOMIAL_H
#define QMCPLUSPLUS_GAUSSIAN_ANGULAR_POLYNOMIAL_H

#include "GaussianOrbitalMetric.h"
#include "Numerics/SoaSphericalTensor.h"
#include "Numerics/SoaCartesianTensor.h"
#include <map>
#include <type_traits>

namespace qmcplusplus::gaussian_metric
{
namespace angular_detail
{
inline long double factorial(int n)
{
  long double value = 1;
  for (int i = 2; i <= n; ++i)
    value *= i;
  return value;
}

inline double evaluate(const std::vector<Monomial>& polynomial, const Position& point)
{
  long double value = 0;
  for (const auto& term : polynomial)
    value += term.coefficient * std::pow(static_cast<long double>(point[0]), term.powers[0]) *
        std::pow(static_cast<long double>(point[1]), term.powers[1]) *
        std::pow(static_cast<long double>(point[2]), term.powers[2]);
  return value;
}

// Analytic solid harmonic from the differentiated Legendre polynomial.
// Its overall scale/sign is supplied by the actual native angular constructor.
inline std::vector<Monomial> solidHarmonic(int l, int m)
{
  const int magnitude = std::abs(m);
  std::map<std::array<int, 3>, std::complex<long double>> coefficients;
  const std::complex<long double> imaginary(0, 1);
  for (int j = 0; j <= (l - magnitude) / 2; ++j)
  {
    const long double legendre = (j % 2 ? -1 : 1) * factorial(2 * l - 2 * j) /
        (std::pow(2.L, l) * factorial(j) * factorial(l - j) * factorial(l - magnitude - 2 * j));

    // Expand (x + i y)^|m| and (x^2 + y^2 + z^2)^j into Cartesian monomials.
    for (int y = 0; y <= magnitude; ++y)
      for (int rx = 0; rx <= j; ++rx)
        for (int ry = 0; ry <= j - rx; ++ry)
        {
          const int rz     = j - rx - ry;
          const auto power = std::array<int, 3>{magnitude - y + 2 * rx, y + 2 * ry, l - magnitude - 2 * j + 2 * rz};
          coefficients[power] += legendre * detail::binomial(magnitude, y) * std::pow(imaginary, y) * factorial(j) /
              (factorial(rx) * factorial(ry) * factorial(rz));
        }
  }

  std::vector<Monomial> result;
  for (const auto& [power, value] : coefficients)
  {
    const double coefficient = m < 0 ? value.imag() : value.real();
    if (coefficient != 0)
      result.push_back({power, coefficient});
  }
  return result;
}

template<class Angular>
std::vector<Monomial> nativeScale(Angular& angular, int index, std::vector<Monomial> polynomial)
{
  using T = std::decay_t<decltype(angular[0][0])>;
  // Algebraic recovery of a constant scale, never integration of an orbital norm.
  // Several nonsymmetric points avoid nodal directions and verify the polynomial identity.
  constexpr Position points[]{{.37, .19, .53}, {-.41, .63, .29}, {.71, -.31, .43}, {.23, .47, -.67}};
  std::vector<T> values(angular.size());
  double scale = 0, best = 0;
  for (const auto& point : points)
  {
    const double raw = evaluate(polynomial, point);
    if (std::abs(raw) > best)
    {
      angular.evaluateV(T(point[0]), T(point[1]), T(point[2]), values.data());
      best  = std::abs(raw);
      scale = values[index] / raw;
    }
  }

  if (best == 0 || !orbital_provenance::finite(scale) || scale == 0)
    throw std::runtime_error("Gaussian angular metric: native polynomial scale is unavailable");
  for (auto& term : polynomial)
    term.coefficient *= scale;

  const double tolerance = 256 * std::numeric_limits<T>::epsilon();
  for (const auto& point : points)
  {
    angular.evaluateV(T(point[0]), T(point[1]), T(point[2]), values.data());
    const double expected = evaluate(polynomial, point);
    if (std::abs(expected - values[index]) >
        tolerance * std::max({1.0, std::abs(expected), double(std::abs(values[index]))}))
      throw std::runtime_error("Gaussian angular metric: unsupported native angular construction");
  }
  return polynomial;
}
} // namespace angular_detail

template<class T>
std::vector<Monomial> angularPolynomial(SoaSphericalTensor<T>& angular, int index)
{
  if (index < 0 || index >= angular.size())
    throw std::out_of_range("Gaussian angular metric: spherical index");
  const int l = static_cast<int>(std::sqrt(index));
  const int m = index - l * (l + 1);
  return angular_detail::nativeScale(angular, index, angular_detail::solidHarmonic(l, m));
}

template<class T>
std::vector<Monomial> angularPolynomial(SoaCartesianTensor<T>& angular, int index)
{
  if (index < 0 || index >= angular.size())
    throw std::out_of_range("Gaussian angular metric: cartesian index");
  int x, y, z;
  angular.getABC(index, x, y, z);
  return angular_detail::nativeScale(angular, index, {{{x, y, z}, 1}});
}
} // namespace qmcplusplus::gaussian_metric
#endif
