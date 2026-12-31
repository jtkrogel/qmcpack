//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
// Copyright (c) 2026 QMCPACK developers.
//////////////////////////////////////////////////////////////////////////////////////
// Source Fourier metrics for orbital normalization; no spatial quadrature.
#ifndef QMCPLUSPLUS_FOURIER_ORBITAL_NORMS_H
#define QMCPLUSPLUS_FOURIER_ORBITAL_NORMS_H
#include "QMCWaveFunctions/OrbitalProvenance.h"
#include <map>

namespace qmcplusplus
{
// Match unpack4fftw exactly, including the asymmetric even-mesh Nyquist range.
class FourierMeshBounds
{
  std::array<int, 3> lower_, upper_;

public:
  explicit FourierMeshBounds(const std::array<int, 3>& mesh)
  {
    for (int d = 0; d < 3; ++d)
    {
      if (mesh[d] <= 0)
        throw std::invalid_argument("Fourier mesh: dimensions must be positive");

      upper_[d] = (mesh[d] - 1) / 2;
      lower_[d] = upper_[d] - mesh[d] + 1;
    }
  }

  template<class Index>
  bool contains(const Index& g) const
  {
    for (int d = 0; d < 3; ++d)
      if (g[d] < lower_[d] || g[d] > upper_[d])
        return false;
    return true;
  }
};

namespace cubic_spline_metric
{
using Long       = long double;
using Complex    = std::complex<Long>;
using Polynomial = std::array<Complex, 4>;

inline Polynomial polynomial(Long theta)
{
  const Complex e = std::exp(Complex(0, theta));
  const Long b    = (2 + std::cos(theta)) / 3;
  return {Complex(1, 0), Complex(0, std::sin(theta) / b), Complex((std::cos(theta) - 1) / b, 0),
          (-std::conj(e) + 3.L - 3.L * e + e * e) / (6 * b)};
}

// A product of two cubics needs the moments of x^n exp(i gamma x) on [0,1] through n = 6.
inline std::array<Complex, 7> exponentialMoments(Long gamma)
{
  std::array<Complex, 7> result{};
  Complex term(1, 0);
  for (int l = 0; l < 160; ++l)
  {
    for (int n = 0; n < 7; ++n)
      result[n] += term / Long(n + l + 1);
    term *= Complex(0, gamma) / Long(l + 1);
    if (std::abs(term) < 1e-25L)
      return result;
  }
  throw std::runtime_error("Cubic metric: analytic exponential moments did not converge");
}

inline Complex product(const Polynomial& first, const Polynomial& second, const std::array<Complex, 7>& moments)
{
  Complex result{};
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j)
      result += first[i] * second[j] * moments[i + j];
  return result;
}
} // namespace cubic_spline_metric

struct CubicSplineSpectrum
{
  std::array<int, 3> mesh;
  bool interpolate_bloch_function; // R2R: interpolate the full Bloch function; C2C/C2R: periodic part
};

struct FourierOrbitalNorms
{
  double norm_per_volume;
  std::optional<std::complex<double>> square_per_volume;
};

struct RealOrbitalComponentMetric
{
  double real_norm, imaginary_norm, overlap;
};

// Construct once per G-vector list and source twist, then reuse for every band.
class FourierOrbitalMetric
{
  std::size_t size_;
  bool square_periodic_;
  std::vector<std::size_t> partners_;
  std::vector<double> norm_weights_;
  std::vector<std::complex<double>> square_weights_;

public:
  template<class GVectors>
  FourierOrbitalMetric(const GVectors& vectors, const orbital_provenance::Position& twist, bool square_periodic)
      : size_(vectors.size()),
        square_periodic_(square_periodic),
        partners_(size_, size_),
        norm_weights_(size_, 1),
        square_weights_(size_, {1, 0})
  {
    using namespace orbital_provenance;
    if (size_ == 0 || !finite(twist))
      throw std::invalid_argument("Fourier metric: invalid reciprocal basis");

    using Index = std::array<std::int64_t, 3>;
    std::map<Index, std::size_t> lookup;
    for (std::size_t i = 0; i < size_; ++i)
      if (!lookup.emplace(Index{vectors[i][0], vectors[i][1], vectors[i][2]}, i).second)
        throw std::invalid_argument("Fourier metric: duplicate reciprocal vector");

    if (!square_periodic_)
      return;

    // Only pairs with G + G' + 2*twist = 0 contribute to the cell average of phi^2.
    Index shift;
    for (int d = 0; d < 3; ++d)
    {
      const double value = 2 * twist[d];
      if (!finite(value) || std::abs(value) > std::numeric_limits<int>::max())
        throw std::invalid_argument("Fourier metric: unsupported source twist range");
      if (std::abs(value - std::round(value)) > 1e-10)
        return; // no zero-frequency pair
      shift[d] = static_cast<std::int64_t>(std::round(value));
    }

    for (std::size_t i = 0; i < size_; ++i)
    {
      const Index opposite{-static_cast<std::int64_t>(vectors[i][0]) - shift[0],
                           -static_cast<std::int64_t>(vectors[i][1]) - shift[1],
                           -static_cast<std::int64_t>(vectors[i][2]) - shift[2]};
      const auto found = lookup.find(opposite);
      if (found != lookup.end())
        partners_[i] = found->second;
    }
  }

  template<class GVectors>
  FourierOrbitalMetric(const GVectors& vectors,
                       const orbital_provenance::Position& twist,
                       bool square_periodic,
                       const CubicSplineSpectrum& interpolation)
      : FourierOrbitalMetric(vectors, twist, square_periodic)
  {
    using namespace cubic_spline_metric;
    using Index = std::array<std::int64_t, 3>;
    const FourierMeshBounds bounds(interpolation.mesh);
    const Long two_pi = 2 * std::acos(-1.L);

    std::array<std::map<std::int64_t, Polynomial>, 3> polynomials;
    auto polynomialFor = [&](int d, std::int64_t g) -> const Polynomial& {
      auto& cache = polynomials[d];
      auto found  = cache.find(g);
      if (found == cache.end())
      {
        const Long frequency = g + (interpolation.interpolate_bloch_function ? Long(twist[d]) : 0.L);
        found                = cache.emplace(g, polynomial(two_pi * frequency / interpolation.mesh[d])).first;
      }
      return found->second;
    };

    const auto ordinary = exponentialMoments(0);
    std::map<Index, std::size_t> lookup;
    for (std::size_t i = 0; i < size_; ++i)
    {
      if (!bounds.contains(vectors[i]))
        throw std::invalid_argument("Cubic metric: spectrum was not mesh-filtered");
      lookup.emplace(Index{vectors[i][0], vectors[i][1], vectors[i][2]}, i);

      // The tensor product separates the integral of |phi|^2 into three one-dimensional factors.
      Long weight = 1;
      for (int d = 0; d < 3; ++d)
      {
        const auto& p        = polynomialFor(d, vectors[i][d]);
        Polynomial conjugate = p;
        for (auto& coefficient : conjugate)
          coefficient = std::conj(coefficient);
        weight *= product(p, conjugate, ordinary).real();
      }
      norm_weights_[i] = double(weight);
    }

    if (!square_periodic_)
      return;

    Index shift;
    for (int d = 0; d < 3; ++d)
    {
      if (std::abs(2 * twist[d] - std::round(2 * twist[d])) > 1e-10)
        return;
      shift[d] = static_cast<std::int64_t>(std::round(2 * twist[d]));
    }

    // When the spline interpolates only the periodic part, phi^2 still carries twice the Bloch phase.
    std::array<std::array<Complex, 7>, 3> moments;
    for (int d = 0; d < 3; ++d)
      moments[d] = exponentialMoments(
          interpolation.interpolate_bloch_function ? 0.L : 2 * two_pi * twist[d] / interpolation.mesh[d]);

    std::array<std::map<std::pair<std::int64_t, std::int64_t>, Complex>, 3> product_cache;
    for (std::size_t i = 0; i < size_; ++i)
    {
      // On a discrete mesh the opposite frequency is defined modulo the mesh dimensions.
      Index opposite;
      for (int d = 0; d < 3; ++d)
      {
        const std::int64_t n = interpolation.mesh[d], lower = (n - 1) / 2 - n + 1;
        const std::int64_t raw = -static_cast<std::int64_t>(vectors[i][d]) - shift[d];
        opposite[d]            = ((raw - lower) % n + n) % n + lower;
      }

      partners_[i]     = size_;
      const auto found = lookup.find(opposite);
      if (found == lookup.end())
        continue;
      partners_[i] = found->second;

      Complex weight(1, 0);
      for (int d = 0; d < 3; ++d)
      {
        const auto key = std::make_pair(std::int64_t(vectors[i][d]), opposite[d]);
        auto& cache    = product_cache[d];
        auto value     = cache.find(key);
        if (value == cache.end())
          value =
              cache.emplace(key, product(polynomialFor(d, key.first), polynomialFor(d, key.second), moments[d])).first;
        weight *= value->second;
      }
      square_weights_[i] = {double(weight.real()), double(weight.imag())};
    }
  }

  template<class Coefficients>
  FourierOrbitalNorms evaluate(const Coefficients& coefficients, bool allow_zero = false) const
  {
    using orbital_provenance::finite;
    if (coefficients.size() != size_)
      throw std::invalid_argument("Fourier metric: coefficient count mismatch");

    double norm = 0;
    std::complex<double> square{};
    for (std::size_t i = 0; i < size_; ++i)
    {
      const std::complex<double> c = coefficients[i];
      if (!finite(c.real()) || !finite(c.imag()))
        throw std::invalid_argument("Fourier metric: nonfinite coefficient");
      norm += norm_weights_[i] * std::norm(c);
      if (partners_[i] != size_)
        square += square_weights_[i] * c * std::complex<double>(coefficients[partners_[i]]);
    }

    if (!finite(norm) || norm < 0 || (norm == 0 && !allow_zero) || !finite(square.real()) || !finite(square.imag()))
      throw std::invalid_argument("Fourier metric: invalid orbital norm");
    return {norm, square_periodic_ ? std::optional<std::complex<double>>(square) : std::nullopt};
  }
};

inline RealOrbitalComponentMetric realOrbitalComponentMetric(const FourierOrbitalNorms& source,
                                                             std::complex<double> phase,
                                                             double volume)
{
  using orbital_provenance::finite;
  if (!source.square_per_volume)
    throw std::invalid_argument("Fourier metric: real components need a periodic square on the integration cell");
  if (!finite(phase.real()) || !finite(phase.imag()) || !finite(volume) || volume <= 0)
    throw std::invalid_argument("Fourier metric: invalid construction phase or volume");

  // For the phase-adjusted orbital x + i y, a averages x^2 + y^2 and b averages x^2 - y^2 + 2i xy.
  const double a = source.norm_per_volume * std::norm(phase);
  const auto b   = *source.square_per_volume * phase * phase;
  if (!finite(a) || a <= 0 || !finite(b.real()) || !finite(b.imag()) ||
      std::abs(b) > a * (1 + 128 * std::numeric_limits<double>::epsilon()))
    throw std::invalid_argument("Fourier metric: inconsistent real component metric");

  const double real    = std::max(0.0, (a + b.real()) / 2) * volume;
  const double imag    = std::max(0.0, (a - b.real()) / 2) * volume;
  const double overlap = b.imag() / 2 * volume;
  if (!finite(real) || !finite(imag) || !finite(overlap))
    throw std::invalid_argument("Fourier metric: component metric overflow");
  return {real, imag, overlap};
}
} // namespace qmcplusplus
#endif
