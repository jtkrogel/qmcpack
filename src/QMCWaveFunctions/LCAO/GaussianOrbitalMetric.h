//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
// Copyright (c) 2026 QMCPACK developers.
//////////////////////////////////////////////////////////////////////////////////////
#ifndef QMCPLUSPLUS_GAUSSIAN_ORBITAL_METRIC_H
#define QMCPLUSPLUS_GAUSSIAN_ORBITAL_METRIC_H

#include "QMCWaveFunctions/OrbitalProvenance.h"

namespace qmcplusplus::gaussian_metric
{
using Position = orbital_provenance::Position;
struct Monomial
{
  std::array<int, 3> powers;
  double coefficient;
};

struct Primitive
{
  double exponent, coefficient; // coefficient after native primitive normalization
};

// Read-only snapshot of native periodic construction, separate from the
// ideal source AO functions. Consumers validate the phase and lattice frame.
struct PeriodicImages
{
  Position cartesian_k;
  std::array<int, 3> counts;
  std::vector<Position> displacements;
  std::vector<std::complex<double>> phases;
};

struct AtomicFunction
{
  Position center;
  std::vector<Primitive> radial;
  std::vector<Monomial> angular;       // actual normalized solid harmonic/cartesian polynomial
  std::optional<double> radial_cutoff; // native cutoff; not silently included in an all-space source metric
  bool radial_interpolated = false;

  void validate() const
  {
    using orbital_provenance::finite;
    if (!finite(center) || radial.empty() || angular.empty())
      throw std::invalid_argument("Gaussian orbital metric: incomplete atomic function");
    if (radial_cutoff && (!finite(*radial_cutoff) || *radial_cutoff <= 0))
      throw std::invalid_argument("Gaussian orbital metric: invalid native radial cutoff");

    for (const auto& primitive : radial)
      if (!finite(primitive.exponent) || primitive.exponent <= 0 || !finite(primitive.coefficient))
        throw std::invalid_argument("Gaussian orbital metric: invalid primitive");
    for (const auto& monomial : angular)
    {
      if (!finite(monomial.coefficient))
        throw std::invalid_argument("Gaussian orbital metric: invalid angular coefficient");
      for (int power : monomial.powers)
        if (power < 0 || power > 24)
          throw std::invalid_argument("Gaussian orbital metric: unsupported polynomial degree");
    }
  }
};

namespace detail
{
inline long double binomial(int n, int k)
{
  long double value = 1;
  for (int j = 1; j <= k; ++j)
    value *= static_cast<long double>(n - k + j) / j;
  return value;
}

// Product-center expansion and analytic Gaussian moments. No spatial quadrature.
inline long double axisOverlap(int a, int b, long double alpha, long double beta, long double separation)
{
  const long double p  = alpha + beta;
  const long double pa = beta * separation / p, pb = -alpha * separation / p;
  std::array<long double, 49> moments{};
  std::array<long double, 25> powers_a{}, powers_b{};
  powers_a[0] = powers_b[0] = 1;
  for (int n = 1; n <= a; ++n)
    powers_a[n] = powers_a[n - 1] * pa;
  for (int n = 1; n <= b; ++n)
    powers_b[n] = powers_b[n - 1] * pb;

  // Odd moments about the product center vanish by symmetry.
  moments[0] = std::sqrt(std::acos(-1.L) / p);
  for (int n = 2; n <= a + b; n += 2)
    moments[n] = (n - 1) * moments[n - 2] / (2 * p);

  long double result   = 0;
  long double choose_a = 1;
  for (int i = 0; i <= a; ++i)
  {
    long double choose_b = 1;
    for (int j = 0; j <= b; ++j)
    {
      if ((i + j) % 2 == 0)
        result += choose_a * choose_b * powers_a[a - i] * powers_b[b - j] * moments[i + j];
      choose_b *= static_cast<long double>(b - j) / (j + 1);
    }
    choose_a *= static_cast<long double>(a - i) / (i + 1);
  }
  return result;
}

inline long double overlapUnchecked(const AtomicFunction& left, const AtomicFunction& right)
{
  long double distance_squared = 0;
  for (int d = 0; d < 3; ++d)
  {
    const long double distance = static_cast<long double>(right.center[d]) - left.center[d];
    distance_squared += distance * distance;
  }

  long double result = 0;
  for (const auto& p : left.radial)
    for (const auto& q : right.radial)
    {
      const long double alpha = p.exponent, beta = q.exponent;
      long double angular_integral = 0;
      for (const auto& l : left.angular)
        for (const auto& r : right.angular)
        {
          long double integral = static_cast<long double>(l.coefficient) * r.coefficient;
          for (int d = 0; d < 3; ++d)
            integral *= axisOverlap(l.powers[d], r.powers[d], alpha, beta,
                                    static_cast<long double>(right.center[d]) - left.center[d]);
          angular_integral += integral;
        }

      // The separation factor is common to all angular terms of this primitive pair.
      result += static_cast<long double>(p.coefficient) * q.coefficient * angular_integral *
          std::exp(-alpha * beta * distance_squared / (alpha + beta));
    }
  return result;
}
} // namespace detail

inline double allSpaceOverlap(const AtomicFunction& left, const AtomicFunction& right)
{
  left.validate();
  right.validate();
  const double value = detail::overlapUnchecked(left, right);
  if (!orbital_provenance::finite(value))
    throw std::runtime_error("Gaussian orbital metric: nonfinite overlap");
  return value;
}

class MolecularMetric
{
  std::size_t size_;
  std::vector<double> overlaps_;

public:
  explicit MolecularMetric(const std::vector<AtomicFunction>& functions) : size_(functions.size())
  {
    if (size_ == 0 || size_ > overlaps_.max_size() / size_)
      throw std::invalid_argument("Gaussian orbital metric: invalid basis size");
    for (const auto& function : functions)
      function.validate();

    overlaps_.resize(size_ * size_);
    for (std::size_t i = 0; i < size_; ++i)
      for (std::size_t j = 0; j <= i; ++j)
      {
        const double value = detail::overlapUnchecked(functions[i], functions[j]);
        if (!orbital_provenance::finite(value))
          throw std::runtime_error("Gaussian orbital metric: nonfinite overlap");
        overlaps_[i * size_ + j] = overlaps_[j * size_ + i] = value;
      }
  }

  std::size_t size() const { return size_; }

  double operator()(std::size_t i, std::size_t j) const
  {
    if (i >= size_ || j >= size_)
      throw std::out_of_range("Gaussian orbital metric: AO index out of range");
    return overlaps_[i * size_ + j];
  }

  template<class Coefficients>
  double squaredNorm(const Coefficients& coefficients) const
  {
    if (coefficients.size() != size_)
      throw std::invalid_argument("Gaussian orbital metric: MO coefficient count differs from AO count");
    for (const auto& c : coefficients)
      if (!orbital_provenance::finite(std::real(c)) || !orbital_provenance::finite(std::imag(c)))
        throw std::invalid_argument("Gaussian orbital metric: nonfinite MO coefficient");

    // Combine the symmetric off-diagonal terms of c^H S c in a single traversal of the lower triangle.
    long double result = 0;
    for (std::size_t i = 0; i < size_; ++i)
    {
      const std::complex<long double> ci = coefficients[i];
      result += std::norm(ci) * overlaps_[i * size_ + i];
      for (std::size_t j = 0; j < i; ++j)
      {
        const std::complex<long double> cj = coefficients[j];
        result += 2 * std::real(std::conj(ci) * cj) * overlaps_[i * size_ + j];
      }
    }

    const double value = result;
    if (!orbital_provenance::finite(value) || value < 0)
      throw std::runtime_error("Gaussian orbital metric: invalid contracted orbital norm");
    return value;
  }
};
} // namespace qmcplusplus::gaussian_metric
#endif
