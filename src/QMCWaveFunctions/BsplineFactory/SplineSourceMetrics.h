//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
// Copyright (c) 2026 QMCPACK developers.
//////////////////////////////////////////////////////////////////////////////////////
#ifndef QMCPLUSPLUS_SPLINE_SOURCE_METRICS_H
#define QMCPLUSPLUS_SPLINE_SOURCE_METRICS_H

#include "QMCWaveFunctions/FourierOrbitalNorms.h"
#include <map>

namespace qmcplusplus::orbital_source
{
namespace detail
{
// Integrate the cardinal cubic basis polynomials analytically. The resulting
// seven-diagonal mass operator is independent of orbital values and mesh size.
constexpr std::array<double, 4> cubicMassWeights()
{
  constexpr long double basis[4][4]{{1.L / 6, -.5L, .5L, -1.L / 6},
                                    {2.L / 3, 0, -1, .5L},
                                    {1.L / 6, .5L, .5L, -.5L},
                                    {0, 0, 0, 1.L / 6}};
  std::array<double, 4> weights{};
  for (int a = 0; a < 4; ++a)
    for (int b = a; b < 4; ++b)
    {
      long double integral = 0;
      for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
          integral += basis[a][i] * basis[b][j] / (i + j + 1);
      weights[b - a] += double(integral);
    }
  return weights;
}

inline std::size_t checkedProduct(std::size_t a, std::size_t b)
{
  if (b && a > std::numeric_limits<std::size_t>::max() / b)
    throw std::overflow_error("1RDM coefficient norm: mesh extent overflow");
  return a * b;
}
} // namespace detail

// Actual stored spline coefficients, including their storage precision and any
// completed coefficient rotation. This is an analytic coefficient contraction,
// with O(mesh_points) scratch, not a spatial numerical-normalization grid.
// complex_components=2 means adjacent real/imaginary coefficient slots.
template<class ST>
std::vector<double> cubicSplineSquaredNorms(const ST* coefficients,
                                            const std::array<int, 3>& mesh,
                                            const std::array<std::size_t, 3>& strides,
                                            std::size_t orbitals,
                                            int complex_components,
                                            const std::array<bool, 3>& antiperiodic,
                                            double volume)
{
  if (!coefficients || orbitals == 0 || (complex_components != 1 && complex_components != 2) ||
      !orbital_provenance::finite(volume) || volume <= 0)
    throw std::invalid_argument("1RDM coefficient norm: invalid coefficient view or volume");
  for (int d = 0; d < 3; ++d)
    if (mesh[d] <= 0 || mesh[d] > std::numeric_limits<int>::max() - 3 || strides[d] == 0)
      throw std::invalid_argument("1RDM coefficient norm: invalid mesh or stride");
  if (detail::checkedProduct(orbitals, complex_components) > strides[2])
    throw std::invalid_argument("1RDM coefficient norm: orbital slots exceed coefficient stride");

  const auto points      = detail::checkedProduct(detail::checkedProduct(mesh[0], mesh[1]), mesh[2]);
  constexpr auto weights = detail::cubicMassWeights();
  std::vector<double> original(points), current(points), next(points), norms(orbitals, 0);
  const auto index = [&](int x, int y, int z) { return (std::size_t(x) * mesh[1] + y) * mesh[2] + z; };

  for (std::size_t orbital = 0; orbital < orbitals; ++orbital)
    for (int component = 0; component < complex_components; ++component)
    {
      const auto slot = orbital * complex_components + component;
      for (int x = 0; x < mesh[0]; ++x)
        for (int y = 0; y < mesh[1]; ++y)
          for (int z = 0; z < mesh[2]; ++z)
          {
            const double coefficient = coefficients[x * strides[0] + y * strides[1] + z * strides[2] + slot];
            if (!orbital_provenance::finite(coefficient))
              throw std::invalid_argument("1RDM coefficient norm: nonfinite coefficient");
            original[index(x, y, z)] = current[index(x, y, z)] = coefficient;
          }

      // Apply the separable cubic overlap matrix one axis at a time.
      for (int axis = 0; axis < 3; ++axis)
      {
        for (int x = 0; x < mesh[0]; ++x)
          for (int y = 0; y < mesh[1]; ++y)
            for (int z = 0; z < mesh[2]; ++z)
            {
              const std::array<int, 3> position{x, y, z};
              double value = 0;
              for (int lag = -3; lag <= 3; ++lag)
              {
                int coordinate = position[axis] + lag;
                int images     = coordinate / mesh[axis];
                coordinate %= mesh[axis];
                if (coordinate < 0)
                {
                  coordinate += mesh[axis];
                  --images;
                }

                // Each crossing of an antiperiodic boundary reverses the coefficient sign.
                auto neighbor     = position;
                neighbor[axis]    = coordinate;
                const double sign = antiperiodic[axis] && images % 2 != 0 ? -1 : 1;
                value += sign * weights[std::abs(lag)] * current[index(neighbor[0], neighbor[1], neighbor[2])];
              }
              next[index(x, y, z)] = value;
            }
        current.swap(next);
      }

      // Contract with the original coefficients and scale by the volume of one mesh cell.
      long double integral = 0;
      for (std::size_t point = 0; point < points; ++point)
        integral += static_cast<long double>(original[point]) * current[point];
      norms[orbital] += double(integral * volume / points);
    }

  for (double norm : norms)
    if (!orbital_provenance::finite(norm) || norm < 0)
      throw std::runtime_error("1RDM coefficient norm: invalid squared norm");
  return norms;
}

// Test the coefficient identity for the actual mesh-filtered full-Bloch nodal
// field. R2R interpolation preserves that identity. A norm/square cancellation
// cannot establish it: arbitrarily small independent coefficients may be hidden.
template<class GVectors, class Coefficients>
bool sourceIsRealUpToPhase(const GVectors& vectors,
                           const Coefficients& coefficients,
                           const std::array<int, 3>& mesh,
                           const orbital_provenance::Position& twist)
{
  if (vectors.size() != coefficients.size())
    throw std::invalid_argument("1RDM source conjugation: coefficient/vector extent mismatch");

  using Index = std::array<std::int64_t, 3>;
  std::array<std::int64_t, 3> shift;
  for (int d = 0; d < 3; ++d)
  {
    const double value = 2 * twist[d];
    if (!orbital_provenance::finite(value) || std::abs(value) > std::numeric_limits<int>::max())
      throw std::invalid_argument("1RDM source conjugation: unsupported translation sector");
    if (std::abs(value - std::round(value)) > 1e-8)
      return false;
    shift[d] = std::llround(value);
  }

  std::map<Index, std::complex<double>> retained;
  const FourierMeshBounds bounds(mesh);
  for (std::size_t i = 0; i < vectors.size(); ++i)
  {
    const std::complex<double> coefficient = coefficients[i];
    if (!orbital_provenance::finite(coefficient.real()) || !orbital_provenance::finite(coefficient.imag()))
      throw std::invalid_argument("1RDM source conjugation: nonfinite source coefficient");
    if (bounds.contains(vectors[i]) &&
        !retained.emplace(Index{vectors[i][0], vectors[i][1], vectors[i][2]}, coefficient).second)
      throw std::invalid_argument("1RDM source conjugation: duplicate reciprocal vector");
  }

  // Conjugation reverses the full frequency G + twist, modulo the FFT mesh.
  const auto opposite = [&](const Index& g) {
    Index result;
    for (int d = 0; d < 3; ++d)
    {
      const std::int64_t n = mesh[d], lower = (n - 1) / 2 - n + 1;
      const auto value = -g[d] - shift[d];
      result[d]        = ((value - lower) % n + n) % n + lower;
    }
    return result;
  };

  // Use the strongest pair to determine the common phase, then test every pair against it.
  const auto largest = std::max_element(retained.begin(), retained.end(), [](const auto& a, const auto& b) {
    return std::abs(a.second) < std::abs(b.second);
  });
  if (largest == retained.end() || std::abs(largest->second) == 0)
    throw std::invalid_argument("1RDM source conjugation: zero retained source");
  const auto partner = retained.find(opposite(largest->first));
  if (partner == retained.end() || std::abs(partner->second) == 0)
    return false;

  auto phase_squared     = partner->second / std::conj(largest->second);
  const double tolerance = 64 * std::numeric_limits<double>::epsilon();
  if (std::abs(std::abs(phase_squared) - 1) > tolerance)
    return false;
  phase_squared /= std::abs(phase_squared);

  for (const auto& [g, coefficient] : retained)
  {
    const auto found  = retained.find(opposite(g));
    const auto paired = found == retained.end() ? std::complex<double>{} : found->second;
    // Scale to each pair, so a tiny independently phased coefficient is not
    // classified as zero simply because the orbital norm is dominated elsewhere.
    if (std::abs(paired - phase_squared * std::conj(coefficient)) >
        tolerance * std::max(std::abs(paired), std::abs(coefficient)))
      return false;
  }
  return true;
}
} // namespace qmcplusplus::orbital_source
#endif
