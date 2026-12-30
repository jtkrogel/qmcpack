//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
// Copyright (c) 2026 QMCPACK developers.
//////////////////////////////////////////////////////////////////////////////////////
#ifndef QMCPLUSPLUS_ONE_BODY_DENSITY_MATRIX_SOURCE_CONJUGATION_H
#define QMCPLUSPLUS_ONE_BODY_DENSITY_MATRIX_SOURCE_CONJUGATION_H
#include "QMCWaveFunctions/FourierOrbitalNorms.h"

namespace qmcplusplus::obdm_source
{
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
} // namespace qmcplusplus::obdm_source
#endif
