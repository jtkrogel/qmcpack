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
public:
  template<class GVectors>
  FourierOrbitalMetric(const GVectors& vectors, const orbital_provenance::Position& twist, bool square_periodic)
      : size_(vectors.size()), square_periodic_(square_periodic), partners_(size_, size_)
  {
    using namespace orbital_provenance;
    if (size_ == 0 || !finite(twist)) throw std::invalid_argument("Fourier metric: invalid reciprocal basis");
    using Index = std::array<std::int64_t,3>;
    std::map<Index,std::size_t> lookup;
    for (std::size_t i = 0; i < size_; ++i)
      if (!lookup.emplace(Index{vectors[i][0],vectors[i][1],vectors[i][2]},i).second)
        throw std::invalid_argument("Fourier metric: duplicate reciprocal vector");
    if (!square_periodic_) return;
    Index shift;
    for (int d = 0; d < 3; ++d)
    {
      const double value = 2*twist[d];
      if (!finite(value) || std::abs(value) > std::numeric_limits<int>::max())
        throw std::invalid_argument("Fourier metric: unsupported source twist range");
      if (std::abs(value-std::round(value)) > 1e-10) return; // no zero-frequency pair
      shift[d] = static_cast<std::int64_t>(std::round(value));
    }
    for (std::size_t i = 0; i < size_; ++i)
    {
      const Index opposite{-static_cast<std::int64_t>(vectors[i][0])-shift[0],
                           -static_cast<std::int64_t>(vectors[i][1])-shift[1],
                           -static_cast<std::int64_t>(vectors[i][2])-shift[2]};
      const auto found = lookup.find(opposite);
      if (found != lookup.end()) partners_[i] = found->second;
    }
  }
  template<class Coefficients>
  FourierOrbitalNorms evaluate(const Coefficients& coefficients) const
  {
    using orbital_provenance::finite;
    if (coefficients.size() != size_) throw std::invalid_argument("Fourier metric: coefficient count mismatch");
    double norm = 0;
    std::complex<double> square{};
    for (std::size_t i = 0; i < size_; ++i)
    {
      const std::complex<double> c = coefficients[i];
      if (!finite(c.real()) || !finite(c.imag())) throw std::invalid_argument("Fourier metric: nonfinite coefficient");
      norm += std::norm(c);
      if (partners_[i] != size_) square += c * std::complex<double>(coefficients[partners_[i]]);
    }
    if (!finite(norm) || norm <= 0 || !finite(square.real()) || !finite(square.imag()))
      throw std::invalid_argument("Fourier metric: invalid orbital norm");
    return {norm,square_periodic_ ? std::optional<std::complex<double>>(square) : std::nullopt};
  }
};

inline RealOrbitalComponentMetric realOrbitalComponentMetric(const FourierOrbitalNorms& source,
                                                            std::complex<double> phase, double volume)
{
  using orbital_provenance::finite;
  if (!source.square_per_volume)
    throw std::invalid_argument("Fourier metric: real components need a periodic square on the integration cell");
  if (!finite(phase.real()) || !finite(phase.imag()) || !finite(volume) || volume <= 0)
    throw std::invalid_argument("Fourier metric: invalid construction phase or volume");
  const double a = source.norm_per_volume * std::norm(phase);
  const auto b = *source.square_per_volume * phase * phase;
  if (!finite(a) || a <= 0 || !finite(b.real()) || !finite(b.imag()) ||
      std::abs(b) > a * (1 + 128*std::numeric_limits<double>::epsilon()))
    throw std::invalid_argument("Fourier metric: inconsistent real component metric");
  const double real = std::max(0.0,(a+b.real())/2) * volume;
  const double imag = std::max(0.0,(a-b.real())/2) * volume;
  const double overlap = b.imag()/2 * volume;
  if (!finite(real) || !finite(imag) || !finite(overlap))
    throw std::invalid_argument("Fourier metric: component metric overflow");
  return {real,imag,overlap};
}
}
#endif
