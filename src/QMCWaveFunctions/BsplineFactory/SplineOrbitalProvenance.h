//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
// Copyright (c) 2026 QMCPACK developers.
//////////////////////////////////////////////////////////////////////////////////////
#ifndef QMCPLUSPLUS_SPLINE_ORBITAL_PROVENANCE_H
#define QMCPLUSPLUS_SPLINE_ORBITAL_PROVENANCE_H
#include "OhmmsPETE/TinyVector.h"
#include "QMCWaveFunctions/FourierOrbitalNorms.h"
#include <algorithm>
#include <map>

namespace qmcplusplus
{
/// Cache source metrics for the Fourier coefficients retained by the spline mesh.
class SplineBandMetrics
{
public:
  SplineBandMetrics(const std::vector<TinyVector<int, 3>>& vectors,
                    CubicSplineSpectrum interpolation,
                    bool square_periodic)
      : source_size_(vectors.size()), interpolation_(interpolation), square_periodic_(square_periodic)
  {
    const FourierMeshBounds bounds(interpolation_.mesh);
    for (std::size_t i = 0; i < vectors.size(); ++i)
      if (bounds.contains(vectors[i]))
      {
        retained_indices_.push_back(i);
        retained_vectors_.push_back({vectors[i][0], vectors[i][1], vectors[i][2]});
      }
  }

  template<class Coefficients>
  FourierOrbitalNorms evaluate(int twist_index,
                               const orbital_provenance::Position& twist,
                               const Coefficients& coefficients,
                               bool spinor)
  {
    // Complex periodic-part norms are independent of twist. In real duplex
    // splines, non-self-conjugate twists also share the same zero square moment.
    int metric_key = square_periodic_ ? twist_index : 0;
    if (square_periodic_ && !interpolation_.interpolate_bloch_function &&
        !std::all_of(twist.begin(), twist.end(), [](double k) { return std::abs(2 * k - std::round(2 * k)) <= 1e-10; }))
      metric_key = -1;
    const auto metric = metrics_.try_emplace(metric_key, retained_vectors_, twist, square_periodic_, interpolation_);
    if (coefficients.size() != source_size_)
      throw std::runtime_error("Spline construction: coefficient and G-vector counts differ");

    struct RetainedCoefficients
    {
      const Coefficients& coefficients;
      const std::vector<std::size_t>& indices;
      std::size_t size() const { return indices.size(); }
      std::complex<double> operator[](std::size_t i) const { return coefficients[indices[i]]; }
    };
    return metric.first->second.evaluate(RetainedCoefficients{coefficients, retained_indices_}, spinor);
  }

private:
  const std::size_t source_size_;
  const CubicSplineSpectrum interpolation_;
  const bool square_periodic_;
  std::vector<std::size_t> retained_indices_;
  std::vector<std::array<int, 3>> retained_vectors_;
  std::map<int, FourierOrbitalMetric> metrics_;
};

// Each band contributes the cell averages A = <|phi|^2> and B = <phi^2> before the reader applies its phase.
struct SplineConstructionData
{
  static constexpr int schema_version = 2;
  static constexpr int columns        = 5; // A, Re(B), Im(B), Re(phase), Im(phase)
  std::vector<double> values;
  std::vector<int> owners, errors;

  explicit SplineConstructionData(std::size_t size) : values(checkedSize(size), 0), owners(size, 0), errors(size, 0) {}

  static std::size_t checkedSize(std::size_t size)
  {
    if (size > static_cast<std::size_t>(std::numeric_limits<int>::max() / columns))
      throw std::overflow_error("Spline construction: metadata extent exceeds MPI count range");
    return size * columns;
  }

  bool valid(std::size_t size) const
  {
    if (values.size() != checkedSize(size))
      return false;
    for (std::size_t i = 0; i < size; ++i)
    {
      const auto* row = values.data() + i * columns;
      for (int j = 0; j < columns; ++j)
        if (!orbital_provenance::finite(row[j]))
          return false;

      if (row[0] < 0 || std::abs(row[3] * row[3] + row[4] * row[4] - 1) > 1e-10 ||
          std::hypot(row[1], row[2]) > row[0] * (1 + 128 * std::numeric_limits<double>::epsilon()))
        return false;
    }
    return true;
  }

  void record(std::size_t band, const FourierOrbitalNorms& moments, std::complex<double> phase)
  {
    if (band >= owners.size())
      throw std::out_of_range("Spline construction: band index out of range");

    auto* row                = values.data() + band * columns;
    row[0]                   = moments.norm_per_volume;
    const auto square_moment = moments.square_per_volume.value_or(std::complex<double>{});
    row[1]                   = square_moment.real();
    row[2]                   = square_moment.imag();
    row[3]                   = phase.real();
    row[4]                   = phase.imag();
    owners[band]             = 1;
  }
};

struct SplineBandConstruction
{
  orbital_provenance::SourceOrbital source;
  FourierOrbitalNorms moments;
  std::complex<double> phase;
  bool two_copies = false;
};

// Input bands are in actual spline-storage order (after BandIndexMap).
inline OrbitalProvenance makeSplineOrbitalProvenance(const std::string& name,
                                                     const std::vector<SplineBandConstruction>& bands,
                                                     const orbital_provenance::Cell& simulation_cell,
                                                     bool fully_periodic,
                                                     bool complex_build,
                                                     std::size_t requested)
{
  using namespace orbital_provenance;
  const double cell_volume = fully_periodic ? volume(simulation_cell) : 0;
  OrbitalProvenance result;
  bool seen_single = false;

  for (std::size_t j = 0; j < bands.size(); ++j)
  {
    if (result.functions.size() == requested)
      break;

    const auto& band = bands[j];
    if (!band.source.reduced_k || !band.source.defining_cell)
      throw std::invalid_argument("Spline construction: source k/frame metadata is missing");
    if (!complex_build && band.two_copies && seen_single)
      throw std::invalid_argument("Spline construction: two-copy bands must precede single bands");
    if (!band.two_copies)
      seen_single = true;

    const auto source               = result.sources.size();
    auto source_record              = band.source;
    source_record.norm_per_volume   = band.moments.norm_per_volume;
    source_record.square_per_volume = band.moments.square_per_volume;
    result.sources.push_back(source_record);
    if (!complex_build)
    {
      auto conjugate       = std::move(source_record);
      conjugate.conjugated = !conjugate.conjugated;
      if (conjugate.square_per_volume)
        conjugate.square_per_volume = std::conj(*conjugate.square_per_volume);
      result.sources.push_back(std::move(conjugate));
    }

    // Real and imaginary parts mix k and -k. They share a translation sector only if 2k is integral.
    bool definite_sector = complex_build;
    if (!complex_build)
    {
      definite_sector = true;
      for (double k : *band.source.reduced_k)
        definite_sector = definite_sector && std::abs(2 * k - std::round(2 * k)) < 1e-8;
    }

    auto add = [&](double norm, bool imaginary) {
      if (result.functions.size() >= requested)
        return;

      Function function;
      function.sposet         = name;
      function.local_index    = static_cast<int>(result.functions.size());
      function.storage_index  = static_cast<int>(j);
      function.complex_valued = complex_build;
      if (fully_periodic)
        function.normalization = {norm, NormDomain::simulation_cell, simulation_cell,
                                  "analytic cubic-interpolation coefficient metric and actual construction phase; "
                                  "storage rounding remains at recorded precision"};
      if (definite_sector)
        function.sector = {band.source.reduced_k, *band.source.defining_cell};

      // Resolve each native SPO into the phased source and, for real functions, its conjugate.
      if (complex_build)
        function.expansion = {{source, band.phase}};
      else if (imaginary)
        function.expansion = {{source, band.phase * std::complex<double>(0, -.5)},
                              {source + 1, std::conj(band.phase) * std::complex<double>(0, .5)}};
      else
        function.expansion = {{source, band.phase * .5}, {source + 1, std::conj(band.phase) * .5}};
      result.functions.push_back(std::move(function));
    };

    if (complex_build)
      add(cell_volume * band.moments.norm_per_volume * std::norm(band.phase), false);
    else
    {
      const auto metric = fully_periodic ? realOrbitalComponentMetric(band.moments, band.phase, cell_volume)
                                         : RealOrbitalComponentMetric{0, 0, 0};
      add(metric.real_norm, false);
      if (band.two_copies)
        add(metric.imaginary_norm, true);
    }
  }

  result.validate(requested);
  return result;
}
} // namespace qmcplusplus
#endif
