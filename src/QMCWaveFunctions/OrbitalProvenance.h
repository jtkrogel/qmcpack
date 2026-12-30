//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
// Copyright (c) 2026 QMCPACK developers.
//////////////////////////////////////////////////////////////////////////////////////
#ifndef QMCPLUSPLUS_ORBITAL_PROVENANCE_H
#define QMCPLUSPLUS_ORBITAL_PROVENANCE_H

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace qmcplusplus
{
// Runtime construction information, distinct from SPOInfo's band ordering/energies.
// These records describe the actual, unnormalized SPO functions. Consumers apply
// normalization explicitly; a missing norm never means a unit norm.
namespace orbital_provenance
{
using Position = std::array<double, 3>;
using Cell     = std::array<double, 9>; // lattice vectors are rows, in Bohr

inline bool finite(double value)
{
  // Preserve validation under the production -ffast-math build flags.
  static_assert(sizeof(double) == sizeof(std::uint64_t));
  std::uint64_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  return (bits & UINT64_C(0x7ff0000000000000)) != UINT64_C(0x7ff0000000000000);
}
inline bool finite(const Position& value) { return finite(value[0]) && finite(value[1]) && finite(value[2]); }
inline double volume(const Cell& cell)
{
  for (double value : cell)
    if (!finite(value))
      throw std::invalid_argument("Orbital provenance: nonfinite defining cell");
  const double determinant = cell[0] * (cell[4] * cell[8] - cell[5] * cell[7]) -
      cell[1] * (cell[3] * cell[8] - cell[5] * cell[6]) + cell[2] * (cell[3] * cell[7] - cell[4] * cell[6]);
  if (!finite(determinant) || determinant == 0)
    throw std::invalid_argument("Orbital provenance: singular or invalid defining cell");
  return std::abs(determinant);
}

enum class NormDomain
{
  unknown,
  simulation_cell,
  all_space
};
struct Normalization
{
  std::optional<double> squared_norm;
  NormDomain domain = NormDomain::unknown;
  Cell cell{};
  std::string derivation;

  void validate() const
  {
    if (!squared_norm)
      return;
    if (!finite(*squared_norm) || *squared_norm < 0 || domain == NormDomain::unknown || derivation.empty())
      throw std::invalid_argument(
          "Orbital provenance: established norm needs a nonnegative finite value, domain and derivation");
    if (domain == NormDomain::simulation_cell)
      volume(cell);
  }
  double factor() const
  {
    validate();
    if (!squared_norm)
      throw std::runtime_error("Orbital provenance: source normalization is unavailable");
    if (*squared_norm == 0)
      throw std::invalid_argument("Orbital provenance: cannot normalize an identically zero function");
    return 1 / std::sqrt(*squared_norm);
  }
};
struct TranslationSector
{
  std::optional<Position> reduced_k; // reciprocal coordinates including 2*pi
  Cell cell{};                       // the cell whose translations define this sector
  void validate() const
  {
    if (!reduced_k)
      return;
    if (!finite(*reduced_k))
      throw std::invalid_argument("Orbital provenance: nonfinite translation sector");
    volume(cell);
  }
};
struct GaussianBasis
{
  std::string name, file, definition, center_set;
  std::vector<Position> centers;
  std::vector<std::string> center_species;
  std::array<int, 3> periodic_images{};
};
struct SourceOrbital
{
  std::string format, file, dataset;
  std::string imaginary_dataset;
  bool real_projection = false;
  std::shared_ptr<const GaussianBasis> gaussian_basis;
  int row = -1, spin = -1, kpoint = -1, band = -1;
  bool conjugated = false;
  std::optional<Position> cartesian_k; // inverse Bohr, when meaningful
  std::string phase_convention;
  std::string representation; // construction applied to the referenced source data
  std::string storage_type;   // precision of interpolation coefficients, when relevant
  std::optional<Cell> defining_cell;
  std::optional<Position> reduced_k;
  // The source spectrum is restricted by this native FFT mesh, when present.
  std::optional<std::array<int, 3>> fourier_mesh;
  // Analytic moments of the referenced complex spline interpolant, before the
  // reader's phase/real-component construction. They distinguish a real
  // function with a global phase from genuinely independent Re/Im functions.
  std::optional<double> norm_per_volume;
  std::optional<std::complex<double>> square_per_volume;
};
struct SourceTerm
{
  std::size_t source;
  std::complex<double> coefficient{1, 0};
  int spin_harmonic = 0;  // exp(i*h*s); scalar=0, whole spinor components=+1/-1
  Position phase_shift{}; // additional exp(+i phase_shift.r), inverse Bohr
};
struct Function
{
  std::string sposet;
  int local_index = -1;
  Normalization normalization;
  TranslationSector sector;
  bool complex_valued        = false;
  bool spinor                = false; // inner product includes ds/(2*pi)
  bool measurement_auxiliary = false; // recovered evaluation channel; never an extra selected axis
  int storage_index          = -1;    // optional computational band index, not a source-file row
  // phi_selected(r,s) = sum_t coefficient_t * exp(i*(phase_shift_t.r + h_t*s)) * phi_source_t(r).
  // These are function-construction records, not a second rotation of matrix data.
  std::vector<SourceTerm> expansion;
};
} // namespace orbital_provenance

struct OrbitalProvenance
{
  using Source   = orbital_provenance::SourceOrbital;
  using Function = orbital_provenance::Function;
  std::vector<Source> sources;
  std::vector<Function> functions; // native SPO order

  void validate(std::size_t count) const
  {
    using orbital_provenance::finite;
    if (functions.size() != count)
      throw std::invalid_argument("Orbital provenance: function count differs from SPO size");
    for (const auto& source : sources)
    {
      if (source.cartesian_k && !finite(*source.cartesian_k))
        throw std::invalid_argument("Orbital provenance: nonfinite source wave vector");
      if (source.reduced_k && !finite(*source.reduced_k))
        throw std::invalid_argument("Orbital provenance: nonfinite source reduced wave vector");
      if (source.defining_cell)
        orbital_provenance::volume(*source.defining_cell);
      if (source.norm_per_volume && (!finite(*source.norm_per_volume) || *source.norm_per_volume < 0))
        throw std::invalid_argument("Orbital provenance: invalid source norm moment");
      if (source.square_per_volume &&
          (!source.norm_per_volume || !finite(source.square_per_volume->real()) ||
           !finite(source.square_per_volume->imag()) ||
           std::abs(*source.square_per_volume) >
               *source.norm_per_volume * (1 + 128 * std::numeric_limits<double>::epsilon())))
        throw std::invalid_argument("Orbital provenance: invalid source square moment");
      if (source.fourier_mesh)
        for (int n : *source.fourier_mesh)
          if (n <= 0)
            throw std::invalid_argument("Orbital provenance: invalid Fourier mesh");
    }
    for (const auto& function : functions)
    {
      function.normalization.validate();
      function.sector.validate();
      for (const auto& term : function.expansion)
        if (term.source >= sources.size() || !finite(term.phase_shift) || !finite(term.coefficient.real()) ||
            !finite(term.coefficient.imag()) ||
            (function.spinor ? (term.spin_harmonic != 1 && term.spin_harmonic != -1) : term.spin_harmonic != 0))
          throw std::invalid_argument("Orbital provenance: invalid source expansion");
    }
  }
};

struct OrbitalProvenanceComponent
{
  std::string name;
  std::size_t size;
  std::shared_ptr<const OrbitalProvenance> provenance;
};

inline OrbitalProvenance concatenateOrbitalProvenance(const std::vector<OrbitalProvenanceComponent>& components)
{
  OrbitalProvenance result;
  for (const auto& component : components)
  {
    if (component.size > result.functions.max_size() - result.functions.size())
      throw std::overflow_error("Orbital provenance: composite size overflow");
    if (!component.provenance)
    {
      for (std::size_t i = 0; i < component.size; ++i)
      {
        orbital_provenance::Function function;
        function.sposet = component.name;
        if (i > static_cast<std::size_t>(std::numeric_limits<int>::max()))
          throw std::overflow_error("Orbital provenance: component index overflow");
        function.local_index = static_cast<int>(i);
        result.functions.push_back(std::move(function));
      }
      continue;
    }
    const auto& info = *component.provenance;
    info.validate(component.size);
    const std::size_t offset = result.sources.size();
    if (info.sources.size() > result.sources.max_size() - offset)
      throw std::overflow_error("Orbital provenance: source count overflow");
    result.sources.insert(result.sources.end(), info.sources.begin(), info.sources.end());
    for (auto function : info.functions)
    {
      for (auto& term : function.expansion)
        term.source += offset;
      result.functions.push_back(std::move(function));
    }
  }
  return result;
}

inline OrbitalProvenance makePlaneWaveProvenance(const std::string& name,
                                                 const std::vector<orbital_provenance::Position>& wavevectors,
                                                 const orbital_provenance::Cell& cell,
                                                 const orbital_provenance::Position& twist,
                                                 bool complex,
                                                 bool fully_periodic,
                                                 double wavevector_roundoff = 0)
{
  using namespace orbital_provenance;
  if (wavevectors.empty() || !finite(twist))
    throw std::invalid_argument("Orbital provenance: invalid plane-wave set");
  const double cell_volume = fully_periodic ? volume(cell) : 0;
  const double two_pi      = 2 * std::acos(-1.0);
  std::set<Position> distinct;
  for (std::size_t i = 0; i < wavevectors.size(); ++i)
  {
    const auto& k = wavevectors[i];
    if (!finite(k))
      throw std::invalid_argument("Orbital provenance: nonfinite plane-wave vector");
    if (!distinct.insert(k).second)
      throw std::invalid_argument("Orbital provenance: duplicate plane wave");
    if (!complex && i > 0)
    {
      Position minus = k;
      for (auto& value : minus)
        value = -value;
      if (!distinct.insert(minus).second)
        throw std::invalid_argument("Orbital provenance: duplicate real plane-wave pair");
    }
    if (fully_periodic)
      for (int d = 0; d < 3; ++d)
      {
        const double x = cell[3 * d] * k[0] / two_pi;
        const double y = cell[3 * d + 1] * k[1] / two_pi;
        const double z = cell[3 * d + 2] * k[2] / two_pi;
        const double g = x + y + z - twist[d];
        const double roundoff =
            wavevector_roundoff * std::max(1.0, std::abs(x) + std::abs(y) + std::abs(z) + std::abs(twist[d]));
        if (!finite(g) || std::abs(g - std::round(g)) > std::max(roundoff, 1e-10 * std::max(1.0, std::abs(g))))
          throw std::invalid_argument("Orbital provenance: plane wave does not match the defining cell/twist");
      }
  }
  if (!complex)
    for (int d = 0; d < 3; ++d)
      if (twist[d] != 0 || wavevectors.front()[d] != 0)
        throw std::invalid_argument("Orbital provenance: real HEG requires a Gamma constant and untwisted pairs");

  OrbitalProvenance result;
  auto addSource = [&](const Position& k) {
    SourceOrbital source;
    source.format           = "analytic_plane_wave";
    source.cartesian_k      = k;
    source.phase_convention = "exp(+i k.r)";
    result.sources.push_back(std::move(source));
    return result.sources.size() - 1;
  };
  auto addFunction = [&](double norm, bool is_complex, std::vector<SourceTerm> expansion) {
    Function function;
    function.sposet         = name;
    function.local_index    = static_cast<int>(result.functions.size());
    function.complex_valued = is_complex;
    function.expansion      = std::move(expansion);
    if (fully_periodic)
    {
      function.normalization = {norm, NormDomain::simulation_cell, cell,
                                "analytic cell integral of native HEG function"};
      function.sector        = {twist, cell};
    }
    result.functions.push_back(std::move(function));
  };
  for (std::size_t i = 0; i < wavevectors.size(); ++i)
  {
    const auto positive = addSource(wavevectors[i]);
    if (complex || i == 0)
      addFunction(cell_volume, complex, {{positive, {1, 0}}});
    else
    {
      Position minus = wavevectors[i];
      for (auto& value : minus)
        value = -value;
      const auto negative = addSource(minus);
      addFunction(cell_volume / 2, false, {{positive, {.5, 0}}, {negative, {.5, 0}}});
      addFunction(cell_volume / 2, false, {{positive, {0, -.5}}, {negative, {0, .5}}});
    }
  }
  result.validate(result.functions.size());
  return result;
}
} // namespace qmcplusplus
#endif
