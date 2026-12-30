//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
// Copyright (c) 2026 QMCPACK developers.
//////////////////////////////////////////////////////////////////////////////////////
#ifndef QMCPLUSPLUS_ONE_BODY_DENSITY_MATRIX_BASIS_H
#define QMCPLUSPLUS_ONE_BODY_DENSITY_MATRIX_BASIS_H

#include "QMCWaveFunctions/OrbitalProvenance.h"

namespace qmcplusplus::obdm
{
// A map of functions, applied before contraction. Native evaluation objects and
// the trial wavefunction retain their own representation. No overlap repair or
// numerical orthogonalization is performed here.
class BasisConstruction
{
public:
  using Complex       = std::complex<double>;
  using Normalization = orbital_provenance::Normalization;
  struct Term
  {
    std::size_t contributor;
    Complex coefficient;
  };

  BasisConstruction(OrbitalProvenance native,
                    const std::vector<Normalization>& norms,
                    const std::vector<std::size_t>& selected_axes = {})
      : native_(std::move(native)),
        logical_(native_),
        rows_(norms.size()),
        roles_(norms.size(), "selected_native_function")
  {
    native_.validate(norms.size());
    for (std::size_t i = 0; i < norms.size(); ++i)
    {
      norms[i].validate();
      native_.functions[i].normalization  = norms[i];
      logical_.functions[i].normalization = norms[i];
      rows_[i]                            = {{i, {1, 0}}};
    }
    std::vector<bool> used(norms.size(), false);
    for (std::size_t i = 0; i < norms.size(); ++i)
    {
      const auto first = realSource(native_, native_.functions[i]);
      if (used[i] || !first)
        continue;
      for (std::size_t j = i + 1; j < norms.size(); ++j)
      {
        if (used[j])
          continue;
        const auto second = realSource(native_, native_.functions[j]);
        if (!second || first->source != second->source || first->conjugate != second->conjugate ||
            native_.functions[i].sposet != native_.functions[j].sposet ||
            native_.functions[i].storage_index != native_.functions[j].storage_index)
          continue;
        // Reader-produced Re/Im helpers have the same scale, with their source
        // coefficients differing by +/-i. Keep the actual construction phase.
        const Complex minus_i(0, -1);
        const bool imag_second = close(second->coefficient, minus_i * first->coefficient);
        const bool imag_first  = close(second->coefficient, -minus_i * first->coefficient);
        if (!imag_second && !imag_first)
          continue;
        const Complex phase = 2.0 * first->coefficient;
        if (!close(std::norm(phase), 1.0))
          continue;
        if (!norms[i].squared_norm || !norms[j].squared_norm)
          throw std::runtime_error("1RDM basis: real-pair source norms are unavailable");
        const auto selected = [&](std::size_t index) {
          return selected_axes.empty() ||
              std::find(selected_axes.begin(), selected_axes.end(), index) != selected_axes.end();
        };
        if ((*norms[i].squared_norm <= 0 || *norms[j].squared_norm <= 0) && selected(i) && selected(j))
          throw std::runtime_error("1RDM basis: a zero real contributor cannot define two independent orbitals");
        if (norms[i].domain != norms[j].domain || norms[i].cell != norms[j].cell)
          throw std::runtime_error("1RDM basis: real-pair normalization domains differ");

        auto norm = norms[i];
        // |Re(phase*phi)|^2+|Im(phase*phi)|^2=|phi|^2 pointwise.
        // This identity does not assume equal individual helper norms.
        norm.squared_norm = *norms[i].squared_norm + *norms[j].squared_norm;
        norm.derivation   = "source complex function: sum of squared norms of the native real/imaginary contributors";
        norm.validate();
        const Complex imaginary(0, imag_second ? 1 : -1);
        rows_[i] = {{i, std::conj(phase)}, {j, imaginary * std::conj(phase)}};
        rows_[j] = {{i, phase}, {j, -imaginary * phase}};
        setLogical(i, first->source, norm, false);
        setLogical(j, first->conjugate, norm, true);
        roles_[i] = "source_orbital";
        roles_[j] = "derived_conjugate";
        used[i] = used[j] = true;
        reconstructed_    = true;
        break;
      }
    }
    for (std::size_t i = 0; i < norms.size(); ++i)
    {
      if (used[i])
        continue;
      const auto& function = native_.functions[i];
      // A direct complex spline can also contain a reader construction phase.
      // Remove that implementation phase, retaining the referenced file band.
      if (function.complex_valued && !function.spinor && function.storage_index >= 0 &&
          function.expansion.size() == 1 &&
          native_.sources[function.expansion.front().source].format == "eshdf_plane_wave")
      {
        const auto& term = function.expansion.front();
        if (std::abs(term.coefficient) == 0)
          throw std::runtime_error("1RDM basis: zero complex spline construction coefficient");
        const Complex inverse = 1.0 / term.coefficient;
        rows_[i]              = {{i, inverse}};
        auto norm             = norms[i];
        if (norm.squared_norm)
          *norm.squared_norm *= std::norm(inverse);
        setLogical(i, term.source, norm, false);
        roles_[i]      = "source_orbital";
        reconstructed_ = reconstructed_ || !close(inverse, {1, 0});
        continue;
      }
      const auto source = realSource(native_, function);
      if (!source)
        continue;
      const auto& record = native_.sources[source->source];
      const auto& k      = record.reduced_k;
      if (k && std::any_of(k->begin(), k->end(), [](double value) {
            return std::abs(2 * value - std::round(2 * value)) > 1e-8;
          }))
        throw std::runtime_error("1RDM basis: selected complex ES-HDF band is missing its real/imaginary partner; "
                                 "additional measurement-component support is required");
      // For a self-conjugate sector a single real component is sufficient only
      // if the source is real up to a global phase. Cauchy-Schwarz equality,
      // |integral(phi^2)|=integral(|phi|^2), determines that phase analytically.
      if (!record.norm_per_volume || !record.square_per_volume || *record.norm_per_volume <= 0)
        throw std::runtime_error("1RDM basis: self-conjugate source phase requires analytic norm and square moments");
      const double magnitude = *record.norm_per_volume;
      if (std::abs(std::abs(*record.square_per_volume) - magnitude) > 1e-10 * magnitude)
        throw std::runtime_error("1RDM basis: the selected self-conjugate complex band has independent real/imaginary "
                                 "components but only one native contributor is available");
      const Complex conjugation = std::conj(*record.square_per_volume) / magnitude;
      const Complex denominator = source->coefficient + std::conj(source->coefficient) * conjugation;
      if (std::abs(denominator) < 1e-10)
        throw std::runtime_error("1RDM basis: the stored real contributor vanishes for the requested source orbital");
      const Complex inverse = 1.0 / denominator;
      rows_[i]              = {{i, inverse}};
      auto norm             = norms[i];
      if (norm.squared_norm)
      {
        *norm.squared_norm *= std::norm(inverse);
        norm.derivation =
            "source complex function reconstructed from analytic norm/square moments and one real contributor";
      }
      setLogical(i, source->source, norm, false);
      logical_.functions[i].complex_valued = std::abs(inverse.imag()) > 1e-10;
      roles_[i]                            = "source_orbital";
      reconstructed_                       = reconstructed_ || !close(inverse, {1, 0});
    }
    if (!selected_axes.empty())
    {
      std::set<std::size_t> distinct;
      auto all_functions = std::move(logical_.functions);
      auto all_rows      = std::move(rows_);
      auto all_roles     = std::move(roles_);
      logical_.functions.clear();
      rows_.clear();
      roles_.clear();
      for (std::size_t index : selected_axes)
      {
        if (!distinct.insert(index).second)
          throw std::invalid_argument("1RDM basis: duplicate selected matrix axis");
        logical_.functions.push_back(all_functions.at(index));
        rows_.push_back(all_rows.at(index));
        roles_.push_back(all_roles.at(index));
      }
    }
    logical_.validate(selected_axes.empty() ? norms.size() : selected_axes.size());
  }

  // A genuinely complex source in a self-conjugate sector needs its discarded
  // imaginary component. This does not add a second reported source axis.
  static std::optional<orbital_provenance::Function> independentImaginaryPartner(
      const OrbitalProvenance& native,
      const orbital_provenance::Function& function,
      bool force = false)
  {
    const auto source = realSource(native, function);
    if (!source)
      return {};
    const auto& record = native.sources[source->source];
    if (!record.reduced_k || !record.norm_per_volume || !record.square_per_volume || *record.norm_per_volume <= 0 ||
        std::any_of(record.reduced_k->begin(), record.reduced_k->end(),
                    [](double value) { return std::abs(2 * value - std::round(2 * value)) > 1e-8; }) ||
        (!force &&
         std::abs(std::abs(*record.square_per_volume) - *record.norm_per_volume) <= 1e-10 * *record.norm_per_volume))
      return {};
    auto imaginary                  = function;
    imaginary.local_index           = -1; // a recovered channel, not another selected SPO
    imaginary.measurement_auxiliary = true;
    for (auto& term : imaginary.expansion)
      term.coefficient *= Complex(0, term.source == source->source ? -1 : 1);
    return imaginary;
  }

  // For a truncated native C2R pair, identify the already-stored imaginary
  // component. The caller verifies exact CPU C2R support and translation-sector
  // commensurability before using the copied squared norm.
  static std::optional<orbital_provenance::Function> omittedImaginaryPartner(const OrbitalProvenance& native,
                                                                             const orbital_provenance::Function& last)
  {
    const auto source = realSource(native, last);
    if (!source || last.local_index < 0 || last.local_index % 2 != 0)
      return {};
    const auto& k = native.sources[source->source].reduced_k;
    if (!k || std::all_of(k->begin(), k->end(), [](double value) {
          return std::abs(2 * value - std::round(2 * value)) <= 1e-8;
        }))
      return {};
    auto imaginary = last;
    ++imaginary.local_index;
    imaginary.measurement_auxiliary = true;
    for (auto& term : imaginary.expansion)
      term.coefficient *= std::complex<double>(0, term.source == source->source ? -1 : 1);
    imaginary.normalization.derivation =
        "commensurate non-self-conjugate translation sector: imaginary and real helper norms are equal";
    return imaginary;
  }

  const OrbitalProvenance& contributors() const { return native_; }
  const OrbitalProvenance& logical() const { return logical_; }
  const std::vector<Term>& row(std::size_t i) const { return rows_.at(i); }
  const std::vector<std::string>& roles() const { return roles_; }
  bool reconstructed() const { return reconstructed_; }
  bool requiresComplex() const
  {
    return std::any_of(logical_.functions.begin(), logical_.functions.end(),
                       [](const auto& function) { return function.complex_valued; });
  }

  template<class Values>
  Complex evaluate(std::size_t orbital, const Values& values) const
  {
    Complex result = 0;
    for (const auto& term : rows_.at(orbital))
      result += term.coefficient * Complex(values[term.contributor]);
    return result;
  }

  // Matrix from individually unit-normalized contributors to the effective
  // measured functions. Numerical replacement may change the output factor.
  std::vector<Term> normalizedRow(std::size_t orbital, double output_factor) const
  {
    if (!orbital_provenance::finite(output_factor) || output_factor <= 0)
      throw std::invalid_argument("1RDM basis: invalid effective normalization factor");
    auto result = rows_.at(orbital);
    for (auto& term : result)
      term.coefficient *= output_factor / native_.functions[term.contributor].normalization.factor();
    return result;
  }

private:
  struct RealSource
  {
    std::size_t source, conjugate;
    Complex coefficient;
  };
  static bool close(Complex a, Complex b) { return std::abs(a - b) < 1e-10; }
  static bool close(double a, double b) { return std::abs(a - b) < 1e-10; }

  static std::optional<RealSource> realSource(const OrbitalProvenance& native,
                                              const orbital_provenance::Function& function)
  {
    if (function.complex_valued || function.spinor || function.storage_index < 0 || function.expansion.size() != 2)
      return {};
    const auto* a = &function.expansion[0];
    const auto* b = &function.expansion[1];
    if (native.sources[a->source].conjugated)
      std::swap(a, b);
    const auto& source    = native.sources[a->source];
    const auto& conjugate = native.sources[b->source];
    if ((source.format != "eshdf_plane_wave" && source.format != "gaussian_hdf5") || source.conjugated ||
        !conjugate.conjugated || source.file != conjugate.file || source.dataset != conjugate.dataset ||
        source.spin != conjugate.spin || source.kpoint != conjugate.kpoint || source.band != conjugate.band ||
        source.row != conjugate.row || !close(b->coefficient, std::conj(a->coefficient)))
      return {};
    return RealSource{a->source, b->source, a->coefficient};
  }

  void setLogical(std::size_t i, std::size_t source_index, const Normalization& norm, bool derived)
  {
    auto& function          = logical_.functions[i];
    const auto& source      = logical_.sources[source_index];
    function.normalization  = norm;
    function.complex_valued = true;
    function.expansion      = {{source_index, {1, 0}}};
    function.sector         = {};
    if (source.reduced_k && source.defining_cell)
    {
      auto k = *source.reduced_k;
      if (derived)
        for (double& value : k)
          value = -value;
      function.sector = {k, *source.defining_cell};
    }
  }

  OrbitalProvenance native_, logical_;
  std::vector<std::vector<Term>> rows_;
  std::vector<std::string> roles_;
  bool reconstructed_ = false;
};
} // namespace qmcplusplus::obdm
#endif
