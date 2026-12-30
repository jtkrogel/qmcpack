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
                    const std::vector<std::size_t>& selected_axes = {});

  // A genuinely complex source in a self-conjugate sector needs its discarded
  // imaginary component. This does not add a second reported source axis.
  static std::optional<orbital_provenance::Function> independentImaginaryPartner(
      const OrbitalProvenance& native,
      const orbital_provenance::Function& function,
      bool force = false);

  // For a truncated native C2R pair, identify the already-stored imaginary
  // component. The caller verifies exact CPU C2R support and translation-sector
  // commensurability before using the copied squared norm.
  static std::optional<orbital_provenance::Function> omittedImaginaryPartner(const OrbitalProvenance& native,
                                                                             const orbital_provenance::Function& last);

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
  std::vector<Term> normalizedRow(std::size_t orbital, double output_factor) const;

private:
  /// Restore conjugate source pairs before resolving the remaining one-contributor axes.
  std::vector<bool> reconstructPairs(const std::vector<Normalization>& norms,
                                     const std::vector<std::size_t>& selected_axes);
  void reconstructSingle(std::size_t i, const Normalization& native_norm);

  struct RealSource
  {
    std::size_t source, conjugate;
    Complex coefficient;
  };
  static bool close(Complex a, Complex b) { return std::abs(a - b) < 1e-10; }
  static bool close(double a, double b) { return std::abs(a - b) < 1e-10; }

  static std::optional<RealSource> realSource(const OrbitalProvenance& native,
                                              const orbital_provenance::Function& function);

  void setLogical(std::size_t i, std::size_t source_index, const Normalization& norm, bool derived);

  OrbitalProvenance native_, logical_;
  std::vector<std::vector<Term>> rows_;
  std::vector<std::string> roles_;
  bool reconstructed_ = false;
};

// These are matrix sectors, not Monte Carlo blocks. Input order is retained
// within each sector; sectors appear in order of their first selected orbital.
// This layout accepts established logical-function sectors. It neither undoes
// rotations nor asserts that the many-body state has translation symmetry.
class KpointBlockLayout
{
public:
  using Position = orbital_provenance::Position;
  using Cell     = orbital_provenance::Cell;
  struct Block
  {
    Position kpoint;
    std::vector<int> orbital_indices;
    std::size_t matrix_offset = 0;
  };

  explicit KpointBlockLayout(const std::vector<orbital_provenance::Function>& functions,
                             std::size_t element_limit = std::numeric_limits<int>::max());
  const Cell& definingCell() const { return cell_; }
  const std::vector<Block>& blocks() const { return blocks_; }
  std::size_t matrixElements() const { return matrix_elements_; }
  bool hasDistinctSectors() const { return blocks_.size() > 1; }

private:
  Cell cell_;
  std::vector<Block> blocks_;
  std::size_t matrix_elements_ = 0;
};
} // namespace qmcplusplus::obdm
#endif
