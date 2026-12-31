//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
// Copyright (c) 2026 QMCPACK developers.
//////////////////////////////////////////////////////////////////////////////////////
#ifndef QMCPLUSPLUS_PERIODIC_GAUSSIAN_METRIC_H
#define QMCPLUSPLUS_PERIODIC_GAUSSIAN_METRIC_H
#include "QMCWaveFunctions/LCAO/GaussianOrbitalMetric.h"

namespace qmcplusplus::orbital_source
{
// Ideal source Bloch sums chi_a^k(r)=sum_T exp(+i k.T) chi_a(r-T).
// Their cell metric is sum_T exp(+i k.T) <chi_a|chi_b(r-T)>_R3.
// This analytic image-overlap series performs no spatial norm quadrature.
// Native interpolation/cutoff/image coverage must be checked by the caller.
class PeriodicGaussianMetric
{
  std::size_t size_;
  std::vector<std::complex<double>> values_;
  int converged_shell_          = 0;
  double final_shell_magnitude_ = 0;

  // Integer row operations only: change the enumeration basis, not the
  // translation lattice or the Cartesian Bloch vector. This avoids premature
  // shell convergence for an otherwise ordinary cell given with large shear.
  static orbital_provenance::Cell reducedCell(const orbital_provenance::Cell& input)
  {
    std::array<orbital_provenance::Position, 3> rows;
    for (int i = 0; i < 3; ++i)
      for (int d = 0; d < 3; ++d)
        rows[i][d] = input[3 * i + d];

    const auto length = [](const auto& row) {
      long double norm = 0;
      for (double x : row)
        norm += static_cast<long double>(x) * x;
      return norm;
    };

    for (int pass = 0; pass < 128; ++pass)
    {
      std::stable_sort(rows.begin(), rows.end(), [&](const auto& a, const auto& b) { return length(a) < length(b); });
      bool changed = false;
      for (int i = 1; i < 3; ++i)
        for (int j = i - 1; j >= 0; --j)
        {
          long double projection = 0;
          for (int d = 0; d < 3; ++d)
            projection += static_cast<long double>(rows[i][d]) * rows[j][d];
          const long double multiple = std::nearbyint(projection / length(rows[j]));
          if (std::abs(multiple) > 1e12L)
            throw std::runtime_error("1RDM periodic Gaussian metric: ill-conditioned lattice reduction");
          if (multiple == 0)
            continue;

          auto candidate = rows[i];
          for (int d = 0; d < 3; ++d)
            candidate[d] -= multiple * rows[j][d];
          if (length(candidate) < length(rows[i]) * (1 - 16 * std::numeric_limits<double>::epsilon()))
          {
            rows[i] = candidate;
            changed = true;
          }
        }

      if (!changed)
      {
        orbital_provenance::Cell result;
        for (int i = 0; i < 3; ++i)
          for (int d = 0; d < 3; ++d)
            result[3 * i + d] = rows[i][d];
        orbital_provenance::volume(result);
        return result;
      }
    }
    throw std::runtime_error("1RDM periodic Gaussian metric: lattice reduction did not converge");
  }

public:
  PeriodicGaussianMetric(const std::vector<gaussian_metric::AtomicFunction>& functions,
                         const orbital_provenance::Cell& cell,
                         const orbital_provenance::Position& cartesian_k,
                         double tolerance  = 1e-12,
                         int maximum_shell = 20)
      : size_(functions.size())
  {
    orbital_provenance::volume(cell);
    if (size_ == 0 || size_ > values_.max_size() / size_ || !orbital_provenance::finite(cartesian_k) ||
        !orbital_provenance::finite(tolerance) || tolerance <= 0 || maximum_shell < 2 || maximum_shell > 64)
      throw std::invalid_argument("1RDM periodic Gaussian metric: invalid geometry, size or convergence controls");
    for (const auto& function : functions)
      function.validate();

    // The dual rows convert Cartesian centers to coordinates in the reduced lattice.
    const auto sum_cell = reducedCell(cell);
    auto working        = functions;
    std::array<orbital_provenance::Position, 3> dual;
    for (int i = 0; i < 3; ++i)
    {
      const int j = (i + 1) % 3, l = (i + 2) % 3;
      for (int d = 0; d < 3; ++d)
        dual[i][d] = sum_cell[3 * j + (d + 1) % 3] * sum_cell[3 * l + (d + 2) % 3] -
            sum_cell[3 * j + (d + 2) % 3] * sum_cell[3 * l + (d + 1) % 3];
    }
    double determinant = 0;
    for (int d = 0; d < 3; ++d)
      determinant += sum_cell[d] * dual[0][d];
    for (auto& row : dual)
      for (double& x : row)
        x /= determinant;

    // Bring each center into the same cell for the image sum. Keep the Bloch phase of its translation.
    std::vector<std::complex<double>> center_phases(size_);
    for (std::size_t a = 0; a < size_; ++a)
    {
      std::array<double, 3> translation_indices;
      for (int i = 0; i < 3; ++i)
      {
        long double coordinate = 0;
        for (int d = 0; d < 3; ++d)
          coordinate += static_cast<long double>(functions[a].center[d]) * dual[i][d];
        if (!orbital_provenance::finite(double(coordinate)) || std::abs(coordinate) > 1e12L)
          throw std::runtime_error(
              "1RDM periodic Gaussian metric: source center is outside the supported coordinate range");
        translation_indices[i] = std::floor(coordinate);
      }

      long double phase_angle = 0;
      for (int d = 0; d < 3; ++d)
      {
        const double translation = translation_indices[0] * sum_cell[d] + translation_indices[1] * sum_cell[3 + d] +
            translation_indices[2] * sum_cell[6 + d];
        working[a].center[d] -= translation;
        phase_angle -= static_cast<long double>(cartesian_k[d]) * translation;
      }
      center_phases[a] = {double(std::cos(phase_angle)), double(std::sin(phase_angle))};
    }

    // Scale each pair's convergence test by the norms of the two isolated atomic functions.
    gaussian_metric::MolecularMetric molecular(working);
    std::vector<long double> scale(size_ * size_);
    for (std::size_t i = 0; i < size_; ++i)
    {
      if (molecular(i, i) <= 0)
        throw std::runtime_error("1RDM periodic Gaussian metric: zero source AO");
      for (std::size_t j = 0; j <= i; ++j)
        scale[i * size_ + j] = std::sqrt(molecular(i, i) * molecular(j, j));
    }

    std::vector<std::complex<long double>> accumulated(size_ * size_);
    std::vector<long double> magnitude(size_ * size_);
    auto shifted                 = working; // Reuse source polynomials/primitives, with no per-overlap allocation.
    int consecutive_small_shells = 0;

    for (int shell = 0; shell <= maximum_shell; ++shell)
    {
      std::fill(magnitude.begin(), magnitude.end(), 0);
      for (int x = -shell; x <= shell; ++x)
        for (int y = -shell; y <= shell; ++y)
          for (int z = -shell; z <= shell; ++z)
          {
            if (std::max({std::abs(x), std::abs(y), std::abs(z)}) != shell)
              continue;

            orbital_provenance::Position translation;
            for (int d = 0; d < 3; ++d)
              translation[d] = x * sum_cell[d] + y * sum_cell[3 + d] + z * sum_cell[6 + d];
            long double angle = 0;
            for (int d = 0; d < 3; ++d)
              angle += static_cast<long double>(cartesian_k[d]) * translation[d];
            const std::complex<long double> phase{std::cos(angle), std::sin(angle)};

            // Translate the ket center. Hermiticity supplies the other triangle after summing over images.
            for (std::size_t j = 0; j < size_; ++j)
            {
              for (int d = 0; d < 3; ++d)
                shifted[j].center[d] = working[j].center[d] + translation[d];
              for (std::size_t i = j; i < size_; ++i)
              {
                const auto overlap = gaussian_metric::detail::overlapUnchecked(working[i], shifted[j]);
                if (!orbital_provenance::finite(double(overlap)))
                  throw std::runtime_error("1RDM periodic Gaussian metric: nonfinite image overlap");
                accumulated[i * size_ + j] += phase * overlap;
                // Absolute term magnitudes prevent twist-phase cancellation from
                // being mistaken for convergence of the image expansion.
                magnitude[i * size_ + j] += std::abs(overlap);
              }
            }
          }

      bool small             = shell >= 2;
      final_shell_magnitude_ = 0;
      for (std::size_t i = 0; i < size_; ++i)
        for (std::size_t j = 0; j <= i; ++j)
        {
          const double relative  = magnitude[i * size_ + j] / scale[i * size_ + j];
          final_shell_magnitude_ = std::max(final_shell_magnitude_, relative);
          small                  = small && relative < tolerance;
        }

      consecutive_small_shells = small ? consecutive_small_shells + 1 : 0;
      if (consecutive_small_shells == 2)
      {
        converged_shell_ = shell;
        break;
      }
    }

    if (!converged_shell_)
      throw std::runtime_error(
          "1RDM periodic Gaussian metric: image-overlap series did not converge within the shell bound");

    // Restore the original center phases, conjugating the phase on the bra.
    values_.resize(size_ * size_);
    for (std::size_t i = 0; i < size_; ++i)
      for (std::size_t j = 0; j <= i; ++j)
      {
        const std::complex<double> value =
            std::complex<double>(accumulated[i * size_ + j]) * std::conj(center_phases[i]) * center_phases[j];
        if (!orbital_provenance::finite(value.real()) || !orbital_provenance::finite(value.imag()))
          throw std::runtime_error("1RDM periodic Gaussian metric: nonfinite cell overlap");
        values_[i * size_ + j] = value;
        values_[j * size_ + i] = std::conj(value);
      }
  }

  std::size_t size() const { return size_; }
  int convergedShell() const { return converged_shell_; }
  double finalShellMagnitude() const { return final_shell_magnitude_; }

  std::complex<double> operator()(std::size_t i, std::size_t j) const
  {
    if (i >= size_ || j >= size_)
      throw std::out_of_range("1RDM periodic Gaussian metric: AO index out of range");
    return values_[i * size_ + j];
  }

  template<class Coefficients>
  double squaredNorm(const Coefficients& coefficients) const
  {
    if (coefficients.size() != size_)
      throw std::invalid_argument("1RDM periodic Gaussian metric: coefficient extent differs");
    for (const auto& c : coefficients)
      if (!orbital_provenance::finite(std::real(c)) || !orbital_provenance::finite(std::imag(c)))
        throw std::invalid_argument("1RDM periodic Gaussian metric: nonfinite MO coefficient");

    // In c^H S c, each off-diagonal pair contributes twice the real part of its lower entry.
    long double norm = 0;
    for (std::size_t i = 0; i < size_; ++i)
    {
      const std::complex<long double> ci = coefficients[i];
      norm += std::norm(ci) * values_[i * size_ + i].real();
      for (std::size_t j = 0; j < i; ++j)
        norm += 2 *
            std::real(std::conj(ci) * std::complex<long double>(coefficients[j]) *
                      std::complex<long double>(values_[i * size_ + j]));
    }

    const double result = norm;
    if (!orbital_provenance::finite(result) || result < 0)
      throw std::runtime_error("1RDM periodic Gaussian metric: invalid contracted norm");
    return result;
  }
};
} // namespace qmcplusplus::orbital_source
#endif
