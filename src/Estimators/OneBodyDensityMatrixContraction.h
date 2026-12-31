//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
// Copyright (c) 2026 QMCPACK developers.
//////////////////////////////////////////////////////////////////////////////////////
#ifndef QMCPLUSPLUS_ONE_BODY_DENSITY_MATRIX_CONTRACTION_H
#define QMCPLUSPLUS_ONE_BODY_DENSITY_MATRIX_CONTRACTION_H

#include "Numerics/MatrixOperators.h"
#include "type_traits/complex_help.hpp"
#include <cassert>

namespace qmcplusplus::obdm
{
// Measurement arithmetic is independent of the trial wavefunction value type.
// P(n,b)=phi_b(r_n), Q(n,m)=(Psi_n(x_m)/Psi)*weight_m, B(m,a)=phi_a(x_m).
// The direct matrix is D=B^H Q^T P. BLAS sees the row-major operands transposed
// and computes D^T=P^T Q (B^T)^H. Real trial ratios can be staged in complex Q.
// Storage and its ownership remain with the caller; no tile allocates memory.
template<class T>
void accumulateTile(bool basis_first,
                    bool first_tile,
                    std::size_t count,
                    const Matrix<T>& particle_basis,
                    const Matrix<T>& weighted_ratios,
                    const Matrix<T>& sampled_basis,
                    Matrix<T>& integrated_basis,
                    Matrix<T>& projected_ratios,
                    Matrix<T>& number_matrix)
{
  const int particles = particle_basis.rows();
  const int orbitals  = particle_basis.cols();
  const int tile      = weighted_ratios.cols();
  assert(weighted_ratios.rows() == particles);
  assert(count <= tile && count <= sampled_basis.rows());
  assert(sampled_basis.cols() == orbitals);
  assert(number_matrix.rows() == orbitals && number_matrix.cols() == orbitals);
  if (count == 0 || particles == 0 || orbitals == 0)
    return;

  constexpr char sample_adjoint = IsComplex_t<T>::value ? 'C' : 'T';
  if (basis_first)
  {
    // Project this tile's ratios onto the particle basis first, then add B^H (Q^T P) to the result.
    assert(projected_ratios.rows() == tile && projected_ratios.cols() == orbitals);
    BLAS::gemm('N', 'T', orbitals, static_cast<int>(count), particles, T(1), particle_basis.data(), orbitals,
               weighted_ratios.data(), tile, T(0), projected_ratios.data(), orbitals);
    BLAS::gemm('N', sample_adjoint, orbitals, orbitals, static_cast<int>(count), T(1), projected_ratios.data(),
               orbitals, sampled_basis.data(), orbitals, T(first_tile ? 0 : 1), number_matrix.data(), orbitals);
  }
  else
  {
    // Accumulate B^H Q^T over tiles. finishMatrix multiplies the sum by P once.
    assert(integrated_basis.rows() == orbitals && integrated_basis.cols() == particles);
    if (first_tile)
      integrated_basis = T(0);
    BLAS::gemm('T', sample_adjoint, particles, orbitals, static_cast<int>(count), T(1), weighted_ratios.data(), tile,
               sampled_basis.data(), orbitals, T(1), integrated_basis.data(), particles);
  }
}

template<class T>
void finishMatrix(bool basis_first,
                  const Matrix<T>& particle_basis,
                  const Matrix<T>& integrated_basis,
                  Matrix<T>& number_matrix)
{
  if (particle_basis.rows() == 0)
    number_matrix = T(0);
  else if (!basis_first)
    MatrixOperators::product(integrated_basis, particle_basis, number_matrix);
}
} // namespace qmcplusplus::obdm
#endif
