//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
// Copyright (c) 2026 QMCPACK developers.
//////////////////////////////////////////////////////////////////////////////////////
#ifndef QMCPLUSPLUS_ONE_BODY_DENSITY_MATRIX_CONTRACTION_H
#define QMCPLUSPLUS_ONE_BODY_DENSITY_MATRIX_CONTRACTION_H

#include "Numerics/MatrixOperators.h"
#include <cassert>

namespace qmcplusplus::obdm
{
// Measurement arithmetic is independent of the trial wavefunction value type.
// F(n,a)=conj(phi_a(r_n)), R(n,m)=conj(Psi_n(x_m)/Psi)*weight_m,
// B(m,b)=phi_b(x_m). The reported matrix is F^T R B, with plain transposes.
// The caller stages real trial ratios in complex R when the measurement needs it.
// Storage and its ownership remain with the caller; no tile allocates memory.
template<class T>
void accumulateTile(bool basis_first, bool first_tile, std::size_t count,
                    const Matrix<T>& particle_basis, const Matrix<T>& weighted_ratios,
                    const Matrix<T>& sampled_basis, Matrix<T>& integrated_basis,
                    Matrix<T>& projected_ratios, Matrix<T>& number_matrix)
{
  const int particles = particle_basis.rows();
  const int orbitals = particle_basis.cols();
  const int tile = weighted_ratios.cols();
  assert(weighted_ratios.rows() == particles);
  assert(count <= tile && count <= sampled_basis.rows());
  assert(sampled_basis.cols() == orbitals);
  assert(number_matrix.rows() == orbitals && number_matrix.cols() == orbitals);
  if (count == 0 || particles == 0 || orbitals == 0)
    return;
  if (basis_first)
  {
    assert(projected_ratios.rows() == orbitals && projected_ratios.cols() == tile);
    BLAS::gemm('N', 'T', static_cast<int>(count), orbitals, particles, T(1),
               weighted_ratios.data(), tile, particle_basis.data(), orbitals,
               T(0), projected_ratios.data(), tile);
    BLAS::gemm('N', 'N', orbitals, orbitals, static_cast<int>(count), T(1),
               sampled_basis.data(), orbitals, projected_ratios.data(), tile,
               T(first_tile ? 0 : 1), number_matrix.data(), orbitals);
  }
  else
  {
    assert(integrated_basis.rows() == particles && integrated_basis.cols() == orbitals);
    if (first_tile)
      integrated_basis = T(0);
    BLAS::gemm('N', 'N', orbitals, particles, static_cast<int>(count), T(1),
               sampled_basis.data(), orbitals, weighted_ratios.data(), tile,
               T(1), integrated_basis.data(), orbitals);
  }
}

template<class T>
void finishMatrix(bool basis_first, const Matrix<T>& particle_basis,
                  const Matrix<T>& integrated_basis, Matrix<T>& number_matrix)
{
  if (particle_basis.rows() == 0)
    number_matrix = T(0);
  else if (!basis_first)
    MatrixOperators::product_AtB(particle_basis, integrated_basis, number_matrix);
}
} // namespace qmcplusplus::obdm
#endif
