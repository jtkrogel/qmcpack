//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
// Copyright (c) 2026 QMCPACK developers.
//////////////////////////////////////////////////////////////////////////////////////
#include "RectilinearGrid.h"
#include <boost/multiprecision/cpp_int.hpp>
#include <stdexcept>

namespace qmcplusplus
{
std::optional<int> RectilinearGrid::preciseBin(const Tensor<Real, 3>& cell, const Position& position,
                                             const Position& origin, int axis, int bins, bool periodic,
                                             const Tensor<Real, 3>* image_cell,
                                             const std::array<std::int64_t, 3>* images)
{
  // All inputs are finite doubles, hence exact binary rationals. Cramer's rule
  // resolves which side of a periodic face a stored point occupies, including
  // one-ulp Cartesian displacements lost by a composed double transformation.
  // It also avoids depending on extended long-double precision on a given CPU.
  using Rational = boost::multiprecision::cpp_rational;
  using Integer = boost::multiprecision::cpp_int;
  using Matrix = std::array<std::array<Rational, 3>, 3>;
  Matrix matrix;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      matrix[i][j] = cell(i, j);
  const auto determinant = [](const Matrix& a) -> Rational {
    return a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) -
           a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0]) +
           a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
  };
  const Rational volume = determinant(matrix);
  if (volume == 0)
    throw std::runtime_error("Rectilinear grid: singular cell in boundary classification");
  for (int j = 0; j < 3; ++j)
  {
    matrix[axis][j] = Rational(position[j]) - Rational(origin[j]);
    if (images)
      for (int i = 0; i < 3; ++i)
        matrix[axis][j] += Rational((*images)[i]) * Rational((*image_cell)(i, j));
  }
  const Rational coordinate = determinant(matrix) / volume;
  const Integer denominator = boost::multiprecision::denominator(coordinate);
  if (!periodic && (coordinate < 0 || coordinate >= 1)) return std::nullopt;
  Integer remainder = boost::multiprecision::numerator(coordinate);
  if (periodic)
  {
    remainder %= denominator;
    if (remainder < 0) remainder += denominator;
  }
  const Integer bin = remainder * bins / denominator;
  return bin.convert_to<int>();
}
} // namespace qmcplusplus
