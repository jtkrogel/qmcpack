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
int RectilinearGrid::foldedBoundaryBin(const Lattice& cell, const Position& position, const Position& origin,
                                      int axis, int bins)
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
      matrix[i][j] = cell.R(i, j);
  const auto determinant = [](const Matrix& a) -> Rational {
    return a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) -
           a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0]) +
           a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
  };
  const Rational volume = determinant(matrix);
  if (volume == 0)
    throw std::runtime_error("Rectilinear grid: singular folded cell in boundary classification");
  for (int j = 0; j < 3; ++j)
    matrix[axis][j] = Rational(position[j]) - Rational(origin[j]);
  const Rational coordinate = determinant(matrix) / volume;
  const Integer denominator = boost::multiprecision::denominator(coordinate);
  Integer remainder = boost::multiprecision::numerator(coordinate) % denominator;
  if (remainder < 0) remainder += denominator;
  const Integer bin = remainder * bins / denominator;
  return bin.convert_to<int>();
}
} // namespace qmcplusplus
