//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
// Copyright (c) 2026 QMCPACK developers.
//////////////////////////////////////////////////////////////////////////////////////
#include "RectilinearGrid.h"
#include "hdf/hdf_archive.h"
#include <boost/multiprecision/cpp_int.hpp>
#include <stdexcept>
#include <type_traits>
#include <cstring>
#include <cmath>
#include <cfenv>

namespace qmcplusplus
{
RectilinearGrid::Bounds RectilinearGrid::measurementBounds() const
{
  // A changed cell can fail validation on just one rank during accumulation.
  try
  {
    return makeBounds();
  }
  catch (const UniformCommunicateError& error)
  {
    throw std::runtime_error(error.what());
  }
}

std::vector<std::string> RectilinearGrid::boundaryConditions() const
{
  std::vector<std::string> boundaries;
  for (bool periodic : makeBounds().wrap_axes)
    boundaries.emplace_back(periodic ? "periodic" : "open");
  return boundaries;
}

void RectilinearGrid::writeMetadata(hdf_archive& file) const
{
  const auto cell = lattice();
  file.write(cell.R, "cell");
  file.write(corner(), "corner");
  file.write(parameters_.grid, "grid");
  file.write(std::string("Bohr"), "length_units");
  file.write(std::string("cell"), "bin_edge_frame");
  file.write(std::string("c_order"), "voxel_order");
  file.write(boundaryConditions(), "boundary_conditions");
  file.write(std::string(hasCustomCell() && !isFolded() ? "cartesian" : "cell"), "coordinate_frame");
  file.write(std::string("reference"), "geometry_role");
  file.write(std::abs(det(cell.R)) / parameters_.npoints, "reference_voxel_volume");
  file.write(std::string("Bohr^3"), "voxel_volume_units");
  writeInputBoolean(file, "folding", isFolded());

  // Record both endpoints of each reduced axis, including the upper face of a periodic grid.
  file.push("bin_edges", true);
  for (int axis = 0; axis < 3; ++axis)
  {
    const int bins = parameters_.grid[axis];
    std::vector<Real> edges(static_cast<std::size_t>(bins) + 1);
    for (std::size_t edge = 0; edge < edges.size(); ++edge)
      edges[edge] = static_cast<Real>(edge) / bins;
    file.write(edges, std::to_string(axis));
  }
  file.pop();
}

void RectilinearGrid::validateMetadata(hdf_archive& file, const std::string& name, const std::string& type) const
{
  const std::string path   = name + "/output_metadata/";
  const auto require_field = [&](const char* field, const auto& expected) {
    std::decay_t<decltype(expected)> existing{};
    if (!file.readEntry(existing, path + field) || !(existing == expected))
      throw std::runtime_error(type + " " + name + ": changed output field " + field +
                               " on continuation; use a new output series");
  };

  require_field("grid", parameters_.grid);
  require_field("cell", lattice().R);
  require_field("corner", corner());
  require_field("boundary_conditions", boundaryConditions());
}

namespace
{
// Error-free expansions resolve ordinary diagonal-cell faces without allocating
// arbitrary-precision integers. This source is compiled with strict FP; the
// exponent guard keeps every exact product/sum far from underflow and overflow,
// including on CPUs whose surrounding performance build flushes subnormals.
struct Expansion
{
  std::array<double, 64> terms{};
  int size = 0;

  bool add(double value)
  {
    int used = 0;
    for (int i = 0; i < size; ++i)
    {
      // Keep the exact rounding error as a separate term and carry the rounded sum forward.
      const double sum       = value + terms[i];
      const double recovered = sum - value;
      const double error     = (value - (sum - recovered)) + (terms[i] - recovered);
      if (error != 0)
        terms[used++] = error;
      value = sum;
    }
    if (value != 0)
    {
      if (used == terms.size())
        return false;
      terms[used++] = value;
    }
    size = used;
    return true;
  }

  bool addProduct(double left, double right)
  {
    const double product = left * right;
    return add(std::fma(left, right, -product)) && add(product);
  }

  int sign() const { return size == 0 ? 0 : terms[size - 1] > 0 ? 1 : -1; }
};

bool safeExpansionInput(double value)
{
  std::uint64_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  return (bits & 0x7fffffffffffffffULL) == 0 || (std::abs(value) >= 0x1p-256 && std::abs(value) <= 0x1p256);
}

// An empty bin with supported=true means the point lies outside an open face.
struct DiagonalResult
{
  bool supported;
  std::optional<int> bin;
};

DiagonalResult diagonalBin(const RectilinearGrid::Position& position,
                           const RectilinearGrid::Position& origin,
                           double length,
                           int axis,
                           int bins,
                           bool periodic,
                           const Tensor<double, 3>* image_cell,
                           const std::array<std::int64_t, 3>* images)
{
#if !defined(QMC_RECTILINEAR_STRICT_FP) || defined(__FAST_MATH__)
  // Unknown toolchains that cannot apply the source-level strict-FP option keep
  // the exact rational fallback instead of using reassociated expansions.
  return {false, {}};
#else
  if (std::fegetround() != FE_TONEAREST)
    return {false, {}};
  if (!safeExpansionInput(position[axis]) || !safeExpansionInput(origin[axis]) || !safeExpansionInput(length))
    return {false, {}};

  Expansion numerator;
  numerator.add(position[axis]);
  numerator.add(-origin[axis]);
  if (images)
    for (int i = 0; i < 3; ++i)
    {
      if ((*images)[i] < -std::int64_t(0x10000000000000LL) || (*images)[i] > std::int64_t(0x10000000000000LL) ||
          !safeExpansionInput((*image_cell)(i, axis)))
        return {false, {}};
      if (!numerator.addProduct(double((*images)[i]), (*image_cell)(i, axis)))
        return {false, {}};
    }

  // Estimate the bin from the leading term, then check its two faces without division.
  const double approximate = numerator.size ? numerator.terms[numerator.size - 1] / length * bins : 0;
  if (!std::isfinite(approximate) || std::abs(approximate) >= 0x1p51)
    return {false, {}};
  std::int64_t candidate = static_cast<std::int64_t>(std::floor(approximate));

  Expansion scaled;
  for (int i = 0; i < numerator.size; ++i)
    if (!scaled.addProduct(numerator.terms[i], double(bins)))
      return {false, {}};

  const auto compare = [&](std::int64_t boundary) {
    Expansion difference = scaled;
    if (!difference.addProduct(-double(boundary), length))
      return 2;
    return length > 0 ? difference.sign() : -difference.sign();
  };

  for (int attempt = 0; attempt < 3; ++attempt)
  {
    const int lower = compare(candidate), upper = compare(candidate + 1);
    if (lower == 2 || upper == 2)
      return {false, {}};
    if (lower < 0)
      --candidate;
    else if (upper >= 0)
      ++candidate;
    else
    {
      if (!periodic && (candidate < 0 || candidate >= bins))
        return {true, {}};
      auto bin = candidate % bins;
      if (bin < 0)
        bin += bins;
      return {true, int(bin)};
    }
  }
  return {false, {}};
#endif
}
} // namespace

std::optional<int> RectilinearGrid::preciseBin(const Tensor<Real, 3>& cell,
                                               const Position& position,
                                               const Position& origin,
                                               int axis,
                                               int bins,
                                               bool periodic,
                                               const Tensor<Real, 3>* image_cell,
                                               const std::array<std::int64_t, 3>* images)
{
  bool diagonal_axis = true;
  for (int row = 0; row < 3; ++row)
    if (row != axis && cell(row, axis) != 0)
      diagonal_axis = false;

  // A diagonal reciprocal axis can be classified independently even when the
  // other two measurement axes have shear.
  if (diagonal_axis && cell(axis, axis) != 0)
  {
    const auto result = diagonalBin(position, origin, cell(axis, axis), axis, bins, periodic, image_cell, images);
    if (result.supported)
      return result.bin;
  }

  // All inputs are finite doubles, hence exact binary rationals. Cramer's rule
  // resolves which side of a periodic face a stored point occupies, including
  // one-ulp Cartesian displacements lost by a composed double transformation.
  // It also avoids depending on extended long-double precision on a given CPU.
  using Rational = boost::multiprecision::cpp_rational;
  using Integer  = boost::multiprecision::cpp_int;
  using Matrix   = std::array<std::array<Rational, 3>, 3>;

  // Decode IEEE storage directly: surrounding fast-math programs may enable
  // DAZ/FTZ, which must not turn a stored subnormal into an exact zero here.
  const auto exact = [](double value) -> Rational {
    std::uint64_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    const unsigned exponent = (bits >> 52) & 0x7ff;
    Integer significand     = bits & 0x000fffffffffffffULL;
    if (exponent != 0)
      significand += Integer(1) << 52;
    if (bits >> 63)
      significand = -significand;
    const int power = exponent == 0 ? -1074 : int(exponent) - 1075;
    Rational result(significand);
    if (power >= 0)
      result *= Integer(1) << power;
    else
      result /= Integer(1) << -power;
    return result;
  };

  Matrix matrix;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      matrix[i][j] = exact(cell(i, j));
  const auto determinant = [](const Matrix& a) -> Rational {
    return a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0]) +
        a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
  };
  const Rational volume = determinant(matrix);
  if (volume == 0)
    throw std::runtime_error("Rectilinear grid: singular cell in boundary classification");

  // Cramer's rule gives the requested reduced coordinate by replacing one row of the cell matrix.
  for (int j = 0; j < 3; ++j)
  {
    matrix[axis][j] = exact(position[j]) - exact(origin[j]);
    if (images)
      for (int i = 0; i < 3; ++i)
        matrix[axis][j] += Rational((*images)[i]) * exact((*image_cell)(i, j));
  }

  const Rational coordinate = determinant(matrix) / volume;
  const Integer denominator = boost::multiprecision::denominator(coordinate);
  if (!periodic && (coordinate < 0 || coordinate >= 1))
    return std::nullopt;

  // Use a nonnegative remainder so negative periodic coordinates wrap into [0,1).
  Integer remainder = boost::multiprecision::numerator(coordinate);
  if (periodic)
  {
    remainder %= denominator;
    if (remainder < 0)
      remainder += denominator;
  }

  const Integer bin = remainder * bins / denominator;
  return bin.convert_to<int>();
}
} // namespace qmcplusplus
