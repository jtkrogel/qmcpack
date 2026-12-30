//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
// Copyright (c) 2026 QMCPACK developers.
//////////////////////////////////////////////////////////////////////////////////////
#ifndef QMCPLUSPLUS_ONE_BODY_DENSITY_MATRIX_SOURCE_NORMS_H
#define QMCPLUSPLUS_ONE_BODY_DENSITY_MATRIX_SOURCE_NORMS_H

#include "QMCWaveFunctions/OrbitalProvenance.h"

namespace qmcplusplus::obdm_source
{
namespace detail
{
// Integrate the cardinal cubic basis polynomials analytically. The resulting
// seven-diagonal mass operator is independent of orbital values and mesh size.
constexpr std::array<double, 4> cubicMassWeights()
{
  constexpr long double basis[4][4]{{1.L / 6, -.5L, .5L, -1.L / 6},
                                    {2.L / 3, 0, -1, .5L},
                                    {1.L / 6, .5L, .5L, -.5L},
                                    {0, 0, 0, 1.L / 6}};
  std::array<double, 4> weights{};
  for (int a = 0; a < 4; ++a)
    for (int b = a; b < 4; ++b)
    {
      long double integral = 0;
      for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
          integral += basis[a][i] * basis[b][j] / (i + j + 1);
      weights[b - a] += double(integral);
    }
  return weights;
}
inline std::size_t checkedProduct(std::size_t a, std::size_t b)
{
  if (b && a > std::numeric_limits<std::size_t>::max() / b)
    throw std::overflow_error("1RDM coefficient norm: mesh extent overflow");
  return a * b;
}
} // namespace detail

// Actual stored spline coefficients, including their storage precision and any
// completed coefficient rotation. This is an analytic coefficient contraction,
// with O(mesh_points) scratch, not a spatial numerical-normalization grid.
// complex_components=2 means adjacent real/imaginary coefficient slots.
template<class ST>
std::vector<double> cubicSplineSquaredNorms(const ST* coefficients,
                                            const std::array<int, 3>& mesh,
                                            const std::array<std::size_t, 3>& strides,
                                            std::size_t orbitals,
                                            int complex_components,
                                            const std::array<bool, 3>& antiperiodic,
                                            double volume)
{
  if (!coefficients || orbitals == 0 || (complex_components != 1 && complex_components != 2) ||
      !orbital_provenance::finite(volume) || volume <= 0)
    throw std::invalid_argument("1RDM coefficient norm: invalid coefficient view or volume");
  for (int d = 0; d < 3; ++d)
    if (mesh[d] <= 0 || mesh[d] > std::numeric_limits<int>::max() - 3 || strides[d] == 0)
      throw std::invalid_argument("1RDM coefficient norm: invalid mesh or stride");
  if (detail::checkedProduct(orbitals, complex_components) > strides[2])
    throw std::invalid_argument("1RDM coefficient norm: orbital slots exceed coefficient stride");
  const auto points      = detail::checkedProduct(detail::checkedProduct(mesh[0], mesh[1]), mesh[2]);
  constexpr auto weights = detail::cubicMassWeights();
  std::vector<double> original(points), current(points), next(points), norms(orbitals, 0);
  const auto index = [&](int x, int y, int z) { return (std::size_t(x) * mesh[1] + y) * mesh[2] + z; };
  for (std::size_t orbital = 0; orbital < orbitals; ++orbital)
    for (int component = 0; component < complex_components; ++component)
    {
      const auto slot = orbital * complex_components + component;
      for (int x = 0; x < mesh[0]; ++x)
        for (int y = 0; y < mesh[1]; ++y)
          for (int z = 0; z < mesh[2]; ++z)
          {
            const double coefficient = coefficients[x * strides[0] + y * strides[1] + z * strides[2] + slot];
            if (!orbital_provenance::finite(coefficient))
              throw std::invalid_argument("1RDM coefficient norm: nonfinite coefficient");
            original[index(x, y, z)] = current[index(x, y, z)] = coefficient;
          }
      for (int axis = 0; axis < 3; ++axis)
      {
        for (int x = 0; x < mesh[0]; ++x)
          for (int y = 0; y < mesh[1]; ++y)
            for (int z = 0; z < mesh[2]; ++z)
            {
              const std::array<int, 3> position{x, y, z};
              double value = 0;
              for (int lag = -3; lag <= 3; ++lag)
              {
                int coordinate = position[axis] + lag;
                int images     = coordinate / mesh[axis];
                coordinate %= mesh[axis];
                if (coordinate < 0)
                {
                  coordinate += mesh[axis];
                  --images;
                }
                auto neighbor     = position;
                neighbor[axis]    = coordinate;
                const double sign = antiperiodic[axis] && images % 2 != 0 ? -1 : 1;
                value += sign * weights[std::abs(lag)] * current[index(neighbor[0], neighbor[1], neighbor[2])];
              }
              next[index(x, y, z)] = value;
            }
        current.swap(next);
      }
      long double integral = 0;
      for (std::size_t point = 0; point < points; ++point)
        integral += static_cast<long double>(original[point]) * current[point];
      norms[orbital] += double(integral * volume / points);
    }
  for (double norm : norms)
    if (!orbital_provenance::finite(norm) || norm < 0)
      throw std::runtime_error("1RDM coefficient norm: invalid squared norm");
  return norms;
}
} // namespace qmcplusplus::obdm_source
#endif
