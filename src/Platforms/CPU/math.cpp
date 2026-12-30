//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
//
// Copyright (c) 2023 QMCPACK developers.
//
// File developed by: Ye Luo, yeluo@anl.gov, Argonne National Laboratory
//
// File created by: Ye Luo, yeluo@anl.gov, Argonne National Laboratory
//////////////////////////////////////////////////////////////////////////////////////


// To make the customized qmcplusplus::numeric_limits/isnan/isfinite/isinf always effective,
// this file must be compiled without -ffast-math.
#include "math.hpp"
#include "finite.hpp"
#include <cstdint>
#include <cstring>
#include <cmath>
#include <limits>

namespace qmcplusplus
{
float numeric_limits<float>::infinity() { return std::numeric_limits<float>::infinity(); }
float numeric_limits<float>::quiet_NaN() { return std::numeric_limits<float>::quiet_NaN(); }

double numeric_limits<double>::infinity() { return std::numeric_limits<double>::infinity(); }
double numeric_limits<double>::quiet_NaN() { return std::numeric_limits<double>::quiet_NaN(); }

bool isnan(float a) { return std::isnan(a); }
bool isnan(double a) { return std::isnan(a); }

bool isfinite(float a) { return std::isfinite(a); }
bool isfinite(double a) { return std::isfinite(a); }

namespace
{
template<class Float, class UInt>
bool allFiniteBits(const Float* values, std::size_t size, UInt exponent_mask)
{
  static_assert(std::numeric_limits<Float>::is_iec559 && sizeof(Float) == sizeof(UInt));
  UInt invalid = 0;
#pragma omp simd reduction(| : invalid)
  for (std::size_t i = 0; i < size; ++i)
  {
    UInt bits;
    std::memcpy(&bits, values + i, sizeof(bits));
    invalid |= (bits & exponent_mask) == exponent_mask;
  }
  return invalid == 0;
}
} // namespace
bool allFinite(const float* values, std::size_t size) { return allFiniteBits(values, size, std::uint32_t(0x7f800000)); }
bool allFinite(const double* values, std::size_t size)
{
  return allFiniteBits(values, size, std::uint64_t(0x7ff0000000000000));
}

bool isinf(float a) { return std::isinf(a); }
bool isinf(double a) { return std::isinf(a); }
} // namespace qmcplusplus
