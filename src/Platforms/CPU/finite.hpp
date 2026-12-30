//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
// Copyright (c) 2026 QMCPACK developers.
//////////////////////////////////////////////////////////////////////////////////////
#ifndef QMCPLUSPLUS_CPU_FINITE_HPP
#define QMCPLUSPLUS_CPU_FINITE_HPP
#include <cstddef>
namespace qmcplusplus
{
// Bulk IEEE classification remains valid when callers use fast-math. A zero
// length is valid, including with a null pointer. No floating-point arithmetic
// is performed, and the complete span is inspected for SIMD-friendly reduction.
bool allFinite(const float* values, std::size_t size);
bool allFinite(const double* values, std::size_t size);
} // namespace qmcplusplus
#endif
