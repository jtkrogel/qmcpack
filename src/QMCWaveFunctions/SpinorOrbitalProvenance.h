//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
// Copyright (c) 2026 QMCPACK developers.
//////////////////////////////////////////////////////////////////////////////////////
#ifndef QMCPLUSPLUS_SPINOR_ORBITAL_PROVENANCE_H
#define QMCPLUSPLUS_SPINOR_ORBITAL_PROVENANCE_H

#include "OrbitalProvenance.h"

namespace qmcplusplus
{
inline OrbitalProvenance makeSpinorOrbitalProvenance(const std::string& name,
                                                     const OrbitalProvenanceComponent& up,
                                                     const OrbitalProvenanceComponent& down)
{
  using namespace orbital_provenance;
  if (up.size > static_cast<std::size_t>(std::numeric_limits<int>::max()))
    throw std::overflow_error("Spinor provenance: component count exceeds native indices");
  if (up.size != down.size)
    throw std::invalid_argument("Spinor provenance: component orbital counts differ");

  // Concatenation also provides explicitly unknown records for unsupported components.
  const auto components = concatenateOrbitalProvenance({up, down});
  OrbitalProvenance result;
  result.sources = components.sources;
  result.functions.reserve(up.size);

  auto zero = [](const Function& function) {
    return function.normalization.squared_norm && *function.normalization.squared_norm == 0;
  };

  for (std::size_t i = 0; i < up.size; ++i)
  {
    const auto& u = components.functions[i];
    const auto& d = components.functions[up.size + i];
    if (u.spinor || d.spinor)
      throw std::invalid_argument("Spinor provenance: nested spinor components are unsupported");

    Function function;
    function.sposet         = name;
    function.local_index    = static_cast<int>(i);
    function.complex_valued = true;
    function.spinor         = true;

    for (auto term : u.expansion)
    {
      term.spin_harmonic = 1;
      function.expansion.push_back(term);
    }
    for (auto term : d.expansion)
    {
      term.spin_harmonic = -1;
      function.expansion.push_back(term);
    }

    // Integration over the spin angle cancels the cross terms between the two harmonics.
    const auto& nu = u.normalization;
    const auto& nd = d.normalization;
    if (nu.squared_norm && nd.squared_norm)
    {
      // A zero component has zero integral in either domain and imposes no cell.
      const auto& defining = zero(u) ? nd : nu;
      if (zero(u) || zero(d) ||
          (nu.domain == nd.domain && (nu.domain != NormDomain::simulation_cell || nu.cell == nd.cell)))
        function.normalization = {*nu.squared_norm + *nd.squared_norm, defining.domain, defining.cell,
                                  "whole spinor: N_up + N_down under d^3r ds/(2*pi); up: " + nu.derivation +
                                      "; down: " + nd.derivation};
    }

    // Two reduced k-points describe the same translations if they differ by a reciprocal vector.
    auto same_sector = [](const TranslationSector& a, const TranslationSector& b) {
      if (!a.reduced_k || !b.reduced_k || a.cell != b.cell)
        return false;
      for (int direction = 0; direction < 3; ++direction)
      {
        const double delta = (*a.reduced_k)[direction] - (*b.reduced_k)[direction];
        if (std::abs(delta - std::round(delta)) > 1e-10)
          return false;
      }
      return true;
    };

    if (zero(u))
      function.sector = d.sector;
    else if (zero(d) || same_sector(u.sector, d.sector))
      function.sector = u.sector;

    result.functions.push_back(std::move(function));
  }

  result.validate(up.size);
  return result;
}
} // namespace qmcplusplus
#endif
