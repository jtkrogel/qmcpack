//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
// Copyright (c) 2026 QMCPACK developers.
//////////////////////////////////////////////////////////////////////////////////////
#include "OrbitalProvenance.h"
#include <set>

namespace qmcplusplus
{
OrbitalProvenance concatenateOrbitalProvenance(const std::vector<OrbitalProvenanceComponent>& components)
{
  OrbitalProvenance result;
  for (const auto& component : components)
  {
    // Keep the native SPO indices aligned even when a component lacks source records.
    if (!component.provenance)
    {
      if (component.size > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::overflow_error("Orbital provenance: component index overflow");
      for (std::size_t i = 0; i < component.size; ++i)
      {
        orbital_provenance::Function function;
        function.sposet      = component.name;
        function.local_index = static_cast<int>(i);
        result.functions.push_back(std::move(function));
      }
      continue;
    }

    const auto& info = *component.provenance;
    info.validate(component.size);

    // Expansion indices refer to the concatenated source array.
    const std::size_t offset = result.sources.size();
    result.sources.insert(result.sources.end(), info.sources.begin(), info.sources.end());
    for (auto function : info.functions)
    {
      for (auto& term : function.expansion)
        term.source += offset;
      result.functions.push_back(std::move(function));
    }
  }
  return result;
}

OrbitalProvenance makePlaneWaveProvenance(const std::string& name,
                                          const std::vector<orbital_provenance::Position>& wavevectors,
                                          const orbital_provenance::Cell& cell,
                                          const orbital_provenance::Position& twist,
                                          bool complex,
                                          bool fully_periodic,
                                          double wavevector_roundoff)
{
  using namespace orbital_provenance;
  if (wavevectors.empty() || !finite(twist))
    throw std::invalid_argument("Orbital provenance: invalid plane-wave set");

  const double cell_volume = fully_periodic ? volume(cell) : 0;
  const double two_pi      = 2 * std::acos(-1.0);
  std::set<Position> distinct;
  for (std::size_t i = 0; i < wavevectors.size(); ++i)
  {
    const auto& k = wavevectors[i];
    if (!finite(k))
      throw std::invalid_argument("Orbital provenance: nonfinite plane-wave vector");
    if (!distinct.insert(k).second)
      throw std::invalid_argument("Orbital provenance: duplicate plane wave");

    // Each real sine/cosine pair already accounts for both k and -k.
    if (!complex && i > 0)
    {
      Position minus = k;
      for (auto& value : minus)
        value = -value;
      if (!distinct.insert(minus).second)
        throw std::invalid_argument("Orbital provenance: duplicate real plane-wave pair");
    }

    // In lattice units, subtracting the twist must leave an integer reciprocal vector.
    if (fully_periodic)
      for (int d = 0; d < 3; ++d)
      {
        const double x = cell[3 * d] * k[0] / two_pi;
        const double y = cell[3 * d + 1] * k[1] / two_pi;
        const double z = cell[3 * d + 2] * k[2] / two_pi;
        const double g = x + y + z - twist[d];
        const double roundoff =
            wavevector_roundoff * std::max(1.0, std::abs(x) + std::abs(y) + std::abs(z) + std::abs(twist[d]));
        if (!finite(g) || std::abs(g - std::round(g)) > std::max(roundoff, 1e-10 * std::max(1.0, std::abs(g))))
          throw std::invalid_argument("Orbital provenance: plane wave does not match the defining cell/twist");
      }
  }

  if (!complex)
    for (int d = 0; d < 3; ++d)
      if (twist[d] != 0 || wavevectors.front()[d] != 0)
        throw std::invalid_argument("Orbital provenance: real HEG requires a Gamma constant and untwisted pairs");

  OrbitalProvenance result;
  auto addSource = [&](const Position& k) {
    SourceOrbital source;
    source.format           = "analytic_plane_wave";
    source.cartesian_k      = k;
    source.phase_convention = "exp(+i k.r)";
    result.sources.push_back(std::move(source));
    return result.sources.size() - 1;
  };

  auto addFunction = [&](double norm, bool is_complex, std::vector<SourceTerm> expansion) {
    Function function;
    function.sposet         = name;
    function.local_index    = static_cast<int>(result.functions.size());
    function.complex_valued = is_complex;
    function.expansion      = std::move(expansion);
    if (fully_periodic)
    {
      function.normalization = {norm, NormDomain::simulation_cell, cell,
                                "analytic cell integral of native HEG function"};
      function.sector        = {twist, cell};
    }
    result.functions.push_back(std::move(function));
  };

  // The constant and complex exponentials have squared norm V. Each sine and cosine has V/2.
  for (std::size_t i = 0; i < wavevectors.size(); ++i)
  {
    const auto positive = addSource(wavevectors[i]);
    if (complex || i == 0)
      addFunction(cell_volume, complex, {{positive, {1, 0}}});
    else
    {
      Position minus = wavevectors[i];
      for (auto& value : minus)
        value = -value;
      const auto negative = addSource(minus);
      addFunction(cell_volume / 2, false, {{positive, {.5, 0}}, {negative, {.5, 0}}});
      addFunction(cell_volume / 2, false, {{positive, {0, -.5}}, {negative, {0, .5}}});
    }
  }

  result.validate(result.functions.size());
  return result;
}
} // namespace qmcplusplus
