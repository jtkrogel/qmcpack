//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
// Copyright (c) 2026 QMCPACK developers.
//////////////////////////////////////////////////////////////////////////////////////
#ifndef QMCPLUSPLUS_ONE_BODY_DENSITY_MATRIX_MANIFEST_H
#define QMCPLUSPLUS_ONE_BODY_DENSITY_MATRIX_MANIFEST_H

#include "OneBodyDensityMatrixBasis.h"
#include "InputSection.h"
#include "OhmmsPETE/OhmmsMatrix.h"
#include "hdf/hdf_archive.h"
#include <filesystem>
#include <unordered_map>

namespace qmcplusplus::obdm
{
/** File-local ordinal of each source, independent of selection and block order.
 * ES-HDF stores orbitals by k-point, spin, then band. A Gaussian coefficient
 * array keeps its native row number. The manifest identifies the file and
 * dataset for both. Record -1 if the ordinal cannot be established.
 */
class OrbitalFileOrder
{
public:
  std::int64_t operator()(const OrbitalProvenance::Source& source)
  {
    if (source.file.empty())
      return -1;
    if (source.format != "eshdf_plane_wave")
      return source.row;

    auto [entry, inserted] = eshdf_.try_emplace(source.file);
    if (inserted)
      entry->second = readESHDF(source.file);
    const auto& offsets = entry->second;
    if (source.kpoint < 0 || source.kpoint >= offsets.size() || source.spin < 0 ||
        source.spin >= offsets[source.kpoint].size() || source.band < 0)
      return -1;
    const auto& range = offsets[source.kpoint][source.spin];
    return source.band < range.second ? range.first + source.band : -1;
  }

private:
  using BandOffsets = std::vector<std::vector<std::pair<std::int64_t, int>>>;

  static BandOffsets readESHDF(const std::string& path)
  {
    hdf_archive file;
    int twists = 0, spins = 0;
    if (!file.open(path, H5F_ACC_RDONLY) || !file.readEntry(twists, "/electrons/number_of_kpoints") ||
        !file.readEntry(spins, "/electrons/number_of_spins") || twists <= 0 || spins <= 0)
      return {};
    BandOffsets offsets(twists);
    std::int64_t start = 0;
    for (int k = 0; k < twists; ++k)
      for (int spin = 0; spin < spins; ++spin)
      {
        const auto group = "/electrons/kpoint_" + std::to_string(k) + "/spin_" + std::to_string(spin);
        int count        = 0;
        if (!file.readEntry(count, group + "/number_of_states") || count < 0)
          return {};
        offsets[k].emplace_back(start, count);
        start += count;
      }
    return offsets;
  }

  std::unordered_map<std::string, BandOffsets> eshdf_;
};

inline void writeManifestFunctions(hdf_archive& file, const OrbitalProvenance& info)
{
  std::vector<std::string> sposets, domains, derivations;
  std::vector<int> local_indices, storage_indices, complex_values, spinors, norm_known, harmonics;
  std::vector<int> sector_known;
  std::vector<int> auxiliaries;
  Matrix<double> sectors(info.functions.size(), 3), sector_cells(info.functions.size(), 9);
  sectors      = 0;
  sector_cells = 0;
  std::vector<std::uint64_t> offsets{0}, source_indices;
  std::vector<orbital_provenance::Position> phase_shifts;
  std::vector<double> squared_norms;
  std::vector<std::complex<double>> coefficients;
  Matrix<double> cells(info.functions.size(), 9);
  cells = 0;
  for (std::size_t i = 0; i < info.functions.size(); ++i)
  {
    const auto& function = info.functions[i];
    sposets.push_back(function.sposet);
    local_indices.push_back(function.local_index);
    storage_indices.push_back(function.storage_index);
    complex_values.push_back(function.complex_valued);
    spinors.push_back(function.spinor);
    auxiliaries.push_back(function.measurement_auxiliary);
    sector_known.push_back(bool(function.sector.reduced_k));
    if (function.sector.reduced_k)
    {
      std::copy(function.sector.reduced_k->begin(), function.sector.reduced_k->end(), sectors[i]);
      std::copy(function.sector.cell.begin(), function.sector.cell.end(), sector_cells[i]);
    }
    const auto& norm = function.normalization;
    norm_known.push_back(bool(norm.squared_norm));
    squared_norms.push_back(norm.squared_norm.value_or(0));
    domains.push_back(norm.domain == orbital_provenance::NormDomain::simulation_cell ? "simulation_cell"
                          : norm.domain == orbital_provenance::NormDomain::all_space ? "all_space"
                                                                                     : "unknown");
    derivations.push_back(norm.derivation.empty() ? "unavailable" : norm.derivation);
    if (norm.domain == orbital_provenance::NormDomain::simulation_cell)
      std::copy(norm.cell.begin(), norm.cell.end(), cells[i]);
    for (const auto& term : function.expansion)
    {
      source_indices.push_back(term.source);
      coefficients.push_back(term.coefficient);
      harmonics.push_back(term.spin_harmonic);
      phase_shifts.push_back(term.phase_shift);
    }
    offsets.push_back(source_indices.size());
  }
  file.write(sposets, "sposets");
  file.write(local_indices, "local_indices");
  file.write(storage_indices, "storage_indices");
  file.write(complex_values, "complex_valued");
  file.write(spinors, "spinor");
  file.write(auxiliaries, "measurement_auxiliary");
  file.write(sector_known, "translation_sector_known");
  file.write(sectors, "translation_sectors");
  file.write(sector_cells, "translation_cells");
  file.write(norm_known, "source_norm_known");
  file.write(squared_norms, "source_squared_norms");
  file.write(domains, "normalization_domains");
  file.write(derivations, "normalization_derivations");
  file.write(cells, "normalization_cells");
  file.push("source_expansion", true);
  file.write(offsets, "row_offsets");
  if (!source_indices.empty())
  {
    Matrix<double> packed(coefficients.size(), 2);
    for (std::size_t i = 0; i < coefficients.size(); ++i)
    {
      packed(i, 0) = coefficients[i].real();
      packed(i, 1) = coefficients[i].imag();
    }
    file.write(source_indices, "source_indices");
    file.write(packed, "coefficients");
    file.write(harmonics, "spin_harmonics");
    if (std::any_of(phase_shifts.begin(), phase_shifts.end(),
                    [](const auto& phase) { return phase != orbital_provenance::Position{}; }))
    {
      Matrix<double> phases(phase_shifts.size(), 3);
      for (std::size_t i = 0; i < phase_shifts.size(); ++i)
        for (int axis = 0; axis < 3; ++axis)
          phases(i, axis) = phase_shifts[i][axis];
      file.write(phases, "cartesian_phase_shifts");
    }
  }
  file.pop();
}

inline void writeManifestSources(hdf_archive& file, const OrbitalProvenance& info)
{
  const std::uint64_t count = info.sources.size();
  file.write(count, "source_count");
  using orbital_provenance::GaussianBasis;
  std::unordered_map<const GaussianBasis*, int> gaussian_basis_indices;
  std::vector<const GaussianBasis*> gaussian_bases;
  file.push("sources", true);
  for (std::size_t i = 0; i < info.sources.size(); ++i)
  {
    const auto& source = info.sources[i];
    file.push("source_" + std::to_string(i), true);
    file.write(source.format, "format");
    if (!source.file.empty())
    {
      file.write(source.file, "file");
      const auto resolved = std::filesystem::absolute(source.file).lexically_normal().string();
      file.write(resolved, "resolved_file");
    }
    if (!source.dataset.empty())
      file.write(source.dataset, "dataset");
    if (!source.imaginary_dataset.empty())
    {
      file.write(source.imaginary_dataset, "imaginary_dataset");
      writeInputBoolean(file, "real_projection", source.real_projection);
    }
    if (source.gaussian_basis)
    {
      const auto* basis            = source.gaussian_basis.get();
      const auto [entry, inserted] = gaussian_basis_indices.emplace(basis, gaussian_bases.size());
      if (inserted)
        gaussian_bases.push_back(basis);
      file.write(entry->second, "gaussian_basis_index");
    }
    file.write(source.row, "row");
    file.write(source.spin, "spin");
    file.write(source.kpoint, "kpoint_index");
    file.write(source.band, "band_index");
    writeInputBoolean(file, "conjugated", source.conjugated);
    if (!source.phase_convention.empty())
      file.write(source.phase_convention, "phase_convention");
    if (!source.representation.empty())
      file.write(source.representation, "representation");
    if (!source.storage_type.empty())
      file.write(source.storage_type, "storage_type");
    if (source.defining_cell)
    {
      Matrix<double> cell(3, 3);
      std::copy(source.defining_cell->begin(), source.defining_cell->end(), cell.data());
      file.write(cell, "defining_cell");
    }
    if (source.reduced_k)
      file.write(std::vector<double>(source.reduced_k->begin(), source.reduced_k->end()), "reduced_k");
    if (source.cartesian_k)
      file.write(std::vector<double>(source.cartesian_k->begin(), source.cartesian_k->end()), "cartesian_k");
    if (source.fourier_mesh)
      file.write(std::vector<int>(source.fourier_mesh->begin(), source.fourier_mesh->end()), "fourier_mesh");
    if (source.norm_per_volume)
      file.write(*source.norm_per_volume, "norm_per_volume");
    if (source.square_per_volume)
      file.write(std::vector<double>{source.square_per_volume->real(), source.square_per_volume->imag()},
                 "square_per_volume");
    file.pop();
  }
  file.pop();
  if (!gaussian_bases.empty())
  {
    file.push("gaussian_bases", true);
    for (std::size_t i = 0; i < gaussian_bases.size(); ++i)
    {
      const auto& basis = *gaussian_bases[i];
      file.push("basis_" + std::to_string(i), true);
      file.write(basis.name, "name");
      if (!basis.file.empty())
      {
        const auto resolved = std::filesystem::absolute(basis.file).lexically_normal().string();
        file.write(resolved, "file");
      }
      if (!basis.definition.empty())
        file.write(basis.definition, "definition");
      if (!basis.center_set.empty())
        file.write(basis.center_set, "center_set");
      file.write(basis.center_species, "center_species");
      Matrix<double> positions(basis.centers.size(), 3);
      for (std::size_t center = 0; center < basis.centers.size(); ++center)
        for (int axis = 0; axis < 3; ++axis)
          positions(center, axis) = basis.centers[center][axis];
      file.write(positions, "centers_bohr");
      file.write(std::vector<int>(basis.periodic_images.begin(), basis.periodic_images.end()), "periodic_images");
      file.pop();
    }
    file.pop();
  }
}

template<class Factors>
void writeBasisManifest(hdf_archive& file, const BasisConstruction& construction, const Factors& factors)
{
  writeManifestSources(file, construction.contributors());
  file.push("contributors", true);
  writeManifestFunctions(file, construction.contributors());
  file.pop();
  file.push("matrix_axes", true);
  writeManifestFunctions(file, construction.logical());
  file.write(construction.roles(), "roles");
  file.write(factors, "effective_factors");
  file.pop();
  std::vector<std::uint64_t> offsets{0}, indices;
  std::vector<std::complex<double>> raw, normalized;
  bool normalization_known = true;
  for (const auto& function : construction.contributors().functions)
    normalization_known =
        normalization_known && function.normalization.squared_norm && *function.normalization.squared_norm > 0;
  for (std::size_t i = 0; i < construction.logical().functions.size(); ++i)
  {
    for (const auto& term : construction.row(i))
    {
      indices.push_back(term.contributor);
      raw.push_back(term.coefficient);
    }
    if (normalization_known)
      for (const auto& term : construction.normalizedRow(i, factors[i]))
        normalized.push_back(term.coefficient);
    offsets.push_back(indices.size());
  }
  file.push("transformation", true);
  file.write(offsets, "row_offsets");
  file.write(indices, "contributor_indices");
  writeInputBoolean(file, "normalized_contributors_available", normalization_known);
  const auto write_coefficients = [&](const auto& coefficients, const std::string& name) {
    Matrix<double> packed(coefficients.size(), 2);
    for (std::size_t i = 0; i < coefficients.size(); ++i)
    {
      packed(i, 0) = coefficients[i].real();
      packed(i, 1) = coefficients[i].imag();
    }
    file.write(packed, name);
  };
  write_coefficients(raw, "raw_coefficients");
  if (normalization_known)
    write_coefficients(normalized, "normalized_coefficients");
  const std::string convention =
      "row i constructs measured axis i from listed contributors; coefficients store real,imag; "
      "raw_coefficients act on native values before effective_factors; normalized_coefficients "
      "act on individually source-normalized contributors and include effective_factors";
  file.write(convention, "convention");
  file.pop();
}
} // namespace qmcplusplus::obdm
#endif
