//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
// Copyright (c) 2026 QMCPACK developers.
//////////////////////////////////////////////////////////////////////////////////////
#include "OneBodyDensityMatrices.h"
#include "InputSection.h"
#include "OhmmsPETE/OhmmsMatrix.h"
#include "hdf/hdf_archive.h"
#include <filesystem>
#include <unordered_map>

namespace qmcplusplus
{
namespace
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

void writeManifestFunctions(hdf_archive& file, const OrbitalProvenance& info)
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

    // Terms for function i occupy [offsets[i], offsets[i+1]) in all four expansion arrays.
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

void writeManifestSources(hdf_archive& file, const OrbitalProvenance& info)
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

    // Several orbitals can refer to the same Gaussian basis. Store its centers and image counts once.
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
void writeBasisManifest(hdf_archive& file, const obdm::BasisConstruction& construction, const Factors& factors)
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

  // The two coefficient arrays share the same sparse rows. The normalized form requires a positive norm for
  // every contributor.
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
} // namespace

void OneBodyDensityMatrices::writeProposalReference(hdf_archive& file) const
{
  if (!proposal_context_)
    return;

  validateProposalSources();
  file.push("proposal_reference", true);
  std::string convention = "fixed configured rank-0 context broadcast to all production MPI ranks, independently "
                           "cloned by each crowd; orbital parameters and all external sources fixed during run";
  file.write(convention, "convention");

  const auto write_particles = [&](const ParticleSet& particles) {
    Matrix<Real> positions(particles.getTotalNum(), OHMMS_DIM);
    for (int p = 0; p < particles.getTotalNum(); ++p)
      for (int d = 0; d < OHMMS_DIM; ++d)
        positions(p, d) = particles.R[p][d];
    std::vector<Real> spins(particles.spins.begin(), particles.spins.end());
    std::vector<int> groups(particles.GroupID.begin(), particles.GroupID.end());
    auto cell    = particles.getLattice().R;
    auto name    = particles.getName();
    int boundary = particles.getLattice().SuperCellEnum;
    std::vector<int> boundary_axes(OHMMS_DIM);
    for (int d = 0; d < OHMMS_DIM; ++d)
      boundary_axes[d] = particles.getLattice().BoxBConds[d];

    file.write(name, "name");
    file.write(positions, "positions");
    file.write(spins, "spins");
    file.write(groups, "group_ids");
    writeSpeciesMetadata(file, particles);
    file.write(cell, "simulation_cell");
    file.write(boundary, "boundary_kind");
    file.write(boundary_axes, "boundary_conditions");
    file.write(TinyVector<Real, OHMMS_DIM>(particles.getTwist()), "twist");
    writeInputBoolean(file, "spinor", particles.isSpinor());

    file.push("species_attributes", true);
    const auto& species_set = particles.getSpeciesSet();
    for (size_t a = 0; a < species_set.attribName.size(); ++a)
      file.write(species_set.d_attrib[a], species_set.attribName[a]);
    file.pop();
  };

  file.push("target", true);
  write_particles(*proposal_context_);
  file.pop();

  file.push("sources", true);
  for (size_t i = 0; i < proposal_sources_.size(); ++i)
  {
    file.push(std::to_string(i), true);
    write_particles(*proposal_sources_[i].source);
    file.write(proposal_sources_[i].table, "distance_table_index");
    file.pop();
  }
  file.pop();
  file.pop();
}

struct OneBodyDensityMatrices::OutputChannel
{
  std::size_t species;
  hdf_path path;
};

std::vector<OneBodyDensityMatrices::OutputChannel> OneBodyDensityMatrices::registerMatrixChannels(hdf_archive& file,
                                                                                                  bool continuing)
{
  const bool species_summed = input_.get_species_summed();
  std::vector<OutputChannel> channels;
  h5desc_.clear();
  for (std::size_t species = 0; species < species_sizes_.size(); ++species)
  {
    if (species_basis_[species] < 0)
      continue;
    const auto channel = species_summed ? hdf_path("sum") : hdf_path("species") / std::to_string(species);
    channels.push_back({species, channel});
    const auto& basis = bases_[species_basis_[species]];

    if (continuing)
    {
      requireOutputField(file, channel.string() + "/block_count", static_cast<int>(basis.blockCount()));
      requireOutputField(file, channel.string() + "/matrix_layout",
                         std::string(basis.kpoint_layout ? "kpoint_blocks" : "dense"));
    }

    for (std::size_t block = 0; block < basis.blockCount(); ++block)
    {
      auto path = hdf_path(my_name_) / channel;
      if (basis.kpoint_layout)
        path /= "block_" + std::to_string(block);
      h5desc_.emplace_back(path);
      std::vector<int> shape(2, basis.blockSize(block));
      if (complex_output_)
        shape.push_back(2);
      h5desc_.back().set_dimensions(shape, matrix_blocks_[species_block_offsets_[species] + block].data_offset);
    }

    // Summed species already share a single output slice. Register its history only once.
    if (species_summed)
      break;
  }
  return channels;
}

void OneBodyDensityMatrices::writeOrbitalManifest(hdf_archive& file) const
{
  file.push("orbital_manifest", true);
  // This version describes the manifest paths, encoding, axes and provenance conventions.
  constexpr int manifest_schema = 2;
  file.write(manifest_schema, "schema_version");
  writeInputBoolean(file, "transformation_applied", true);
  file.write(std::string("lattice_vectors_as_rows"), "cell_convention");

  for (std::size_t index = 0; index < bases_.size(); ++index)
  {
    file.push("basis_" + std::to_string(index), true);
    const auto& basis = bases_[index];
    writeBasisManifest(file, *basis.construction, basis.norms);
    file.write(basis.selected_native_axes, "selected_native_axes");

    // Preserve the requested SPO names and local order even when reconstruction adds auxiliary contributors.
    std::vector<std::string> requested_sposets;
    std::vector<int> requested_local_indices;
    const auto& component_offsets = basis.functions.component_offsets;
    requested_sposets.reserve(component_offsets.back());
    requested_local_indices.reserve(component_offsets.back());
    for (std::size_t component = 0; component < basis.names.size(); ++component)
    {
      const int count = component_offsets[component + 1] - component_offsets[component];
      requested_sposets.insert(requested_sposets.end(), count, basis.names[component]);
      for (int local = 0; local < count; ++local)
        requested_local_indices.push_back(local);
    }

    file.push("matrix_axes", true);
    file.write(requested_sposets, "requested_sposets");
    file.write(requested_local_indices, "requested_local_indices");
    file.pop();
    file.pop();
  }
  file.pop();
}

void OneBodyDensityMatrices::writeMatrixChannels(hdf_archive& file,
                                                 const std::vector<OutputChannel>& channels,
                                                 const std::string& instance_path) const
{
  OrbitalFileOrder file_order;
  for (const auto& [species, channel] : channels)
  {
    const int index   = species_basis_[species];
    const auto& basis = bases_[index];
    file.push(channel, true);
    const std::string manifest_path =
        instance_path + "/output_metadata/orbital_manifest/basis_" + std::to_string(index);
    file.write(manifest_path, "basis_manifest");
    file.write(basis.names, "basis_sposets");
    file.write(basis.norms, "basis_factors");
    if (input_.get_integrator() == Integrator::DENSITY)
      file.write(basis.proposal_norms, "proposal_basis_factors");

    file.write(basis.normalization_grid, "normalization_grid");
    file.write(basis.normalization_error, "normalization_error");
    if (all_space_density_)
    {
      file.write(basis.effective_all_space_squared_norms, "effective_all_space_squared_norms");
      file.write(basis.full_space_normalization_error, "full_space_normalization_error");
    }
    if (!basis.numerical_squared_norms.empty())
      file.write(basis.numerical_squared_norms, "numerical_squared_norms");

    file.write(std::string(basis.kpoint_layout ? "kpoint_blocks" : "dense"), "matrix_layout");
    file.write(static_cast<int>(basis.blockCount()), "block_count");
    file.write(std::string("source_file_order"), "orbital_index_convention");
    if (basis.kpoint_layout)
    {
      Matrix<Real> kpoints(basis.blockCount(), OHMMS_DIM), defining_cell(OHMMS_DIM, OHMMS_DIM);
      for (std::size_t block = 0; block < basis.blockCount(); ++block)
        for (int d = 0; d < OHMMS_DIM; ++d)
          kpoints(block, d) = basis.kpoint_layout->blocks()[block].kpoint[d];
      std::copy(basis.kpoint_layout->definingCell().begin(), basis.kpoint_layout->definingCell().end(),
                defining_cell.data());
      file.write(kpoints, "kpoints");
      file.write(defining_cell, "kpoint_cell");
      file.write(std::string("cell"), "kpoint_units");
      file.write(std::string("Bohr"), "kpoint_cell_units");
      file.write(std::string("exp(+i*2*pi*dot(kpoint,n))"), "translation_phase");
      file.write(std::string("primitive_translation"), "symmetry_assumption");
    }

    // Matrix indices identify the selected axes before blocking. File indices refer to the full source and stay
    // -1 when an axis has no unique source row.
    const auto& logical = basis.construction->logical();
    for (std::size_t block = 0; block < basis.blockCount(); ++block)
    {
      if (basis.kpoint_layout)
        file.push("block_" + std::to_string(block), true);
      std::vector<int> axes(basis.blockSize(block));
      std::vector<std::int64_t> ordinals(axes.size(), -1);
      for (std::size_t axis = 0; axis < axes.size(); ++axis)
      {
        axes[axis]        = basis.orbitalIndex(block, axis);
        const auto& terms = logical.functions[axes[axis]].expansion;
        if (terms.size() == 1)
          ordinals[axis] = file_order(logical.sources.at(terms.front().source));
      }

      file.write(axes, "matrix_axis_indices");
      file.write(ordinals, "orbital_indices");
      if (basis.kpoint_layout)
        file.pop();
    }
    file.pop();
  }
}

void OneBodyDensityMatrices::registerOperatorEstimator(hdf_archive& file)
{
  static auto& timer = createGlobalTimer("OneBodyDensityMatrixHDFRegistration", timer_level_fine);
  ScopedTimer measured(timer);

  // Bump when public paths, fields (required or optional), types, axes, encoding, units or conventions change.
  constexpr int schema_version = 0;
  const std::string convention = "direct";
  const bool species_summed    = input_.get_species_summed();
  using Integrator             = OneBodyDensityMatricesInput::Integrator;
  const auto integrator        = input_.get_integrator();
  const std::string sampling   = integrator == Integrator::DENSITY ? "density"
        : integrator == Integrator::UNIFORM                        ? "uniform"
                                                                   : "uniform_grid";
  const std::string domain     = all_space_density_ ? "all_space" : "finite_cell";

  const bool continuing        = validateOutputIdentity(file, schema_version);
  if (continuing)
  {
    requireOutputField(file, "matrix_convention", convention);
    requireOutputField(file, "integrator", sampling);
    requireOutputField(file, "integration_domain", domain);
    requireOutputField(file, "sample_count", samples_);
    if (integrator == Integrator::DENSITY)
      requireOutputField(file, "density_fraction", density_fraction_);
    if (file.is_group(my_name_ + "/output_metadata/sum") != species_summed)
      throw std::runtime_error("OneBodyDensityMatrices: species summation changed on continuation");
  }

  const auto channels = registerMatrixChannels(file, continuing);

  // Channel metadata points to the shared manifest by its absolute path, including any parent HDF group.
  auto instance_path = std::string("/") + file.group_path_as_string();
  if (instance_path.back() != '/')
    instance_path += '/';
  instance_path += my_name_;

  writeVersionedMetadata(file, input_, schema_version, continuing, "orbital_basis");
  file.push(hdf_path(my_name_) / "output_metadata");
  const std::string measure = is_spinor_ ? "dr^3*ds/(2*pi)" : "dr^3";
  const std::string normalization =
      input_.get_normalization() == OneBodyDensityMatricesInput::Normalization::SOURCE ? "source" : "numerical";
  writeInputBoolean(file, "species_summed", species_summed);
  file.write(sampling, "integrator");
  file.write(domain, "integration_domain");
  file.write(samples_, "sample_count");
  file.write(convention, "matrix_convention");
  file.write(std::string("conj(phi_a(x))*Psi_i(x)/Psi*weight(x)*phi_b(r_i)"), "matrix_element");
  file.write(measure, "integration_measure");
  file.write(normalization, "basis_normalization");
  file.write(std::string("1"), "value_units");

  // All-space sampling can still use a finite cell for a numerical check. Record the two domains separately.
  const auto cell = lattice_.R * input_.get_scale();
  if (!all_space_density_)
  {
    file.write(cell, "measurement_cell");
    file.write(rcorner_, "measurement_corner");
    file.write(std::string("Bohr"), "measurement_length_units");
  }
  if (input_.get_normalization() == OneBodyDensityMatricesInput::Normalization::NUMERICAL ||
      input_.get_check_normalization())
  {
    file.write(cell, "normalization_cell");
    file.write(rcorner_, "normalization_corner");
    file.write(std::string("Bohr"), "normalization_length_units");
  }

  if (integrator == Integrator::DENSITY)
  {
    const std::string proposal = all_space_density_
        ? "q=mean_species(mean_basis(abs(phi)^2))"
        : "q=(1-density_fraction)/V+density_fraction*mean_species(mean_basis(abs(phi)^2))";
    file.write(proposal, "density_proposal");
    file.write(density_fraction_, "density_fraction");
    writeProposalReference(file);
  }

  writeOrbitalManifest(file);
  writeMatrixChannels(file, channels, instance_path);
  file.pop();
}
} // namespace qmcplusplus
