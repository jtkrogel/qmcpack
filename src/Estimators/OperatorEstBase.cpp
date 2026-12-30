//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
//
// Copyright (c) 2025 QMCPACK developers.
//
// File developed by: Peter Doak, doakpw@ornl.gov, Oak Ridge National Laboratory
//
// File refactored from: OperatorBase.cpp
//////////////////////////////////////////////////////////////////////////////////////

/**@file
 */
#include "Message/Communicate.h"
#include "OperatorEstBase.h"
#include "CPU/math.hpp"
#include "QMCHamiltonians/QMCHamiltonian.h"

namespace qmcplusplus
{
using Real = OperatorEstBase::Real;

OperatorEstBase::OperatorEstBase(DataLocality data_locality, const std::string& name, const std::string& type)
    : data_locality_(data_locality), my_name_(name), my_type_(type), walkers_weight_(0)
{}

OperatorEstBase::OperatorEstBase(const OperatorEstBase& oth)
    : data_locality_(oth.data_locality_),
      my_name_(oth.my_name_),
      my_type_(oth.my_type_),
      output_particles_(oth.output_particles_),
      output_tile_matrix_(oth.output_tile_matrix_),
      output_primitive_cell_(oth.output_primitive_cell_),
      output_wavefunction_(oth.output_wavefunction_),
      output_hamiltonian_(oth.output_hamiltonian_),
      particle_context_known_(oth.particle_context_known_),
      particle_is_spinor_(oth.particle_is_spinor_),
      walkers_weight_(0)
{}

std::optional<int> OperatorEstBase::validateOutputIdentity(hdf_archive& file,
                                                           int schema_version,
                                                           std::optional<int> append_compatible_version) const
{
  if (!file.is_group(my_name_))
    return std::nullopt;
  const std::string metadata = my_name_ + "/output_metadata";
  int existing_version       = -1;
  std::string existing_name, existing_type;
  if (!file.is_group(metadata) || !file.readEntry(existing_version, metadata + "/schema_version") ||
      (existing_version != schema_version && existing_version != append_compatible_version.value_or(schema_version)) ||
      !file.readEntry(existing_type, metadata + "/type") || existing_type != my_type_ ||
      !file.readEntry(existing_name, metadata + "/name") || existing_name != my_name_)
    throw std::runtime_error(my_type_ + " " + my_name_ +
                             ": incompatible output schema on continuation; use a new output series");
  return existing_version;
}

void OperatorEstBase::validateHistoryLayout(hdf_archive& file) const
{
  if (!output_wavefunction_.empty())
    requireOutputField(file, "wavefunction", output_wavefunction_);
  if (!output_hamiltonian_.empty())
    requireOutputField(file, "hamiltonian", output_hamiltonian_);
  if (output_particles_)
  {
    const auto& lattice = output_particles_->getLattice();
    std::vector<std::string> boundaries;
    for (int axis = 0; axis < QMCTraits::DIM; ++axis)
      boundaries.emplace_back(lattice.BoxBConds[axis] ? "periodic" : "open");
    requireOutputField(file, "simulation_boundary_conditions", boundaries);
    if (lattice.getExplicitlyDefined() || lattice.SuperCellEnum != SUPERCELL_OPEN)
      requireOutputField(file, "simulation_cell", lattice.R);
    if (lattice.SuperCellEnum != SUPERCELL_OPEN)
      requireOutputField(file, "twist", output_particles_->getTwist());
  }
  if (h5desc_.empty())
    return;
  const hsize_t blocks = h5desc_.front().validateLayout(file);
  for (std::size_t i = 1; i < h5desc_.size(); ++i)
    if (h5desc_[i].validateLayout(file) != blocks)
      throw std::runtime_error(my_type_ + " " + my_name_ + ": out-of-sync block histories");
}

void OperatorEstBase::writeOutputMetadata(hdf_archive& file,
                                          int schema_version,
                                          const std::string& representation) const
{
  file.push("output_metadata", true);
  file.write(my_type_, "type");
  file.write(my_name_, "name");
  file.write(schema_version, "schema_version");
  file.write(representation, "representation");
  if (!output_wavefunction_.empty())
    file.write(output_wavefunction_, "wavefunction");
  if (!output_hamiltonian_.empty())
    file.write(output_hamiltonian_, "hamiltonian");
  writeParticleContext(file);
  if (output_particles_)
  {
    writeMeasurementCell(file, *output_particles_);
    writeSpeciesMetadata(file, *output_particles_);
  }
  if (output_tile_matrix_)
  {
    file.write(*output_tile_matrix_, "tile_matrix");
    file.write(output_primitive_cell_, "primitive_cell");
    file.write(std::string("Bohr"), "primitive_cell_units");
    file.write(std::string("simulation_cell=tile_matrix*primitive_cell"), "tile_matrix_convention");
  }
  file.pop();
}

void OperatorEstBase::validateFixedSpecies(hdf_archive& file, const ParticleSet* fixed) const
{
  if (file.is_group(my_name_ + "/output_metadata/fixed_species") != (fixed != nullptr))
    throw std::runtime_error(my_type_ + " " + my_name_ + ": fixed particle set changed on continuation");
  if (fixed)
    validateSpeciesMetadata(file, *fixed, true);
}

void OperatorEstBase::writeMeasurementCell(hdf_archive& file, const ParticleSet& particles)
{
  const auto& lattice           = particles.getLattice();
  const std::string particleset = particles.getName();
  file.write(particleset, "particleset");
  std::vector<std::string> boundaries;
  for (int axis = 0; axis < QMCTraits::DIM; ++axis)
    boundaries.emplace_back(lattice.BoxBConds[axis] ? "periodic" : "open");
  file.write(boundaries, "simulation_boundary_conditions");
  if (lattice.getExplicitlyDefined() || lattice.SuperCellEnum != SUPERCELL_OPEN)
  {
    file.write(lattice.R, "simulation_cell");
    file.write(std::string("Bohr"), "simulation_cell_units");
  }
  if (lattice.SuperCellEnum != SUPERCELL_OPEN)
  {
    // Existing HDF5 datasets keep their stored type when appending a version-0 history.
    file.write(TinyVector<Real, QMCTraits::DIM>(particles.getTwist()), "twist");
    file.write(std::string("simulation_cell"), "twist_frame");
  }
}

void OperatorEstBase::validateSpeciesMetadata(hdf_archive& file, const ParticleSet& particles, bool fixed) const
{
  const std::string species_path = fixed ? "fixed_species/" : "species/";
  requireOutputField(file, fixed ? "fixed_particleset" : "particleset", std::string(particles.getName()));
  if (file.is_group(my_name_ + "/output_metadata/" + species_path + std::to_string(particles.groups())))
    throw std::runtime_error(my_type_ + " " + my_name_ + ": species count changed on continuation");
  for (int group = 0; group < particles.groups(); ++group)
  {
    const auto path = species_path + std::to_string(group) + "/";
    requireOutputField(file, path + "name", particles.getSpeciesSet().speciesName.at(group));
    requireOutputField(file, path + "population", particles.groupsize(group));
    if (fixed && particles.groupsize(group) > 0)
    {
      Matrix<Real> previous;
      const auto dataset = my_name_ + "/output_metadata/" + path + "positions";
      if (!file.readEntry(previous, dataset) || previous.rows() != particles.groupsize(group) ||
          previous.cols() != QMCTraits::DIM)
        throw std::runtime_error(my_type_ + " " + my_name_ + ": fixed position shape changed");
      for (int p = particles.first(group); p < particles.last(group); ++p)
        for (int axis = 0; axis < QMCTraits::DIM; ++axis)
          if (previous(p - particles.first(group), axis) != particles.R[p][axis])
            throw std::runtime_error(my_type_ + " " + my_name_ + ": fixed positions changed on continuation");
    }
  }
}

void OperatorEstBase::writeSpeciesMetadata(hdf_archive& file, const ParticleSet& particles, bool fixed)
{
  if (fixed)
    file.write(std::string(particles.getName()), "fixed_particleset");
  const auto& species = particles.getSpeciesSet();
  file.push(fixed ? "fixed_species" : "species", true);
  for (int group = 0; group < particles.groups(); ++group)
  {
    file.push(std::to_string(group), true);
    writeSpeciesProperties(file, species, group, particles.groupsize(group));
    if (fixed)
    {
      Matrix<Real> positions(particles.groupsize(group), QMCTraits::DIM);
      std::vector<int> particle_indices;
      for (int particle = particles.first(group); particle < particles.last(group); ++particle)
      {
        particle_indices.push_back(particle);
        for (int axis = 0; axis < QMCTraits::DIM; ++axis)
          positions(particle - particles.first(group), axis) = particles.R[particle][axis];
      }
      if (!particle_indices.empty())
      {
        file.write(particle_indices, "particle_indices");
        file.write(positions, "positions");
        file.write(std::string("Bohr"), "position_units");
      }
    }
    file.pop();
  }
  file.pop();
}

void OperatorEstBase::writeSpeciesProperties(hdf_archive& file, const SpeciesSet& species, int group, int population)
{
  file.write(species.speciesName.at(group), "name");
  file.write(population, "population");
  const int charge = species.findAttribute("charge");
  const int mass   = species.findAttribute("mass");
  if (charge >= 0)
  {
    file.write(species(charge, group), "charge");
    file.write(std::string("e"), "charge_units");
  }
  if (mass >= 0)
  {
    file.write(species(mass, group), "mass");
    file.write(std::string("electron_mass"), "mass_units");
  }
}

void OperatorEstBase::validateWeights(const RefVector<MCPWalker>& walkers) const
{
  for (const auto& walker : walkers)
    if (!qmcplusplus::isfinite(walker.get().Weight) || walker.get().Weight < 0)
      throw std::runtime_error(my_type_ + ": walker weight must be finite and nonnegative");
}

void OperatorEstBase::collect(const RefVector<OperatorEstBase>& type_erased_operator_estimators)
{
  for (const OperatorEstBase& crowd : type_erased_operator_estimators)
    if (crowd.get_data().size() != data_.size())
      throw std::runtime_error("OperatorEstBase: crowd payload shape differs from rank payload");
  for (OperatorEstBase& crowd_oeb : type_erased_operator_estimators)
  {
    std::transform(data_.begin(), data_.end(), crowd_oeb.get_data().begin(), data_.begin(), std::plus<>{});
    walkers_weight_ += crowd_oeb.walkers_weight_;
  }
}

void OperatorEstBase::zero(RefVector<OperatorEstBase>& type_erased_operator_estimators)
{
  for (OperatorEstBase& crowd_oeb : type_erased_operator_estimators)
    crowd_oeb.zero();
}

void OperatorEstBase::normalize(Real invTotWgt)
{
  for (Real& elem : data_)
    elem *= invTotWgt;
}

void OperatorEstBase::write(hdf_archive& file)
{
  if (h5desc_.empty())
    return;
  for (auto& descriptor : h5desc_)
    descriptor.write(data_.data(), file);
}

void OperatorEstBase::resumeOutput(hdf_archive& file)
{
  for (auto& descriptor : h5desc_)
    descriptor.resume(file);
}

void OperatorEstBase::packData(PooledData<Real>& buffer) const { buffer.add(data_.begin(), data_.end()); }

void OperatorEstBase::unpackData(PooledData<Real>& buffer) { buffer.get(data_.begin(), data_.end()); }

void OperatorEstBase::zero(RefVector<OperatorEstBase>& type_erased_operator_estimators) const
{
  for (OperatorEstBase& crowd_oeb : type_erased_operator_estimators)
    crowd_oeb.zero();
}

void OperatorEstBase::zero()
{
  if (data_locality_ == DataLocality::rank || data_locality_ == DataLocality::crowd)
    std::fill(data_.begin(), data_.end(), 0.0);
  else
    data_.clear();
  walkers_weight_ = 0;
}

} // namespace qmcplusplus
