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
#include <cassert>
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
    file.write(TinyVector<Real, QMCTraits::DIM>(particles.getTwist()), "twist");
    file.write(std::string("simulation_cell"), "twist_frame");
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

    // Store both the species-local row order and the corresponding particle-set indices.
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

void OperatorEstBase::collect(const RefVector<OperatorEstBase>& type_erased_operator_estimators)
{
  for (OperatorEstBase& crowd_oeb : type_erased_operator_estimators)
  {
    assert(crowd_oeb.get_data().size() == data_.size());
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
