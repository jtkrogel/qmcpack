//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
//
// Copyright (c) 2025 QMCPACK developers.
//
// File developed by: Peter W. Doak, doakpw@ornl.gov, Oak Ridge National Laboratory
//
// Some code refactored from: QMCHamiltonian/{SkEstimator.cpp, SkAllEstimator.cpp}
//////////////////////////////////////////////////////////////////////////////////////

#include "StructureFactorEstimator.h"
#include "Particle/LongRange/StructFact.h"
#include <limits>
#include <optional>

namespace qmcplusplus
{
StructureFactorEstimator::StructureFactorEstimator(const StructureFactorInput& input,
                                                   const PSPool& pool,
                                                   DataLocality locality)
    : StructureFactorEstimator(input,
                               getParticleSet(pool,
                                              input.get_write_ion_ion() ? input.get_source() : input.get_target()),
                               getParticleSet(pool, input.get_target()),
                               locality)
{}

StructureFactorEstimator::StructureFactorEstimator(const StructureFactorInput& input,
                                                   const ParticleSet& ions,
                                                   const ParticleSet& electrons,
                                                   DataLocality locality)
    : OperatorEstBase(locality, input.get_name(), std::string(StructureFactorInput::type_tag)),
      input_(input),
      elns_(electrons),
      ions_(input.get_write_ion_ion() ? &ions : nullptr),
      elec_num_species_(electrons.groups()),
      phase_lattice_(input.has_kmax() || input.has_kpoints() ? electrons.getLattice() : electrons.getLRBox())
{
  setOutputParticles(electrons);
  if (electrons.groups() == 0 || electrons.getTotalNum() == 0)
    throw UniformCommunicateError("StructureFactor: requires a nonempty target particle set");
  if (electrons.getSpeciesSet().size() != electrons.groups())
    throw UniformCommunicateError("StructureFactor: species metadata must match the measured ParticleSet");
  if (electrons.getLattice().SuperCellEnum == SUPERCELL_OPEN)
    throw UniformCommunicateError("StructureFactor: reciprocal grids require at least one periodic direction");
  EstimatorKSpaceGrid grid;
  if (input.has_kmax() || input.has_kpoints())
  {
    std::array<bool, 3> directions{};
    for (int d = 0; d < 3; ++d)
      directions[d] = phase_lattice_.BoxBConds[d];
    if (input.has_kmax())
      grid = EstimatorKSpaceGrid::spherical(phase_lattice_, input.get_kmax(), {}, input.get_include_k0(), directions);
    else
    {
      for (const auto& point : input.get_kpoints())
        for (int d = 0; d < 3; ++d)
          if (!directions[d] && point[d] != 0)
            throw UniformCommunicateError("StructureFactor: reciprocal index in an open direction must be zero");
      grid = EstimatorKSpaceGrid::explicitPoints(phase_lattice_, input.get_kpoints());
    }
  }
  else
  {
    const auto& cached = electrons.getSimulationCell().getKLists();
    for (const auto& point : cached.getKpts())
      for (int axis = 0; axis < 3; ++axis)
        if (!electrons.getLattice().BoxBConds[axis] && point[axis] != 0)
          throw UniformCommunicateError(
              "StructureFactor: the inherited reciprocal grid includes an open direction; specify kmax or kpoints");
    grid.integers = cached.getKpts();
    for (const auto& point : cached.getKptsCart())
      grid.cartesian.emplace_back(point);
  }
  if (grid.cartesian.empty())
    throw UniformCommunicateError("StructureFactor: grid must be nonempty");
  grid_      = std::make_shared<const EstimatorKSpaceGrid>(std::move(grid));
  use_cache_ = cacheMatches(electrons);
  for (const auto& point : grid_->integers)
    for (int d = 0; d < 3; ++d)
    {
      const auto magnitude = std::abs(static_cast<std::int64_t>(point[d]));
      max_m_[d]            = static_cast<int>(
          std::min<std::int64_t>(std::numeric_limits<int>::max(), std::max<std::int64_t>(max_m_[d], magnitude)));
    }
  for (int species = 0; species < elec_num_species_; ++species)
  {
    populations_.push_back(electrons.groupsize(species));
    for (int other = species; other < elec_num_species_; ++other)
      pair_indices_.push_back({species, other});
  }
  allocate();
}

StructureFactorEstimator::StructureFactorEstimator(const StructureFactorEstimator& other, DataLocality locality)
    : OperatorEstBase(other),
      input_(other.input_),
      elns_(other.elns_),
      ions_(other.ions_),
      elec_num_species_(other.elec_num_species_),
      phase_lattice_(other.phase_lattice_),
      grid_(other.grid_),
      use_cache_(other.use_cache_),
      max_m_(other.max_m_),
      pair_indices_(other.pair_indices_),
      populations_(other.populations_)
{
  data_locality_ = locality;
  allocate();
}

void StructureFactorEstimator::allocate()
{
  const std::size_t nk       = getNumKPoints();
  const std::size_t channels = elec_num_species_;
  // The real diagonal and complex upper triangle account for channels^2 components.
  const std::size_t components = channels * channels + (input_.get_write_rho() ? 2 * channels : 0);
  if (nk > static_cast<std::size_t>(std::numeric_limits<int>::max()) / components)
    throw UniformCommunicateError("StructureFactor: output exceeds supported reduction size");
  data_.resize(components * nk);
  rho_scratch_.resize(channels, nk);
  configurePhaseTables();
}

void StructureFactorEstimator::configurePhaseTables()
{
  const auto nk = getNumKPoints();
  // Bound recurrence storage and avoid constructing long mostly unused tables for sparse lists.
  const auto max_index         = *std::max_element(max_m_.begin(), max_m_.end());
  const std::size_t table_rows = 2 * static_cast<std::size_t>(max_index) + 1;
  if (!use_cache_ && max_index <= 256 && table_rows <= 4 * nk)
  {
    phases_ = std::make_unique<PhaseFactors1D<3, 64, Real>>(max_m_);
    position_tile_.resize(64);
  }
}

bool StructureFactorEstimator::cacheMatches(const ParticleSet& particles) const
{
  if (!particles.hasSK())
    return false;
  const auto& cached = particles.getSimulationCell().getKLists();
  if (cached.getKpts().size() != grid_->integers.size())
    return false;
  for (std::size_t k = 0; k < getNumKPoints(); ++k)
    for (int d = 0; d < 3; ++d)
      if (cached.getKpts()[k][d] != grid_->integers[k][d] ||
          std::abs(static_cast<Real>(cached.getKptsCart()[k][d]) - grid_->cartesian[k][d]) > 8 *
                  std::numeric_limits<QMCTraits::RealType>::epsilon() *
                  std::max(Real(1), std::abs(grid_->cartesian[k][d])))
        return false;
  return true;
}

void StructureFactorEstimator::computeRho(const ParticleSet& particles, Matrix<Complex>& rho, bool allow_cache)
{
  rho = Complex(0);
  if (allow_cache && use_cache_ && &particles.getSimulationCell() == &elns_.getSimulationCell() && particles.hasSK())
  {
    const auto& sk = particles.getSK();
    if (sk.rhok_r.rows() == particles.groups() && sk.rhok_r.cols() == getNumKPoints())
    {
      for (int species = 0; species < particles.groups(); ++species)
        for (std::size_t k = 0; k < getNumKPoints(); ++k)
          rho(species, k) = Complex(sk.rhok_r(species, k), sk.rhok_i(species, k));
      return;
    }
  }
  for (int species = 0; species < particles.groups(); ++species)
  {
    const int first = particles.first(species);
    const int last  = particles.last(species);
    if (phases_)
      for (int begin = first; begin < last; begin += 64)
      {
        const int count = std::min(64, last - begin);
        for (int d = 0; d < 3; ++d)
          for (int p = 0; p < count; ++p)
            position_tile_.data(d)[p] = particles.R[begin + p][d];
        phases_->compute(phase_lattice_, position_tile_, 0, count);
        for (std::size_t k = 0; k < getNumKPoints(); ++k)
        {
          Real real, imag;
          phases_->evalSum(grid_->integers[k], count, real, imag);
          rho(species, k) += Complex(real, imag);
        }
      }
    else
      for (std::size_t k = 0; k < getNumKPoints(); ++k)
      {
        Real real = 0, imag = 0;
        const auto& q = grid_->cartesian[k];
        for (int p = first; p < last; ++p)
        {
          const Real phase = dot(q, KPt(particles.R[p]));
          real += std::cos(phase);
          imag += std::sin(phase);
        }
        rho(species, k) = Complex(real, imag);
      }
  }
}

void StructureFactorEstimator::accumulate(const RefVector<MCPWalker>& walkers,
                                          const RefVector<ParticleSet>& psets,
                                          const RefVector<TrialWaveFunction>&,
                                          const RefVector<QMCHamiltonian>&,
                                          RandomBase<FullPrecReal>&)
{
  validateWeights(walkers);
  if (walkers.size() != psets.size())
    throw std::runtime_error("StructureFactor: walker and particle-set counts differ");
  // The Hamiltonian may regenerate its cache independently of this fixed grid.
  if (use_cache_ && !cacheMatches(elns_))
  {
    use_cache_ = false;
    configurePhaseTables();
  }
  for (std::size_t iw = 0; iw < walkers.size(); ++iw)
  {
    const Real weight = walkers[iw].get().Weight;
    if (weight == 0)
      continue;
    const auto& particles = psets[iw].get();
    if (particles.isSpinor() != particle_is_spinor_)
      throw std::runtime_error("StructureFactor: measured spinor context changed");
    if (particles.groups() != elec_num_species_ || particles.getTotalNum() != elns_.getTotalNum())
      throw std::runtime_error("StructureFactor: measured particle populations changed");
    for (int species = 0; species < elec_num_species_; ++species)
      if (particles.groupsize(species) != populations_[species])
        throw std::runtime_error("StructureFactor: measured species populations changed");
    const auto& current_lattice =
        input_.has_kmax() || input_.has_kpoints() ? particles.getLattice() : particles.getLRBox();
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j)
        if (current_lattice.R(i, j) != phase_lattice_.R(i, j))
          throw std::runtime_error(
              "StructureFactor: lattice changed; construct a new estimator for the new reciprocal grid");
    computeRho(particles, rho_scratch_);
    const auto nk   = getNumKPoints();
    Real* component = data_.data();
    for (const auto& pair : pair_indices_)
    {
      const Complex* rho_a = rho_scratch_[pair[0]];
      if (pair[0] == pair[1])
      {
        for (std::size_t k = 0; k < nk; ++k)
          component[k] += weight * std::norm(rho_a[k]);
        component += nk;
      }
      else
      {
        const Complex* rho_b = rho_scratch_[pair[1]];
        for (std::size_t k = 0; k < nk; ++k)
        {
          const Complex cross = std::conj(rho_a[k]) * rho_b[k];
          component[2 * k] += weight * cross.real();
          component[2 * k + 1] += weight * cross.imag();
        }
        component += 2 * nk;
      }
    }
    if (input_.get_write_rho())
      for (std::size_t channel = 0; channel < rho_scratch_.rows(); ++channel)
      {
        const Complex* rho = rho_scratch_[channel];
        for (std::size_t k = 0; k < nk; ++k)
        {
          component[2 * k] += weight * rho[k].real();
          component[2 * k + 1] += weight * rho[k].imag();
        }
        component += 2 * nk;
      }
    walkers_weight_ += weight;
  }
}

const ParticleSet& StructureFactorEstimator::getParticleSet(const PSPool& pool, const std::string& name)
{
  const auto found = pool.find(name);
  if (found == pool.end())
    throw UniformCommunicateError("StructureFactor: particle set not found: " + name);
  return *found->second;
}

void StructureFactorEstimator::registerOperatorEstimator(hdf_archive& file)
{
  // Increment when any public stat.h5 path, field, type, axis, encoding,
  // units, or measurement convention changes. Run-specific values do not change it.
  constexpr int schema_version = 1; // Twist metadata uses a fixed float64 storage type.
  const auto existing_version  = validateOutputIdentity(file, schema_version, 0);
  const bool continuing        = existing_version.has_value();
  if (continuing)
  {
    requireOutputField(file, "kpoints", grid_->cartesian);
    validateFixedSpecies(file, ions_);
    bool previous_write_rho = false;
    if (!file.readEntry(previous_write_rho, my_name_ + "/input/writerho") ||
        previous_write_rho != input_.get_write_rho())
      throw std::runtime_error("StructureFactor: writerho changed on continuation");
  }

  const int nk = getNumKPoints();
  int offset   = 0;
  h5desc_.clear();
  const auto add_history = [&](const std::string& path, const std::vector<int>& extents) {
    h5desc_.emplace_back(hdf_path(my_name_) / path);
    h5desc_.back().set_dimensions(extents, offset);
    offset += extents.size() == 1 ? nk : 2 * nk;
  };

  for (const auto& pair : pair_indices_)
    add_history("species/" + std::to_string(pair[0]) + "/" + std::to_string(pair[1]),
                pair[0] == pair[1] ? std::vector<int>{nk} : std::vector<int>{nk, 2});
  if (input_.get_write_rho())
    for (int species = 0; species < elec_num_species_; ++species)
      add_history("rho/species/" + std::to_string(species), {nk, 2});

  writeVersionedMetadata(file, input_, schema_version, existing_version, "reciprocal_vector");
  file.push(my_name_);
  file.push("output_metadata");
  const std::string phase         = "rho_i(k)=sum_in_species_i exp(+i*k.r)";
  const std::string normalization = "weighted mean of conj(rho_i)*rho_j, with the self term on the diagonal";
  file.write(phase, "phase_convention");
  file.write(normalization, "normalization");
  file.write(std::string("1/Bohr"), "kpoint_units");
  file.write(phase_lattice_.R, "kpoint_cell");
  file.write(grid_->cartesian, "kpoints");
  file.write(grid_->integers, "kpoints_integer");
  if (ions_)
    writeSpeciesMetadata(file, *ions_, true);
  file.pop();

  if (ions_)
  {
    Matrix<Complex> ion_rho(ions_->groups(), getNumKPoints());
    // Static sources need not share the dynamic SK list or cache.
    computeRho(*ions_, ion_rho, false);
    for (int species = 0; species < ions_->groups(); ++species)
    {
      file.push(hdf_path("fixed_species") / std::to_string(species) / "rho", true);
      std::vector<Complex> values(ion_rho[species], ion_rho[species] + nk);
      file.write(values, "value");
      file.pop();
    }
  }
  file.pop();
}

UPtr<OperatorEstBase> StructureFactorEstimator::spawnCrowdClone() const
{
  return std::make_unique<StructureFactorEstimator>(*this, data_locality_);
}

void StructureFactorEstimator::zero()
{
  std::fill(data_.begin(), data_.end(), 0);
  walkers_weight_ = 0;
}
} // namespace qmcplusplus
