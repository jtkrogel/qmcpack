//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
// Copyright (c) 2026 QMCPACK developers.
//////////////////////////////////////////////////////////////////////////////////////
#include "StructureFactorEstimator.h"
#include "Particle/LongRange/StructFact.h"
#include <limits>

namespace qmcplusplus
{
StructureFactorEstimator::StructureFactorEstimator(const StructureFactorInput& input,
                                                   const PSPool& pool, DataLocality locality)
    : StructureFactorEstimator(input,
          getParticleSet(pool, input.get_write_ion_ion() ? input.get_source() : input.get_target()),
          getParticleSet(pool, input.get_target()), locality)
{}

StructureFactorEstimator::StructureFactorEstimator(const StructureFactorInput& input,
    const ParticleSet& ions, const ParticleSet& electrons, DataLocality locality)
    : OperatorEstBase(locality, input.get_name(), std::string(StructureFactorInput::type_tag)),
      input_(input), elns_(electrons), ions_(input.get_write_ion_ion() ? &ions : nullptr),
      elec_num_species_(electrons.groups()),
      phase_lattice_(input.has_kmax() || input.has_kpoints() ? electrons.getLattice() : electrons.getLRBox())
{
  setParticleContext(electrons.isSpinor());
  input_.resolveSpin(electrons.isSpinor(), "StructureFactor");
  if (electrons.getSpeciesSet().size() != electrons.groups())
    throw UniformCommunicateError("StructureFactor: species metadata must match the measured ParticleSet");
  EstimatorKSpaceGrid grid;
  if (input.has_kmax() || input.has_kpoints())
  {
    std::array<bool, 3> directions{};
    bool any_periodic = false;
    for (int d = 0; d < 3; ++d)
    {
      directions[d] = phase_lattice_.BoxBConds[d];
      any_periodic = any_periodic || directions[d];
    }
    if (!any_periodic)
      throw UniformCommunicateError("StructureFactor: reciprocal integer grids require periodic directions");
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
    grid.integers = cached.getKpts();
    for (const auto& point : cached.getKptsCart())
      grid.cartesian.emplace_back(point);
  }
  if (grid.cartesian.empty() || electrons.getTotalNum() <= 0)
    throw UniformCommunicateError("StructureFactor: grid and measured particle set must be nonempty");
  grid_ = std::make_shared<const EstimatorKSpaceGrid>(std::move(grid));
  use_cache_ = cacheMatches(electrons);
  for (const auto& point : grid_->integers)
    for (int d = 0; d < 3; ++d)
    {
      const auto magnitude = std::abs(static_cast<std::int64_t>(point[d]));
      max_m_[d] = static_cast<int>(std::min<std::int64_t>(std::numeric_limits<int>::max(),
                                                       std::max<std::int64_t>(max_m_[d], magnitude)));
    }
  for (int species = 0; species < elec_num_species_; ++species)
  {
    populations_.push_back(electrons.groupsize(species));
    if (input_.get_spin_resolved())
      for (int other = species; other < elec_num_species_; ++other)
        pair_indices_.push_back({species, other});
  }
  allocate();
}

StructureFactorEstimator::StructureFactorEstimator(const StructureFactorEstimator& other, DataLocality locality)
    : OperatorEstBase(other), input_(other.input_), elns_(other.elns_), ions_(other.ions_),
      elec_num_species_(other.elec_num_species_), phase_lattice_(other.phase_lattice_), grid_(other.grid_),
      use_cache_(other.use_cache_), max_m_(other.max_m_), pair_indices_(other.pair_indices_),
      populations_(other.populations_)
{
  data_locality_ = locality;
  allocate();
}

void StructureFactorEstimator::allocate()
{
  const std::size_t nk = getNumKPoints();
  const std::size_t channels = input_.get_spin_resolved() ? elec_num_species_ : 1;
  if (nk > static_cast<std::size_t>(std::numeric_limits<int>::max()) /
           (1 + 2 * channels + 2 * pair_indices_.size()))
    throw UniformCommunicateError("StructureFactor: output exceeds supported reduction size");
  sfk_e_e_.resize(nk);
  normalized_total_.resize(nk);
  if (input_.get_write_rho())
  {
    rhok_e_.resize(nk);
    if (input_.get_spin_resolved())
      species_rho_.resize(elec_num_species_, nk);
  }
  if (input_.get_spin_resolved())
    species_pairs_.resize(pair_indices_.size(), nk);
  rho_scratch_.resize(channels, nk);
  configurePhaseTables();
  zero();
}

void StructureFactorEstimator::configurePhaseTables()
{
  const auto nk = getNumKPoints();
  // Bound recurrence storage and avoid constructing long mostly unused tables for sparse lists.
  const auto max_index = *std::max_element(max_m_.begin(), max_m_.end());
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
          std::abs(static_cast<Real>(cached.getKptsCart()[k][d]) - grid_->cartesian[k][d]) >
              8 * std::numeric_limits<QMCTraits::RealType>::epsilon() *
                  std::max(Real(1), std::abs(grid_->cartesian[k][d])))
        return false;
  return true;
}

void StructureFactorEstimator::computeRho(const ParticleSet& particles, Matrix<Complex>& rho, bool split_species)
{
  rho = Complex(0);
  if (use_cache_ && &particles.getSimulationCell() == &elns_.getSimulationCell() && particles.hasSK())
  {
    const auto& sk = particles.getSK();
    if (sk.rhok_r.rows() == particles.groups() && sk.rhok_r.cols() == getNumKPoints())
    {
      for (int species = 0; species < particles.groups(); ++species)
        for (std::size_t k = 0; k < getNumKPoints(); ++k)
          rho(split_species ? species : 0, k) += Complex(sk.rhok_r(species, k), sk.rhok_i(species, k));
      return;
    }
  }
  const int groups = split_species ? particles.groups() : 1;
  for (int species = 0; species < groups; ++species)
  {
    const int first = split_species ? particles.first(species) : 0;
    const int last = split_species ? particles.last(species) : particles.getTotalNum();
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

void StructureFactorEstimator::accumulate(const RefVector<MCPWalker>& walkers, const RefVector<ParticleSet>& psets,
    const RefVector<TrialWaveFunction>&, const RefVector<QMCHamiltonian>&, RandomBase<FullPrecReal>&)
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
    if (particles.isSpinor() != input_.is_automatic_spinor())
      throw std::runtime_error("StructureFactor: measured spinor context changed");
    if (particles.groups() != elec_num_species_ || particles.getTotalNum() != elns_.getTotalNum())
      throw std::runtime_error("StructureFactor: measured particle populations changed");
    for (int species = 0; species < elec_num_species_; ++species)
      if (particles.groupsize(species) != populations_[species])
        throw std::runtime_error("StructureFactor: measured species populations changed");
    const auto& current_lattice = input_.has_kmax() || input_.has_kpoints() ? particles.getLattice() : particles.getLRBox();
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j)
        if (current_lattice.R(i, j) != phase_lattice_.R(i, j))
          throw std::runtime_error("StructureFactor: lattice changed; construct a new estimator for the new reciprocal grid");
    computeRho(particles, rho_scratch_, input_.get_spin_resolved());
    for (std::size_t k = 0; k < getNumKPoints(); ++k)
    {
      Complex total = 0;
      for (int species = 0; species < rho_scratch_.rows(); ++species)
        total += rho_scratch_(species, k);
      sfk_e_e_[k] += weight * std::norm(total);
      if (input_.get_write_rho())
        rhok_e_[k] += weight * total;
    }
    for (std::size_t pair = 0; pair < pair_indices_.size(); ++pair)
      for (std::size_t k = 0; k < getNumKPoints(); ++k)
        species_pairs_(pair, k) += weight * std::conj(rho_scratch_(pair_indices_[pair][0], k)) *
                                            rho_scratch_(pair_indices_[pair][1], k);
    if (species_rho_.size())
      for (std::size_t i = 0; i < species_rho_.size(); ++i)
        species_rho_.data()[i] += weight * rho_scratch_.data()[i];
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
  append_positions_.fill(0);
  file.push(my_name_, true);
  writeMetadata(file, input_);
  auto spin_treatment = input_.get_spin_treatment();
  file.write(spin_treatment, "spin_treatment");
  std::string phase = "rho_s(G)=sum_i_in_s exp(+i G.r_i)";
  std::string total_norm = "sfk_e_e=<abs(rho_total)^2>; total=<abs(rho_total)^2>/N";
  std::string pair_norm = "species_pair_ab=<conj(rho_a)*rho_b>; a<=b; C_ba=conj(C_ab); no population division";
  std::string units = "inverse Bohr";
  file.write(phase, "phase_convention");
  file.write(total_norm, "normalization");
  file.write(units, "kpoint_units");
  file.write(populations_, "species_populations");
  auto names = elns_.getSpeciesSet().speciesName;
  file.write(names, "species_names");
  file.push("kpoints", true);
  file.write(grid_->cartesian, "value");
  file.write(grid_->integers, "integer_vectors");
  file.pop();
  if (input_.get_spin_resolved())
  {
    file.write(pair_indices_, "species_pair_indices");
    file.write(pair_norm, "species_pair_normalization");
  }
  if (ions_)
  {
    Matrix<Complex> ion_rho(ions_->groups(), getNumKPoints());
    // Static sources need not share the electron SK list or cache.
    const bool old_cache = use_cache_;
    use_cache_ = false;
    computeRho(*ions_, ion_rho, true);
    use_cache_ = old_cache;
    file.write(ion_rho, "rhok_ion");
    Vector<Real> ion_total(getNumKPoints());
    for (std::size_t k = 0; k < getNumKPoints(); ++k)
    {
      Complex rho = 0;
      for (int species = 0; species < ions_->groups(); ++species)
        rho += ion_rho(species, k);
      ion_total[k] = std::norm(rho);
    }
    file.write(ion_total, "sfk_ion_ion");
    std::vector<int> ion_populations;
    for (int species = 0; species < ions_->groups(); ++species)
      ion_populations.push_back(ions_->groupsize(species));
    file.write(ion_populations, "ion_species_populations");
    auto ion_names = ions_->getSpeciesSet().speciesName;
    file.write(ion_names, "ion_species_names");
  }
  file.pop();
}

void StructureFactorEstimator::resumeOutput(hdf_archive& file)
{
  file.push(my_name_);
  append_positions_[0] = ObservableHelper::getRecordCount(file, "sfk_e_e");
  append_positions_[1] = ObservableHelper::getRecordCount(file, "total");
  append_positions_[2] = input_.get_write_rho() ? ObservableHelper::getRecordCount(file, "rhok_e") : 0;
  append_positions_[3] = species_pairs_.size() ? ObservableHelper::getRecordCount(file, "species_pair") : 0;
  append_positions_[4] = species_rho_.size() ? ObservableHelper::getRecordCount(file, "species_rho") : 0;
  file.pop();
}

void StructureFactorEstimator::write(hdf_archive& file)
{
  file.push(my_name_);
  append_positions_[0] = file.append(sfk_e_e_, "sfk_e_e", append_positions_[0]);
  for (std::size_t k = 0; k < getNumKPoints(); ++k)
    normalized_total_[k] = sfk_e_e_[k] / elns_.getTotalNum();
  append_positions_[1] = file.append(normalized_total_, "total", append_positions_[1]);
  if (input_.get_write_rho())
    append_positions_[2] = file.append(rhok_e_, "rhok_e", append_positions_[2]);
  if (species_pairs_.size())
    append_positions_[3] = file.append(species_pairs_, "species_pair", append_positions_[3]);
  if (species_rho_.size())
    append_positions_[4] = file.append(species_rho_, "species_rho", append_positions_[4]);
  file.pop();
}

void StructureFactorEstimator::collect(const RefVector<OperatorEstBase>& estimators)
{
  for (OperatorEstBase& erased : estimators)
  {
    auto& crowd = dynamic_cast<StructureFactorEstimator&>(erased);
    sfk_e_e_ += crowd.sfk_e_e_;
    rhok_e_ += crowd.rhok_e_;
    species_pairs_ += crowd.species_pairs_;
    species_rho_ += crowd.species_rho_;
    walkers_weight_ += crowd.walkers_weight_;
  }
}

std::size_t StructureFactorEstimator::getFullDataSize() const
{
  return sfk_e_e_.size() + 2 * (rhok_e_.size() + species_pairs_.size() + species_rho_.size());
}
void StructureFactorEstimator::packData(PooledData<Real>& buffer) const
{
  buffer.add(sfk_e_e_.begin(), sfk_e_e_.end());
  buffer.add(rhok_e_.begin(), rhok_e_.end());
  buffer.add(species_pairs_.begin(), species_pairs_.end());
  buffer.add(species_rho_.begin(), species_rho_.end());
}
void StructureFactorEstimator::unpackData(PooledData<Real>& buffer)
{
  buffer.get(sfk_e_e_.begin(), sfk_e_e_.end());
  buffer.get(rhok_e_.begin(), rhok_e_.end());
  buffer.get(species_pairs_.begin(), species_pairs_.end());
  buffer.get(species_rho_.begin(), species_rho_.end());
}
void StructureFactorEstimator::normalize(Real inverse_weight)
{
  sfk_e_e_ *= inverse_weight;
  rhok_e_ *= inverse_weight;
  species_pairs_ *= inverse_weight;
  species_rho_ *= inverse_weight;
}
UPtr<OperatorEstBase> StructureFactorEstimator::spawnCrowdClone() const
{
  return std::make_unique<StructureFactorEstimator>(*this, data_locality_);
}
void StructureFactorEstimator::zero()
{
  OperatorEstBase::zero();
  sfk_e_e_ = 0;
  rhok_e_ = 0;
  species_pairs_ = Complex(0);
  species_rho_ = Complex(0);
}
} // namespace qmcplusplus
