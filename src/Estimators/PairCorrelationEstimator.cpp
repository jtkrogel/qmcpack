//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
//
// Copyright (c) 2025 QMCPACK developers.
//
// File developed by: Peter W. Doak, doakpw@ornl.gov, Oak Ridge National Laboratory
//
// Some code refactored from: QMCHamiltonian/PairCorrEstimator.h
//////////////////////////////////////////////////////////////////////////////////////

#include "PairCorrelationEstimator.h"
#include <cmath>
#include <limits>
#include "CPU/math.hpp"
#include "OperatorEstBase.h"
#include <DistanceTable.h>

namespace qmcplusplus
{

namespace
{
using Real = OperatorEstBase::Real;

Real shellVolume(Real lower, Real upper)
{
  return (4.0 * M_PI / 3) * (upper - lower) * (upper * upper + upper * lower + lower * lower);
}
} // namespace

PairCorrelationEstimator::ParticleLayout PairCorrelationEstimator::layout(const ParticleSet& particles)
{
  ParticleLayout result;
  result.name = particles.getName();
  result.particles = particles.getTotalNum();
  result.species = particles.getSpeciesSet().speciesName;
  result.group_ids.assign(particles.GroupID.begin(), particles.GroupID.end());
  if (particles.groups() != result.species.size() || result.group_ids.size() != result.particles)
    throw UniformCommunicateError("PairCorrelation: inconsistent particle/species layout for " + result.name);
  std::vector<int> observed(particles.groups(), 0);
  for (const int group : result.group_ids)
  {
    if (group < 0 || group >= observed.size())
      throw UniformCommunicateError("PairCorrelation: invalid group ID for " + result.name);
    ++observed[group];
  }
  for (int group = 0; group < particles.groups(); ++group)
  {
    result.populations.push_back(particles.groupsize(group));
    if (result.populations.back() != observed[group])
      throw UniformCommunicateError("PairCorrelation: inconsistent group population for " + result.name);
  }
  return result;
}

void PairCorrelationEstimator::validateLayout(const ParticleSet& particles, const ParticleLayout& expected)
{
  if (particles.getName() != expected.name || particles.getTotalNum() != expected.particles ||
      particles.groups() != expected.populations.size() || particles.GroupID.size() != expected.group_ids.size() ||
      particles.getSpeciesSet().speciesName != expected.species ||
      !std::equal(particles.GroupID.begin(), particles.GroupID.end(), expected.group_ids.begin()))
    throw std::runtime_error("PairCorrelation: particle/species layout changed for " + expected.name);
  for (int group = 0; group < particles.groups(); ++group)
    if (particles.groupsize(group) != expected.populations[group])
      throw std::runtime_error("PairCorrelation: group population changed for " + expected.name);
}

void PairCorrelationEstimator::validateParticles(const ParticleSet& particles) const
{
  validateLayout(particles, target_layout_);
  if (particles.isSpinor() != particle_is_spinor_)
    throw std::runtime_error("PairCorrelation: measured spinor context changed");
  for (int d = 0; d < OHMMS_DIM; ++d)
  {
    if (particles.getLattice().BoxBConds[d] != lattice_.BoxBConds[d])
      throw std::runtime_error("PairCorrelation: target boundary conditions changed; reconstruct the estimator");
    for (int j = 0; j < OHMMS_DIM; ++j)
      if (particles.getLattice().R(d, j) != lattice_.R(d, j))
        throw std::runtime_error("PairCorrelation: target cell changed; reconstruct the estimator");
  }
  if (particles.getLattice().Volume != lattice_.Volume ||
      particles.getLattice().SuperCellEnum != lattice_.SuperCellEnum || d_aa_id_ >= particles.getNumDistTables())
    throw std::runtime_error("PairCorrelation: target cell or AA table layout changed");
  const auto& aa = particles.getDistTable(d_aa_id_);
  if (&aa.get_origin() != &particles || aa.targets() != n_e_ || aa.sources() != n_e_)
    throw std::runtime_error("PairCorrelation: invalid AA distance table");
  if (fixed_)
  {
    if (ab_id_ >= particles.getNumDistTables())
      throw std::runtime_error("PairCorrelation: missing fixed distance table");
    const auto& ab = particles.getDistTable(ab_id_);
    validateLayout(ab.get_origin(), fixed_layout_);
    if (&ab.get_origin() == &particles || ab.targets() != n_e_ || ab.sources() != fixed_layout_.particles)
      throw std::runtime_error("PairCorrelation: invalid fixed distance table");
  }
}

PairCorrelationEstimator::PairCorrelationEstimator(const PairCorrelationInput& pci,
                                                   const PSPool& pset_pool,
                                                   ParticleSet& elecs,
                                                   DataLocality data_locality)
    : OperatorEstBase(data_locality, pci.get_name(), std::string{PairCorrelationInput::type_tag}), input_(pci),
      target_layout_(layout(elecs)), lattice_(elecs.getLattice())
{
  setOutputParticles(elecs);
  num_species_ = elecs.groups();
  n_vec_.resize(num_species_, 0);
  for (int i = 0; i < num_species_; i++)
    n_vec_[i] = elecs.last(i) - elecs.first(i);
  n_e_ = elecs.getTotalNum();

  if (n_e_ <= 0)
    throw UniformCommunicateError("PairCorrelation requires a nonempty target particle set");
  d_aa_id_ = elecs.addTable(elecs, DTModes::ALL_OFF);
  aa_distances_.resize(n_e_);
  aa_displacements_.resize(n_e_);

  // legacy behavior is that the input rmax wins these are overwritten by input tags for rmax
  if (elecs.getLattice().SuperCellEnum)
  {
    rmax_   = input_.get_explicit_set_rmax() ? input_.get_rmax() : elecs.getLattice().WignerSeitzRadius;
    volume_ = elecs.getLattice().Volume;
  }
  else // Open BC's
  {
    rmax_   = input_.get_rmax();
    volume_ = 1.0;
  }

  if (!qmcplusplus::isfinite(volume_) || volume_ <= 0)
    throw UniformCommunicateError("PairCorrelation requires a finite positive normalization volume");
  if (!qmcplusplus::isfinite(rmax_) || rmax_ <= 0)
    throw UniformCommunicateError("PairCorrelation requires a finite positive cutoff");
  num_bins_ = input_.get_nbins();
  if (input_.get_explicit_set_delta())
  {
    delta_ = input_.get_delta();
    if (input_.get_explicit_set_nbins())
    {
      const Real extent = delta_ * num_bins_;
      if (input_.get_explicit_set_rmax() &&
          std::abs(rmax_ - extent) > 32 * std::numeric_limits<Real>::epsilon() * std::max(rmax_, extent))
        throw UniformCommunicateError("PairCorrelation: explicit bins, spacing and cutoff are inconsistent");
      rmax_ = extent;
    }
    else
    {
      const Real count = rmax_ / delta_;
      if (!qmcplusplus::isfinite(count) || count > std::numeric_limits<int>::max())
        throw UniformCommunicateError("PairCorrelation: requested histogram is too large");
      // The final bin may be shorter than dr; its exact shell volume is used below.
      const Real rounded = std::round(count);
      const Real tolerance = 32 * std::numeric_limits<Real>::epsilon() * std::max(Real(1), count);
      num_bins_ = std::max(1, static_cast<int>(std::abs(count - rounded) <= tolerance ? rounded : std::ceil(count)));
    }
  }
  else
    delta_ = rmax_ / num_bins_;

  delta_inv_ = 1.0 / delta_;
  if (!qmcplusplus::isfinite(rmax_) || !qmcplusplus::isfinite(delta_inv_) || delta_ <= 0)
    throw UniformCommunicateError("PairCorrelation: derived histogram extent or spacing is not representable");

  if (static_cast<size_t>(num_species_) > static_cast<size_t>(std::numeric_limits<int>::max()) / num_species_)
    throw UniformCommunicateError("PairCorrelation: species-pair index range is too large");
  pair_ids_.resize(static_cast<size_t>(num_species_) * num_species_);
  for (int i = 0; i < num_species_; ++i)
    for (int j = 0; j < num_species_; ++j)
      pair_ids_[i * num_species_ + j] = gen_pair_id(i, j, num_species_);
  for (int i = 0; i < num_species_; ++i)
    for (int j = i; j < num_species_; ++j)
      pair_counts_.push_back(i == j ? Real(n_vec_[i]) * (n_vec_[i] - 1) / 2 : Real(n_vec_[i]) * n_vec_[j]);

  std::string fixed_name;
  for (const auto& source : input_.get_sources())
    if (source != elecs.getName())
    {
      if (!fixed_name.empty() && source != fixed_name)
        throw UniformCommunicateError("PairCorrelation: each estimator accepts one fixed particle set");
      fixed_name = source;
    }
  if (!fixed_name.empty())
  {
    for (int k = 0; k < elecs.getNumDistTables(); ++k)
      if (elecs.getDistTable(k).get_origin().getName() == fixed_name)
      {
        fixed_ = &elecs.getDistTable(k).get_origin();
        break;
      }
    if (!fixed_)
      fixed_ = &getParticleSet(pset_pool, fixed_name);
    ab_id_ = elecs.addTable(*fixed_, DTModes::NEED_FULL_TABLE_ANYTIME);
    fixed_layout_ = layout(*fixed_);
    ab_offset_ = pair_counts_.size();
    for (int i = 0; i < fixed_->groups(); ++i)
      for (int j = 0; j < num_species_; ++j)
        pair_counts_.push_back(Real(fixed_->groupsize(i)) * n_vec_[j]);
  }
  if (pair_counts_.size() > static_cast<size_t>(std::numeric_limits<int>::max()) / num_bins_)
    throw UniformCommunicateError("PairCorrelation: requested histogram is too large");
  data_.resize(num_bins_ * pair_counts_.size());
  set_norm_factor();
  report();
}

PairCorrelationEstimator::PairCorrelationEstimator(const PairCorrelationEstimator& pce, DataLocality dl)
    : qmcplusplus::PairCorrelationEstimator(pce)
{
  data_locality_ = dl;
  data_.resize(pce.data_.size());
}

// The value should match the index to norm_factor in set_norm_factor
int PairCorrelationEstimator::gen_pair_id(const int ig, const int jg, const int ns)
{
  if (jg < ig)
    return ns * (ns - 1) / 2 - (ns - jg) * (ns - jg - 1) / 2 + ig;
  else
    return ns * (ns - 1) / 2 - (ns - ig) * (ns - ig - 1) / 2 + jg;
}

void PairCorrelationEstimator::accumulate(const RefVector<MCPWalker>& walkers,
                                          const RefVector<ParticleSet>& psets,
                                          const RefVector<TrialWaveFunction>& wfns,
                                          const RefVector<QMCHamiltonian>& hams,
                                          RandomBase<FullPrecReal>& rng)
{
  validateWeights(walkers);
  if (walkers.size() != psets.size())
    throw std::runtime_error("PairCorrelation: inconsistent walker/ParticleSet counts");
  // Validate the whole batch before mutating the block sums.
  for (size_t iw = 0; iw < walkers.size(); ++iw)
  {
    validateParticles(psets[iw]);
  }
  for (int iw = 0; iw < walkers.size(); ++iw)
  {
    const Real weight = walkers[iw].get().Weight;
    if (weight == 0)
      continue;
    ParticleSet& pset = psets[iw];
    const auto& dii(pset.getDistTableAA(d_aa_id_));
    for (int iat = 1; iat < dii.centers(); ++iat)
    {
      dii.evalRow(pset, iat, aa_distances_, aa_displacements_, 0, iat);
      const int ig = pset.GroupID[iat];
      for (int j = 0; j < iat; ++j)
      {
        const Real r = aa_distances_[j];
        if (r < rmax_)
        {
          const int loc     = std::min(num_bins_ - 1, static_cast<int>(delta_inv_ * r));
          const int jg      = pset.GroupID[j];
          const int pair_id = pair_ids_[ig * num_species_ + jg];
          data_[pair_id * num_bins_ + loc] += weight * norm_factor_(pair_id, loc);
        }
      }
    }
    if (fixed_)
    {
      const auto& ab = pset.getDistTableAB(ab_id_);
      const auto& fixed_groups = ab.get_origin().GroupID;
      for (int iat = 0; iat < ab.targets(); ++iat)
      {
        const int dynamic_group = pset.GroupID[iat];
        const auto& dist = ab.getDistRow(iat);
        const int offset = ab_offset_ + dynamic_group;
        for (int j = 0; j < ab.centers(); ++j)
        {
          const Real r = dist[j];
          if (r < rmax_)
          {
            const int pair_id = offset + fixed_groups[j] * num_species_;
            const int bin = std::min(num_bins_ - 1, static_cast<int>(delta_inv_ * r));
            data_[pair_id * num_bins_ + bin] += weight * norm_factor_(pair_id, bin);
          }
        }
      }
    }
    walkers_weight_ += weight;
  }
}

const ParticleSet& PairCorrelationEstimator::getParticleSet(const PSPool& pset_pool, const std::string& psname) const
{
  auto pset_iter(pset_pool.find(psname));
  if (pset_iter == pset_pool.end())
  {
    throw UniformCommunicateError("Particle set pool does not contain \"" + psname +
                                  "\" so PairCorrelationEstimator::getParticleSet fails!");
  }
  return *(pset_iter->second.get());
}

void PairCorrelationEstimator::registerOperatorEstimator(hdf_archive& file)
{
  // Bump when public paths, fields (required or optional), types, axes, encoding, units or conventions change.
  constexpr int schema_version = 1; // Twist metadata uses a fixed float64 storage type.
  const auto existing_version  = validateOutputIdentity(file, schema_version, 0);
  std::vector<Real> edges(static_cast<std::size_t>(num_bins_) + 1);
  for (int i = 0; i < num_bins_; ++i)
    edges[i] = i * delta_;
  edges.back() = rmax_;
  if (existing_version.has_value())
  {
    requireOutputField(file, "bin_edges", edges);
    requireOutputField(file, "normalization_volume", volume_);
    if (fixed_)
      validateSpeciesMetadata(file, *fixed_, true);
    else if (file.is_group(my_name_ + "/output_metadata/fixed_species"))
      throw std::runtime_error("PairCorrelation: fixed particle set changed on continuation");
  }

  h5desc_.clear();
  const auto add_history = [&](const char* kind, int i, int j) {
    h5desc_.emplace_back(hdf_path(my_name_) / kind / std::to_string(i) / std::to_string(j));
    h5desc_.back().set_dimensions({num_bins_}, (h5desc_.size() - 1) * num_bins_);
  };
  for (int i = 0; i < num_species_; ++i)
    for (int j = i; j < num_species_; ++j)
      add_history("species", i, j);
  if (fixed_)
    for (int i = 0; i < fixed_->groups(); ++i)
      for (int j = 0; j < num_species_; ++j)
        add_history("fixed_species", i, j);

  writeVersionedMetadata(file, input_, schema_version, existing_version, "radial_histogram");
  file.push(hdf_path(my_name_) / "output_metadata");
  std::vector<Real> shell_volumes(num_bins_);
  for (int bin = 0; bin < num_bins_; ++bin)
    shell_volumes[bin] = shellVolume(edges[bin], edges[bin + 1]);
  file.write(edges, "bin_edges");
  file.write(shell_volumes, "shell_volumes");
  file.write(delta_, "bin_width");
  file.write(rmax_, "cutoff");
  file.write(volume_, "normalization_volume");
  file.write(std::string("Bohr"), "length_units");
  file.write(std::string("Bohr^3"), "volume_units");
  file.write(std::string("1"), "value_units");
  writeInputBoolean(file, "periodic_normalization", lattice_.SuperCellEnum != SUPERCELL_OPEN);
  file.write(std::string("pair_count*normalization_volume/(pair_population*shell_volume)"), "normalization");
  if (fixed_)
    writeSpeciesMetadata(file, *fixed_, true);
  int channel = 0;
  const auto write_pair = [&](const char* kind, int i, int j) {
    file.push(hdf_path(kind) / std::to_string(i) / std::to_string(j), true);
    file.write(pair_counts_[channel++], "pair_population");
    file.pop();
  };
  for (int i = 0; i < num_species_; ++i)
    for (int j = i; j < num_species_; ++j)
      write_pair("species", i, j);
  if (fixed_)
    for (int i = 0; i < fixed_->groups(); ++i)
      for (int j = 0; j < num_species_; ++j)
        write_pair("fixed_species", i, j);
  file.pop();
}

void PairCorrelationEstimator::set_norm_factor()
{
  norm_factor_.resize(pair_counts_.size(), num_bins_);
  for (int bin = 0; bin < num_bins_; ++bin)
  {
    const Real lower = bin * delta_;
    const Real upper = bin == num_bins_ - 1 ? rmax_ : (bin + 1) * delta_;
    const Real shell_volume = shellVolume(lower, upper);
    if (!qmcplusplus::isfinite(shell_volume) || shell_volume <= 0)
      throw UniformCommunicateError("PairCorrelation: shell volume is not representable");
    for (std::size_t channel = 0; channel < pair_counts_.size(); ++channel)
    {
      norm_factor_(channel, bin) = pair_counts_[channel] > 0 ? volume_ / (pair_counts_[channel] * shell_volume) : 0;
      if (pair_counts_[channel] > 0 &&
          (!qmcplusplus::isfinite(norm_factor_(channel, bin)) || norm_factor_(channel, bin) <= 0))
        throw UniformCommunicateError("PairCorrelation: histogram normalization is not representable");
    }
  }
}

void PairCorrelationEstimator::startBlock(int steps) {}

void PairCorrelationEstimator::report()
{
  app_log() << "PairCorrEstimator report" << std::endl;
  app_log() << "  num_species = " << num_species_ << std::endl;
  app_log() << "  Volume      = " << volume_ << std::endl;
  app_log() << "  Dmax        = " << rmax_ << std::endl;
  app_log() << "  NumBins     = " << num_bins_ << std::endl;
  app_log() << "  Delta       = " << delta_ << std::endl;
  app_log() << "  DeltaInv    = " << delta_inv_ << std::endl;
  //app_log()<<"  x = "<< x << std::endl;
  app_log() << "end PairCorrEstimator report" << std::endl;
}

UPtr<OperatorEstBase> PairCorrelationEstimator::spawnCrowdClone() const
{
  UPtr<PairCorrelationEstimator> spawn(std::make_unique<PairCorrelationEstimator>(*this, data_locality_));
  //default constructor is sufficient
  return spawn;
}


} // namespace qmcplusplus
