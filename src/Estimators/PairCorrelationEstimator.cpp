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
#include <set>
#include <cmath>
#include <limits>
#include "CPU/math.hpp"
#include "OperatorEstBase.h"
#include <DistanceTable.h>

namespace qmcplusplus
{

PairCorrelationEstimator::PairCorrelationEstimator(const PairCorrelationInput& pci,
                                                   const PSPool& pset_pool,
                                                   ParticleSet& elecs,
                                                   DataLocality data_locality)
    : OperatorEstBase(data_locality, pci.get_name(), std::string{PairCorrelationInput::type_tag}), input_(pci)
{
  num_species_ = elecs.groups();
  n_vec_.resize(num_species_, 0);
  for (int i = 0; i < num_species_; i++)
    n_vec_[i] = elecs.last(i) - elecs.first(i);
  n_e_ = elecs.getTotalNum();

  if (n_e_ <= 0)
    throw UniformCommunicateError("PairCorrelation requires a nonempty target particle set");
  d_aa_id_ = elecs.addTable(elecs, DTModes::ALL_OFF);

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

  pair_ids_.resize(num_species_ * num_species_);
  for (int i = 0; i < num_species_; ++i)
    for (int j = 0; j < num_species_; ++j)
      pair_ids_[i * num_species_ + j] = gen_pair_id(i, j, num_species_);
  for (int i = 0; i < num_species_; ++i)
    for (int j = i; j < num_species_; ++j)
    {
      gof_r_prefix_.push_back("gofr_" + elecs.getName() + "_" + std::to_string(i) + "_" + std::to_string(j));
      pair_counts_.push_back(i == j ? n_vec_[i] * (n_vec_[i] - 1) / 2 : n_vec_[i] * n_vec_[j]);
    }

  // Preserve actual distance-table IDs, including when the AA table is not table zero.
  std::set<int> others_sorted;
  for (const auto& source : input_.get_sources())
  {
    if (source == elecs.getName())
      continue;
    int id = -1;
    for (int k = 0; k < elecs.getNumDistTables(); ++k)
      if (elecs.getDistTable(k).get_origin().getName() == source)
      {
        id = elecs.addTable(elecs.getDistTable(k).get_origin(), DTModes::NEED_FULL_TABLE_ANYTIME);
        break;
      }
    if (id < 0)
      id = elecs.addTable(getParticleSet(pset_pool, source), DTModes::NEED_FULL_TABLE_ANYTIME);
    others_sorted.insert(id);
  }
  other_ids_.assign(others_sorted.begin(), others_sorted.end());
  other_offsets_.resize(other_ids_.size());
  for (int k = 0; k < other_ids_.size(); ++k)
  {
    const auto& table = elecs.getDistTable(other_ids_[k]);
    const auto& source = table.get_origin();
    const auto& species = source.getSpeciesSet();
    other_offsets_[k] = gof_r_prefix_.size();
    for (int group = 0; group < source.groups(); ++group)
    {
      gof_r_prefix_.push_back("gofr_" + table.getName() + "_" + species.speciesName[group]);
      pair_counts_.push_back(Real(n_e_) * (source.last(group) - source.first(group)));
    }
  }
  const std::size_t channels = gof_r_prefix_.size();
  if (channels > std::numeric_limits<std::size_t>::max() / num_bins_)
    throw UniformCommunicateError("PairCorrelation: requested histogram is too large");
  data_.resize(num_bins_ * channels);
  output_buffer_.resize(num_bins_);
  append_positions_.resize(channels, 0);
  // Set normalization based on updated parameters & report status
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
  DistanceTable::DistRow dist(n_e_);
  DistanceTable::DisplRow displ(n_e_);
  for (int iw = 0; iw < walkers.size(); ++iw)
  {
    Real weight       = walkers[iw].get().Weight;
    ParticleSet& pset = psets[iw];
    const auto& dii(pset.getDistTableAA(d_aa_id_));
    for (int iat = 1; iat < dii.centers(); ++iat)
    {
      dii.evalRow(pset, iat, dist, displ, 0, iat);
      const int ig = pset.GroupID[iat];
      for (int j = 0; j < iat; ++j)
      {
        const Real r = dist[j];
        if (r < rmax_)
        {
          const int loc     = std::min(num_bins_ - 1, static_cast<int>(delta_inv_ * r));
          const int jg      = pset.GroupID[j];
          const int pair_id = pair_ids_[ig * num_species_ + jg];
          data_[pair_id * num_bins_ + loc] += weight * norm_factor_(pair_id, loc);
        }
      }
    }
    for (int k = 0; k < other_ids_.size(); ++k)
    {
      const auto& d1(pset.getDistTableAB(other_ids_[k]));
      const ParticleSet::ParticleIndex& gid(d1.get_origin().GroupID);
      int koff    = other_offsets_[k];
      for (int iat = 0; iat < d1.targets(); ++iat)
      {
        const auto& dist = d1.getDistRow(iat);
        for (int j = 0; j < d1.centers(); ++j)
        {
          const Real r = dist[j];
          if (r < rmax_)
          {
            int toff = (gid[j] + koff) * num_bins_;
            int loc  = std::min(num_bins_ - 1, static_cast<int>(delta_inv_ * r));
            data_[toff + loc] += weight * norm_factor_(gid[j] + koff, loc);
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
  std::fill(append_positions_.begin(), append_positions_.end(), 0);
  file.push(hdf_path{my_name_});
  std::vector<Real> edges(num_bins_ + 1);
  for (int i = 0; i <= num_bins_; ++i)
    edges[i] = i == num_bins_ ? rmax_ : i * delta_;
  for (const auto& prefix : gof_r_prefix_)
  {
    file.push(prefix);
    file.write(delta_, "delta");
    file.write(rmax_, "cutoff");
    file.write(edges, "bin_edges");
    file.pop();
  }
  file.pop();
}

void PairCorrelationEstimator::write(hdf_archive& file)
{
  file.push(hdf_path{my_name_});
  for (std::size_t channel = 0; channel < gof_r_prefix_.size(); ++channel)
  {
    file.push(gof_r_prefix_[channel]);
    std::copy_n(data_.begin() + channel * num_bins_, num_bins_, output_buffer_.begin());
    append_positions_[channel] = file.append(output_buffer_, "values", append_positions_[channel]);
    file.pop();
  }
  file.pop();
}

void PairCorrelationEstimator::set_norm_factor()
{
  norm_factor_.resize(pair_counts_.size(), num_bins_);
  for (int bin = 0; bin < num_bins_; ++bin)
  {
    const Real lower = bin * delta_;
    const Real upper = bin == num_bins_ - 1 ? rmax_ : (bin + 1) * delta_;
    const Real shell_volume = (4.0 * M_PI / 3) * (upper - lower) *
        (upper * upper + upper * lower + lower * lower);
    if (!qmcplusplus::isfinite(shell_volume) || shell_volume <= 0)
      throw UniformCommunicateError("PairCorrelation: shell volume is not representable");
    for (std::size_t channel = 0; channel < pair_counts_.size(); ++channel)
      norm_factor_(channel, bin) = pair_counts_[channel] > 0 ? volume_ / (pair_counts_[channel] * shell_volume) : 0;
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
