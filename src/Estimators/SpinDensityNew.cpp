//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
//
// Copyright (c) 2020 QMCPACK developers.
//
// File developed by: Peter Doak, doakpw@ornl.gov, Oak Ridge National Laboratory
//
// File refactored from: SpinDensity.cpp
//////////////////////////////////////////////////////////////////////////////////////


#include "SpinDensityNew.h"
#include "Particle/SpeciesSet.h"
#include <numeric>
#include <limits>

namespace qmcplusplus
{
SpinDensityNew::SpinDensityNew(SpinDensityInput&& input, const ParticleSet& particles, DataLocality locality)
    : SpinDensityNew(std::move(input), particles.getLattice(), particles.getSpeciesSet(), locality)
{
  if (particles.isSpinor())
    throw UniformCommunicateError("SpinDensity: spinor wavefunctions are unsupported");
  setOutputParticles(particles);
}

SpinDensityNew::SpinDensityNew(SpinDensityInput&& input,
                               const Lattice& simulation,
                               const SpeciesSet& species,
                               DataLocality locality)
    : OperatorEstBase(locality, input.get_name(), std::string(SpinDensityInput::type_tag)),
      input_(std::move(input)),
      species_(species),
      species_size_(getSpeciesSize(species)),
      grid_(input_, simulation),
      full_data_size_(checkedDataSize(species, grid_)),
      sparse_limit_(full_data_size_ * sizeof(Real) / sizeof(Entry))
{
  if (input_.get_save_memory() && locality == DataLocality::crowd)
    data_locality_ = DataLocality::rank;
  if (data_locality_ != DataLocality::queue)
    data_.resize(getFullDataSize());
  if (input_.get_write_report())
    app_log() << "SpinDensity " << my_name_ << ": grid " << grid_.parameters().grid << ", " << species_.size()
              << " species; sparse crowds=" << (data_locality_ == DataLocality::rank) << '\n';
}

SpinDensityNew::SpinDensityNew(const SpinDensityNew& other, DataLocality locality)
    : OperatorEstBase(other),
      input_(other.input_),
      species_(other.species_),
      species_size_(other.species_size_),
      grid_(other.grid_),
      full_data_size_(other.full_data_size_),
      sparse_limit_(other.sparse_limit_)
{
  data_locality_ = locality;
  if (locality != DataLocality::queue)
    data_.resize(getFullDataSize());
}

std::vector<int> SpinDensityNew::getSpeciesSize(const SpeciesSet& species)
{
  const int attribute = species.findAttribute("membersize");
  if (attribute < 0)
    throw UniformCommunicateError("SpinDensity: species require membersize");
  std::vector<int> sizes;
  std::size_t total = 0;
  for (int s = 0; s < species.size(); ++s)
  {
    const double size = species(attribute, s);
    if (!qmcplusplus::isfinite(size) || size < 0 || size > std::numeric_limits<int>::max() || size != std::trunc(size))
      throw UniformCommunicateError("SpinDensity: species population must be a nonnegative integer");
    total += static_cast<std::size_t>(size);
    if (total > static_cast<std::size_t>(std::numeric_limits<int>::max()))
      throw UniformCommunicateError("SpinDensity: total particle count exceeds supported range");
    sizes.push_back(static_cast<int>(size));
  }
  return sizes;
}

std::size_t SpinDensityNew::checkedDataSize(const SpeciesSet& species, const RectilinearGrid& grid)
{
  if (static_cast<std::size_t>(species.size()) >
      static_cast<std::size_t>(std::numeric_limits<int>::max()) / grid.parameters().npoints)
    throw UniformCommunicateError("SpinDensity: data size exceeds supported output dimensions");
  return species.size() * grid.parameters().npoints;
}

std::unique_ptr<OperatorEstBase> SpinDensityNew::spawnCrowdClone() const
{
  return std::make_unique<SpinDensityNew>(*this,
                                          data_locality_ == DataLocality::rank ? DataLocality::queue : data_locality_);
}

void SpinDensityNew::startBlock(int steps)
{
  if (data_locality_ == DataLocality::queue && !dense_queue_)
  {
    const std::size_t particles = std::accumulate(species_size_.begin(), species_size_.end(), std::size_t(0));
    const std::size_t limit     = sparse_limit_;
    const std::size_t reserve   = steps > 0 ? std::min(limit, particles * static_cast<std::size_t>(steps)) : 0;
    queue_.reserve(std::min(reserve, std::size_t(4096)));
  }
}

void SpinDensityNew::accumulate(const RefVector<MCPWalker>& walkers,
                                const RefVector<ParticleSet>& psets,
                                const RefVector<TrialWaveFunction>&,
                                const RefVector<QMCHamiltonian>&,
                                RandomBase<FullPrecRealType>&)
{
  validateWeights(walkers);
  if (walkers.size() != psets.size())
    throw std::runtime_error("SpinDensity: walker and particle-set counts differ");
  if (data_locality_ != DataLocality::crowd && data_locality_ != DataLocality::queue)
    throw std::runtime_error("SpinDensity: accumulation requires a crowd clone");
  const auto bounds = [&]() {
    try
    {
      return grid_.makeBounds();
    }
    catch (const UniformCommunicateError& error)
    {
      throw std::runtime_error(error.what());
    }
  }();
  const auto voxels            = grid_.parameters().npoints;
  const int expected_particles = std::accumulate(species_size_.begin(), species_size_.end(), 0);
  for (std::size_t iw = 0; iw < walkers.size(); ++iw)
  {
    const auto& particles = psets[iw].get();
    const auto weight     = walkers[iw].get().Weight;
    if (weight == 0)
      continue;
    if (particles.isSpinor())
      throw std::runtime_error("SpinDensity: spinor wavefunctions are unsupported");
    if (particles.getTotalNum() != expected_particles)
      throw std::runtime_error("SpinDensity: particle population differs from configured species");
    if (particles.groups() != species_size_.size())
      throw std::runtime_error("SpinDensity: particle species layout changed");
    for (int species = 0; species < species_size_.size(); ++species)
      if (particles.groupsize(species) != species_size_[species])
        throw std::runtime_error("SpinDensity: particle species populations changed");
    walkers_weight_ += weight;
    int particle = 0;
    for (int species = 0; species < species_size_.size(); ++species)
      for (int i = 0; i < species_size_[species]; ++i, ++particle)
        if (const auto point = grid_.index(RectilinearGrid::Position(particles.R[particle]), bounds))
          accumulateToData(species * voxels + *point, weight);
  }
}

void SpinDensityNew::accumulateToData(std::size_t point, FullPrecRealType weight)
{
  if (data_locality_ == DataLocality::queue && !dense_queue_)
  {
    const std::size_t limit = sparse_limit_;
    if (queue_.size() < limit)
    {
      if (queue_.size() == queue_.capacity())
        queue_.reserve(std::min(limit, std::max(std::size_t(1), 2 * queue_.capacity())));
      queue_.push_back({point, weight});
      return;
    }
    // Sparse traffic is no longer smaller than a dense histogram. Convert once,
    // retaining the dense allocation for later blocks and releasing the queue.
    data_.resize(getFullDataSize(), 0);
    for (const auto& entry : queue_)
      data_[entry.point] += entry.weight;
    std::vector<Entry>().swap(queue_);
    dense_queue_ = true;
  }
  data_[point] += weight;
}

void SpinDensityNew::collect(const RefVector<OperatorEstBase>& estimators)
{
  if (data_locality_ == DataLocality::crowd)
  {
    OperatorEstBase::collect(estimators);
    return;
  }
  if (data_locality_ != DataLocality::rank)
    throw std::runtime_error("SpinDensity: collection requires a rank or dense estimator");
  for (OperatorEstBase& erased : estimators)
  {
    auto& crowd = dynamic_cast<SpinDensityNew&>(erased);
    if (crowd.dense_queue_)
      for (std::size_t i = 0; i < data_.size(); ++i)
        data_[i] += crowd.data_[i];
    else
      for (const auto& entry : crowd.queue_)
        data_[entry.point] += entry.weight;
    // A walker contributes once, including walkers entirely outside the cell.
    walkers_weight_ += crowd.walkers_weight_;
  }
}

void SpinDensityNew::zero()
{
  if (data_locality_ == DataLocality::queue && dense_queue_)
  {
    std::fill(data_.begin(), data_.end(), 0);
    walkers_weight_ = 0;
  }
  else
    OperatorEstBase::zero();
  queue_.clear();
}

void SpinDensityNew::registerOperatorEstimator(hdf_archive& file)
{
  // Bump when public paths, fields (required or optional), types, axes, encoding, units or conventions change.
  constexpr int schema_version = 1; // Twist metadata uses a fixed float64 storage type.
  const auto existing_version  = validateOutputIdentity(file, schema_version, 0);
  const auto& parameters       = grid_.parameters();
  if (existing_version.has_value())
    grid_.validateMetadata(file, my_name_, my_type_);

  h5desc_.clear();
  for (int species = 0; species < species_.size(); ++species)
  {
    h5desc_.emplace_back(hdf_path(my_name_) / "species" / std::to_string(species));
    h5desc_.back().set_dimensions({static_cast<int>(parameters.npoints)}, species * parameters.npoints);
  }
  writeVersionedMetadata(file, input_, schema_version, existing_version, "cartesian_histogram");
  file.push(hdf_path(my_name_) / "output_metadata");
  grid_.writeMetadata(file);
  if (!output_particles_)
  {
    file.push("species", true);
    for (int species = 0; species < species_.size(); ++species)
    {
      file.push(std::to_string(species), true);
      writeSpeciesProperties(file, species_, species, species_size_[species]);
      file.pop();
    }
    file.pop();
  }
  file.write(std::string("1"), "value_units");
  file.write(std::string("1/Bohr^3"), "density_units");
  file.write(std::string("voxel_integral"), "normalization");
  file.pop();
}
} // namespace qmcplusplus
