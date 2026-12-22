//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
// Copyright (c) 2026 QMCPACK developers.
//////////////////////////////////////////////////////////////////////////////////////
#include "EnergyDensityEstimator.h"
#include "NEReferencePoints.h"
#include "NESpaceGrid.h"
#include <limits>

namespace qmcplusplus
{
struct NEEnergyDensityEstimator::LegacyBackend
{
  std::vector<SpaceGridInput> inputs;
  std::unique_ptr<NEReferencePoints> references;
  UPtrVector<NESpaceGrid<FullPrecReal>> grids;
  ParticlePos positions;
  Matrix<FullPrecReal> particle_values;
  std::vector<bool> outside, grid_outside;
  LegacyBackend(const EnergyDensityInput& input, ParticleSet& dynamic, std::optional<ParticleSet>& ions)
      : inputs(input.get_space_grid_inputs())
  {
    RefVector<ParticleSet> sources;
    if (ions)
      sources.emplace_back(*ions);
    references = std::make_unique<NEReferencePoints>(input.get_ref_points_input(), dynamic, sources);
    const std::size_t count = dynamic.getTotalNum() + (ions && !input.get_ion_points() ? ions->getTotalNum() : 0);
    positions.resize(count);
    const int fields = 3 * (1 + (input.get_spin_resolved() ? dynamic.groups() : 0));
    particle_values.resize(count, fields);
    outside.resize(count);
    grid_outside.resize(count);
    for (auto& geometry : inputs)
      grids.push_back(std::make_unique<NESpaceGrid<FullPrecReal>>(geometry, references->get_points(), fields,
                                 dynamic.getLattice().SuperCellEnum != SUPERCELL_OPEN));
  }
};

const ParticleSet& NEEnergyDensityEstimator::getParticleSet(const PSPool& pool, const std::string& name)
{
  const auto found = pool.find(name);
  if (found == pool.end())
    throw UniformCommunicateError("EnergyDensity: particle set not found: " + name);
  return *found->second;
}
NEEnergyDensityEstimator::NEEnergyDensityEstimator(const EnergyDensityInput& input, const PSPool& pool,
                                                   DataLocality locality)
    : OperatorEstBase(locality, input.get_name(), std::string(EnergyDensityInput::type_tag)), input_(input),
      pset_dynamic_(getParticleSet(pool, input.get_dynamic())), dynamic_count_(pset_dynamic_.getTotalNum()),
      outside_union_(3)
{
  setParticleContext(pset_dynamic_.isSpinor());
  if (locality != DataLocality::crowd)
    throw UniformCommunicateError("EnergyDensity: only crowd accumulation is supported");
  if (!input.get_static().empty())
  {
    pset_static_.emplace(getParticleSet(pool, input.get_static()));
    ion_count_ = pset_static_->getTotalNum();
  }
  requires_listener_ = true;
  input_.resolveSpin(pset_dynamic_.isSpinor(), "EnergyDensity");
  if (pset_dynamic_.isSpinor() && pset_dynamic_.groups() != 1)
    throw UniformCommunicateError("EnergyDensity: spinor measurements require one electron species");
  if (input_.get_spin_resolved() && pset_dynamic_.getSpeciesSet().size() != pset_dynamic_.groups())
    throw UniformCommunicateError("EnergyDensity: resolved fields require dynamic species metadata");
  nfields_ = 3 * (1 + (input_.get_spin_resolved() ? pset_dynamic_.groups() : 0));
  outside_union_.resize(nfields_);
  constructBackend();
}
NEEnergyDensityEstimator::NEEnergyDensityEstimator(const NEEnergyDensityEstimator& other, DataLocality locality)
    : OperatorEstBase(other), input_(other.input_), pset_dynamic_(other.pset_dynamic_), pset_static_(other.pset_static_),
      nfields_(other.nfields_), dynamic_count_(other.dynamic_count_), ion_count_(other.ion_count_), outside_union_(other.nfields_)
{
  data_locality_ = locality;
  requires_listener_ = true;
  if (other.legacy_)
    legacy_ = std::make_unique<LegacyBackend>(input_, pset_dynamic_, pset_static_);
  else
    direct_grids_ = std::vector<DirectGrid>(other.direct_grids_);
  if (input_.get_ion_points())
    ion_values_.resize(ion_count_, 3);
}
NEEnergyDensityEstimator::~NEEnergyDensityEstimator() = default;

void NEEnergyDensityEstimator::constructBackend()
{
  if (input_.usesDirectGrids())
  {
    std::size_t projected = outside_union_.size() + (input_.get_ion_points() ? 3 * ion_count_ : 0);
    const auto limit = static_cast<std::size_t>(std::numeric_limits<int>::max()) - 1;
    if (projected >= limit)
      throw UniformCommunicateError("EnergyDensity: ion data exceeds supported reduction size");
    direct_grids_.reserve(input_.get_measurement_grids().size());
    for (const auto& geometry : input_.get_measurement_grids())
    {
      direct_grids_.emplace_back(geometry, pset_dynamic_.getLattice());
      const auto voxels = direct_grids_.back().geometry.parameters().npoints;
      if (projected > limit - nfields_ || voxels > (limit - projected - nfields_) / nfields_)
        throw UniformCommunicateError("EnergyDensity: grid arrays exceed supported reduction size");
      projected += nfields_ * voxels + nfields_;
    }
    for (auto& grid : direct_grids_)
    {
      grid.values.resize(grid.geometry.parameters().npoints, nfields_);
      grid.outside.resize(nfields_);
    }
  }
  else
    legacy_ = std::make_unique<LegacyBackend>(input_, pset_dynamic_, pset_static_);
  if (input_.get_ion_points())
    ion_values_.resize(ion_count_, 3);
  if (getFullDataSize() >= static_cast<std::size_t>(std::numeric_limits<int>::max()))
    throw UniformCommunicateError("EnergyDensity: accumulated grid data exceeds supported reduction size");
}

void NEEnergyDensityEstimator::registerListeners(QMCHamiltonian& leader)
{
  ListenerVector<Real> kinetic("kinetic", getListener(kinetic_values_));
  QMCHamiltonian::mw_registerKineticListener(leader, kinetic);
  ListenerVector<Real> potential("potential", getListener(local_pot_values_));
  QMCHamiltonian::mw_registerLocalPotentialListener(leader, potential);
  if (pset_static_)
  {
    ListenerVector<Real> ions("potential", getListener(local_ion_pot_values_));
    QMCHamiltonian::mw_registerLocalIonPotentialListener(leader, ions);
  }
}
ListenerVector<NEEnergyDensityEstimator::Real>::ReportingFunction NEEnergyDensityEstimator::getListener(
    CrowdEnergyValues<Real>& values)
{
  return [&values](int walker, const std::string& component, const Vector<Real>& report) {
    if (walker < 0)
      throw std::runtime_error("EnergyDensity: negative listener walker index");
    auto& rows = values[component];
    if (rows.size() <= static_cast<std::size_t>(walker))
      rows.resize(walker + 1);
    rows[walker] = report;
  };
}
void NEEnergyDensityEstimator::combineActiveReports(const CrowdEnergyValues<Real>& reports,
    std::vector<Vector<FullPrecReal>>& result, const RefVector<MCPWalker>& walkers, std::size_t particles)
{
  const std::size_t active = walkers.size();
  if (result.size() < active)
    result.resize(active);
  for (std::size_t walker = 0; walker < active; ++walker)
  {
    result[walker].resize(particles);
    std::fill(result[walker].begin(), result[walker].end(), 0);
  }
  for (const auto& [name, rows] : reports)
  {
    const bool present = std::any_of(rows.begin(), rows.begin() + std::min(active, rows.size()),
                                  [](const auto& row) { return row.size() != 0; });
    if (present)
    {
      if (rows.size() < active)
        throw std::runtime_error("EnergyDensity: incomplete active-walker reports from " + name);
      for (std::size_t walker = 0; walker < active; ++walker)
      {
        if (rows[walker].size() != particles)
          throw std::runtime_error("EnergyDensity: wrong particle count in active report from " + name);
        if (walkers[walker].get().Weight != 0)
          for (std::size_t particle = 0; particle < particles; ++particle)
          {
            const FullPrecReal value = rows[walker][particle];
            if (!qmcplusplus::isfinite(value) || !qmcplusplus::isfinite(result[walker][particle] + value))
              throw std::runtime_error("EnergyDensity: nonfinite active report from " + name);
            result[walker][particle] += value;
          }
      }
    }
  }
}
void NEEnergyDensityEstimator::prepareGrids()
{
  bool changed = !ion_bins_valid_;
  const auto& simulation = pset_dynamic_.getLattice();
  changed = changed || cached_boundary_mode_ != simulation.SuperCellEnum;
  for (int i = 0; i < 3; ++i)
  {
    changed = changed || cached_boundary_axes_[i] != simulation.BoxBConds[i];
    for (int j = 0; j < 3; ++j)
      changed = changed || cached_simulation_cell_(i, j) != simulation.R(i, j);
  }
  for (auto& grid : direct_grids_)
  {
    try { grid.bounds = grid.geometry.makeBounds(); }
    catch (const UniformCommunicateError& error) { throw std::runtime_error(error.what()); }
    if (changed && pset_static_ && !input_.get_ion_points())
    {
      grid.ion_bins.resize(ion_count_);
      for (std::size_t ion = 0; ion < ion_count_; ++ion)
        grid.ion_bins[ion] = grid.geometry.index(RectilinearGrid::Position(pset_static_->R[ion]), grid.bounds);
    }
  }
  cached_simulation_cell_ = simulation.R;
  cached_boundary_mode_ = simulation.SuperCellEnum;
  for (int d = 0; d < 3; ++d) cached_boundary_axes_[d] = simulation.BoxBConds[d];
  ion_bins_valid_ = true;
}
void NEEnergyDensityEstimator::accumulate(const RefVector<MCPWalker>& walkers, const RefVector<ParticleSet>& psets,
    const RefVector<TrialWaveFunction>&, const RefVector<QMCHamiltonian>&, RandomBase<FullPrecReal>&)
{
  validateWeights(walkers);
  if (walkers.size() != psets.size())
    throw std::runtime_error("EnergyDensity: walker and particle-set counts differ");
  if (walkers.size() > std::numeric_limits<std::uint64_t>::max() - sample_count_)
    throw std::runtime_error("EnergyDensity: local measurement count exceeds uint64 range");
  // Validate every known shape and geometry before consuming a report or
  // depositing a particle. Scratch reductions may change during validation;
  // the reports and persistent block sums remain intact on failure.
  for (std::size_t walker = 0; walker < walkers.size(); ++walker)
  {
    if (psets[walker].get().getTotalNum() != dynamic_count_)
      throw std::runtime_error("EnergyDensity: dynamic particle population changed");
    const auto& measured = psets[walker].get();
    if (measured.groups() != pset_dynamic_.groups() || measured.isSpinor() != pset_dynamic_.isSpinor() ||
        measured.GroupID.size() != pset_dynamic_.GroupID.size() ||
        !std::equal(measured.GroupID.begin(), measured.GroupID.end(), pset_dynamic_.GroupID.begin()))
      throw std::runtime_error("EnergyDensity: dynamic species partition or spinor mode changed");
    const auto& current_cell = measured.getLattice();
    if (current_cell.SuperCellEnum != pset_dynamic_.getLattice().SuperCellEnum)
      throw std::runtime_error("EnergyDensity: walker boundary mode differs from configured dynamic set");
    for (int d = 0; d < 3; ++d)
      if (current_cell.BoxBConds[d] != pset_dynamic_.getLattice().BoxBConds[d])
        throw std::runtime_error("EnergyDensity: walker boundary axes differ from configured dynamic set");
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j)
        if (current_cell.R(i, j) != pset_dynamic_.getLattice().R(i, j))
          throw std::runtime_error("EnergyDensity: walker simulation cell differs from configured dynamic set");
  }
  if (!legacy_)
    prepareGrids();
  combineActiveReports(kinetic_values_, reduced_kinetic_, walkers, dynamic_count_);
  combineActiveReports(local_pot_values_, reduced_potential_, walkers, dynamic_count_);
  combineActiveReports(local_ion_pot_values_, reduced_ion_potential_, walkers, ion_count_);
  for (std::size_t walker = 0; walker < walkers.size(); ++walker)
  {
    evaluate(psets[walker], walkers[walker], walker);
    walkers_weight_ += walkers[walker].get().Weight;
    ++sample_count_;
  }
  // Preserve capacity while invalidating every consumed and inactive row,
  // including undefined reports associated with a zero-weight state.
  for (auto* reports : {&kinetic_values_, &local_pot_values_, &local_ion_pot_values_})
    for (auto& [name, rows] : *reports)
      for (auto& row : rows)
        row.resize(0);
}
void NEEnergyDensityEstimator::deposit(const RectilinearGrid::Position& position,
    const std::array<FullPrecReal, 3>& values, std::optional<int> static_ion, int species)
{
  bool inside_any = false;
  for (auto& grid : direct_grids_)
  {
    const auto point = static_ion ? grid.ion_bins[*static_ion] : grid.geometry.index(position, grid.bounds);
    if (point)
    {
      inside_any = true;
      for (int field = 0; field < 3; ++field)
      {
        grid.values(*point, field) += values[field];
        if (input_.get_spin_resolved() && species >= 0)
          grid.values(*point, 3 + 3 * species + field) += values[field];
      }
    }
    else
      for (int field = 0; field < 3; ++field)
      {
        grid.outside[field] += values[field];
        if (input_.get_spin_resolved() && species >= 0)
          grid.outside[3 + 3 * species + field] += values[field];
      }
  }
  if (!inside_any)
    for (int field = 0; field < 3; ++field)
    {
      outside_union_[field] += values[field];
      if (input_.get_spin_resolved() && species >= 0)
        outside_union_[3 + 3 * species + field] += values[field];
    }
}
void NEEnergyDensityEstimator::evaluate(ParticleSet& particles, const MCPWalker& walker, int walker_index)
{
  const FullPrecReal weight = walker.Weight;
  if (!qmcplusplus::isfinite(weight) || weight < 0)
    throw std::runtime_error("EnergyDensity: walker weight must be finite and nonnegative");
  // Accumulate consumes listener reports and counts this measurement even when
  // the weight is zero. No undefined per-particle value should be multiplied by zero.
  if (weight == 0)
    return;
  auto dynamic_values = [&](std::size_t particle) {
    return std::array<FullPrecReal, 3>{{weight, weight * reduced_kinetic_[walker_index][particle],
                                             weight * reduced_potential_[walker_index][particle]}};
  };
  auto static_values = [&](std::size_t ion) {
    return std::array<FullPrecReal, 3>{{weight, 0, weight * reduced_ion_potential_[walker_index][ion]}};
  };
  if (!legacy_)
  {
    for (std::size_t particle = 0; particle < dynamic_count_; ++particle)
      deposit(RectilinearGrid::Position(particles.R[particle]), dynamic_values(particle), std::nullopt, particles.GroupID[particle]);
    if (!input_.get_ion_points() && pset_static_)
      for (std::size_t ion = 0; ion < ion_count_; ++ion)
        deposit(RectilinearGrid::Position(pset_static_->R[ion]), static_values(ion), ion);
  }
  else
  {
    legacy_->particle_values = 0;
    for (std::size_t particle = 0; particle < dynamic_count_; ++particle)
    {
      legacy_->positions[particle] = particles.R[particle];
      const auto values = dynamic_values(particle);
      std::copy(values.begin(), values.end(), legacy_->particle_values[particle]);
      if (input_.get_spin_resolved())
        std::copy(values.begin(), values.end(), legacy_->particle_values[particle] + 3 + 3 * particles.GroupID[particle]);
    }
    if (!input_.get_ion_points() && pset_static_)
      for (std::size_t ion = 0; ion < ion_count_; ++ion)
      {
        const auto row = dynamic_count_ + ion;
        legacy_->positions[row] = pset_static_->R[ion];
        const auto values = static_values(ion);
        std::copy(values.begin(), values.end(), legacy_->particle_values[row]);
      }
    if (particles.getLattice().SuperCellEnum != SUPERCELL_OPEN)
      particles.applyMinimumImage(legacy_->positions);
    std::fill(legacy_->outside.begin(), legacy_->outside.end(), true);
    for (auto& grid : legacy_->grids)
    {
      grid->accumulate(legacy_->positions, legacy_->particle_values, legacy_->grid_outside);
      for (std::size_t particle = 0; particle < legacy_->outside.size(); ++particle)
        legacy_->outside[particle] = legacy_->outside[particle] && legacy_->grid_outside[particle];
    }
    for (std::size_t particle = 0; particle < legacy_->outside.size(); ++particle)
      if (legacy_->outside[particle])
        for (int field = 0; field < nfields_; ++field)
          outside_union_[field] += legacy_->particle_values(particle, field);
  }
  if (input_.get_ion_points())
    for (std::size_t ion = 0; ion < ion_count_; ++ion)
    {
      const auto values = static_values(ion);
      for (int field = 0; field < 3; ++field)
        ion_values_(ion, field) += values[field];
    }
}

std::size_t NEEnergyDensityEstimator::getFullDataSize() const
{
  std::size_t size = outside_union_.size() + ion_values_.size();
  for (const auto& grid : direct_grids_)
    size += grid.values.size() + grid.outside.size();
  if (legacy_)
    for (const auto& grid : legacy_->grids)
      size += grid->getDataVector().size();
  return size;
}
void NEEnergyDensityEstimator::packData(PooledData<FullPrecReal>& buffer) const
{
  buffer.add(outside_union_.begin(), outside_union_.end());
  buffer.add(ion_values_.begin(), ion_values_.end());
  for (const auto& grid : direct_grids_)
  {
    buffer.add(grid.values.begin(), grid.values.end());
    buffer.add(grid.outside.begin(), grid.outside.end());
  }
  if (legacy_)
    for (const auto& grid : legacy_->grids)
      buffer.add(grid->getDataVector().begin(), grid->getDataVector().end());
}
void NEEnergyDensityEstimator::unpackData(PooledData<FullPrecReal>& buffer)
{
  buffer.get(outside_union_.begin(), outside_union_.end());
  buffer.get(ion_values_.begin(), ion_values_.end());
  for (auto& grid : direct_grids_)
  {
    buffer.get(grid.values.begin(), grid.values.end());
    buffer.get(grid.outside.begin(), grid.outside.end());
  }
  if (legacy_)
    for (auto& grid : legacy_->grids)
      buffer.get(grid->getDataVector().begin(), grid->getDataVector().end());
}
void NEEnergyDensityEstimator::collect(const RefVector<OperatorEstBase>& estimators)
{
  auto collected_count = sample_count_;
  for (const OperatorEstBase& erased : estimators)
  {
    const auto& crowd = dynamic_cast<const NEEnergyDensityEstimator&>(erased);
    if (nfields_ != crowd.nfields_ || bool(legacy_) != bool(crowd.legacy_) || direct_grids_.size() != crowd.direct_grids_.size() ||
        ion_values_.rows() != crowd.ion_values_.rows() || ion_values_.cols() != crowd.ion_values_.cols())
      throw std::runtime_error("EnergyDensity: crowd backend or ion shape differs from rank layout");
    for (std::size_t grid = 0; grid < direct_grids_.size(); ++grid)
    {
      if (direct_grids_[grid].name != crowd.direct_grids_[grid].name ||
          direct_grids_[grid].values.rows() != crowd.direct_grids_[grid].values.rows())
        throw std::runtime_error("EnergyDensity: crowd measurement grid differs from rank layout");
      for (int d = 0; d < 3; ++d)
        if (direct_grids_[grid].geometry.parameters().grid[d] != crowd.direct_grids_[grid].geometry.parameters().grid[d])
          throw std::runtime_error("EnergyDensity: crowd grid dimensions differ from rank layout");
    }
    if (legacy_)
    {
      if (legacy_->grids.size() != crowd.legacy_->grids.size())
        throw std::runtime_error("EnergyDensity: crowd compatibility grid count differs from rank layout");
      for (std::size_t grid = 0; grid < legacy_->grids.size(); ++grid)
        if (legacy_->grids[grid]->getDataVector().size() != crowd.legacy_->grids[grid]->getDataVector().size())
          throw std::runtime_error("EnergyDensity: crowd compatibility grid shape differs from rank layout");
    }
    if (crowd.sample_count_ > std::numeric_limits<std::uint64_t>::max() - collected_count)
      throw std::runtime_error("EnergyDensity: crowd measurement count sum exceeds uint64 range");
    collected_count += crowd.sample_count_;
  }
  const auto add = [](auto& destination, const auto& source) {
    auto* output = destination.data(); const auto* input = source.data();
    for (std::size_t i = 0; i < destination.size(); ++i) output[i] += input[i];
  };
  for (OperatorEstBase& erased : estimators)
  {
    const auto& crowd = dynamic_cast<NEEnergyDensityEstimator&>(erased);
    add(outside_union_, crowd.outside_union_);
    add(ion_values_, crowd.ion_values_);
    for (std::size_t i = 0; i < direct_grids_.size(); ++i)
    {
      add(direct_grids_[i].values, crowd.direct_grids_[i].values);
      add(direct_grids_[i].outside, crowd.direct_grids_[i].outside);
    }
    if (legacy_)
      for (std::size_t i = 0; i < legacy_->grids.size(); ++i)
      {
        auto& destination = legacy_->grids[i]->getDataVector();
        const auto& source = crowd.legacy_->grids[i]->getDataVector();
        for (std::size_t element = 0; element < destination.size(); ++element)
          destination[element] += source[element];
      }
    walkers_weight_ += crowd.walkers_weight_;
  }
  sample_count_ = collected_count;
}
void NEEnergyDensityEstimator::normalize(FullPrecReal inverse_weight)
{
  for (auto& value : outside_union_) value *= inverse_weight;
  for (auto& value : ion_values_) value *= inverse_weight;
  for (auto& grid : direct_grids_)
  {
    for (auto& value : grid.values) value *= inverse_weight;
    for (auto& value : grid.outside) value *= inverse_weight;
  }
  if (legacy_)
    for (auto& grid : legacy_->grids)
      grid->normalize(inverse_weight);
}
void NEEnergyDensityEstimator::zero()
{
  OperatorEstBase::zero();
  outside_union_ = 0;
  ion_values_ = 0;
  sample_count_ = 0;
  for (auto& grid : direct_grids_)
  {
    grid.values = 0;
    grid.outside = 0;
  }
  if (legacy_)
    for (auto& grid : legacy_->grids)
      grid->zero();
}
UPtr<OperatorEstBase> NEEnergyDensityEstimator::spawnCrowdClone() const
{
  return std::make_unique<NEEnergyDensityEstimator>(*this, data_locality_);
}
RefVector<NESpaceGrid<NEEnergyDensityEstimator::FullPrecReal>> NEEnergyDensityEstimator::getSpaceGrids()
{
  return legacy_ ? convertUPtrToRefVector(legacy_->grids) : RefVector<NESpaceGrid<FullPrecReal>>{};
}

void NEEnergyDensityEstimator::registerOperatorEstimator(hdf_archive& file)
{
  append_positions_.fill(0);
  file.push(my_name_, true);
  writeMetadata(file, input_);
  auto spin_treatment = input_.get_spin_treatment();
  file.write(spin_treatment, "spin_treatment");
  std::string backend = legacy_ ? "spacegrid_compatibility" : "rectilinear";
  std::vector<std::string> fields{"W", "T", "V"};
  std::string normalization = "weighted mean per voxel: W=count, T=kinetic Hartree, V=potential Hartree; folded fields remain extensive";
  if (input_.get_spin_resolved())
    for (const auto& species : pset_dynamic_.getSpeciesSet().speciesName)
      for (const auto& field : {"W", "T", "V"})
        fields.push_back(species + "_" + field);
  std::string allocation = "electron fields inherit Hamiltonian per-particle listeners: equal electron/ion shares for source-ion pair terms including Coulomb and ECP/SOC, and electronic-only one-body terms on their electron; ionic listener shares remain ionic and are excluded from electron species fields";
  file.write(allocation, "species_energy_allocation");
  file.write(backend, "backend");
  file.write(fields, "fields");
  file.write(normalization, "normalization");
  file.push("variables", true);
  auto particles = dynamic_count_ + (input_.get_ion_points() ? 0 : ion_count_);
  auto grids = legacy_ ? legacy_->grids.size() : direct_grids_.size();
  file.write(particles, "nparticles");
  file.write(ion_count_, "nions");
  file.write(grids, "nspacegrids");
  if (pset_static_)
  {
    Matrix<FullPrecReal> positions(ion_count_, 3);
    for (std::size_t ion = 0; ion < ion_count_; ++ion)
      for (int d = 0; d < 3; ++d)
        positions(ion, d) = pset_static_->R[ion][d];
    file.write(positions, "ion_positions");
  }
  file.pop();
  if (legacy_)
  {
    legacy_->references->write(file);
    for (std::size_t i = 0; i < legacy_->grids.size(); ++i)
      legacy_->grids[i]->registerGrid(file, i);
  }
  else
  {
    file.push("grids", true);
    for (auto& grid : direct_grids_)
    {
      grid.append.fill(0);
      file.push(grid.name, true);
      auto cell = grid.geometry.lattice();
      auto corner = grid.geometry.corner();
      auto shape = grid.geometry.parameters().grid;
      std::string frame = grid.geometry.hasCustomCell() && !grid.geometry.isFolded() ? "fixed Cartesian" : "simulation reduced coordinates";
      std::string role = "cell and corner are the reference geometry at registration; reduced-coordinate bins co-move with simulation-cell changes";
      const FullPrecReal voxel_volume = std::abs(cell.Volume) / grid.geometry.parameters().npoints;
      file.write(cell.R, "cell");
      file.write(corner, "corner");
      file.write(shape, "grid");
      file.write(frame, "coordinate_frame");
      file.write(role, "geometry_role");
      file.write(voxel_volume, "reference_voxel_volume");
      file.pop();
    }
    file.pop();
  }
  file.pop();
}
void NEEnergyDensityEstimator::resumeOutput(hdf_archive& file)
{
  file.push(my_name_);
  append_positions_[0] = ObservableHelper::getRecordCount(file, "outside/value");
  append_positions_[1] = ion_values_.size() ? ObservableHelper::getRecordCount(file, "ions/value") : 0;
  append_positions_[2] = ObservableHelper::getRecordCount(file, "variables/nsamples");
  if (legacy_)
    for (auto& grid : legacy_->grids)
      grid->resumeOutput(file);
  else
  {
    file.push("grids");
    for (auto& grid : direct_grids_)
    {
      file.push(grid.name);
      grid.append[0] = ObservableHelper::getRecordCount(file, "value");
      grid.append[1] = ObservableHelper::getRecordCount(file, "outside");
      file.pop();
    }
    file.pop();
  }
  file.pop();
}

void NEEnergyDensityEstimator::write(hdf_archive& file)
{
  file.push(my_name_);
  file.push("outside", true);
  append_positions_[0] = file.append(outside_union_, "value", append_positions_[0]);
  file.pop();
  if (ion_values_.size())
  {
    file.push("ions", true);
    append_positions_[1] = file.append(ion_values_, "value", append_positions_[1]);
    file.pop();
  }
  file.push("variables");
  std::vector<std::uint64_t> count{sample_count_};
  append_positions_[2] = file.append(count, "nsamples", append_positions_[2]);
  file.pop();
  if (legacy_)
    for (auto& grid : legacy_->grids)
      grid->write(file);
  else
  {
    file.push("grids");
    for (auto& grid : direct_grids_)
    {
      file.push(grid.name);
      grid.append[0] = file.append(grid.values, "value", grid.append[0]);
      grid.append[1] = file.append(grid.outside, "outside", grid.append[1]);
      file.pop();
    }
    file.pop();
  }
  file.pop();
}
} // namespace qmcplusplus
