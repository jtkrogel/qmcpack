/////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
//
// Copyright (c) 2025 QMCPACK developers.
//
// File developed by: Ye Luo, yeluo@anl.gov, Argonne National Laboratory
//                    Jaron T. Krogel, krogeljt@ornl.gov, Oak Ridge National Laboratory
//                    Mark A. Berrill, berrillma@ornl.gov, Oak Ridge National Laboratory
//                    Peter W. Doak, doakpw@ornl.gov, Oak Ridge National Laboratory
//
// Some code refactored from: QMCHamiltonian/EnergyDensityEstimator.cpp (removed)
//////////////////////////////////////////////////////////////////////////////////////

#include "EnergyDensityEstimator.h"
#include <limits>
#include <string_view>

namespace qmcplusplus
{
const ParticleSet& NEEnergyDensityEstimator::getParticleSet(const PSPool& pool, const std::string& name)
{
  const auto found = pool.find(name);
  if (found == pool.end())
    throw UniformCommunicateError("EnergyDensity: particle set not found: " + name);
  return *found->second;
}

NEEnergyDensityEstimator::NEEnergyDensityEstimator(const EnergyDensityInput& input,
                                                   const PSPool& pool,
                                                   DataLocality locality)
    : OperatorEstBase(locality, input.get_name(), std::string(EnergyDensityInput::type_tag)),
      input_(input),
      dynamic_(getParticleSet(pool, input.get_dynamic())),
      geometry_(input.get_geometry(), dynamic_.getLattice())
{
  if (locality != DataLocality::crowd)
    throw UniformCommunicateError("EnergyDensity: only crowd accumulation is supported");

  if (!input.get_static().empty())
    fixed_ = &getParticleSet(pool, input.get_static());

  if (dynamic_.getSpeciesSet().size() != dynamic_.groups() || dynamic_.groups() == 0 ||
      (dynamic_.isSpinor() && dynamic_.groups() != 1))
    throw UniformCommunicateError("EnergyDensity: invalid dynamic species layout");
  if (fixed_ && fixed_->getSpeciesSet().size() != fixed_->groups())
    throw UniformCommunicateError("EnergyDensity: invalid fixed species layout");

  // Each field has one bin per voxel and one for particles outside the grid.
  field_stride_   = static_cast<std::size_t>(geometry_.parameters().npoints) + 1;
  species_stride_ = field_names.size() * field_stride_;
  ion_count_      = fixed_ ? fixed_->getTotalNum() : 0;

  // The reduction buffer also needs one entry for the total walker weight.
  const auto limit = static_cast<std::size_t>(std::numeric_limits<int>::max()) - 1;
  if (ion_count_ > limit || species_stride_ > (limit - ion_count_) / dynamic_.groups())
    throw UniformCommunicateError("EnergyDensity: grid arrays exceed supported reduction size");

  data_.resize(ionOffset() + ion_count_);
  setOutputParticles(dynamic_);
  requires_listener_ = true;
}

NEEnergyDensityEstimator::NEEnergyDensityEstimator(const EnergyDensityInput& input,
                                                   const PSPool& pool,
                                                   const QMCHamiltonian& hamiltonian)
    : NEEnergyDensityEstimator(input, pool)
{
  for (int i = 0; i < hamiltonian.size(); ++i)
  {
    const auto& component = *hamiltonian.getComponent(i);
    term_names_.push_back(component.getName());

    // NonLocalECPotential appends "Ion" to the listener name for its fixed-site share.
    ion_report_names_.push_back(component.getClassName() == "NonLocalECPotential" ? component.getName() + "Ion"
                                                                                  : component.getName());
  }
  term_presence_.resize(term_fields.size() * term_names_.size());
}

NEEnergyDensityEstimator::NEEnergyDensityEstimator(const NEEnergyDensityEstimator& other, DataLocality locality)
    : OperatorEstBase(other),
      input_(other.input_),
      dynamic_(other.dynamic_),
      fixed_(other.fixed_),
      geometry_(other.geometry_),
      field_stride_(other.field_stride_),
      species_stride_(other.species_stride_),
      ion_count_(other.ion_count_),
      term_names_(other.term_names_),
      ion_report_names_(other.ion_report_names_),
      term_presence_(other.term_presence_.size())
{
  data_locality_     = locality;
  requires_listener_ = true;
  data_.resize(other.data_.size());
}

void NEEnergyDensityEstimator::registerListeners(QMCHamiltonian& leader)
{
  ListenerVector<Real> kinetic("kinetic", getListener(kinetic_values_));
  QMCHamiltonian::mw_registerKineticListener(leader, kinetic);

  ListenerVector<Real> potential("potential", getListener(local_pot_values_));
  QMCHamiltonian::mw_registerLocalPotentialListener(leader, potential);

  if (fixed_)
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
                                                    std::vector<Vector<FullPrecReal>>& result,
                                                    const RefVector<MCPWalker>& walkers,
                                                    std::size_t particles)
{
  const std::size_t active = walkers.size();
  if (result.size() < active)
    result.resize(active);
  for (std::size_t walker = 0; walker < active; ++walker)
  {
    result[walker].resize(particles);
    std::fill(result[walker].begin(), result[walker].end(), 0);
  }

  // A component can be absent for the entire crowd. Once it reports for any
  // active walker, it must supply a complete row for every active walker.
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

        // Zero-weight walkers still need complete rows, but their energies can be undefined.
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

void NEEnergyDensityEstimator::recordActiveTerms(const CrowdEnergyValues<Real>& reports,
                                                 std::size_t active,
                                                 std::size_t field)
{
  // Only the fixed_potential field (index 2 in term_fields) uses ion report names.
  const auto& report_names = field == 2 ? ion_report_names_ : term_names_;
  for (std::size_t i = 0; i < report_names.size(); ++i)
  {
    const auto found = reports.find(report_names[i]);
    if (found != reports.end())
    {
      const auto& rows = found->second;
      if (std::any_of(rows.begin(), rows.begin() + std::min(active, rows.size()),
                      [](const auto& row) { return row.size() != 0; }))
        term_presence_[i * term_fields.size() + field] = 1;
    }
  }
}

void NEEnergyDensityEstimator::accumulate(const RefVector<MCPWalker>& walkers,
                                          const RefVector<ParticleSet>& psets,
                                          const RefVector<TrialWaveFunction>&,
                                          const RefVector<QMCHamiltonian>&,
                                          RandomBase<FullPrecReal>&)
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
    if (psets[walker].get().getTotalNum() != dynamic_.getTotalNum())
      throw std::runtime_error("EnergyDensity: dynamic particle population changed");
    const auto& measured = psets[walker].get();
    if (measured.groups() != dynamic_.groups() || measured.isSpinor() != dynamic_.isSpinor() ||
        measured.GroupID.size() != dynamic_.GroupID.size() ||
        !std::equal(measured.GroupID.begin(), measured.GroupID.end(), dynamic_.GroupID.begin()))
      throw std::runtime_error("EnergyDensity: dynamic species partition or spinor mode changed");

    const auto& current_cell = measured.getLattice();
    if (current_cell.SuperCellEnum != dynamic_.getLattice().SuperCellEnum)
      throw std::runtime_error("EnergyDensity: walker boundary mode differs from configured dynamic set");
    for (int d = 0; d < 3; ++d)
      if (current_cell.BoxBConds[d] != dynamic_.getLattice().BoxBConds[d])
        throw std::runtime_error("EnergyDensity: walker boundary axes differ from configured dynamic set");
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j)
        if (current_cell.R(i, j) != dynamic_.getLattice().R(i, j))
          throw std::runtime_error("EnergyDensity: walker simulation cell differs from configured dynamic set");
  }

  const auto bounds = [&]() {
    try
    {
      return geometry_.makeBounds();
    }
    catch (const UniformCommunicateError& error)
    {
      throw std::runtime_error(error.what());
    }
  }();

  // Sum the Hamiltonian contributions per particle before assigning particles to voxels.
  combineActiveReports(kinetic_values_, reduced_kinetic_, walkers, dynamic_.getTotalNum());
  combineActiveReports(local_pot_values_, reduced_potential_, walkers, dynamic_.getTotalNum());
  combineActiveReports(local_ion_pot_values_, reduced_ion_potential_, walkers, ion_count_);

  // A reported term can sum to zero, so track its presence from the listener rows.
  recordActiveTerms(kinetic_values_, walkers.size(), 0);
  recordActiveTerms(local_pot_values_, walkers.size(), 1);
  recordActiveTerms(local_ion_pot_values_, walkers.size(), 2);

  for (std::size_t walker = 0; walker < walkers.size(); ++walker)
  {
    evaluate(psets[walker], walkers[walker].get().Weight, walker, bounds);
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

void NEEnergyDensityEstimator::evaluate(const ParticleSet& particles,
                                        FullPrecReal weight,
                                        std::size_t walker,
                                        const RectilinearGrid::Bounds& bounds)
{
  if (weight == 0)
    return;

  // The last bin of each field collects particles outside the measurement grid.
  const auto outside = geometry_.parameters().npoints;
  for (int p = 0; p < particles.getTotalNum(); ++p)
  {
    const auto voxel = geometry_.index(RectilinearGrid::Position(particles.R[p]), bounds).value_or(outside);
    auto* weights   = data_.data() + particles.GroupID[p] * species_stride_;
    auto* kinetic   = weights + field_stride_;
    auto* potential = kinetic + field_stride_;
    weights[voxel] += weight;
    kinetic[voxel] += weight * reduced_kinetic_[walker][p];
    potential[voxel] += weight * reduced_potential_[walker][p];
  }

  // Keep fixed-site energies in particle order, independent of the grid.
  auto* ions = data_.data() + ionOffset();
  for (std::size_t i = 0; i < ion_count_; ++i)
    ions[i] += weight * reduced_ion_potential_[walker][i];
}

void NEEnergyDensityEstimator::collect(const RefVector<OperatorEstBase>& estimators)
{
  // Check all crowd layouts and counts before modifying the rank accumulator.
  auto collected_count = sample_count_;
  for (const OperatorEstBase& erased : estimators)
  {
    const auto& crowd = dynamic_cast<const NEEnergyDensityEstimator&>(erased);
    if (&dynamic_ != &crowd.dynamic_ || fixed_ != crowd.fixed_ ||
        geometry_.parameters().grid != crowd.geometry_.parameters().grid ||
        geometry_.lattice().R != crowd.geometry_.lattice().R || geometry_.corner() != crowd.geometry_.corner() ||
        geometry_.isFolded() != crowd.geometry_.isFolded() || term_names_ != crowd.term_names_)
      throw std::runtime_error("EnergyDensity: crowd measurement layout differs from rank layout");

    if (crowd.sample_count_ > std::numeric_limits<std::uint64_t>::max() - collected_count)
      throw std::runtime_error("EnergyDensity: crowd measurement count sum exceeds uint64 range");
    collected_count += crowd.sample_count_;
  }

  OperatorEstBase::collect(estimators);
  sample_count_ = collected_count;

  // A term is present on this rank if any crowd reported it.
  for (const OperatorEstBase& erased : estimators)
  {
    const auto& crowd = static_cast<const NEEnergyDensityEstimator&>(erased);
    for (std::size_t i = 0; i < term_presence_.size(); ++i)
      term_presence_[i] |= crowd.term_presence_[i];
  }
}

void NEEnergyDensityEstimator::packCounters(Counters& values) const
{
  values[0] = sample_count_;
  std::copy(term_presence_.begin(), term_presence_.end(), values.begin() + 1);
}

void NEEnergyDensityEstimator::unpackCounters(const Counters& values)
{
  sample_count_ = values[0];
  for (std::size_t i = 0; i < term_presence_.size(); ++i)
    term_presence_[i] = values[i + 1] != 0;
}

void NEEnergyDensityEstimator::zero()
{
  OperatorEstBase::zero();
  sample_count_ = 0;
  std::fill(term_presence_.begin(), term_presence_.end(), 0);
}

UPtr<OperatorEstBase> NEEnergyDensityEstimator::spawnCrowdClone() const
{
  return std::make_unique<NEEnergyDensityEstimator>(*this, data_locality_);
}

void NEEnergyDensityEstimator::registerOperatorEstimator(hdf_archive& file)
{
  // Bump when public paths, fields (required or optional), types, axes, encoding, units or conventions change.
  constexpr int schema_version = 0;
  const bool continuing        = validateOutputIdentity(file, schema_version);
  if (continuing)
  {
    geometry_.validateMetadata(file, my_name_, my_type_);
    validateFixedSpecies(file, fixed_);
    requireOutputField(file, "hamiltonian_term_count", static_cast<int>(term_names_.size()));
    for (std::size_t i = 0; i < term_names_.size(); ++i)
      requireOutputField(file, "hamiltonian_terms/" + std::to_string(i) + "/name", term_names_[i]);
  }

  // Each field occupies one contiguous array. Expose its final bin separately in HDF5.
  const int voxels = geometry_.parameters().npoints;
  h5desc_.clear();
  for (int group = 0; group < dynamic_.groups(); ++group)
  {
    const auto species = hdf_path("species") / std::to_string(group);
    for (std::size_t field = 0; field < field_names.size(); ++field)
    {
      const auto offset = group * species_stride_ + field * field_stride_;
      h5desc_.emplace_back(hdf_path(my_name_) / species / field_names[field]);
      h5desc_.back().set_dimensions({voxels}, offset);
      h5desc_.emplace_back(hdf_path(my_name_) / "outside" / species / field_names[field]);
      h5desc_.back().set_dimensions({1}, offset + voxels);
    }
  }

  // Fixed species occupy consecutive slices of the per-ion array.
  if (fixed_)
    for (int group = 0; group < fixed_->groups(); ++group)
      if (fixed_->groupsize(group) > 0)
      {
        h5desc_.emplace_back(hdf_path(my_name_) / "fixed_species" / std::to_string(group) / "potential");
        h5desc_.back().set_dimensions({fixed_->groupsize(group)}, ionOffset() + fixed_->first(group));
      }

  // On restart, the sample count and field histories must end at the same block.
  sample_cursor_ = 0;
  if (continuing)
  {
    std::vector<int> count_shape;
    const std::string path = my_name_ + "/variables/nsamples";
    const hsize_t blocks   = h5desc_.front().validateLayout(file);
    const bool has_count   = file.getShape<std::uint64_t>(path, count_shape);
    if ((has_count && (count_shape.size() != 2 || count_shape[1] != 1 || count_shape[0] != blocks)) ||
        (!has_count && blocks != 0))
      throw std::runtime_error("EnergyDensity: sample counts and measurement histories are out of sync");
  }

  writeVersionedMetadata(file, input_, schema_version, continuing, "cartesian_histogram");
  file.push(hdf_path(my_name_) / "output_metadata");
  writeEnergyMetadata(file, continuing);
  file.pop();
}

void NEEnergyDensityEstimator::writeEnergyMetadata(hdf_archive& file, bool continuing)
{
  geometry_.writeMetadata(file);
  for (const auto* field : field_names)
  {
    file.push(field, true);
    const bool weight = std::string_view(field) == "weight";
    file.write(std::string(weight ? "1" : "Ha"), "value_units");
    file.write(std::string(weight ? "1/Bohr^3" : "Ha/Bohr^3"), "density_units");
    file.pop();
  }

  file.write(std::string("voxel_integral"), "normalization");
  file.write(std::string("hamiltonian_per_particle_listeners"), "allocation");
  file.write(static_cast<int>(term_names_.size()), "hamiltonian_term_count");

  // Preserve flags from earlier runs. A new file starts with every term marked absent.
  written_terms_.assign(term_presence_.size(), false);
  for (std::size_t i = 0; i < term_names_.size(); ++i)
  {
    file.push(hdf_path("hamiltonian_terms") / std::to_string(i), true);
    file.write(term_names_[i], "name");
    if (!continuing)
      for (const auto* field : term_fields)
        writeInputBoolean(file, field, false);
    file.pop();
  }

  if (fixed_)
  {
    writeSpeciesMetadata(file, *fixed_, true);
    const auto bounds = geometry_.makeBounds();
    for (int group = 0; group < fixed_->groups(); ++group)
    {
      file.push(hdf_path("fixed_species") / std::to_string(group));
      file.write(std::string("Ha"), "value_units");

      // Use the same voxel lookup as for dynamic particles, with -1 for sites outside the grid.
      std::vector<int> grid_indices;
      for (int particle = fixed_->first(group); particle < fixed_->last(group); ++particle)
      {
        const auto index = geometry_.index(RectilinearGrid::Position(fixed_->R[particle]), bounds);
        grid_indices.push_back(index ? static_cast<int>(*index) : -1);
      }
      if (!grid_indices.empty())
        file.write(grid_indices, "grid_indices");
      file.pop();
    }
  }
}

void NEEnergyDensityEstimator::resumeOutput(hdf_archive& file)
{
  OperatorEstBase::resumeOutput(file);
  sample_cursor_ = ObservableHelper::getRecordCount(file, my_name_ + "/variables/nsamples");
}

void NEEnergyDensityEstimator::write(hdf_archive& file)
{
  OperatorEstBase::write(file);

  // Store the exact number of samples separately from the weighted fields.
  file.push(hdf_path(my_name_) / "variables", true);
  std::vector<std::uint64_t> count{sample_count_};
  sample_cursor_ = file.append(count, "nsamples", sample_cursor_);
  file.pop();

  // Write each flag once per run, even if the listener reports in every block.
  for (std::size_t i = 0; i < term_presence_.size(); ++i)
    if (term_presence_[i] && !written_terms_[i])
    {
      file.push(hdf_path(my_name_) / "output_metadata" / "hamiltonian_terms" / std::to_string(i / term_fields.size()));
      writeInputBoolean(file, term_fields[i % term_fields.size()], true);
      file.pop();
      written_terms_[i] = true;
    }
}
} // namespace qmcplusplus
