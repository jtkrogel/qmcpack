//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
// Copyright (c) 2026 QMCPACK developers.
//////////////////////////////////////////////////////////////////////////////////////
#include "OneBodyDensityMatrices.h"
#include "OneBodyDensityMatrixSourceNormalization.h"
#include "OneBodyDensityMatrixManifest.h"
#ifndef QMC_COMPLEX
#include "QMCWaveFunctions/BsplineFactory/SplineC2R.h"
#endif
#include "QMCWaveFunctions/TrialWaveFunction.h"
#include "OneBodyDensityMatrixContraction.h"
#include "Concurrency/OpenMP.h"
#include "CPU/math.hpp"
#include "Particle/DistanceTable.h"
#include "Message/CommOperators.h"
#include <sstream>
#include <iomanip>
#include <locale>
#include <numeric>
#include <set>

namespace qmcplusplus
{
namespace
{
size_t checkedProduct(size_t a, size_t b)
{
  if (b && a > static_cast<size_t>(std::numeric_limits<int>::max()) / b)
    throw UniformCommunicateError("OneBodyDensityMatrices: array extent exceeds supported integer range");
  return a * b;
}
std::vector<std::unique_ptr<SPOSet>> cloneSPOSets(const SPOSet::SPOMap& spomap,
                                               const std::vector<std::string>& names)
{
  std::vector<std::unique_ptr<SPOSet>> result;
  size_t size = 0;
  for (const auto& name : names)
  {
    const auto found = spomap.find(name);
    if (found == spomap.end())
      throw UniformCommunicateError("OneBodyDensityMatrices: unknown SPOSet " + name);
    const auto count = found->second->getOrbitalSetSize();
    if (count <= 0 || size > static_cast<size_t>(std::numeric_limits<int>::max()) - count)
      throw UniformCommunicateError("OneBodyDensityMatrices: invalid composite basis size");
    size += count;
    result.emplace_back(found->second->makeClone());
  }
  return result;
}

void validateCompletedPairCell(const orbital_provenance::Function& function,
                               const OrbitalProvenance& info, const Lattice& lattice)
{
  if (function.expansion.empty())
    throw std::runtime_error("1RDM basis: omitted contributor has no source");
  const auto& source = info.sources[function.expansion.front().source];
  if (!source.defining_cell || !source.reduced_k)
    throw std::runtime_error("1RDM basis: omitted contributor has no primitive cell/k-point");
  orbital_provenance::volume(*source.defining_cell);
  Lattice primitive;
  for (int i = 0; i < OHMMS_DIM; ++i)
    for (int j = 0; j < OHMMS_DIM; ++j)
      primitive.R(i, j) = (*source.defining_cell)[3 * i + j];
  primitive.BoxBConds = 1;
  primitive.reset();
  // A primitive translation acts on psi^2 with phase exp(4*pi*i*k).
  // Its cell integral vanishes in a commensurate simulation torus when this
  // phase is nontrivial and psi^2 is periodic on every simulation translation.
  // Therefore Re and Im have equal norms, without spatial quadrature.
  for (int i = 0; i < OHMMS_DIM; ++i)
  {
    if (!lattice.BoxBConds[i])
      throw std::runtime_error("1RDM basis: C2R partner completion requires periodic boundaries");
    const auto translation = primitive.toUnit(TinyVector<QMCTraits::FullPrecRealType, OHMMS_DIM>(
        lattice.R(i, 0), lattice.R(i, 1), lattice.R(i, 2)));
    double twice_phase = 0;
    for (int j = 0; j < OHMMS_DIM; ++j)
    {
      if (std::abs(translation[j] - std::round(translation[j])) > 1e-8)
        throw std::runtime_error("1RDM basis: primitive and simulation cells are not commensurate");
      twice_phase += 2 * translation[j] * (*source.reduced_k)[j];
    }
    if (std::abs(twice_phase - std::round(twice_phase)) > 1e-8)
      throw std::runtime_error("1RDM basis: omitted real partner does not define a periodic squared function");
  }
}

bool supportsCompletedPair(const SPOSet& component)
{
#ifndef QMC_COMPLEX
  return !component.isOMPoffload() &&
      (typeid(component) == typeid(SplineC2R<float>) || typeid(component) == typeid(SplineC2R<double>));
#else
  return false;
#endif
}
}
OneBodyDensityMatrices::Timers::Timers()
    : eval(createGlobalTimer("OneBodyDensityMatrixEval", timer_level_fine)),
      sampling(createGlobalTimer("OneBodyDensityMatrixGenSamples", timer_level_fine)),
      sample_basis(createGlobalTimer("OneBodyDensityMatrixGenSampleBasis", timer_level_fine)),
      ratios(createGlobalTimer("OneBodyDensityMatrixGenSampleRatios", timer_level_fine)),
      particle_basis(createGlobalTimer("OneBodyDensityMatrixGenParticleBasis", timer_level_fine)),
      products(createGlobalTimer("OneBodyDensityMatrixMatrixProducts", timer_level_fine)),
      accumulate(createGlobalTimer("OneBodyDensityMatrixAccumulate", timer_level_fine))
{}
OneBodyDensityMatrices::Basis::Basis(const SPOMap& spomap, const std::vector<std::string>& spo_names,
                                    int particle, size_t tile)
    : functions("OneBodyDensityMatrices::basis", cloneSPOSets(spomap, spo_names)),
      names(spo_names), representative(particle)
{
  if (size() == 0)
    throw UniformCommunicateError("OneBodyDensityMatrices: empty basis");

  checkedProduct(size(), tile);
  values.resize(size());
  gradients.resize(size());
  laplacians.resize(size());
  spin_gradients.resize(size());
  norms.resize(size());
  proposal_norms.resize(size());

}
void OneBodyDensityMatrices::Basis::evaluate(ParticleSet& particles, const Position& r, Real spin,
                                            bool spinor, bool derivatives, int particle)
{
  const int p = particle < 0 ? representative : particle;
  const QMCTraits::PosType displacement = QMCTraits::PosType(r) - particles.R[p];
  if (spinor)
    particles.makeMoveWithSpin(p, displacement, spin - particles.spins[p]);
  else
    particles.makeMove(p, displacement);
  if (!component_evaluation_sizes.empty())
  {
    const auto evaluate_component = [&](SPOSet& component, std::size_t offset, std::size_t count) {
      SPOSet::ValueVector v(values.data() + offset, count);
      if (derivatives)
      {
        SPOSet::GradVector g(gradients.data() + offset, count);
        SPOSet::ValueVector l(laplacians.data() + offset, count);
        if (spinor)
        {
          SPOSet::ValueVector ds(spin_gradients.data() + offset, count);
          component.evaluateVGL_spin(particles, p, v, g, l, ds);
        }
        else
          component.evaluateVGL(particles, p, v, g, l);
      }
      else
        component.evaluateValue(particles, p, v);
    };
    std::size_t offset = 0;
    for (std::size_t c = 0; c < functions.components.size(); ++c)
    {
      const auto count = component_evaluation_sizes[c];
      SPOSet* auxiliary = imaginary_components.empty() ? nullptr : imaginary_components[c].functions.get();
      const std::size_t extra = auxiliary ? auxiliary->getOrbitalSetSize() : 0;
      auto& primary = primary_measurement_components.empty() ||
              !primary_measurement_components[c].functions ?
          *functions.components[c] : *primary_measurement_components[c].functions;
      evaluate_component(primary, offset, count - extra);
      if (auxiliary)
        evaluate_component(*auxiliary, offset + count - extra, extra);
      offset += count;
    }
  }
  else if (derivatives)
  {
    if (spinor)
      functions.evaluateVGL_spin(particles, p, values, gradients, laplacians, spin_gradients);
    else
      functions.evaluateVGL(particles, p, values, gradients, laplacians);
  }
  else
    functions.evaluateValue(particles, p, values);
  particles.rejectMove(p);
  if (construction && construction->reconstructed())
  {
    static auto& timer = createGlobalTimer("OneBodyDensityMatrixReconstructBasis", timer_level_fine);
    ScopedTimer measured(timer);
    for (std::size_t b = 0; b < size(); ++b)
    {
      transformed_values[b] = construction->evaluate(b, values);
      if (derivatives)
      {
        transformed_gradients[b].fill(MeasurementComplex(0));
        transformed_spin_gradients[b] = 0;
        for (const auto& term : construction->row(b))
        {
          for (int d = 0; d < OHMMS_DIM; ++d)
            transformed_gradients[b][d] += term.coefficient * MeasurementComplex(gradients[term.contributor][d]);
          if (spinor)
            transformed_spin_gradients[b] += term.coefficient * MeasurementComplex(spin_gradients[term.contributor]);
        }
      }
    }
  }
}

namespace
{
void agreeReferenceContext(ParticleSet& particles, Communicate* comm);
void validateReferenceDefinition(const ParticleSet& particles, Communicate* comm);
}

OneBodyDensityMatrices::OneBodyDensityMatrices(OneBodyDensityMatricesInput&& input, const Lattice& lattice,
                                               const SpeciesSet& species, const SPOMap& spomap,
                                               const ParticleSet& particles, Communicate* comm)
    : OperatorEstBase(DataLocality::crowd, input.get_name(), std::string(OneBodyDensityMatricesInput::type_tag)),
      input_(std::move(input)), lattice_(lattice), species_(species), is_spinor_(particles.isSpinor())
{
  setOutputParticles(particles);
  // Check rank-varying configuration before any local validation can throw
  // while another rank is entering a reference broadcast.
  validateReferenceDefinition(particles, comm);
  if (comm)
  {
    // Agree branch-controlling inputs before any rank enters source or numerical
    // normalization collectives. This concerns live setup, not restart basis identity.
    std::vector<Real> controls{Real(input_.get_normalization() == OneBodyDensityMatricesInput::Normalization::NUMERICAL),
      Real(input_.get_check_normalization()),Real(input_.get_kpoint_resolved()),Real(lattice_.getExplicitlyDefined()),
      Real(input_.get_normalization_points()),input_.get_normalization_tolerance(),input_.get_scale(),
      Real(input_.get_integrator()),Real(input_.has_integrator()),input_.get_density_fraction(),
      Real(input_.has_density_fraction()),Real(lattice_.BoxBConds[0]),Real(lattice_.BoxBConds[1]),Real(lattice_.BoxBConds[2])};
    auto root_controls = controls;
    comm->bcast(root_controls.data(),static_cast<int>(root_controls.size()));
    int mismatch = controls != root_controls;
    comm->allreduce(mismatch);
    if (mismatch)
      throw UniformCommunicateError("OneBodyDensityMatrices: normalization controls/cell definition differ across MPI ranks");
  }
  int periodic_axes=0;
  for(int d=0;d<3;++d) periodic_axes+=lattice_.BoxBConds[d]!=0;
  if(periodic_axes!=0 && periodic_axes!=3)
    throw UniformCommunicateError("OneBodyDensityMatrices: mixed periodic/open boundaries are unsupported");
  input_.resolveBoundary(periodic_axes==3);
  density_fraction_=input_.get_density_fraction();
  all_space_density_=periodic_axes==0 && input_.get_integrator()==Integrator::DENSITY;
  if(periodic_axes==0 && !all_space_density_ && !lattice_.getExplicitlyDefined())
    throw UniformCommunicateError("OneBodyDensityMatrices: OBC uniform/grid integration requires an explicitly defined cell/window");
  input_.resolveSpin(is_spinor_, "OneBodyDensityMatrices");
  if (particles.getTotalNum() <= 0 || species.size() != particles.groups() || !species.hasAttribute("membersize"))
    throw UniformCommunicateError("OneBodyDensityMatrices: inconsistent or empty particle species");
  lattice_.reset();
  const Real scale = input_.get_scale();
  volume_ = lattice_.Volume * scale * scale * scale;
  if (!qmcplusplus::isfinite(volume_) || volume_ <= 0)
    throw UniformCommunicateError("OneBodyDensityMatrices: measurement volume must be finite and positive");
  if (input_.get_corner_defined())
    rcorner_ = input_.get_corner();
  else
  {
    center_ = input_.get_center_defined() ? input_.get_center() : Position(lattice_.Center);
    rcorner_ = center_ - scale * Position(lattice_.Center);
  }
  center_ = rcorner_ + scale * Position(lattice_.Center);
  if (input_.get_integrator() == Integrator::UNIFORM_GRID)
  {
    const size_t points = input_.get_points();
    samples_ = checkedProduct(checkedProduct(points, points), points);
  }
  else
    samples_ = input_.get_samples();
  sampling_ = input_.get_integrator() == Integrator::DENSITY ? Sampling::METROPOLIS : Sampling::VOLUME_BASED;
  metric_ = (sampling_ == Sampling::METROPOLIS ? Real(1) : volume_) / samples_;
  tile_ = std::min(size_t(64), samples_);
  if (is_spinor_ && !input_.get_species_basis_sets().empty())
    throw UniformCommunicateError("OneBodyDensityMatrices: spinor states require the shared spinor basis input");
  if (is_spinor_ && sampling_ != Sampling::METROPOLIS)
    throw UniformCommunicateError("OneBodyDensityMatrices: spinor states require density sampling");
  species_names_ = species.speciesName;
  const int members = species.getAttribute("membersize");
  int active_species = 0;
  for (int s = 0; s < species.size(); ++s)
  {
    if (species(members, s) != particles.groupsize(s) || species_names_[s].empty() ||
        species_names_[s] == "." || species_names_[s] == ".." || species_names_[s].find('/') != std::string::npos)
      throw UniformCommunicateError("OneBodyDensityMatrices: invalid species population or output name");
    species_sizes_.push_back(particles.groupsize(s));
    species_firsts_.push_back(particles.first(s));
    active_species += particles.groupsize(s) > 0;
  }
  for (const auto& entry : input_.get_species_basis_sets())
    if (std::find(species_names_.begin(), species_names_.end(), entry.first) == species_names_.end())
      throw UniformCommunicateError("OneBodyDensityMatrices: unknown basis species " + entry.first);
  for (int s = 0; s < species.size(); ++s)
  {
    const auto found = input_.get_species_basis_sets().find(species_names_[s]);
    const auto& names = input_.get_basis_sets().empty() ?
        (found == input_.get_species_basis_sets().end() ? input_.get_basis_sets() : found->second) : input_.get_basis_sets();
    if (names.empty())
    {
      if (species_sizes_[s] > 0)
        throw UniformCommunicateError("OneBodyDensityMatrices: missing basis for " + species_names_[s]);
      species_basis_.push_back(-1);
      continue;
    }
    auto matching = std::find_if(bases_.begin(), bases_.end(), [&](const Basis& b) { return b.names == names && b.functions.isParticleContextIndependent(); });
    int index;
    if (matching == bases_.end())
    {
      index = bases_.size();
      bases_.emplace_back(spomap, names, species_sizes_[s] ? species_firsts_[s] : -1, tile_);
      proposal_weights_.push_back(0);
    }
    else
    {
      index = matching - bases_.begin();
      if (matching->representative < 0 && species_sizes_[s])
        matching->representative = species_firsts_[s];
    }
    species_basis_.push_back(index);
    if (species_sizes_[s])
      proposal_weights_[index] += Real(1) / active_species;
  }
  basis_size_ = bases_.front().size();
  if ((input_.get_normalization() == OneBodyDensityMatricesInput::Normalization::NUMERICAL ||
       input_.get_check_normalization()) && !lattice_.getExplicitlyDefined())
    throw UniformCommunicateError("OneBodyDensityMatrices: numerical normalization/check requires an explicitly defined cell");
  applySourceNormalization(comm); // Known construction errors are invalid in numerical mode too.
  setupKpointLayouts(comm);
  if (all_space_density_)
    for(auto& basis:bases_) basis.proposal_norms=basis.norms;

  if (sampling_ == Sampling::METROPOLIS)
    initializeProposalContext(particles, comm);
  if (input_.get_normalization() == OneBodyDensityMatricesInput::Normalization::NUMERICAL || input_.get_check_normalization())
  {
    if (proposal_context_)
      normalizeBasis(*proposal_context_, comm);
    else
    {
      ParticleSet scratch(particles);
      // Cloned tables initialize their temporary move rows on update.
      agreeReferenceContext(scratch, comm);
      scratch.update();
      normalizeBasis(scratch, comm);
    }
  }
  if (!all_space_density_)
    for(auto& basis:bases_) basis.proposal_norms=basis.norms;
  else
  {
    int failed=0;
    for(auto& basis:bases_)
    {
      basis.effective_all_space_squared_norms.resize(basis.size());
      for(std::size_t i=0;i<basis.size();++i)
      {
        const Real normalized=std::sqrt(*basis.source_normalizations[i].squared_norm)*basis.norms[i];
        basis.effective_all_space_squared_norms[i]=normalized*normalized;
        if(!qmcplusplus::isfinite(basis.effective_all_space_squared_norms[i])) failed=1;
        basis.full_space_normalization_error=std::max(basis.full_space_normalization_error,
            std::abs(basis.effective_all_space_squared_norms[i]-1));
      }
      if(basis.full_space_normalization_error>input_.get_normalization_tolerance())
      {
        if(input_.get_check_normalization()) failed=1;
        else if(input_.get_normalization()==OneBodyDensityMatricesInput::Normalization::NUMERICAL)
          app_warning()<<"OneBodyDensityMatrices: finite-cell numerical factors differ from established all-space norms; "
                          <<"full-space norm error="<<basis.full_space_normalization_error<<" (omitted tails).\n";
      }
    }
    if(comm) comm->allreduce(failed);
    if(failed)
      throw UniformCommunicateError("OneBodyDensityMatrices: effective all-space normalization is nonfinite or fails the requested check; the numerical window may omit orbital weight");
  }
  allocate();
}
namespace
{
// Input orbitals and external ParticleSets are fixed for a run. Keep the configured
// target reference identical across ranks, including when initial walkers differ.
void agreeReferenceContext(ParticleSet& particles, Communicate* comm)
{
  if (!comm)
    return;
  int count = particles.getTotalNum(), root_count = count;
  comm->bcast(root_count);
  int mismatch = count != root_count;
  comm->allreduce(mismatch);
  if (mismatch)
    throw UniformCommunicateError("OneBodyDensityMatrices: reference particle count differs across ranks");
  const size_t position_count = static_cast<size_t>(count) * OHMMS_DIM;
  if (position_count > std::numeric_limits<int>::max())
    throw UniformCommunicateError("OneBodyDensityMatrices: reference configuration exceeds MPI count range");
  std::vector<QMCTraits::RealType> positions(position_count);
  std::vector<PtclOnLatticeTraits::Scalar_t> spins(count);
  for (int p = 0; p < count; ++p)
  {
    for (int d = 0; d < OHMMS_DIM; ++d)
      positions[p * OHMMS_DIM + d] = particles.R[p][d];
    spins[p] = particles.spins[p];
  }
  comm->bcast(positions.data(), static_cast<int>(positions.size()));
  comm->bcast(spins.data(), count);
  for (int p = 0; p < count; ++p)
  {
    for (int d = 0; d < OHMMS_DIM; ++d)
      particles.R[p][d] = positions[p * OHMMS_DIM + d];
    particles.spins[p] = spins[p];
  }
  // Shape/configuration agreement was checked before constructing the bases.
}

void validateReferenceDefinition(const ParticleSet& particles, Communicate* comm)
{
  if (!comm)
    return;
  int invalid = particles.getTotalNum() <= 0 || particles.spins.size() != particles.getTotalNum() ||
      particles.GroupID.size() != particles.getTotalNum();
  comm->allreduce(invalid);
  if (invalid)
    throw UniformCommunicateError("OneBodyDensityMatrices: invalid reference particle metadata on an MPI rank");
  // The remaining geometry, species and external configurations define the same
  // physical system on every rank; reject a mismatched proposal before sampling.
  std::ostringstream key;
  key.imbue(std::locale::classic());
  key << std::setprecision(std::numeric_limits<double>::max_digits10);
  const auto describe = [&](const ParticleSet& set, bool positions) {
    key << std::quoted(set.getName()) << ' ' << set.isSpinor() << ' ' << set.getTotalNum() << ' ';
    for (int d = 0; d < OHMMS_DIM; ++d)
    {
      key << set.getLattice().BoxBConds[d] << ' ' << set.getTwist()[d] << ' ';
      for (int j = 0; j < OHMMS_DIM; ++j)
        key << set.getLattice().R(d, j) << ' ';
    }
    const auto& species = set.getSpeciesSet();
    for (const auto& name : species.speciesName)
      key << std::quoted(name) << ' ';
    for (size_t a = 0; a < species.attribName.size(); ++a)
    {
      key << std::quoted(species.attribName[a]) << ' ';
      for (const auto value : species.d_attrib[a])
        key << value << ' ';
    }
    for (int p = 0; p < set.getTotalNum(); ++p)
    {
      key << set.GroupID[p] << ' ';
      if (positions)
      {
        key << set.spins[p] << ' ';
        for (int d = 0; d < OHMMS_DIM; ++d)
          key << set.R[p][d] << ' ';
      }
    }
  };
  describe(particles, false);
  for (int table = 0; table < particles.getNumDistTables(); ++table)
  {
    const auto& source = particles.getDistTable(table).get_origin();
    if (&source != &particles)
      describe(source, true);
  }
  std::string local_key = key.str(), root_key = local_key;
  comm->bcast(root_key);
  int mismatch = local_key != root_key;
  comm->allreduce(mismatch);
  if (mismatch)
    throw UniformCommunicateError("OneBodyDensityMatrices: reference geometry, species or sources differ across ranks");
}
} // namespace

void OneBodyDensityMatrices::initializeProposalContext(const ParticleSet& particles, Communicate* comm)
{
  // Preserve representative/group/environment and native subtract/add rounding.
  // A changing walker context must not change the stationary proposal target.
  auto context = std::make_unique<ParticleSet>(particles);
  agreeReferenceContext(*context, comm);
  context->update();
  proposal_context_ = std::move(context);
  proposal_sources_.clear();
  for (int table = 0; table < proposal_context_->getNumDistTables(); ++table)
  {
    const auto& source = proposal_context_->getDistTable(table).get_origin();
    if (&source == proposal_context_.get())
      continue;
    ProposalSource snapshot;
    snapshot.source = &source;
    snapshot.name = source.getName();
    snapshot.positions = source.R;
    snapshot.cell = source.getLattice().R;
    snapshot.boundary = source.getLattice().SuperCellEnum;
    snapshot.spins.assign(source.spins.begin(), source.spins.end());
    snapshot.groups.assign(source.GroupID.begin(), source.GroupID.end());
    snapshot.species = source.getSpeciesSet().speciesName;
    snapshot.attributes = source.getSpeciesSet().attribName;
    snapshot.attribute_values = source.getSpeciesSet().d_attrib;
    snapshot.twist = Position(source.getTwist());
    for (int d = 0; d < OHMMS_DIM; ++d)
      snapshot.boundary_axes[d] = source.getLattice().BoxBConds[d];
    snapshot.spinor = source.isSpinor();
    snapshot.table = table;
    proposal_sources_.push_back(std::move(snapshot));
  }
}
void OneBodyDensityMatrices::validateProposalSources() const
{
  if (proposal_context_)
    validateParticles(*proposal_context_);
  for (const auto& snapshot : proposal_sources_)
  {
    const auto& source = *snapshot.source;
    bool same = source.getName() == snapshot.name && source.getTotalNum() == snapshot.positions.size() &&
        source.spins.size() == snapshot.spins.size() && source.GroupID.size() == snapshot.groups.size() &&
        source.getSpeciesSet().speciesName == snapshot.species && source.isSpinor() == snapshot.spinor &&
        source.getSpeciesSet().attribName == snapshot.attributes &&
        source.getSpeciesSet().d_attrib == snapshot.attribute_values &&
        source.getLattice().SuperCellEnum == snapshot.boundary;
    for (int i = 0; i < OHMMS_DIM; ++i)
    {
      same = same && source.getLattice().BoxBConds[i] == snapshot.boundary_axes[i] &&
          source.getTwist()[i] == snapshot.twist[i];
      for (int j = 0; j < OHMMS_DIM; ++j)
        same = same && source.getLattice().R(i, j) == snapshot.cell(i, j);
    }
    if (same)
    {
      for (size_t p = 0; p < snapshot.positions.size(); ++p)
        for (int d = 0; d < OHMMS_DIM; ++d)
          same = same && source.R[p][d] == snapshot.positions[p][d];
      for (size_t p = 0; p < snapshot.spins.size(); ++p)
        same = same && source.spins[p] == snapshot.spins[p];
      for (size_t p = 0; p < snapshot.groups.size(); ++p)
        same = same && source.GroupID[p] == snapshot.groups[p];
    }
    if (!same)
      throw std::runtime_error("OneBodyDensityMatrices: proposal source configuration changed for " + snapshot.name +
                               "; reconstruct the estimator to refresh the reference context");
  }
}
void OneBodyDensityMatrices::writeProposalReference(hdf_archive& file) const
{
  if (!proposal_context_)
    return;
  validateProposalSources();
  file.push("proposal_reference", true);
  std::string convention = "fixed configured rank-0 context broadcast to all production MPI ranks, independently cloned by each crowd; orbital parameters and all external sources fixed during run";
  file.write(convention, "convention");
  const auto write_particles = [&](const ParticleSet& particles) {
    Matrix<Real> positions(particles.getTotalNum(), OHMMS_DIM);
    for (int p = 0; p < particles.getTotalNum(); ++p)
      for (int d = 0; d < OHMMS_DIM; ++d)
        positions(p, d) = particles.R[p][d];
    std::vector<Real> spins(particles.spins.begin(), particles.spins.end());
    std::vector<int> groups(particles.GroupID.begin(), particles.GroupID.end());
    auto cell = particles.getLattice().R;
    auto name = particles.getName();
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

bool OneBodyDensityMatrices::preferBasisFirst(int particles) const
{
  const size_t count = static_cast<size_t>(particles);
  // Multiple tiles add BLAS calls to the basis-first association. Near the
  // crossover, retain particle-first unless at least one tile of quadratic
  // basis work is saved; a single tile has equal call counts for both orders.
  return count > samples_ && (samples_ <= tile_ || count - samples_ >= tile_);
}

template<class T>
void OneBodyDensityMatrices::allocateBuffers(MeasurementBuffers<T>& buffers)
{
  buffers = MeasurementBuffers<T>{};
  for (const auto& basis : bases_)
    for (std::size_t block = 0; block < basis.blockCount(); ++block)
      buffers.samples.emplace_back(tile_, basis.blockSize(block));
  for (int particles : species_sizes_)
  {
    checkedProduct(particles, tile_);
    buffers.ratios.emplace_back(particles, tile_);
  }
  for (const auto& block : matrix_blocks_)
  {
    const std::size_t size = bases_[block.basis].blockSize(block.block);
    const int particles = species_sizes_[block.species];
    checkedProduct(particles, size);
    buffers.particle_basis.emplace_back(particles, size);
    if (basis_first_[block.species])
    {
      checkedProduct(size, tile_);
      buffers.integrated_basis.emplace_back();
      buffers.projected_ratios.emplace_back(tile_, size);
    }
    else
    {
      buffers.integrated_basis.emplace_back(size, particles);
      buffers.projected_ratios.emplace_back();
    }
    buffers.number_matrix.emplace_back(size, size);
  }
}

void OneBodyDensityMatrices::allocate()
{
  const std::size_t width = complex_output_ ? 2 : 1;
  const std::size_t limit = std::numeric_limits<int>::max();
  std::size_t sample_slot = 0;
  for (auto& basis : bases_)
  {
    basis.sample_block_start = sample_slot;
    sample_slot += basis.blockCount();
  }
  data_offsets_.assign(1, 0);
  species_block_offsets_.assign(1, 0);
  matrix_blocks_.clear();
  if (basis_first_.size() != species_sizes_.size())
  {
    basis_first_.resize(species_sizes_.size());
    for (std::size_t s = 0; s < species_sizes_.size(); ++s)
      basis_first_[s] = preferBasisFirst(species_sizes_[s]);
  }
  for (std::size_t s = 0; s < species_sizes_.size(); ++s)
  {
    std::size_t entries = 0;
    if (species_basis_[s] >= 0)
    {
      const std::size_t basis_index = species_basis_[s];
      const auto& basis = bases_[basis_index];
      for (std::size_t b = 0; b < basis.blockCount(); ++b)
      {
        const std::size_t size = basis.blockSize(b);
        const std::size_t block_entries = checkedProduct(checkedProduct(size, size), width);
        if (entries > limit - block_entries)
          throw UniformCommunicateError("OneBodyDensityMatrices: block output extent exceeds supported integer range");
        const std::size_t offset = (input_.separateSpeciesChannels() ? data_offsets_.back() : 0) + entries;
        matrix_blocks_.push_back({s, basis_index, b, basis.sample_block_start + b, offset});
        entries += block_entries;
      }
    }
    if (data_offsets_.back() > limit - entries)
      throw UniformCommunicateError("OneBodyDensityMatrices: output extent exceeds supported integer range");
    data_offsets_.push_back(data_offsets_.back() + entries);
    species_block_offsets_.push_back(matrix_blocks_.size());
  }
  std::size_t output_entries = data_offsets_.back();
  if (!input_.separateSpeciesChannels())
  {
    const auto& basis = bases_.front();
    output_entries = 0;
    for (std::size_t b = 0; b < basis.blockCount(); ++b)
      output_entries += checkedProduct(checkedProduct(basis.blockSize(b), basis.blockSize(b)), width);
  }
  data_.assign(output_entries, 0);
  matrices_ = MeasurementBuffers<FullPrecValue>{};
  complex_matrices_ = MeasurementBuffers<MeasurementComplex>{};
  if constexpr (IsComplex_t<FullPrecValue>::value)
    allocateBuffers(matrices_);
  else if (complex_output_)
    allocateBuffers(complex_matrices_);
  else
    allocateBuffers(matrices_);
  psi_ratios_.resize(std::accumulate(species_sizes_.begin(), species_sizes_.end(), 0));
  rsamples_.resize(samples_);
  samples_weights_.resize(samples_);
  if (is_spinor_)
    ssamples_.resize(samples_);
}
OneBodyDensityMatrices::OneBodyDensityMatrices(const OneBodyDensityMatrices& other)
    : OperatorEstBase(other), input_(other.input_), lattice_(other.lattice_), species_(other.species_),
      is_spinor_(other.is_spinor_), complex_output_(other.complex_output_), samples_(other.samples_), tile_(other.tile_), sampling_(other.sampling_),
      center_(other.center_), rcorner_(other.rcorner_), volume_(other.volume_), metric_(other.metric_),
      density_fraction_(other.density_fraction_), all_space_density_(other.all_space_density_), basis_size_(other.basis_size_), bases_(other.bases_), species_basis_(other.species_basis_),
      species_sizes_(other.species_sizes_), species_firsts_(other.species_firsts_), species_names_(other.species_names_),
      proposal_weights_(other.proposal_weights_), basis_first_(other.basis_first_)
{
  if (other.proposal_context_)
  {
    other.validateProposalSources();
    initializeProposalContext(*other.proposal_context_);
  }
  allocate();
}
OneBodyDensityMatrices::OneBodyDensityMatrices(const OneBodyDensityMatrices& other, DataLocality locality)
    : OneBodyDensityMatrices(other)
{ data_locality_ = locality; }
std::unique_ptr<OperatorEstBase> OneBodyDensityMatrices::spawnCrowdClone() const
{
  if (data_locality_ != DataLocality::crowd)
    throw UniformCommunicateError("OneBodyDensityMatrices: only crowd storage is implemented");
  return std::make_unique<OneBodyDensityMatrices>(*this, DataLocality::crowd);
}
void OneBodyDensityMatrices::validateParticles(const ParticleSet& particles) const
{
  if (particles.getTotalNum() != psi_ratios_.size() || particles.groups() != species_sizes_.size() ||
      particles.isSpinor() != is_spinor_)
    throw std::runtime_error("OneBodyDensityMatrices: particle/spin metadata changed");
  for (size_t s = 0; s < species_sizes_.size(); ++s)
    if (particles.groupsize(s) != species_sizes_[s])
      throw std::runtime_error("OneBodyDensityMatrices: species partition changed");
  for (int d = 0; d < 3; ++d)
  {
    if (particles.getLattice().BoxBConds[d] != lattice_.BoxBConds[d])
      throw std::runtime_error("OneBodyDensityMatrices: boundary conditions changed; reconstruct the measurement basis");
    for (int j = 0; j < 3; ++j)
      if (particles.getLattice().R(d, j) != lattice_.R(d, j))
        throw std::runtime_error("OneBodyDensityMatrices: lattice changed; reconstruct the measurement basis");
  }
}

void OneBodyDensityMatrices::applySourceNormalization(Communicate* comm)
{
  static auto& timer = createGlobalTimer("OneBodyDensityMatrixSourceSetup", timer_level_fine);
  ScopedTimer measured(timer);
  std::string message;
  int failed = 0;
  try
  {
    for (auto& basis : bases_)
    {
      obdm_source::validateNativeConstruction(basis.functions, lattice_);
      const auto retained = basis.functions.getOrbitalProvenance();
      OrbitalProvenance native;
      if (retained)
        native = *retained;
      else
        for (std::size_t component = 0; component < basis.functions.components.size(); ++component)
          for (int i = 0; i < basis.functions.components[component]->getOrbitalSetSize(); ++i)
          {
            orbital_provenance::Function function;
            function.sposet = basis.names[component];
            function.local_index = i;
            function.complex_valued = IsComplex_t<Value>::value;
            function.spinor = is_spinor_;
            native.functions.push_back(std::move(function));
          }
      std::vector<orbital_provenance::Normalization> native_norms;
      if (input_.get_normalization() == OneBodyDensityMatricesInput::Normalization::SOURCE || all_space_density_)
        native_norms = obdm_source::deriveNativeNormalization(basis.functions, lattice_);
      else
        for (const auto& function : native.functions)
          native_norms.push_back(function.normalization);
      if (native_norms.size() != native.functions.size())
        throw std::runtime_error("native norm count differs from supplied functions");
      OrbitalProvenance complete;
      complete.sources = native.sources;
      std::vector<orbital_provenance::Normalization> complete_norms;
      basis.component_evaluation_sizes.clear();
      basis.selected_native_axes.clear();
      basis.imaginary_components.clear();
      basis.imaginary_components.resize(basis.functions.components.size());
      basis.primary_measurement_components.clear();
      basis.primary_measurement_components.resize(basis.functions.components.size());
      std::size_t original_offset = 0, component_index = 0;
      bool completed = false;
      for (const auto& component : basis.functions.components)
      {
        const std::size_t count = component->getOrbitalSetSize();
        const auto offset = complete.functions.size();
        for (std::size_t i = 0; i < count; ++i)
        {
          basis.selected_native_axes.push_back(complete.functions.size());
          complete.functions.push_back(native.functions[original_offset + i]);
          complete_norms.push_back(native_norms[original_offset + i]);
        }
        auto partner = count % 2 ? obdm::BasisConstruction::omittedImaginaryPartner(
            native, native.functions[original_offset + count - 1]) :
            std::optional<orbital_provenance::Function>{};
        if (partner)
        {
          if (!supportsCompletedPair(*component))
            throw std::runtime_error("1RDM basis: omitted partner requires a native CPU C2R evaluation object");
          validateCompletedPairCell(*partner, native, lattice_);
#ifndef QMC_COMPLEX
          if (auto* single = dynamic_cast<SplineC2R<float>*>(component.get()))
            single->enableLastPairForMeasurement();
          else if (auto* dual = dynamic_cast<SplineC2R<double>*>(component.get()))
            dual->enableLastPairForMeasurement();
#endif
          partner->normalization = native_norms[original_offset + count - 1];
          partner->normalization.derivation =
              "commensurate non-self-conjugate translation sector: imaginary and real helper norms are equal";
          complete_norms.push_back(partner->normalization);
          complete.functions.push_back(std::move(*partner));
          completed = true;
        }
        std::vector<std::size_t> missing;
        for (std::size_t i = 0; i < count; ++i)
          if (auto imaginary = obdm::BasisConstruction::independentImaginaryPartner(
                  native, native.functions[original_offset + i],
                  obdm_source::needsIndependentImaginaryComponent(*component, native, original_offset + i)))
          {
            const auto& function = native.functions[original_offset + i];
            const auto term = std::find_if(function.expansion.begin(), function.expansion.end(),
                [&](const auto& entry) { return !native.sources[entry.source].conjugated; });
            const auto& source = native.sources[term->source];
            auto norm = native_norms[original_offset + i];
            if (!norm.squared_norm ||
                norm.domain != orbital_provenance::NormDomain::simulation_cell)
              throw std::runtime_error("imaginary recovery requires an established cell-domain source norm");
            norm.squared_norm = *source.norm_per_volume * orbital_provenance::volume(norm.cell) -
                *norm.squared_norm;
            norm.derivation = "analytic complex source norm minus its stored real-contributor norm";
            norm.validate();
            imaginary->normalization = norm;
            complete.functions.push_back(std::move(*imaginary));
            complete_norms.push_back(norm);
            missing.push_back(original_offset + i);
          }
        if (!missing.empty())
        {
          if (auto packed = obdm_source::makePackedC2RMeasurementComponents(
                  *component, native, missing, count + bool(partner)))
            basis.primary_measurement_components[component_index].functions = std::move(packed);
          else
            basis.imaginary_components[component_index].functions =
                obdm_source::recoverImaginaryMeasurementComponents(*component, native, missing);
          completed = true;
        }
        auto gaussian = obdm_source::recoverGaussianImaginaryComponents(*component, native, original_offset);
        if (gaussian.functions)
        {
          const auto imaginary_norms = obdm_source::deriveNativeNormalization(*gaussian.functions, lattice_);
          if (std::any_of(gaussian.indices.begin(), gaussian.indices.end(),
                          [&](std::size_t i) { return !complete_norms[offset + i].squared_norm; }))
          {
            const auto real_norms = obdm_source::deriveNativeNormalization(*component, lattice_);
            for (const auto i : gaussian.indices)
              complete_norms[offset + i] = real_norms[i];
          }
          for (std::size_t j = 0; j < gaussian.indices.size(); ++j)
          {
            const auto i = gaussian.indices[j];
            auto& real = complete.functions[offset + i];
            const std::size_t source_index = real.expansion.front().source;
            auto conjugate = complete.sources[source_index];
            complete.sources[source_index].real_projection = false;
            conjugate.real_projection = false;
            conjugate.conjugated = true;
            const auto conjugate_index = complete.sources.size();
            complete.sources.push_back(std::move(conjugate));
            real.expansion = {{source_index, {.5, 0}}, {conjugate_index, {.5, 0}}};
            auto imaginary = real;
            imaginary.local_index = -1;
            imaginary.measurement_auxiliary = true;
            imaginary.expansion = {{source_index, {0, -.5}}, {conjugate_index, {0, .5}}};
            imaginary.normalization = imaginary_norms[j];
            complete.functions.push_back(std::move(imaginary));
            complete_norms.push_back(imaginary_norms[j]);
          }
          basis.imaginary_components[component_index].functions = std::move(gaussian.functions);
          completed = true;
        }
        basis.component_evaluation_sizes.push_back(count + bool(partner) + missing.size() + gaussian.indices.size());
        original_offset += count;
        ++component_index;
      }
      if (!completed)
        basis.component_evaluation_sizes.clear();
      const std::size_t native_count = complete.functions.size();
      basis.values.resize(native_count);
      basis.gradients.resize(native_count);
      basis.laplacians.resize(native_count);
      basis.spin_gradients.resize(native_count);
      basis.construction = std::make_shared<const obdm::BasisConstruction>(
          std::move(complete), complete_norms, basis.selected_native_axes);
      basis.source_normalizations.clear();
      for (const auto& function : basis.construction->logical().functions)
        basis.source_normalizations.push_back(function.normalization);
      if (basis.source_normalizations.size() != basis.size())
        throw std::runtime_error("source norm count differs from basis size");
      if (input_.get_normalization() == OneBodyDensityMatricesInput::Normalization::SOURCE || all_space_density_)
        for (std::size_t i = 0; i < basis.size(); ++i)
          basis.norms[i] = basis.source_normalizations[i].factor();
      complex_output_ = complex_output_ || basis.construction->requiresComplex();
      if (basis.construction->reconstructed())
      {
        basis.transformed_values.resize(basis.size());
        basis.transformed_gradients.resize(basis.size());
        basis.transformed_spin_gradients.resize(basis.size());
      }
    }
  }
  catch (const std::exception& error) { failed = 1; message = error.what(); }
  if (comm) comm->allreduce(failed);
  if (failed)
    throw UniformCommunicateError("OneBodyDensityMatrices: source normalization failed: " +
                                  (message.empty() ? "failure on another MPI rank" : message));
  if (comm)
  {
    int root_complex = complex_output_;
    comm->bcast(root_complex);
    int mismatch = root_complex != complex_output_;
    comm->allreduce(mismatch);
    if (mismatch)
      throw UniformCommunicateError("OneBodyDensityMatrices: measurement arithmetic differs across MPI ranks");
  }
}

void OneBodyDensityMatrices::setupKpointLayouts(Communicate* comm)
{
  if (!input_.get_kpoint_resolved())
    return;
  int failed = 0;
  std::string message;
  std::vector<Real> signature;
  try
  {
    for (int d = 0; d < OHMMS_DIM; ++d)
      if (!lattice_.BoxBConds[d])
        throw std::runtime_error("kpoint_resolved requires fully periodic boundaries");
    bool distinct = false;
    signature.push_back(bases_.size());
    for (auto& basis : bases_)
    {
      basis.kpoint_layout = std::make_shared<const obdm::KpointBlockLayout>(
          basis.construction->logical().functions,
          std::numeric_limits<int>::max() / (complex_output_ ? 2 : 1));
      distinct = distinct || basis.kpoint_layout->hasDistinctSectors();
      signature.push_back(basis.size());
      signature.push_back(basis.blockCount());
      for (double value : basis.kpoint_layout->definingCell())
        signature.push_back(value);
      for (const auto& block : basis.kpoint_layout->blocks())
      {
        for (double value : block.kpoint)
          signature.push_back(value);
        signature.push_back(block.orbital_indices.size());
        for (int index : block.orbital_indices)
          signature.push_back(index);
      }
    }
    if (!distinct)
      throw std::runtime_error("kpoint_resolved requires distinct sectors within at least one measured matrix; "
                               "differences only between spin channels do not qualify");
    if (signature.size() > std::numeric_limits<int>::max())
      throw std::runtime_error("k-point layout exceeds supported MPI count range");
  }
  catch (const std::exception& error) { failed = 1; message = error.what(); }
  if (comm) comm->allreduce(failed);
  if (failed)
    throw UniformCommunicateError("OneBodyDensityMatrices: " +
        (message.empty() ? std::string("k-point layout failed on another MPI rank") : message));
  if (comm)
  {
    int count = signature.size();
    comm->bcast(count);
    std::vector<Real> root(count);
    if (comm->rank() == 0)
      root = signature;
    comm->bcast(root.data(), count);
    int mismatch = root != signature;
    comm->allreduce(mismatch);
    if (mismatch)
      throw UniformCommunicateError("OneBodyDensityMatrices: k-point output layouts differ across MPI ranks");
  }
}

void OneBodyDensityMatrices::normalizeBasis(ParticleSet& particles, Communicate* comm)
{
  if (!comm)
  {
    normalizeBasisImpl(particles);
    return;
  }
  int failed = 0;
  try
  {
    normalizeBasisImpl(particles);
  }
  catch (const std::runtime_error& error)
  {
    failed = 1;
  }
  comm->allreduce(failed);
  if (failed)
    throw UniformCommunicateError("OneBodyDensityMatrices: numerical orbital normalization failed on at least one MPI rank");
}

void OneBodyDensityMatrices::normalizeBasisImpl(ParticleSet& particles)
{
  // Convergence is an empirical finite-cell check. It cannot prove that OBC
  // tails outside this cell are negligible, nor replace missing basis identity.
  constexpr std::size_t work_limit = 100000000;
  std::size_t work = 0;
  const Real tolerance = input_.get_normalization_tolerance();
  for (auto& basis : bases_)
  {
    if (basis.representative < 0) continue;
    const auto integrate = [&](std::size_t n, Real offset) {
      if (n > 511)
        throw UniformCommunicateError("OneBodyDensityMatrices: numerical normalization grid exceeds its bound");
      const std::size_t n2 = checkedProduct(n,n), count = checkedProduct(n2,n);
      const std::size_t terms = checkedProduct(basis.size(),is_spinor_ ? 2 : 1);
      if (terms > work_limit || count > (work_limit-work)/terms)
        throw UniformCommunicateError("OneBodyDensityMatrices: numerical norm work bound reached; lower normalization_points or revise the integration cell");
      work += count*terms;
      std::vector<long double> sum(basis.size(),0);
      for (std::size_t point = 0; point < count; ++point)
      {
        const Position u{Real(point/n2)+offset,Real((point/n)%n)+offset,Real(point%n)+offset};
        const Position r = lattice_.toCart(u*(input_.get_scale()/n))+rcorner_;
        const int spins = is_spinor_ ? 2 : 1;
        for (int spin = 0; spin < spins; ++spin)
        {
          basis.evaluate(particles,r,spin*M_PI/2,is_spinor_,false);
          for (std::size_t orbital = 0; orbital < basis.size(); ++orbital)
            sum[orbital] += std::norm(basis.value<MeasurementComplex>(orbital))*(volume_/count/spins);
        }
      }
      std::vector<Real> result(sum.begin(),sum.end());
      for (Real value : result)
        if (!qmcplusplus::isfinite(value) || value <= 0)
          throw UniformCommunicateError("OneBodyDensityMatrices: zero/nonfinite numerical orbital norm");
      return result;
    };
    std::size_t n = input_.get_normalization_points();
    auto previous = integrate(n,.5);
    std::vector<Real> current;
    Real error;
    do
    {
      n = 2*n+1;
      if (n > 511)
        throw UniformCommunicateError("OneBodyDensityMatrices: numerical orbital norms did not converge within the grid bound");
      current = integrate(n,.5);
      error = 0;
      for (std::size_t i = 0; i < basis.size(); ++i)
        error = std::max(error,std::abs(current[i]/previous[i]-1));
      previous = current;
    } while (error > tolerance/2);
    basis.numerical_squared_norms = current;
    basis.normalization_grid = n;
    basis.normalization_error = error;
    if (input_.get_normalization() == OneBodyDensityMatricesInput::Normalization::NUMERICAL)
      for (std::size_t i = 0; i < basis.size(); ++i) basis.norms[i] = 1/std::sqrt(current[i]);
    if (input_.get_check_normalization())
    {
      // Different grid size and offset from every replacement quadrature.
      const std::size_t checking_grid = n <= 509 ? n+2 : n-2;
      auto checked = integrate(checking_grid,Real(1)/3);
      const auto partner = integrate(checking_grid,Real(2)/3);
      for (std::size_t i = 0; i < basis.size(); ++i) checked[i] = (checked[i]+partner[i])/2;
      for (std::size_t i = 0; i < basis.size(); ++i)
      {
        const Real deviation = std::abs(checked[i]*basis.norms[i]*basis.norms[i]-1);
        basis.normalization_error = std::max(basis.normalization_error,deviation);
        if (deviation > tolerance)
          throw UniformCommunicateError("OneBodyDensityMatrices: requested orbital normalization check failed (finite-cell norm or omitted OBC tails)");
      }
    }
  }
}
void OneBodyDensityMatrices::proposal(const Position& r, Real spin, Real& density, Position& drift,
                                     Real& spin_drift, ParticleSet& particles, bool derivatives)
{
  ParticleSet& context = proposal_context_ ? *proposal_context_ : particles;
  density = 0;
  drift = 0;
  spin_drift = 0;
  for (int d=0;d<3;++d)
    if(!qmcplusplus::isfinite(r[d]))
      throw std::runtime_error("OneBodyDensityMatrices: nonfinite proposal position");
  if (!all_space_density_)
  {
    const Position u = lattice_.toUnit(r - rcorner_);
    for (int d = 0; d < 3; ++d)
      if (!qmcplusplus::isfinite(u[d]) || u[d] < 0 || u[d] >= input_.get_scale()) return;
  }
  density = all_space_density_ ? 0 : (1 - density_fraction_) / volume_;
  for (size_t index = 0; index < bases_.size(); ++index)
  {
    if (proposal_weights_[index] == 0 || density_fraction_ == 0)
      continue;
    auto& basis = bases_[index];
    basis.evaluate(context, r, spin, is_spinor_, derivatives);
    const Real factor = density_fraction_ * proposal_weights_[index] / basis.size();
    const auto add_basis = [&](auto zero) {
      using T = decltype(zero);
      for (std::size_t b = 0; b < basis.size(); ++b)
      {
        // Normalize amplitudes before squaring. Include the same construction
        // map in values and derivatives of the importance proposal.
        const T value = basis.value<T>(b) * basis.proposal_norms[b];
        density += factor * std::norm(value);
        if (derivatives)
        {
          for (int d = 0; d < 3; ++d)
            drift[d] += factor * std::real(qmcplusplus::conj(value) *
                (basis.proposal_norms[b] * basis.gradient<T>(b, d)));
          if (is_spinor_)
            spin_drift += factor * std::real(qmcplusplus::conj(value) *
                (basis.proposal_norms[b] * basis.spinGradient<T>(b)));
        }
      }
    };
    if (basis.construction && basis.construction->reconstructed())
      add_basis(MeasurementComplex(0));
    else
      add_basis(FullPrecValue(0));
  }
  if (!qmcplusplus::isfinite(density) || density < 0)
    throw std::runtime_error("OneBodyDensityMatrices: nonfinite/negative proposal density");
  if (density == 0)
    return; // A nodal/unsupported proposal is rejected without dividing by its density.
  if (derivatives)
  {
    drift *= input_.get_timestep() / density;
    spin_drift *= input_.get_timestep() / density;
    for (int d = 0; d < 3; ++d)
      if (!qmcplusplus::isfinite(drift[d]))
        throw std::runtime_error("OneBodyDensityMatrices: nonfinite proposal drift");
    if (!qmcplusplus::isfinite(spin_drift))
      throw std::runtime_error("OneBodyDensityMatrices: nonfinite spin proposal drift");
  }
}
void OneBodyDensityMatrices::calcDensity(const Position& r, Real& density, ParticleSet& particles)
{ Position drift; Real spin_drift; proposal(r, 0, density, drift, spin_drift, particles, false); }
void OneBodyDensityMatrices::calcDensityWithSpin(const Position& r, Real spin, Real& density, ParticleSet& particles)
{ Position drift; Real spin_drift; proposal(r, spin, density, drift, spin_drift, particles, false); }
void OneBodyDensityMatrices::calcDensityDrift(const Position& r, Real& density, Position& drift, ParticleSet& particles)
{ Real spin_drift; proposal(r, 0, density, drift, spin_drift, particles, true); }
void OneBodyDensityMatrices::calcDensityDriftWithSpin(const Position& r, Real spin, Real& density, Position& drift,
                                                    Real& spin_drift, ParticleSet& particles)
{ proposal(r, spin, density, drift, spin_drift, particles, true); }
OneBodyDensityMatrices::Position OneBodyDensityMatrices::diffuse(Real sqt, RandomBase<FullPrecReal>& rng)
{ Position noise; assignGaussRand(noise.data(), OHMMS_DIM, rng); return noise * sqt; }
OneBodyDensityMatrices::Real OneBodyDensityMatrices::diffuseSpin(Real sqt, RandomBase<FullPrecReal>& rng)
{ Real noise; assignGaussRand(&noise, 1, rng); return noise * sqt; }
OneBodyDensityMatrices::Real OneBodyDensityMatrices::logProposalRatio(Real noise_dot_drift_sum,
                                                                    Real drift_sum_squared, Real inverse_timestep)
{ return -inverse_timestep * (noise_dot_drift_sum + 0.5 * drift_sum_squared); }
void OneBodyDensityMatrices::warmupSampling(ParticleSet& particles, RandomBase<FullPrecReal>& rng)
{
  if (sampling_ != Sampling::METROPOLIS || warmed_up_)
    return;
  constexpr int max_initialization_attempts = 128;
  for (int attempt = 0; attempt < max_initialization_attempts; ++attempt)
  {
    if (all_space_density_)
    {
      const auto& context=proposal_context_ ? *proposal_context_ : particles;
      rpcur_=Position(context.R[attempt%context.getTotalNum()]);
      if (attempt) rpcur_+=diffuse(std::sqrt(input_.get_timestep()),rng);
    }
    else
    {
      Position u;
      for (int d = 0; d < 3; ++d) u[d] = input_.get_scale() * rng();
      rpcur_ = lattice_.toCart(u) + rcorner_;
    }
    spcur_ = is_spinor_ ? 2 * M_PI * rng() : 0;
    proposal(rpcur_, spcur_, rhocur_, dpcur_, dspcur_, particles, input_.get_use_drift());
    if (rhocur_ > 0)
    {
      warmed_up_ = true;
      break;
    }
  }
  if (!warmed_up_)
    throw std::runtime_error("OneBodyDensityMatrices: no positive-density initialization after 128 attempts");
  generateDensitySamples(false, input_.get_warmup_samples(), rng, particles);
}
void OneBodyDensityMatrices::generateDensitySamples(bool save, int steps, RandomBase<FullPrecReal>& rng,
                                                   ParticleSet& particles)
{
  const Real timestep = input_.get_timestep(), sqt = std::sqrt(timestep);
  for (int step = 0; step < steps; ++step)
  {
    ++nmoves_;
    const Position noise = diffuse(sqt, rng);
    const Real spin_noise = is_spinor_ ? diffuseSpin(sqt, rng) : 0;
    const Position rnew = rpcur_ + noise + dpcur_;
    const Real snew = spcur_ + spin_noise + dspcur_;
    Position new_drift;
    Real new_density, new_spin_drift;
    proposal(rnew, snew, new_density, new_drift, new_spin_drift, particles, input_.get_use_drift());
    bool accept = false;
    const Real uniform = rng();
    if (new_density > 0)
    {
      const Position drift_sum = new_drift + dpcur_;
      const Real spin_sum = new_spin_drift + dspcur_;
      const Real log_accept = std::log(new_density) - std::log(rhocur_) +
          logProposalRatio(dot(noise, drift_sum) + spin_noise * spin_sum,
                           dot(drift_sum, drift_sum) + spin_sum * spin_sum, 1 / timestep);
      accept = std::log(uniform) < log_accept;
    }
    if (accept)
    {
      rpcur_ = rnew;
      spcur_ = snew;
      rhocur_ = new_density;
      dpcur_ = new_drift;
      dspcur_ = new_spin_drift;
      ++naccepted_;
    }
    if (save)
    {
      rsamples_[step] = rpcur_;
      samples_weights_[step] = 1 / rhocur_;
      if (!qmcplusplus::isfinite(samples_weights_[step]))
        throw std::runtime_error("OneBodyDensityMatrices: inverse proposal density exceeds storage range");
      if (is_spinor_)
        ssamples_[step] = spcur_;
    }
  }
  acceptance_ratio_ = nmoves_ ? Real(naccepted_) / nmoves_ : 0;
}
void OneBodyDensityMatrices::generateDensitySamplesWithSpin(bool save, int steps, RandomBase<FullPrecReal>& rng,
                                                           ParticleSet& particles)
{ generateDensitySamples(save, steps, rng, particles); }
void OneBodyDensityMatrices::generateUniformSamples(RandomBase<FullPrecReal>& rng)
{
  for (auto& r : rsamples_)
  {
    Position u;
    for (int d = 0; d < 3; ++d)
      u[d] = input_.get_scale() * rng();
    r = lattice_.toCart(u) + rcorner_;
  }
}
void OneBodyDensityMatrices::generateUniformGrid(RandomBase<FullPrecReal>& rng)
{
  Position shift;
  const Real du = input_.get_scale() / input_.get_points();
  for (int d = 0; d < 3; ++d)
    shift[d] = rng() * du;
  const size_t n = input_.get_points();
  for (size_t point = 0; point < samples_; ++point)
  {
    const Position u{Real(point / (n * n)), Real((point / n) % n), Real(point % n)};
    rsamples_[point] = lattice_.toCart(u * du + shift) + rcorner_;
  }
}
void OneBodyDensityMatrices::generateSamples(Real weight, ParticleSet& particles, RandomBase<FullPrecReal>& rng, int steps)
{
  ScopedTimer timer(timers_.sampling);
  if (sampling_ == Sampling::METROPOLIS)
  {
    warmupSampling(particles, rng);
    if (steps > 0)
      generateDensitySamples(false, steps, rng, particles);
    else
    {
      generateDensitySamples(true, samples_, rng, particles);
      for (auto& value : samples_weights_)
        value *= weight;
    }
  }
  else
  {
    if (input_.get_integrator() == Integrator::UNIFORM_GRID)
      generateUniformGrid(rng);
    else
      generateUniformSamples(rng);
    std::fill(samples_weights_.begin(), samples_weights_.end(), weight);
  }
  if (steps == 0 && input_.get_rstats() && omp_get_thread_num() == 0)
  {
    Position minimum(std::numeric_limits<Real>::max()), maximum(-std::numeric_limits<Real>::max());
    Position mean, squares;
    for (const auto& r : rsamples_)
      for (int d = 0; d < 3; ++d)
      {
        minimum[d] = std::min(minimum[d], r[d]);
        maximum[d] = std::max(maximum[d], r[d]);
        mean[d] += r[d] / samples_;
        squares[d] += r[d] * r[d] / samples_;
      }
    Position deviation;
    for (int d = 0; d < 3; ++d)
      deviation[d] = std::sqrt(std::max(Real(0), squares[d] - mean[d] * mean[d]));
    app_log() << my_name_ << " sample min/max/mean/std: " << minimum << " / " << maximum << " / "
              << mean << " / " << deviation << '\n';
  }
  if (input_.get_write_acceptance_ratio() && omp_get_thread_num() == 0)
    app_log() << my_name_ << " acceptance_ratio = " << acceptance_ratio_ << '\n';
}

void OneBodyDensityMatrices::evaluateMatrix(ParticleSet& particles, TrialWaveFunction& psi, const MCPWalker& walker,
                                           RandomBase<FullPrecReal>& rng)
{
  if constexpr (IsComplex_t<FullPrecValue>::value)
    evaluateMatrixImpl(particles, psi, walker, rng, matrices_);
  else if (complex_output_)
    evaluateMatrixImpl(particles, psi, walker, rng, complex_matrices_);
  else
    evaluateMatrixImpl(particles, psi, walker, rng, matrices_);
}

template<class T>
void OneBodyDensityMatrices::evaluateMatrixImpl(ParticleSet& particles, TrialWaveFunction& psi, const MCPWalker& walker,
                                           RandomBase<FullPrecReal>& rng, MeasurementBuffers<T>& buffers)
{
  ScopedTimer timer(timers_.eval);
  validateParticles(particles);
  generateSamples(metric_, particles, rng);
  {
    ScopedTimer timer(timers_.particle_basis);
    for (size_t s = 0; s < species_sizes_.size(); ++s)
    {
      if (species_sizes_[s] == 0 || species_basis_[s] < 0)
        continue;
      auto& basis = bases_[species_basis_[s]];
      for (int n = 0; n < species_sizes_[s]; ++n)
      {
        const int p = species_firsts_[s] + n;
        basis.evaluate(particles, Position(particles.R[p]), particles.spins[p], is_spinor_, false, p);
        for (std::size_t slot = species_block_offsets_[s]; slot < species_block_offsets_[s + 1]; ++slot)
        {
          const auto& block = matrix_blocks_[slot];
          for (std::size_t b = 0; b < basis.blockSize(block.block); ++b)
          {
            const auto orbital = basis.orbitalIndex(block.block, b);
            buffers.particle_basis[slot](n, b) = basis.value<T>(orbital) * basis.norms[orbital];
          }
        }
      }
    }
  }
  const bool individual_ratios = is_spinor_ ||
      std::any_of(psi.getOrbitals().begin(), psi.getOrbitals().end(), [](const auto& component) {
        return component->isMultiDet() || component->getClassName() == "SlaterDetWithBackflow";
      });
  for (size_t begin = 0; begin < samples_; begin += tile_)
  {
    const size_t count = std::min(tile_, samples_ - begin);
    {
      ScopedTimer timer(timers_.sample_basis);
      for (std::size_t index = 0; index < bases_.size(); ++index)
      {
        auto& basis = bases_[index];
        if (basis.representative < 0)
          continue;
        for (size_t m = 0; m < count; ++m)
        {
          basis.evaluate(particles, rsamples_[begin + m], is_spinor_ ? ssamples_[begin + m] : 0,
                         is_spinor_, false);
          for (std::size_t block = 0; block < basis.blockCount(); ++block)
            for (std::size_t b = 0; b < basis.blockSize(block); ++b)
            {
              const auto orbital = basis.orbitalIndex(block, b);
              buffers.samples[basis.sample_block_start + block](m, b) =
                  basis.value<T>(orbital) * basis.norms[orbital];
            }
        }
      }
    }
    {
      ScopedTimer timer(timers_.ratios);
      if (individual_ratios)
      {
        // Prepare each CI/adjoint group after the driver's accepted moves.
        // Rejected estimator moves preserve this cache across the complete tile.
        for (size_t species = 0; species < species_sizes_.size(); ++species)
        {
          if (species_sizes_[species] == 0)
            continue;
          psi.prepareGroup(particles, species);
          for (size_t m = 0; m < count; ++m)
          {
            const auto r = QMCTraits::PosType(rsamples_[begin + m]);
            for (int n = 0; n < species_sizes_[species]; ++n)
            {
              const int particle = species_firsts_[species] + n;
              const Real spin = is_spinor_ ? ssamples_[begin + m] : particles.spins[particle];
              particles.makeMoveWithSpin(particle, r - particles.R[particle], spin - particles.spins[particle]);
              buffers.ratios[species](n, m) = T(psi.calcRatio(particles, particle)) * samples_weights_[begin + m];
              psi.rejectMove(particle);
              particles.rejectMove(particle);
            }
          }
        }
      }
      else
        for (size_t m = 0; m < count; ++m)
        {
          particles.makeVirtualMoves(QMCTraits::PosType(rsamples_[begin + m]));
          psi.evaluateRatiosAlltoOne(particles, psi_ratios_);
          for (size_t species = 0; species < species_sizes_.size(); ++species)
            for (int n = 0; n < species_sizes_[species]; ++n)
              buffers.ratios[species](n, m) = T(psi_ratios_[species_firsts_[species] + n]) *
                  samples_weights_[begin + m];
        }
    }
    {
      ScopedTimer timer(timers_.products);
      for (std::size_t slot = 0; slot < matrix_blocks_.size(); ++slot)
      {
        const auto& block = matrix_blocks_[slot];
        if (species_sizes_[block.species] == 0)
          continue;
        obdm::accumulateTile(basis_first_[block.species], begin == 0, count,
                             buffers.particle_basis[slot], buffers.ratios[block.species],
                             buffers.samples[block.sample_slot], buffers.integrated_basis[slot],
                             buffers.projected_ratios[slot], buffers.number_matrix[slot]);
      }
    }
  }
  {
    ScopedTimer timer(timers_.products);
    for (std::size_t slot = 0; slot < matrix_blocks_.size(); ++slot)
    {
      const auto& block = matrix_blocks_[slot];
      if (species_sizes_[block.species] > 0)
        obdm::finishMatrix(basis_first_[block.species], buffers.particle_basis[slot],
                           buffers.integrated_basis[slot], buffers.number_matrix[slot]);
      else
        buffers.number_matrix[slot] = T(0);
    }
  }
  {
    ScopedTimer timer(timers_.accumulate);
    for (std::size_t slot = 0; slot < matrix_blocks_.size(); ++slot)
      for (std::size_t element = 0; element < buffers.number_matrix[slot].size(); ++element)
      {
        const auto value = walker.Weight * buffers.number_matrix[slot].data()[element];
        if constexpr (IsComplex_t<T>::value)
        {
          data_[matrix_blocks_[slot].data_offset + 2 * element] += value.real();
          data_[matrix_blocks_[slot].data_offset + 2 * element + 1] += value.imag();
        }
        else
          data_[matrix_blocks_[slot].data_offset + element] += value;
      }
  }
}
void OneBodyDensityMatrices::implAccumulate(const RefVector<MCPWalker>& walkers, const RefVector<ParticleSet>& psets,
                                           const RefVector<TrialWaveFunction>& wfns, RandomBase<FullPrecReal>& rng)
{
  validateWeights(walkers);
  if (walkers.size() != psets.size() || walkers.size() != wfns.size())
    throw std::runtime_error("OneBodyDensityMatrices: inconsistent walker/ParticleSet/wavefunction counts");
  validateProposalSources();
  for (size_t iw = 0; iw < walkers.size(); ++iw)
  {
    if (walkers[iw].get().Weight == 0)
      continue;
    evaluateMatrix(psets[iw], wfns[iw], walkers[iw], rng);
    walkers_weight_ += walkers[iw].get().Weight;
  }
}
void OneBodyDensityMatrices::accumulate(const RefVector<MCPWalker>& walkers, const RefVector<ParticleSet>& psets,
                                       const RefVector<TrialWaveFunction>& wfns, const RefVector<QMCHamiltonian>&,
                                       RandomBase<FullPrecReal>& rng)
{ implAccumulate(walkers, psets, wfns, rng); }
void OneBodyDensityMatrices::registerOperatorEstimator(hdf_archive& file)
{
  static auto& timer = createGlobalTimer("OneBodyDensityMatrixHDFRegistration", timer_level_fine);
  ScopedTimer measured(timer);
  // Bump when public paths, fields (required or optional), types, axes, encoding, units or conventions change.
  constexpr int schema_version = 1; // Twist metadata uses a fixed float64 storage type.
  const std::string convention = "direct";
  const bool species_summed = input_.get_species_summed();
  using Integrator = OneBodyDensityMatricesInput::Integrator;
  const auto integrator = input_.get_integrator();
  const std::string sampling = integrator == Integrator::DENSITY ? "density" :
      integrator == Integrator::UNIFORM ? "uniform" : "uniform_grid";
  const std::string domain = all_space_density_ ? "all_space" : "finite_cell";
  const int output_version = validateOutputIdentity(file, schema_version, 0);
  const bool continuing = file.is_group(my_name_);
  std::vector<std::size_t> channels;
  for (std::size_t species = 0; species < species_sizes_.size(); ++species)
    if (species_basis_[species] >= 0)
    {
      channels.push_back(species);
      if (species_summed)
        break;
    }
  const auto channel_path = [&](std::size_t species) {
    return species_summed ? hdf_path("sum") : hdf_path("species") / std::to_string(species);
  };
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
  h5desc_.clear();
  for (const std::size_t species : channels)
  {
    const auto& basis = bases_[species_basis_[species]];
    const auto channel = channel_path(species);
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
  }

  auto instance_path = std::string("/") + file.group_path_as_string();
  if (instance_path.back() != '/')
    instance_path += '/';
  instance_path += my_name_;
  writeVersionedMetadata(file, input_, output_version, "orbital_basis");
  file.push(hdf_path(my_name_) / "output_metadata");
  const std::string measure = is_spinor_ ? "dr^3*ds/(2*pi)" : "dr^3";
  const std::string normalization = input_.get_normalization() == OneBodyDensityMatricesInput::Normalization::SOURCE ?
      "source" : "numerical";
  writeInputBoolean(file, "species_summed", species_summed);
  file.write(sampling, "integrator");
  file.write(domain, "integration_domain");
  file.write(samples_, "sample_count");
  file.write(convention, "matrix_convention");
  file.write(std::string("conj(phi_a(x))*Psi_i(x)/Psi*weight(x)*phi_b(r_i)"), "matrix_element");
  file.write(measure, "integration_measure");
  file.write(normalization, "basis_normalization");
  file.write(std::string("1"), "value_units");
  const auto cell = lattice_.R * input_.get_scale();
  if (!all_space_density_)
  {
    file.write(cell, "measurement_cell");
    file.write(rcorner_, "measurement_corner");
    file.write(std::string("Bohr"), "measurement_length_units");
  }
  if (input_.get_normalization() == OneBodyDensityMatricesInput::Normalization::NUMERICAL || input_.get_check_normalization())
  {
    file.write(cell, "normalization_cell");
    file.write(rcorner_, "normalization_corner");
    file.write(std::string("Bohr"), "normalization_length_units");
  }
  if (integrator == Integrator::DENSITY)
  {
    const std::string proposal = all_space_density_ ? "q=mean_species(mean_basis(abs(phi)^2))" :
        "q=(1-density_fraction)/V+density_fraction*mean_species(mean_basis(abs(phi)^2))";
    file.write(proposal, "density_proposal");
    file.write(density_fraction_, "density_fraction");
    writeProposalReference(file);
  }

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
    obdm::writeBasisManifest(file, *basis.construction, basis.norms);
    file.write(basis.selected_native_axes, "selected_native_axes");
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

  obdm::OrbitalFileOrder file_order;
  for (const std::size_t species : channels)
  {
    const int index = species_basis_[species];
    const auto& basis = bases_[index];
    const auto channel = channel_path(species);
    file.push(channel, true);
    const std::string manifest_path = instance_path + "/output_metadata/orbital_manifest/basis_" + std::to_string(index);
    file.write(manifest_path, "basis_manifest");
    file.write(basis.names, "basis_sposets");
    file.write(basis.norms, "basis_factors");
    if (integrator == Integrator::DENSITY)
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
      std::copy(basis.kpoint_layout->definingCell().begin(),
                basis.kpoint_layout->definingCell().end(), defining_cell.data());
      file.write(kpoints, "kpoints");
      file.write(defining_cell, "kpoint_cell");
      file.write(std::string("cell"), "kpoint_units");
      file.write(std::string("Bohr"), "kpoint_cell_units");
      file.write(std::string("exp(+i*2*pi*dot(kpoint,n))"), "translation_phase");
      file.write(std::string("primitive_translation"), "symmetry_assumption");
    }
    const auto& logical = basis.construction->logical();
    for (std::size_t block = 0; block < basis.blockCount(); ++block)
    {
      if (basis.kpoint_layout)
        file.push("block_" + std::to_string(block), true);
      std::vector<int> axes(basis.blockSize(block));
      std::vector<std::int64_t> ordinals(axes.size(), -1);
      for (std::size_t axis = 0; axis < axes.size(); ++axis)
      {
        axes[axis] = basis.orbitalIndex(block, axis);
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
  file.pop();
}
} // namespace qmcplusplus
