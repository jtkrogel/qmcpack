//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
//
// Copyright (c) 2025 QMCPACK developers.
//
// File developed by: Jaron T. Krogel, krogeljt@ornl.gov, Oak Ridge National Laboratory
//
// File refactored from: MomentumEstimator.cpp
//////////////////////////////////////////////////////////////////////////////////////

#include "MomentumDistribution.h"
#include "TrialWaveFunction.h"
#include "CPU/BLAS.hpp"
#include "CPU/e2iphi.h"
#include <numeric>
#include <set>

namespace qmcplusplus
{
namespace
{
void checkProduct(size_t a, size_t b)
{
  if (a == 0 || b == 0 || a > static_cast<size_t>(std::numeric_limits<int>::max()) / b)
    throw UniformCommunicateError("MomentumDistribution: empty or excessive array extent");
}

std::shared_ptr<const EstimatorKSpaceGrid> makeGrid(const MomentumDistributionInput& input,
                                                    size_t np,
                                                    const Lattice& lattice,
                                                    const EstimatorKSpaceGrid::Position& twist)
{
  const bool directional = input.get_kmax0() > 0 || input.get_kmax1() > 0 || input.get_kmax2() > 0;
  const bool sphere      = input.get_kmax() > 0 || !directional;
  std::set<std::array<int, 3>> integers;
  const auto insert = [&](const EstimatorKSpaceGrid& grid) {
    for (const auto& n : grid.integers)
      integers.insert({n[0], n[1], n[2]});
  };
  if (sphere)
  {
    const auto cutoff = input.get_kmax() > 0 ? input.get_kmax() : 2 * std::cbrt(6 * M_PI * M_PI * np / lattice.Volume);
    insert(EstimatorKSpaceGrid::spherical(lattice, cutoff, twist, true));
  }
  if (directional)
    insert(
        EstimatorKSpaceGrid::reciprocalBox(lattice, {input.get_kmax0(), input.get_kmax1(), input.get_kmax2()}, twist));
  std::vector<EstimatorKSpaceGrid::IntegerVector> points;
  points.reserve(integers.size());
  for (const auto& n : integers)
    points.push_back({n[0], n[1], n[2]});
  if (points.empty())
    throw UniformCommunicateError("MomentumDistribution: the requested reciprocal grid is empty");
  // Lexicographic integer ordering preserves the historical MomentumDistribution order.
  return std::make_shared<const EstimatorKSpaceGrid>(EstimatorKSpaceGrid::explicitPoints(lattice, points, twist));
}
} // namespace

MomentumDistribution::MomentumDistribution(MomentumDistributionInput&& input,
                                           const ParticleSet& particles,
                                           DataLocality locality)
    : MomentumDistribution(std::move(input),
                           particles.getTotalNum(),
                           particles.getTwist(),
                           particles.getLattice(),
                           &particles,
                           locality)
{}

MomentumDistribution::MomentumDistribution(MomentumDistributionInput&& input,
                                           size_t np,
                                           const PosType& twist,
                                           const Lattice& lattice,
                                           DataLocality locality)
    : MomentumDistribution(std::move(input), np, twist, lattice, nullptr, locality)
{}

MomentumDistribution::MomentumDistribution(MomentumDistributionInput&& input,
                                           size_t np,
                                           const PosType& twist_in,
                                           const Lattice& lattice_in,
                                           const ParticleSet* particles,
                                           DataLocality locality)
    : OperatorEstBase(locality, input.get_name(), std::string(MomentumDistributionInput::type_tag)),
      input_(std::move(input)),
      twist(twist_in),
      lattice(lattice_in),
      norm_nofK(Real(1) / input_.get_samples()),
      num_particles_(np)
{
  if (particles)
    setOutputParticles(*particles);
  checkProduct(np, input_.get_samples());
  if (locality != DataLocality::crowd && locality != DataLocality::rank)
    throw UniformCommunicateError("MomentumDistribution: unsupported data locality");
  for (int d = 0; d < 3; ++d)
    if (!lattice.BoxBConds[d])
      throw UniformCommunicateError("MomentumDistribution: reciprocal occupations require a fully periodic cell");
  if (particles)
  {
    species_offsets_.push_back(0);
    for (int species = 0; species < particles->groups(); ++species)
    {
      populations_.push_back(particles->groupsize(species));
      species_offsets_.push_back(particles->last(species));
    }
    if (particles->getSpeciesSet().size() != populations_.size() || species_offsets_.back() != np)
      throw UniformCommunicateError("MomentumDistribution: inconsistent species metadata");
  }
  else
  {
    populations_.push_back(np);
    species_offsets_ = {0, np};
  }
  grid_ = makeGrid(input_, np, lattice, EstimatorKSpaceGrid::Position(twist));
  allocate();
  app_log() << "  MomentumDistribution " << my_name_ << ": " << grid_->cartesian.size() << " k points, "
            << input_.get_samples() << " samples, " << populations_.size() << " species channels\n";
}

MomentumDistribution::MomentumDistribution(const MomentumDistribution& other)
    : OperatorEstBase(other),
      input_(other.input_),
      twist(other.twist),
      lattice(other.lattice),
      norm_nofK(other.norm_nofK),
      num_particles_(other.num_particles_),
      grid_(other.grid_),
      populations_(other.populations_),
      species_offsets_(other.species_offsets_),
      kernel_(other.kernel_)
{
  allocate();
}

MomentumDistribution::MomentumDistribution(const MomentumDistribution& other, DataLocality locality)
    : MomentumDistribution(other)
{
  data_locality_ = locality;
}

void MomentumDistribution::allocate()
{
  const size_t samples     = input_.get_samples();
  const size_t num_kpoints = grid_->cartesian.size();
  const size_t width       = std::min(k_tile, num_kpoints);
  checkProduct(num_kpoints, populations_.size());
  checkProduct(num_particles_, width);
  checkProduct(samples, width);
  data_.assign(num_kpoints * populations_.size(), 0);
  psi_ratios.resize(num_particles_);
  psi_ratios_all.resize(num_particles_, samples);
  vPos.resize(samples);
  particle_cos_.resize(num_particles_, width);
  particle_sin_.resize(num_particles_, width);
  sample_cos_.resize(samples, width);
  sample_sin_.resize(samples, width);
  contraction_.resize(width, samples);
#ifdef QMC_COMPLEX
  particle_complex_.resize(num_particles_, width);
#else
  contraction_imag_.resize(width, samples);
#endif
  nofK.resize(width);
  for (const auto& n : grid_->integers)
    for (int d = 0; d < 3; ++d)
    {
      const auto magnitude = std::abs(static_cast<int64_t>(n[d]));
      if (magnitude > std::numeric_limits<int>::max())
        continue; // Large sparse indices use direct trigonometry below.
      max_m_[d] = std::max(max_m_[d], static_cast<int>(magnitude));
    }
  bool bounded = true;
  for (const auto& n : grid_->integers)
    for (int d = 0; d < 3; ++d)
      bounded &= std::abs(static_cast<int64_t>(n[d])) <= 256;
  const size_t table_rows = 2 * static_cast<size_t>(*std::max_element(max_m_.begin(), max_m_.end())) + 1;
  if (bounded && table_rows <= 4 * num_kpoints)
  {
    phase_tables_ = std::make_unique<PhaseFactors1D<3, 64, Real>>(max_m_, twist);
    position_tile_.resize(64);
  }
}

std::unique_ptr<OperatorEstBase> MomentumDistribution::spawnCrowdClone() const
{
  if (data_locality_ != DataLocality::crowd)
    throw std::runtime_error("MomentumDistribution: only crowd storage is implemented");
  return std::make_unique<MomentumDistribution>(*this, DataLocality::crowd);
}

void MomentumDistribution::validateParticles(const ParticleSet& particles) const
{
  if (particles.isSpinor() != particle_is_spinor_)
    throw std::runtime_error("MomentumDistribution: spinor context changed or was absent at construction");
  if (particles.getTotalNum() != num_particles_)
    throw std::runtime_error("MomentumDistribution: particle count changed");
  if (output_particles_)
    for (size_t species = 0; species < populations_.size(); ++species)
      if (particles.groups() != populations_.size() || particles.groupsize(species) != populations_[species])
        throw std::runtime_error("MomentumDistribution: species partition changed");
  for (int d = 0; d < 3; ++d)
  {
    if (particles.getTwist()[d] != twist[d] || !particles.getLattice().BoxBConds[d])
      throw std::runtime_error("MomentumDistribution: twist or boundary conditions changed");
    for (int j = 0; j < 3; ++j)
      if (particles.getLattice().R(d, j) != lattice.R(d, j))
        throw std::runtime_error("MomentumDistribution: lattice changed; construct a new reciprocal grid");
  }
}

void MomentumDistribution::computePhases(const PosType* positions,
                                         size_t count,
                                         size_t kbegin,
                                         size_t nk,
                                         Matrix<Real>& cosine,
                                         Matrix<Real>& sine)
{
  for (size_t begin = 0; begin < count; begin += 64)
  {
    const size_t batch = std::min(size_t(64), count - begin);
    if (phase_tables_)
    {
      for (int d = 0; d < 3; ++d)
        for (size_t p = 0; p < batch; ++p)
          position_tile_.data(d)[p] = positions[begin + p][d];
      phase_tables_->compute(lattice, position_tile_, 0, batch);
      alignas(QMC_SIMD_ALIGNMENT) Real real[64], imag[64];
      for (size_t k = 0; k < nk; ++k)
      {
        phase_tables_->evalBatch(grid_->integers[kbegin + k], batch, real, imag);
        for (size_t p = 0; p < batch; ++p)
        {
          cosine(begin + p, k) = real[p];
          sine(begin + p, k)   = imag[p];
        }
      }
    }
    else
      for (size_t p = begin; p < begin + batch; ++p)
        for (size_t k = 0; k < nk; ++k)
        {
          const auto phase = dot(grid_->cartesian[kbegin + k], EstimatorKSpaceGrid::Position(positions[p]));
          cosine(p, k)     = std::cos(phase);
          sine(p, k)       = std::sin(phase);
        }
  }
}

void MomentumDistribution::contract(size_t first, size_t last, size_t nk, Real* result)
{
  std::fill_n(result, nk, Real(0));
  const int samples = input_.get_samples();
  const int stride  = particle_cos_.cols();
  if (first == last)
    return;
  const bool use_blas =
      kernel_ == Kernel::blas || (kernel_ == Kernel::automatic && (last - first) * samples * nk >= 16384);
  if (use_blas)
  {
    // Row-major C=P^T R: a plain transpose, NOT a conjugate transpose.
#ifdef QMC_COMPLEX
    BLAS::gemm('N', 'T', samples, static_cast<int>(nk), static_cast<int>(last - first), Value(1), psi_ratios_all[first],
               samples, particle_complex_[first], stride, Value(0), contraction_.data(), samples);
#else
    BLAS::gemm('N', 'T', samples, static_cast<int>(nk), static_cast<int>(last - first), Real(1), psi_ratios_all[first],
               samples, particle_cos_[first], stride, Real(0), contraction_.data(), samples);
    BLAS::gemm('N', 'T', samples, static_cast<int>(nk), static_cast<int>(last - first), Real(1), psi_ratios_all[first],
               samples, particle_sin_[first], stride, Real(0), contraction_imag_.data(), samples);
#endif
    for (size_t k = 0; k < nk; ++k)
      for (int s = 0; s < samples; ++s)
#ifdef QMC_COMPLEX
        result[k] += contraction_(k, s).real() * sample_cos_(s, k) + contraction_(k, s).imag() * sample_sin_(s, k);
#else
        result[k] += contraction_(k, s) * sample_cos_(s, k) + contraction_imag_(k, s) * sample_sin_(s, k);
#endif
  }
  else
    for (size_t p = first; p < last; ++p)
      for (int s = 0; s < samples; ++s)
      {
        const Real a            = std::real(psi_ratios_all(p, s));
        const Real b            = std::imag(psi_ratios_all(p, s));
        const Real* restrict pc = particle_cos_[p];
        const Real* restrict ps = particle_sin_[p];
        const Real* restrict sc = sample_cos_[s];
        const Real* restrict ss = sample_sin_[s];
#pragma omp simd
        for (size_t k = 0; k < nk; ++k)
          result[k] += (pc[k] * sc[k] + ps[k] * ss[k]) * a - (ps[k] * sc[k] - pc[k] * ss[k]) * b;
      }
}

void MomentumDistribution::evaluateMomentum(const ParticleSet& particles, Real weight)
{
  const size_t num_kpoints = grid_->cartesian.size();
  for (size_t begin = 0; begin < num_kpoints; begin += k_tile)
  {
    const size_t nk = std::min(k_tile, num_kpoints - begin);
    computePhases(particles.R.data(), num_particles_, begin, nk, particle_cos_, particle_sin_);
    computePhases(vPos.data(), vPos.size(), begin, nk, sample_cos_, sample_sin_);
#ifdef QMC_COMPLEX
    for (size_t p = 0; p < num_particles_; ++p)
      for (size_t k = 0; k < nk; ++k)
        particle_complex_(p, k) = Complex(particle_cos_(p, k), particle_sin_(p, k));
#endif
    for (size_t channel = 0; channel < populations_.size(); ++channel)
    {
      contract(species_offsets_[channel], species_offsets_[channel + 1], nk, nofK.data());
      Real* result     = data_.data() + channel * num_kpoints + begin;
      const Real scale = weight * norm_nofK;
#pragma omp simd
      for (size_t k = 0; k < nk; ++k)
        result[k] += scale * nofK[k];
    }
  }
}

void MomentumDistribution::accumulate(const RefVector<MCPWalker>& walkers,
                                      const RefVector<ParticleSet>& psets,
                                      const RefVector<TrialWaveFunction>& wfns,
                                      const RefVector<QMCHamiltonian>&,
                                      RandomBase<FullPrecRealType>& rng)
{
  validateWeights(walkers);
  if (walkers.size() != psets.size() || walkers.size() != wfns.size())
    throw std::runtime_error("MomentumDistribution: inconsistent walker, ParticleSet or wavefunction counts");
  for (size_t iw = 0; iw < walkers.size(); ++iw)
  {
    const Real weight = walkers[iw].get().Weight;
    if (weight == 0)
      continue;
    auto& particles = psets[iw].get();
    validateParticles(particles);
    auto& psi = wfns[iw].get();
    // A spinor orbital depends on the spin of the electron being moved. The
    // all-to-one shortcut evaluates a single orbital vector and cannot retain
    // distinct electron spins. CI/backflow components lack a valid shortcut too.
    const bool individual_ratios =
        particles.isSpinor() ||
        std::any_of(psi.getOrbitals().begin(), psi.getOrbitals().end(), [](const auto& component) {
          return component->isMultiDet() || component->getClassName() == "SlaterDetWithBackflow";
        });
    for (auto& position : vPos)
    {
      PosType reduced;
      for (int d = 0; d < 3; ++d)
        reduced[d] = rng();
      // Phases use this same stored native position, including mixed-precision rounding.
      position = lattice.toCart(reduced);
    }
    if (individual_ratios)
    {
      // Accepted moves in another group invalidate precomputed CI/adjoint data.
      // All estimator moves are rejected, so one preparation per group suffices
      // for every sample of this unchanged physical walker.
      for (int group = 0; group < particles.groups(); ++group)
      {
        if (particles.first(group) == particles.last(group))
          continue;
        psi.prepareGroup(particles, group);
        for (size_t sample = 0; sample < vPos.size(); ++sample)
          for (int particle = particles.first(group); particle < particles.last(group); ++particle)
          {
            particles.makeMoveWithSpin(particle, vPos[sample] - particles.R[particle], 0);
            psi_ratios_all(particle, sample) = psi.calcRatio(particles, particle);
            psi.rejectMove(particle);
            particles.rejectMove(particle);
          }
      }
    }
    else
      for (size_t sample = 0; sample < vPos.size(); ++sample)
      {
        particles.makeVirtualMoves(vPos[sample]);
        psi.evaluateRatiosAlltoOne(particles, psi_ratios);
        for (size_t particle = 0; particle < num_particles_; ++particle)
          psi_ratios_all(particle, sample) = psi_ratios[particle];
      }
    evaluateMomentum(particles, weight);
    walkers_weight_ += weight;
  }
}

void MomentumDistribution::collect(const RefVector<OperatorEstBase>& estimators)
{
  if (data_locality_ != DataLocality::crowd)
    throw std::runtime_error("MomentumDistribution: collection requires crowd storage");
  OperatorEstBase::collect(estimators);
}

void MomentumDistribution::registerOperatorEstimator(hdf_archive& file)
{
  // Bump when public paths, fields (required or optional), types, axes, encoding, units or conventions change.
  constexpr int schema_version = 1; // Twist metadata uses a fixed float64 storage type.
  const auto existing_version  = validateOutputIdentity(file, schema_version, 0);
  const auto& kPoints          = grid_->cartesian;
  if (existing_version.has_value())
    requireOutputField(file, "kpoints", kPoints);

  h5desc_.clear();
  for (size_t species = 0; species < populations_.size(); ++species)
  {
    h5desc_.emplace_back(hdf_path(my_name_) / "species" / std::to_string(species));
    h5desc_.back().set_dimensions({static_cast<int>(kPoints.size())}, species * kPoints.size());
  }
  writeVersionedMetadata(file, input_, schema_version, existing_version, "reciprocal_vector");
  file.push(hdf_path(my_name_) / "output_metadata");
  file.write(kPoints, "kpoints");
  file.write(std::vector<int>(kPoints.size(), 1), "kweights");
  file.write(grid_->integers, "kpoints_integer");
  file.write(lattice.R, "kpoint_cell");
  if (input_.get_kmax() == 0 && input_.get_kmax0() == 0 && input_.get_kmax1() == 0 && input_.get_kmax2() == 0)
    file.write(Real(2) * std::cbrt(6 * M_PI * M_PI * num_particles_ / lattice.Volume), "automatic_kmax");
  file.write(std::string("1/Bohr"), "kpoint_units");
  file.write(std::string("1"), "value_units");
  file.write(std::string("occupation_per_kpoint"), "normalization");
  file.write(std::string("Re[exp(+i*k.(r_i-r'))*Psi_i(r')/Psi], k=G+twist"), "phase_convention");
  if (!output_particles_)
  {
    file.push(hdf_path("species") / "0", true);
    file.write(std::string("0"), "name");
    file.write(populations_.front(), "population");
    file.pop();
  }
  file.pop();
}
} // namespace qmcplusplus
