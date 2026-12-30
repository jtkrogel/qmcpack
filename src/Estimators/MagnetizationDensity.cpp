//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
//
// Copyright (c) 2025 QMCPACK developers.
//
// File developed by: Raymond Clay, rclay@sandia.gov, Sandia National Laboratories
//
// File created by: Raymond Clay, rclay@sandia.gov, Sandia National Laboratories
//////////////////////////////////////////////////////////////////////////////////////
#include "MagnetizationDensity.h"
#include "TrialWaveFunction.h"

namespace qmcplusplus
{
MagnetizationDensity::MagnetizationDensity(MagnetizationDensityInput&& input, const Lattice& lattice)
    : OperatorEstBase(DataLocality::crowd, input.get_name(), std::string(MagnetizationDensityInput::type_tag)),
      input_(std::move(input)),
      integrator_(input_.get_integrator()),
      lattice_(lattice),
      geometry_(input_.get_geometry(), lattice_),
      nsamples_(input_.get_nsamples())
{
  if (geometry_.parameters().npoints > static_cast<size_t>(std::numeric_limits<int>::max()) / DIM)
    throw UniformCommunicateError("MagnetizationDensity: grid data exceeds supported output size");
  data_.assign(getFullDataSize(), 0);
  spin_nodes_.resize(nsamples_);
  spin_displacements_.resize(nsamples_);
  position_displacements_.assign(nsamples_, Position(0));
  ratios_.resize(nsamples_);
  quadrature_weights_.assign(nsamples_, FullPrecReal(1) / nsamples_);
  sin_nodes_.resize(nsamples_);
  cos_nodes_.resize(nsamples_);
  if (integrator_ == Integrator::SIMPSONS)
  {
    for (int s = 0; s < nsamples_; ++s)
      quadrature_weights_[s] =
          (s == 0 || s == nsamples_ - 1 ? 1 : (s % 2 ? 4 : 2)) / (FullPrecReal(3) * (nsamples_ - 1));
    prepareNodes();
  }
  if (input_.get_write_report())
    app_log() << "MagnetizationDensity " << my_name_ << ": grid " << geometry_.parameters().grid << ", samples "
              << nsamples_ << '\n';
}

MagnetizationDensity::MagnetizationDensity(MagnetizationDensityInput&& input, const ParticleSet& particles)
    : MagnetizationDensity(std::move(input), particles.getLattice())
{
#ifndef QMC_COMPLEX
  throw UniformCommunicateError("MagnetizationDensity requires a complex spinor calculation");
#endif
  setOutputParticles(particles);
  if (!particles.isSpinor())
    throw UniformCommunicateError("MagnetizationDensity requires a spinor ParticleSet");
  if (particles.groups() != 1)
    throw UniformCommunicateError("MagnetizationDensity requires one spinor species");
}

MagnetizationDensity::MagnetizationDensity(const MagnetizationDensity& other)
    : OperatorEstBase(other),
      input_(other.input_),
      integrator_(other.integrator_),
      lattice_(other.lattice_),
      geometry_(other.geometry_, lattice_),
      nsamples_(other.nsamples_),
      spin_nodes_(other.spin_nodes_),
      spin_displacements_(other.spin_displacements_),
      position_displacements_(other.position_displacements_),
      ratios_(other.ratios_),
      quadrature_weights_(other.quadrature_weights_),
      sin_nodes_(other.sin_nodes_),
      cos_nodes_(other.cos_nodes_)
{
  data_.assign(getFullDataSize(), 0);
}

MagnetizationDensity::MagnetizationDensity(const MagnetizationDensity& other, DataLocality locality)
    : MagnetizationDensity(other)
{
  data_locality_ = locality;
}

std::unique_ptr<OperatorEstBase> MagnetizationDensity::spawnCrowdClone() const
{
  if (data_locality_ != DataLocality::crowd)
    throw UniformCommunicateError("MagnetizationDensity: only crowd storage is implemented");
  return std::make_unique<MagnetizationDensity>(*this, DataLocality::crowd);
}

void MagnetizationDensity::prepareNodes(RandomBase<FullPrecReal>* rng)
{
  if (integrator_ == Integrator::SIMPSONS)
    for (int s = 0; s < nsamples_; ++s)
      spin_nodes_[s] = FullPrecReal(2) * M_PI * s / (nsamples_ - 1);
  else
  {
    if (!rng)
      throw std::runtime_error("MagnetizationDensity: Monte Carlo nodes require the crowd RNG");
    for (auto& node : spin_nodes_)
      node = FullPrecReal(2) * M_PI * (*rng)();
  }
  for (int s = 0; s < nsamples_; ++s)
  {
    sin_nodes_[s] = std::sin(FullPrecReal(spin_nodes_[s]));
    cos_nodes_[s] = std::cos(FullPrecReal(spin_nodes_[s]));
  }
}

TinyVector<MagnetizationDensity::FullPrecReal, 3> MagnetizationDensity::spinIntegral(ParticleSet& particles,
                                                                                     TrialWaveFunction& psi,
                                                                                     VirtualParticleSet& virtuals,
                                                                                     int p,
                                                                                     RandomBase<FullPrecReal>& rng)
{
  if (integrator_ == Integrator::MONTECARLO)
    prepareNodes(&rng);
  for (int s = 0; s < nsamples_; ++s)
    spin_displacements_[s] = spin_nodes_[s] - particles.spins[p];
  virtuals.makeMovesWithSpin(particles, p, position_displacements_, spin_displacements_);
  // Set the canonical native nodes exactly: subtract/add rounding otherwise
  // depends on the reference particle's spin and would misalign cached phases.
  for (int s = 0; s < nsamples_; ++s)
    virtuals.spins[s] = spin_nodes_[s];
  psi.evaluateRatios(virtuals, ratios_);
  const FullPrecReal ci = std::cos(FullPrecReal(particles.spins[p]));
  const FullPrecReal si = std::sin(FullPrecReal(particles.spins[p]));
  FullPrecReal mx = 0, my = 0, mz = 0;
#pragma omp simd reduction(+ : mx, my, mz)
  for (int s = 0; s < nsamples_; ++s)
  {
    const FullPrecReal a = std::real(ratios_[s]), b = std::imag(ratios_[s]);
    const FullPrecReal cs = cos_nodes_[s], ss = sin_nodes_[s];
    const FullPrecReal w = 2 * quadrature_weights_[s];
    mx += w * (cs * ci - ss * si) * a;
    my += w * (ss * ci + cs * si) * a;
    mz += w * (ss * ci - cs * si) * b;
  }
  return {mx, my, mz};
}

void MagnetizationDensity::accumulate(const RefVector<MCPWalker>& walkers,
                                      const RefVector<ParticleSet>& psets,
                                      const RefVector<TrialWaveFunction>& wfns,
                                      const RefVector<QMCHamiltonian>&,
                                      RandomBase<FullPrecReal>& rng)
{
  validateWeights(walkers);
  if (walkers.size() != psets.size() || walkers.size() != wfns.size())
    throw std::runtime_error("MagnetizationDensity: inconsistent walker/ParticleSet/wavefunction counts");
  for (size_t iw = 0; iw < walkers.size(); ++iw)
  {
    const FullPrecReal weight = walkers[iw].get().Weight;
    if (weight == 0)
      continue;
    auto& particles = psets[iw].get();
    if (!particles.isSpinor())
      throw std::runtime_error("MagnetizationDensity requires a spinor ParticleSet");
#ifndef QMC_COMPLEX
    throw std::runtime_error("MagnetizationDensity requires a complex spinor calculation");
#endif
    const auto& current = particles.getLattice();
    if (!qmcplusplus::isfinite(det(current.R)) || det(current.R) == 0 ||
        (geometry_.isFolded() && current.SuperCellEnum != SUPERCELL_BULK) ||
        (!geometry_.hasCustomCell() && current.SuperCellEnum == SUPERCELL_OPEN))
      throw std::runtime_error("MagnetizationDensity: invalid changed simulation cell");
    lattice_          = current;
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
    walkers_weight_ += weight;
    // Distance tables may refer to this physical walker. Reuse within its
    // particle loop, then destroy before switching to another walker/source.
    std::unique_ptr<VirtualParticleSet> virtuals;
    for (int p = 0; p < particles.getTotalNum(); ++p)
      if (const auto bin = geometry_.index(RectilinearGrid::Position(particles.R[p]), bounds))
      {
        if (!virtuals)
          virtuals = std::make_unique<VirtualParticleSet>(particles);
        const auto integral = spinIntegral(particles, wfns[iw], *virtuals, p, rng);
        for (int d = 0; d < DIM; ++d)
          data_[DIM * *bin + d] += weight * integral[d];
      }
  }
}

void MagnetizationDensity::collect(const RefVector<OperatorEstBase>& estimators)
{
  if (data_locality_ != DataLocality::crowd)
    throw std::runtime_error("MagnetizationDensity: collection requires crowd storage");
  OperatorEstBase::collect(estimators);
}

size_t MagnetizationDensity::computeBin(const Position& r, unsigned int component) const
{
  if (component >= DIM)
    throw std::runtime_error("MagnetizationDensity: component index is out of range");
  const auto bin = geometry_.index(RectilinearGrid::Position(r), geometry_.makeBounds());
  return bin ? DIM * *bin + component : getFullDataSize();
}

void MagnetizationDensity::generateUniformGrid(std::vector<Real>& nodes, Real start, Real stop) const
{
  if (nodes.size() < 2 || !qmcplusplus::isfinite(start) || !qmcplusplus::isfinite(stop) || stop <= start)
    throw std::runtime_error("MagnetizationDensity: invalid uniform integration interval");
  for (size_t s = 0; s < nodes.size(); ++s)
    nodes[s] = FullPrecReal(start) + (FullPrecReal(stop) - start) * s / (nodes.size() - 1);
}

void MagnetizationDensity::generateRandomGrid(std::vector<Real>& nodes,
                                              RandomBase<FullPrecReal>& rng,
                                              Real start,
                                              Real stop) const
{
  if (!qmcplusplus::isfinite(start) || !qmcplusplus::isfinite(stop) || stop <= start)
    throw std::runtime_error("MagnetizationDensity: invalid Monte Carlo integration interval");
  for (auto& node : nodes)
    node = FullPrecReal(start) + (FullPrecReal(stop) - start) * rng();
}

void MagnetizationDensity::registerOperatorEstimator(hdf_archive& file)
{
  // Bump when public paths, fields (required or optional), types, axes, encoding, units or conventions change.
  constexpr int schema_version = 1; // Twist metadata uses a fixed float64 storage type.
  const auto existing_version  = validateOutputIdentity(file, schema_version, 0);
  if (existing_version.has_value())
    geometry_.validateMetadata(file, my_name_, my_type_);

  h5desc_.clear();
  h5desc_.emplace_back(hdf_path(my_name_) / "species" / "0");
  h5desc_.back().set_dimensions({static_cast<int>(geometry_.parameters().npoints), DIM}, 0);
  writeVersionedMetadata(file, input_, schema_version, existing_version, "cartesian_histogram");
  file.push(hdf_path(my_name_) / "output_metadata");
  geometry_.writeMetadata(file);
  file.write(std::vector<std::string>{"x", "y", "z"}, "components");
  file.write(std::string("1"), "value_units");
  file.write(std::string("1/Bohr^3"), "density_units");
  file.write(std::string("pauli_voxel_integral"), "normalization");
  file.write(std::string("ds/(2*pi)"), "spin_measure");
  file.write(std::string(integrator_ == Integrator::SIMPSONS ? "simpsons" : "montecarlo"), "integrator");
  file.write(nsamples_, "spin_samples");
  file.pop();
}
} // namespace qmcplusplus
