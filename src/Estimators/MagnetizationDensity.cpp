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

  // Simpson nodes and weights are fixed for the run. Both integration methods use the measure ds/(2*pi).
  if (integrator_ == Integrator::SIMPSONS)
  {
    for (int s = 0; s < nsamples_; ++s)
      quadrature_weights_[s] =
          (s == 0 || s == nsamples_ - 1 ? 1 : (s % 2 ? 4 : 2)) / (FullPrecReal(3) * (nsamples_ - 1));
    generateUniformGrid(spin_nodes_, 0, 2 * M_PI);
    updateSpinPhases();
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

void MagnetizationDensity::updateSpinPhases()
{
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
  {
    generateRandomGrid(spin_nodes_, rng, 0, 2 * M_PI);
    updateSpinPhases();
  }

  // Change only the spin angle. All virtual positions coincide with the particle being measured.
  for (int s = 0; s < nsamples_; ++s)
    spin_displacements_[s] = spin_nodes_[s] - particles.spins[p];
  virtuals.makeMovesWithSpin(particles, p, position_displacements_, spin_displacements_);

  // Set the canonical native nodes exactly: subtract/add rounding otherwise
  // depends on the reference particle's spin and would misalign cached phases.
  for (int s = 0; s < nsamples_; ++s)
    virtuals.spins[s] = spin_nodes_[s];
  psi.evaluateRatios(virtuals, ratios_);

  // The transverse Pauli kernels depend on the sum of the two spin angles. The longitudinal kernel uses their
  // difference and the imaginary part of the ratio.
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
  if (walkers.empty())
    return;

  // The walkers in a crowd share the same simulation cell.
  lattice_          = psets.front().get().getLattice();
  const auto bounds = geometry_.measurementBounds();

  for (size_t iw = 0; iw < walkers.size(); ++iw)
  {
    const FullPrecReal weight = walkers[iw].get().Weight;
    if (weight == 0)
      continue;

    auto& particles = psets[iw].get();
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

size_t MagnetizationDensity::computeBin(const Position& r, unsigned int component) const
{
  assert(component < DIM);
  const auto bin = geometry_.index(RectilinearGrid::Position(r), geometry_.makeBounds());
  return bin ? DIM * *bin + component : getFullDataSize();
}

void MagnetizationDensity::generateUniformGrid(std::vector<Real>& nodes, FullPrecReal start, FullPrecReal stop) const
{
  assert(nodes.size() >= 2 && stop > start);
  for (size_t s = 0; s < nodes.size(); ++s)
    nodes[s] = start + (stop - start) * s / (nodes.size() - 1);
}

void MagnetizationDensity::generateRandomGrid(std::vector<Real>& nodes,
                                              RandomBase<FullPrecReal>& rng,
                                              FullPrecReal start,
                                              FullPrecReal stop) const
{
  assert(stop > start);
  for (auto& node : nodes)
    node = start + (stop - start) * rng();
}

void MagnetizationDensity::registerOperatorEstimator(hdf_archive& file)
{
  // Bump when public paths, fields (required or optional), types, axes, encoding, units or conventions change.
  constexpr int schema_version = 0;
  const bool continuing        = validateOutputIdentity(file, schema_version);
  if (continuing)
    geometry_.validateMetadata(file, my_name_, my_type_);

  h5desc_.clear();
  h5desc_.emplace_back(hdf_path(my_name_) / "species" / "0");
  h5desc_.back().set_dimensions({static_cast<int>(geometry_.parameters().npoints), DIM}, 0);

  writeVersionedMetadata(file, input_, schema_version, continuing, "cartesian_histogram");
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
