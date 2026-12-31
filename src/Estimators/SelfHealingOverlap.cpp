//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
//
// Copyright (c) 2021 QMCPACK developers.
//
// File developed by: Jaron T. Krogel, krogeljt@ornl.gov, Oak Ridge National Laboratory
//
//////////////////////////////////////////////////////////////////////////////////////

#include "SelfHealingOverlap.h"
#include "TrialWaveFunction.h"
#include "QMCWaveFunctions/Fermion/MultiSlaterDetBase.h"
#include "CPU/finite.hpp"
#include <cassert>
#include <limits>
#include <numeric>

namespace qmcplusplus
{
SelfHealingOverlap::SelfHealingOverlap(SelfHealingOverlapInput&& input,
                                       const TrialWaveFunction& wavefunction,
                                       DataLocality locality)
    : OperatorEstBase(locality, input.get_name(), std::string(SelfHealingOverlapInput::type_tag)),
      input_(std::move(input)),
      use_param_deriv(input_.get_param_deriv())
{
  if (locality != DataLocality::crowd)
    throw UniformCommunicateError("SelfHealingOverlap: only crowd accumulation is supported");
  if (use_param_deriv)
    throw UniformCommunicateError("SelfHealingOverlap: parameter-derivative mode is unsupported");

  // Identify the determinant expansion and the factors contributing to the correlation weight.
  const auto& components        = wavefunction.getOrbitals();
  std::size_t multideterminants = 0, other_fermions = 0;
  for (std::size_t i = 0; i < components.size(); ++i)
    if (components[i]->isMultiDet())
    {
      ++multideterminants;
      msd_index_ = i;
    }
    else if (components[i]->isFermionic())
      ++other_fermions;
    else
      correlation_indices_.push_back(i);

  if (multideterminants != 1 || other_fermions != 0)
    throw UniformCommunicateError("SelfHealingOverlap: requires exactly one multideterminant component; "
                                  "single-determinant modes are unsupported");
  const auto& msd = dynamic_cast<const MultiSlaterDetBase&>(*components[msd_index_]);
  if (msd.hasCSF())
    throw UniformCommunicateError(
        "SelfHealingOverlap: CSF coefficients are unsupported; use a CI determinant expansion");

  const auto count                           = msd.getLinearExpansionCoefs().size();
  constexpr std::size_t components_per_value = IsComplex_t<ValueType>::value ? 2 : 1;
  if (count == 0 || count > static_cast<std::size_t>(std::numeric_limits<int>::max()) / components_per_value)
    throw UniformCommunicateError("SelfHealingOverlap: invalid coefficient count");

  determinant_source_ = msd.getDeterminantSource();
  if (determinant_source_ && determinant_source_->indices.size() != count)
    throw UniformCommunicateError("SelfHealingOverlap: determinant source index count differs from CI expansion");

  det_ratios.resize(count);
  data_.resize(count * components_per_value, 0);
  contributions_.resize(data_.size());
}

SelfHealingOverlap::SelfHealingOverlap(const SelfHealingOverlap& other, DataLocality locality)
    : SelfHealingOverlap(other)
{
  data_locality_ = locality;
  data_.resize(other.data_.size(), 0);
}

std::unique_ptr<OperatorEstBase> SelfHealingOverlap::spawnCrowdClone() const
{
  return std::make_unique<SelfHealingOverlap>(*this, data_locality_);
}

void SelfHealingOverlap::startBlock(int) {}

void SelfHealingOverlap::accumulate(const RefVector<MCPWalker>& walkers,
                                    const RefVector<ParticleSet>&,
                                    const RefVector<TrialWaveFunction>& wavefunctions,
                                    const RefVector<QMCHamiltonian>&,
                                    RandomBase<FullPrecRealType>&)
{
  for (std::size_t iw = 0; iw < walkers.size(); ++iw)
  {
    const FullPrecRealType weight = walkers[iw].get().Weight;
    if (weight == 0)
      continue;

    // All wavefunction clones have the component order established at construction.
    const auto& components = wavefunctions[iw].get().getOrbitals();
    assert(components[msd_index_]->isMultiDet());
    auto& msd = static_cast<MultiSlaterDetBase&>(*components[msd_index_]);
    msd.calcIndividualDetRatios(det_ratios);
    assert(det_ratios.size() * (IsComplex_t<ValueType>::value ? 2 : 1) == data_.size());

    // Remove |J|^2 from the sampling weight using the log magnitudes of the correlation factors.
    WaveFunctionComponent::LogValue correlation_log = 0;
    for (const auto index : correlation_indices_)
      correlation_log += components[index]->get_log_value();
    const FullPrecRealType weighted_prefactor = weight * std::exp(-2 * std::real(correlation_log));

    // The overlap uses the conjugate determinant ratio, so the imaginary component changes sign.
#pragma omp simd
    for (std::size_t coefficient = 0; coefficient < det_ratios.size(); ++coefficient)
    {
#ifndef QMC_COMPLEX
      contributions_[coefficient] = weighted_prefactor * det_ratios[coefficient];
#else
      contributions_[2 * coefficient]     = weighted_prefactor * std::real(det_ratios[coefficient]);
      contributions_[2 * coefficient + 1] = -weighted_prefactor * std::imag(det_ratios[coefficient]);
#endif
    }

    // Check the weighted result before adding any part of this walker to the block.
    if (!qmcplusplus::allFinite(contributions_.data(), contributions_.size()))
      throw std::runtime_error("SelfHealingOverlap: nonfinite weighted contribution");

    walkers_weight_ += weight;
#pragma omp simd
    for (std::size_t element = 0; element < data_.size(); ++element)
      data_[element] += contributions_[element];
  }
}

void SelfHealingOverlap::registerOperatorEstimator(hdf_archive& file)
{
  // Bump when public paths, fields (required or optional), types, axes, encoding, units or conventions change.
  constexpr int schema_version  = 0;
  const bool continuing         = validateOutputIdentity(file, schema_version);
  const std::string source_kind = determinant_source_ ? "hdf5" : "inline";
  if (continuing)
  {
    requireOutputField(file, "source_kind", source_kind);
    if (determinant_source_)
    {
      requireOutputField(file, "source_file", determinant_source_->file);
      requireOutputField(file, "source_indices", determinant_source_->indices);
    }
  }

  h5desc_.clear();
  h5desc_.emplace_back(hdf_path(my_name_));
  std::vector<int> shape{static_cast<int>(det_ratios.size())};
  if constexpr (IsComplex_t<ValueType>::value)
    shape.push_back(2);
  h5desc_.back().set_dimensions(shape, 0);

  // Coefficient indices follow the active expansion. Source indices refer to the original determinant file.
  writeVersionedMetadata(file, input_, schema_version, continuing, "determinant_basis");
  file.push(hdf_path(my_name_) / "output_metadata");
  std::vector<int> indices(det_ratios.size());
  std::iota(indices.begin(), indices.end(), 0);
  file.write(indices, "coefficient_indices");
  file.write(std::string("1"), "value_units");
  file.write(std::string("mean(conj(D_i/Phi)/abs(J)^2), Psi=J*Phi"), "normalization");
  file.write(source_kind, "source_kind");
  if (determinant_source_)
  {
    file.write(determinant_source_->file, "source_file");
    file.write(std::string("/MultiDet"), "source_group");
    file.write(determinant_source_->indices, "source_indices");
  }
  file.pop();
}
} // namespace qmcplusplus
