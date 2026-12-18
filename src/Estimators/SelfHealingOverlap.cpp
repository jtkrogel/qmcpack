//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
// Copyright (c) 2026 QMCPACK developers.
//////////////////////////////////////////////////////////////////////////////////////
#include "SelfHealingOverlap.h"
#include "TrialWaveFunction.h"
#include "QMCWaveFunctions/Fermion/MultiSlaterDetBase.h"
#include "CPU/math.hpp"
#include <limits>
#include <numeric>

namespace qmcplusplus
{
SelfHealingOverlap::SelfHealingOverlap(SelfHealingOverlapInput&& input, const TrialWaveFunction& wavefunction,
                                       DataLocality locality)
    : OperatorEstBase(locality, input.get_name(), std::string(SelfHealingOverlapInput::type_tag)),
      input_(std::move(input)), wf_type(msd_wf), use_param_deriv(input_.get_param_deriv())
{
  if (locality != DataLocality::crowd)
    throw UniformCommunicateError("SelfHealingOverlap: only crowd accumulation is supported");
  if (use_param_deriv)
    throw UniformCommunicateError("SelfHealingOverlap: parameter-derivative mode is unsupported");
  const auto& components = wavefunction.getOrbitals();
  component_count_ = components.size();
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
    throw UniformCommunicateError("SelfHealingOverlap: requires exactly one multideterminant component; single-determinant modes are unsupported");
  const auto& msd = dynamic_cast<const MultiSlaterDetBase&>(*components[msd_index_]);
  if (msd.hasCSF())
    throw UniformCommunicateError("SelfHealingOverlap: CSF coefficients are unsupported; use a CI determinant expansion");
  const auto count = msd.getLinearExpansionCoefs().size();
  constexpr std::size_t components_per_value = IsComplex_t<ValueType>::value ? 2 : 1;
  if (count == 0 || count > static_cast<std::size_t>(std::numeric_limits<int>::max()) / components_per_value)
    throw UniformCommunicateError("SelfHealingOverlap: invalid coefficient count");
  det_ratios.resize(count);
  data_.resize(count * components_per_value, 0);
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

void SelfHealingOverlap::accumulate(const RefVector<MCPWalker>& walkers, const RefVector<ParticleSet>&,
    const RefVector<TrialWaveFunction>& wavefunctions, const RefVector<QMCHamiltonian>&,
    RandomBase<FullPrecRealType>&)
{
  if (walkers.size() != wavefunctions.size())
    throw UniformCommunicateError("SelfHealingOverlap: walker and wavefunction counts differ");
  for (std::size_t iw = 0; iw < walkers.size(); ++iw)
  {
    const auto& components = wavefunctions[iw].get().getOrbitals();
    if (components.size() != component_count_ || !components[msd_index_]->isMultiDet())
      throw UniformCommunicateError("SelfHealingOverlap: wavefunction component layout changed");
    auto& msd = static_cast<MultiSlaterDetBase&>(*components[msd_index_]);
    msd.calcIndividualDetRatios(det_ratios);
    constexpr std::size_t components_per_value = IsComplex_t<ValueType>::value ? 2 : 1;
    if (det_ratios.size() * components_per_value != data_.size())
      throw UniformCommunicateError("SelfHealingOverlap: determinant-ratio shape changed");
    WaveFunctionComponent::LogValue correlation_log = 0;
    for (const auto index : correlation_indices_)
      correlation_log += components[index]->get_log_value();
    const FullPrecRealType prefactor = std::exp(-2 * std::real(correlation_log));
    const FullPrecRealType weight = walkers[iw].get().Weight;
    const FullPrecRealType weighted_prefactor = weight * prefactor;
    if (!qmcplusplus::isfinite(weighted_prefactor))
      throw UniformCommunicateError("SelfHealingOverlap: nonfinite correlation prefactor or walker weight");
    walkers_weight_ += weight;
    for (std::size_t coefficient = 0; coefficient < det_ratios.size(); ++coefficient)
    {
#ifndef QMC_COMPLEX
      data_[coefficient] += weighted_prefactor * det_ratios[coefficient];
#else
      const auto value = weighted_prefactor * std::conj(std::complex<FullPrecRealType>(det_ratios[coefficient]));
      data_[2 * coefficient] += value.real();
      data_[2 * coefficient + 1] += value.imag();
#endif
    }
  }
}
void SelfHealingOverlap::collect(const RefVector<OperatorEstBase>& estimators)
{
  OperatorEstBase::collect(estimators);
}
void SelfHealingOverlap::registerOperatorEstimator(hdf_archive& file)
{
  h5desc_.clear();
  file.push(my_name_, true);
  std::string type = "SelfHealingOverlap";
  std::string normalization = "<conj(D_i/Phi) / abs(J)^2> with walker weights; Psi=J*Phi";
  std::string layout = IsComplex_t<ValueType>::value ? "interleaved real,imaginary per coefficient" : "real per coefficient";
  std::vector<int> indices(det_ratios.size());
  std::iota(indices.begin(), indices.end(), 0);
  file.write(type, "type");
  file.write(normalization, "normalization");
  file.write(layout, "layout");
  file.write(indices, "coefficient_indices");
  file.pop();
  h5desc_.emplace_back(hdf_path(my_name_));
  h5desc_.back().set_dimensions({static_cast<int>(data_.size())}, 0);
}
} // namespace qmcplusplus
