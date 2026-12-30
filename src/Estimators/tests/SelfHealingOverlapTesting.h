// Copyright (c) 2026 QMCPACK developers. Distributed under the UIUC/NCSA license.
#ifndef QMCPLUSPLUS_SELF_HEALING_OVERLAP_TESTING_H
#define QMCPLUSPLUS_SELF_HEALING_OVERLAP_TESTING_H
#include "Fermion/MultiSlaterDetBase.h"
namespace qmcplusplus::testing
{
// An estimator-interface fixture, not a multideterminant evaluation algorithm.
class PresetDeterminantRatios : public MultiSlaterDetBase
{
public:
  Vector<ValueType> values;
  explicit PresetDeterminantRatios(std::size_t count = 2) : MultiSlaterDetBase("preset"), values(count)
  {
    C = std::make_shared<std::vector<ValueType>>(count, 1);
  }
  std::string getClassName() const override { return "PresetDeterminantRatios"; }
  void calcIndividualDetRatios(Vector<ValueType>& output) override { output = values; }
  std::vector<TWFFastDerivWrapper::MultiDiracDetView> getMultiDiracDetViews() const override { return {}; }
  PsiValue ratio(ParticleSet&, int) override { return 1; }
  LogValue evaluateLog(const ParticleSet&, ParticleSet::ParticleGradient&, ParticleSet::ParticleLaplacian&) override
  {
    return 0;
  }
  void acceptMove(ParticleSet&, int, bool) override {}
  void restore(int) override {}
  void registerData(ParticleSet&, WFBufferType&) override {}
  LogValue updateBuffer(ParticleSet&, WFBufferType&, bool) override { return 0; }
  void copyFromBuffer(ParticleSet&, WFBufferType&) override {}
  void evaluateDerivatives(ParticleSet&, const OptVariables&, Vector<ValueType>&, Vector<ValueType>&) override {}
  std::unique_ptr<WaveFunctionComponent> makeClone(ParticleSet&) const override
  {
    return std::make_unique<PresetDeterminantRatios>(*this);
  }
};
} // namespace qmcplusplus::testing
#endif
