//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
// Copyright (c) 2026 QMCPACK developers.
//////////////////////////////////////////////////////////////////////////////////////
#include <catch2/catch_test_macros.hpp>
#include "Utilities/for_testing/Catch2Approx.h"
#include "MagnetizationDensity.h"
#include "TrialWaveFunction.h"
#include "QMCWaveFunctions/WaveFunctionComponent.h"
#include "OhmmsData/Libxml2Doc.h"
#include "Utilities/RuntimeOptions.h"
#include "Utilities/StdRandom.h"
#include "FakeRandom.h"

namespace qmcplusplus
{
#ifdef QMC_COMPLEX
namespace
{
class AuxiliarySpinState : public WaveFunctionComponent
{
public:
  using Complex = std::complex<double>;
  AuxiliarySpinState(Complex up, Complex down) : up_(up), down_(down) {}
  Complex orbital(double spin) const { return up_ * std::polar(1.0, spin) + down_ * std::polar(1.0, -spin); }
  std::string getClassName() const override { return "AuxiliarySpinState"; }
  PsiValue ratio(ParticleSet& particles, int p) override
  {
    return orbital(particles.activeSpin(p)) / orbital(particles.spins[p]);
  }
  void evaluateRatios(const VirtualParticleSet& vp, std::vector<ValueType>& ratios) override
  {
    const auto denominator = orbital(vp.getRefPS().spins[vp.refPtcl]);
    for (size_t s = 0; s < ratios.size(); ++s)
      ratios[s] = orbital(vp.spins[s]) / denominator;
  }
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
    return std::make_unique<AuxiliarySpinState>(*this);
  }

private:
  Complex up_, down_;
};
class SpinQuadratureRandom : public FakeRandom<double>
{
public:
  double operator()() override { return (0.5 + (calls_++ % 8)) / 8; }
  size_t calls() const { return calls_; }

private:
  size_t calls_ = 0;
};
Lattice magnetizationCell(bool periodic = true)
{
  Lattice lattice;
  lattice.BoxBConds = periodic;
  lattice.R.diagonal(2);
  lattice.reset();
  return lattice;
}
void magnetizationParticle(ParticleSet& particles)
{
  particles.create({1});
  particles.getSpeciesSet().addSpecies("spinor");
  particles.getSpeciesSet()(particles.getSpeciesSet().addAttribute("mass"), 0) = 1;
  particles.resetGroups();
  particles.setSpinor(true);
  particles.R[0]     = {0.5, 0.5, 0.5};
  particles.spins[0] = 0.3;
  particles.update();
}
} // namespace

TEST_CASE("Magnetization quadrature and crowd RNG reproduce analytic Bloch vectors",
          "[estimators][magnetization_analytic]")
{
  using Complex  = std::complex<double>;
  const double h = 1 / std::sqrt(2.0);
  const std::vector<std::pair<Complex, Complex>> states{{{1, 0}, {0, 0}},
                                                        {{0, 0}, {1, 0}},
                                                        {{h, 0}, {h, 0}},
                                                        {{h, 0}, {0, h}},
                                                        {{std::sqrt(0.7), 0}, std::polar(std::sqrt(0.3), 0.83)}};
  for (const auto& [up, down] : states)
    for (const bool montecarlo : {false, true})
    {
      CAPTURE(up, down, montecarlo);
      const auto lattice = magnetizationCell();
      SimulationCell cell(lattice);
      ParticleSet particles(cell);
      magnetizationParticle(particles);
      RuntimeOptions options;
      TrialWaveFunction psi(options);
      auto state            = std::make_unique<AuxiliarySpinState>(up, down);
      const auto* reference = state.get();
      psi.addComponent(std::move(state));
      Libxml2Document doc;
      const auto xml =
          std::string("<estimator type='MagnetizationDensity' name='m'><parameter name='grid'>1 1 1</parameter>") +
          "<parameter name='integrator'>" + (montecarlo ? "montecarlo" : "simpsons") +
          "</parameter><parameter name='samples'>" + (montecarlo ? "8" : "9") + "</parameter></estimator>";
      REQUIRE(doc.parseFromString(xml));
      MagnetizationDensity estimator(MagnetizationDensityInput(doc.getRoot()), particles);
      auto erased = estimator.spawnCrowdClone();
      auto& crowd = dynamic_cast<MagnetizationDensity&>(*erased);
      OperatorEstBase::MCPWalker walker(1);
      const double tolerance = std::is_same_v<QMCTraits::RealType, float> ? 5e-6 : 1e-12;
      for (int block = 0; block < 3; ++block)
      {
        estimator.zero();
        crowd.zero();
        SpinQuadratureRandom rng;
        for (double weight : {0.75, 2.25})
          for (int point = 0; point < 32; ++point)
          {
            particles.spins[0]     = 2 * M_PI * (point + 0.5) / 32;
            const auto before_spin = particles.spins[0];
            walker.Weight          = weight * std::norm(reference->orbital(before_spin));
            crowd.accumulate({walker}, {particles}, {psi}, {}, rng);
            CHECK(particles.spins[0] == before_spin);
            CHECK(particles.R[0][0] == Approx(0.5));
          }
        CHECK(rng.calls() == (montecarlo ? 64 * 8 : 0));
        estimator.collect({crowd});
        CHECK(estimator.get_walkers_weight() == Approx(96).margin(1e-4));
        estimator.normalize(1 / estimator.get_walkers_weight());
        const auto overlap = std::conj(up) * down;
        const TinyVector<double, 3> expected{2 * overlap.real(), 2 * overlap.imag(), std::norm(up) - std::norm(down)};
        for (int d = 0; d < 3; ++d)
          CHECK(estimator.get_data()[d] == Approx(expected[d]).margin(tolerance));
      }
    }
}

TEST_CASE("Magnetization Monte Carlo converges to the conditional spin integral",
          "[estimators][magnetization_analytic]")
{
  const auto lattice = magnetizationCell();
  SimulationCell cell(lattice);
  ParticleSet particles(cell);
  magnetizationParticle(particles);
  particles.spins[0] = 0.17;
  const std::complex<double> up(std::sqrt(0.7), 0), down = std::polar(std::sqrt(0.3), 0.83);
  RuntimeOptions options;
  TrialWaveFunction psi(options);
  psi.addComponent(std::make_unique<AuxiliarySpinState>(up, down));
  Libxml2Document doc;
  REQUIRE(doc.parseFromString(
      "<estimator type='MagnetizationDensity' name='mc'><parameter name='grid'>1 1 1</parameter>"
      "<parameter name='integrator'>montecarlo</parameter><parameter name='samples'>2048</parameter></estimator>"));
  MagnetizationDensity estimator(MagnetizationDensityInput(doc.getRoot()), particles);
  OperatorEstBase::MCPWalker walker(1);
  walker.Weight = 1;
  StdRandom<double> rng;
  rng.init(1279);
  estimator.accumulate({walker}, {particles}, {psi}, {}, rng);
  const double s = particles.spins[0];
  const auto a = up * std::polar(1.0, s), b = down * std::polar(1.0, -s), denominator = a + b;
  const std::array<double, 3> expected{
      {std::real((up * std::polar(1.0, -s) + down * std::polar(1.0, s)) / denominator),
       std::real(std::complex<double>(0, 1) * (up * std::polar(1.0, -s) - down * std::polar(1.0, s)) / denominator),
       std::real((a - b) / denominator)}};
  for (int d = 0; d < 3; ++d)
    CHECK(estimator.get_data()[d] == Approx(expected[d]).margin(0.08));
}

TEST_CASE("Magnetization excludes open-cell particles without dropping walker normalization",
          "[estimators][magnetization_analytic]")
{
  const auto lattice = magnetizationCell(false);
  SimulationCell cell(lattice);
  ParticleSet particles(cell);
  magnetizationParticle(particles);
  RuntimeOptions options;
  TrialWaveFunction psi(options);
  psi.addComponent(std::make_unique<AuxiliarySpinState>(std::complex<double>(1, 0), std::complex<double>(0, 0)));
  Libxml2Document doc;
  REQUIRE(doc.parseFromString(
      "<estimator type='MagnetizationDensity' name='m'><parameter name='grid'>1 1 1</parameter>"
      "<parameter name='cell'>2 0 0 0 2 0 0 0 2</parameter><parameter name='corner'>0 0 0</parameter></estimator>"));
  MagnetizationDensity estimator(MagnetizationDensityInput(doc.getRoot()), particles);
  OperatorEstBase::MCPWalker walker(1);
  walker.Weight = 2;
  FakeRandom<double> rng;
  particles.R[0][2] = 2;
  estimator.accumulate({walker}, {particles}, {psi}, {}, rng);
  CHECK(estimator.get_data()[2] == 0);
  particles.R[0][2] = 0.5;
  estimator.accumulate({walker}, {particles}, {psi}, {}, rng);
  CHECK(estimator.get_walkers_weight() == 4);
  estimator.normalize(0.25);
  const double tolerance = std::is_same_v<QMCTraits::RealType, float> ? 2e-6 : 1e-12;
  CHECK(estimator.get_data()[2] == Approx(0.5).margin(tolerance));
}
#endif


} // namespace qmcplusplus
