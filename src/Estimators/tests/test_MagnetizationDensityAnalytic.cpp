//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
// Copyright (c) 2026 QMCPACK developers.
//////////////////////////////////////////////////////////////////////////////////////
#include <catch2/catch_test_macros.hpp>
#include "EstimatorBenchmark.h"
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
  { return orbital(particles.activeSpin(p)) / orbital(particles.spins[p]); }
  void evaluateRatios(const VirtualParticleSet& vp, std::vector<ValueType>& ratios) override
  {
    const auto denominator = orbital(vp.getRefPS().spins[vp.refPtcl]);
    for (size_t s = 0; s < ratios.size(); ++s)
      ratios[s] = orbital(vp.spins[s]) / denominator;
  }
  LogValue evaluateLog(const ParticleSet&, ParticleSet::ParticleGradient&, ParticleSet::ParticleLaplacian&) override
  { return 0; }
  void acceptMove(ParticleSet&, int, bool) override {}
  void restore(int) override {}
  void registerData(ParticleSet&, WFBufferType&) override {}
  LogValue updateBuffer(ParticleSet&, WFBufferType&, bool) override { return 0; }
  void copyFromBuffer(ParticleSet&, WFBufferType&) override {}
  void evaluateDerivatives(ParticleSet&, const OptVariables&, Vector<ValueType>&, Vector<ValueType>&) override {}
  std::unique_ptr<WaveFunctionComponent> makeClone(ParticleSet&) const override
  { return std::make_unique<AuxiliarySpinState>(*this); }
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
  particles.R[0] = {0.5, 0.5, 0.5};
  particles.spins[0] = 0.3;
  particles.update();
}
}

TEST_CASE("Magnetization quadrature and crowd RNG reproduce analytic Bloch vectors", "[estimators][magnetization_analytic]")
{
  using Complex = std::complex<double>;
  const double h = 1 / std::sqrt(2.0);
  const std::vector<std::pair<Complex, Complex>> states{
      {{1, 0}, {0, 0}}, {{0, 0}, {1, 0}}, {{h, 0}, {h, 0}}, {{h, 0}, {0, h}},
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
    auto state = std::make_unique<AuxiliarySpinState>(up, down);
    const auto* reference = state.get();
    psi.addComponent(std::move(state));
    Libxml2Document doc;
    const auto xml = std::string("<estimator type='MagnetizationDensity' name='m'><parameter name='grid'>1 1 1</parameter>") +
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
          particles.spins[0] = 2 * M_PI * (point + 0.5) / 32;
          const auto before_spin = particles.spins[0];
          walker.Weight = weight * std::norm(reference->orbital(before_spin));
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

TEST_CASE("Magnetization Monte Carlo converges to the conditional spin integral", "[estimators][magnetization_analytic]")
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
  REQUIRE(doc.parseFromString("<estimator type='MagnetizationDensity' name='mc'><parameter name='grid'>1 1 1</parameter>"
      "<parameter name='integrator'>montecarlo</parameter><parameter name='samples'>16384</parameter></estimator>"));
  MagnetizationDensity estimator(MagnetizationDensityInput(doc.getRoot()), particles);
  OperatorEstBase::MCPWalker walker(1);
  walker.Weight = 1;
  StdRandom<double> rng;
  rng.init(1279);
  estimator.accumulate({walker}, {particles}, {psi}, {}, rng);
  const double s = particles.spins[0];
  const auto a = up * std::polar(1.0, s), b = down * std::polar(1.0, -s), denominator = a + b;
  const std::array<double, 3> expected{{std::real((up * std::polar(1.0, -s) + down * std::polar(1.0, s)) / denominator),
      std::real(std::complex<double>(0, 1) * (up * std::polar(1.0, -s) - down * std::polar(1.0, s)) / denominator),
      std::real((a - b) / denominator)}};
  for (int d = 0; d < 3; ++d)
    CHECK(estimator.get_data()[d] == Approx(expected[d]).margin(0.08));
}

TEST_CASE("Magnetization excludes open-cell particles without dropping walker normalization", "[estimators][magnetization_analytic]")
{
  const auto lattice = magnetizationCell(false);
  SimulationCell cell(lattice);
  ParticleSet particles(cell);
  magnetizationParticle(particles);
  RuntimeOptions options;
  TrialWaveFunction psi(options);
  psi.addComponent(std::make_unique<AuxiliarySpinState>(std::complex<double>(1, 0), std::complex<double>(0, 0)));
  Libxml2Document doc;
  REQUIRE(doc.parseFromString("<estimator type='MagnetizationDensity' name='m'><parameter name='grid'>1 1 1</parameter>"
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

TEST_CASE("Magnetization cached phases and fused Pauli arithmetic", "[.][magnetization_benchmark]")
{
  namespace bench = testing::benchmark;
  using Complex = std::complex<double>;
  const std::array<int, 3> sample_counts{{9, 65, 257}};
  for (int shape = 0; shape < sample_counts.size(); ++shape)
  {
    if (bench::selectedCase() >= 0 && shape != bench::selectedCase()) continue;
    const int samples = sample_counts[shape], configurations = 1024;
    std::vector<double> nodes(samples), weights(samples), cos_nodes(samples), sin_nodes(samples), spins(configurations);
    std::vector<Complex> ratios(samples * configurations);
    std::vector<std::array<double, 3>> control(configurations), fused(configurations);
    for (int s = 0; s < samples; ++s)
    {
      nodes[s] = 2 * M_PI * s / (samples - 1);
      weights[s] = (s == 0 || s == samples - 1 ? 1 : s % 2 ? 4 : 2) / (3.0 * (samples - 1));
      cos_nodes[s] = std::cos(nodes[s]); sin_nodes[s] = std::sin(nodes[s]);
    }
    const Complex up(std::sqrt(0.7), 0), down = std::polar(std::sqrt(0.3), 0.83);
    for (int c = 0; c < configurations; ++c)
    {
      spins[c] = 2 * M_PI * (c + 0.5) / configurations;
      const auto denominator = up * std::polar(1.0, spins[c]) + down * std::polar(1.0, -spins[c]);
      for (int s = 0; s < samples; ++s)
        ratios[c * samples + s] = (up * std::polar(1.0, nodes[s]) + down * std::polar(1.0, -nodes[s])) / denominator;
    }
    auto component_wise = [&]() {
      for (int c = 0; c < configurations; ++c)
      {
        std::array<double, 3> result{};
        // Corrected original integrands and normalized Simpson weights, on the
        // exact same ratios. One ratio evaluation is sufficient for all axes.
        for (int s = 0; s < samples; ++s) result[0] += weights[s] * std::real(2 * std::cos(nodes[s] + spins[c]) * ratios[c * samples + s]);
        for (int s = 0; s < samples; ++s) result[1] += weights[s] * std::real(2 * std::sin(nodes[s] + spins[c]) * ratios[c * samples + s]);
        for (int s = 0; s < samples; ++s) result[2] += weights[s] * std::real(Complex(0, -2 * std::sin(nodes[s] - spins[c])) * ratios[c * samples + s]);
        control[c] = result;
      }
    };
    auto fused_kernel = [&]() {
      for (int c = 0; c < configurations; ++c)
      {
        const double ci = std::cos(spins[c]), si = std::sin(spins[c]);
        double mx = 0, my = 0, mz = 0;
#pragma omp simd reduction(+ : mx, my, mz)
        for (int s = 0; s < samples; ++s)
        {
          const double a = ratios[c * samples + s].real(), b = ratios[c * samples + s].imag();
          const double cs = cos_nodes[s], ss = sin_nodes[s], w = 2 * weights[s];
          mx += w * (cs * ci - ss * si) * a;
          my += w * (ss * ci + cs * si) * a;
          mz += w * (ss * ci - cs * si) * b;
        }
        fused[c] = {mx, my, mz};
      }
    };
    for (const bool first : {true, false})
    {
      const bool original = first != bench::reverse();
      const auto times = original ? bench::measure([]() {}, component_wise, 4) : bench::measure([]() {}, fused_kernel, 4);
      bench::print("MAGNETIZATION_BENCH", shape, original ? "component_wise_trig" : "cached_fused", times,
                   ratios.size() * sizeof(Complex) + nodes.size() * 4 * sizeof(double));
    }
    for (int c = 0; c < configurations; ++c)
      for (int axis = 0; axis < 3; ++axis)
        CHECK(fused[c][axis] == Approx(control[c][axis]).epsilon(2e-12).margin(2e-12));
    if (!bench::verifyOnly()) std::cout << "MAGNETIZATION_SHAPE," << shape << ',' << configurations << ',' << samples << ",arithmetic_only\n";
  }
}

#ifdef QMC_COMPLEX
TEST_CASE("Magnetization sampling error and time for a fixed analytic spin state", "[.][magnetization_sampling_benchmark]")
{
  namespace bench = testing::benchmark;
  const auto lattice = magnetizationCell(); const SimulationCell cell(lattice);
  ParticleSet particles(cell); magnetizationParticle(particles); particles.spins[0] = 0.17;
  const std::complex<double> up(std::sqrt(0.7), 0), down = std::polar(std::sqrt(0.3), 0.83);
  RuntimeOptions options; TrialWaveFunction psi(options); psi.addComponent(std::make_unique<AuxiliarySpinState>(up, down));
  const double spin = particles.spins[0];
  const auto a = up * std::polar(1.0, spin), b = down * std::polar(1.0, -spin), denominator = a + b;
  const std::array<double, 3> exact{{std::real((up * std::polar(1.0, -spin) + down * std::polar(1.0, spin)) / denominator),
      std::real(std::complex<double>(0, 1) * (up * std::polar(1.0, -spin) - down * std::polar(1.0, spin)) / denominator),
      std::real((a - b) / denominator)}};
  OperatorEstBase::MCPWalker walker(1); walker.Weight = 1;
  const std::array<int, 3> counts{{9, 65, 257}};
  const int trials = bench::verifyOnly() ? 16 : 128;
  for (int shape = 0; shape < counts.size(); ++shape)
  {
    if (bench::selectedCase() >= 0 && shape != bench::selectedCase()) continue;
    for (const std::string integrator : {"simpsons", "montecarlo"})
    {
      Libxml2Document doc;
      REQUIRE(doc.parseFromString("<estimator type='MagnetizationDensity' name='sampling'><parameter name='grid'>1 1 1</parameter>"
          "<parameter name='integrator'>" + integrator + "</parameter><parameter name='samples'>" + std::to_string(counts[shape]) + "</parameter></estimator>"));
      MagnetizationDensity estimator(MagnetizationDensityInput(doc.getRoot()), particles);
      StdRandom<double> rng; std::vector<double> times; double squared_error = 0;
      std::array<double, 3> mean{};
      for (int trial = 0; trial < trials; ++trial)
      {
        estimator.zero(); rng.init(817 + trial);
        const auto start = bench::Clock::now(); estimator.accumulate({walker}, {particles}, {psi}, {}, rng);
        times.push_back(bench::seconds(start));
        for (int axis = 0; axis < 3; ++axis)
        {
          const auto value = estimator.get_data()[axis];
          CHECK(qmcplusplus::isfinite(value)); mean[axis] += value / trials;
          squared_error += std::pow(value - exact[axis], 2) / trials;
        }
      }
      const double rmse = std::sqrt(squared_error);
      if (integrator == "simpsons") CHECK(rmse < (std::is_same_v<QMCTraits::RealType, float> ? 1e-5 : 1e-11));
      else CHECK(rmse < 2 / std::sqrt(double(counts[shape])));
      bench::print("MAGNETIZATION_SAMPLING", shape, integrator, bench::summarize(times));
      if (!bench::verifyOnly()) std::cout << "MAGNETIZATION_ERROR," << shape << ',' << integrator << ',' << counts[shape] << ',' << trials
          << ',' << rmse << ',' << mean[0] - exact[0] << ',' << mean[1] - exact[1] << ',' << mean[2] - exact[2] << ",independent_spin_nodes\n";
    }
  }
}
#endif

} // namespace qmcplusplus
