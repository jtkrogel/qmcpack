//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
// Copyright (c) 2026 QMCPACK developers.
//////////////////////////////////////////////////////////////////////////////////////
#include <catch2/catch_test_macros.hpp>
#include "Utilities/for_testing/Catch2Approx.h"
#include "OneBodyDensityMatrices.h"
#include "TrialWaveFunction.h"
#include "QMCWaveFunctions/WaveFunctionComponent.h"
#include "OhmmsData/Libxml2Doc.h"
#include "Utilities/RuntimeOptions.h"
#include "Utilities/StdRandom.h"
#include "FakeRandom.h"
#include <tuple>

namespace qmcplusplus
{
namespace testing
{
class OneBodyDensityMatricesAnalyticAccess
{
public:
  static auto proposal(OneBodyDensityMatrices& estimator, ParticleSet& particles,
                       const OneBodyDensityMatrices::Position& r, double spin = 0)
  {
    double q, spin_drift;
    OneBodyDensityMatrices::Position drift;
    estimator.proposal(r, spin, q, drift, spin_drift, particles, true);
    return std::make_tuple(q, drift, spin_drift);
  }
  static auto norms(const OneBodyDensityMatrices& estimator) { return estimator.bases_[0].norms; }
  static auto moves(const OneBodyDensityMatrices& estimator) { return estimator.nmoves_; }
  static double spinIntegral(const OneBodyDensityMatrices& estimator)
  {
    double sum = 0;
    for (double spin : estimator.ssamples_)
    {
      const double z = (1.16 + 0.8 * std::cos(2 * spin)) / 1.16;
      sum += z / (0.05 + 0.95 * z) / estimator.samples_;
    }
    return sum;
  }
  static void samples(const OneBodyDensityMatrices& estimator, double expected_weight)
  {
    for (size_t m = 0; m < estimator.samples_; ++m)
    {
      CHECK(estimator.samples_weights_[m] == Approx(expected_weight));
      const auto u = estimator.lattice_.toUnit(estimator.rsamples_[m] - estimator.rcorner_);
      for (int d = 0; d < 3; ++d)
      {
        CHECK(u[d] >= 0);
        CHECK(u[d] < estimator.input_.get_scale());
      }
    }
  }
};
}
namespace
{
/** Analytic SPO definitions with independently known norms and integrals.
 * The explicit group check catches accidental evaluation through electron zero.
 */
class DensityAnalyticSPO : public SPOSet
{
public:
  enum class Kind { fourier, constant, polynomial, spinor };
  DensityAnalyticSPO(std::string name, int size, int axis, int group, Kind kind)
      : SPOSet(name, size), axis_(axis), group_(group), kind_(kind)
  {}
  std::string getClassName() const override { return "DensityAnalyticSPO"; }
  bool isParticleContextIndependent() const override { return group_ == -1; }
  std::unique_ptr<SPOSet> makeClone() const override { return std::make_unique<DensityAnalyticSPO>(*this); }
  void evaluateValue(const ParticleSet& p, int iat, ValueVector& values) override
  {
    GradVector grad(OrbitalSetSize);
    ValueVector lap(OrbitalSetSize), spin(OrbitalSetSize);
    evaluate(p, iat, values, grad, lap, spin);
  }
  void evaluateVGL(const ParticleSet& p, int iat, ValueVector& values, GradVector& gradients,
                   ValueVector& laplacians) override
  {
    ValueVector spin(OrbitalSetSize);
    evaluate(p, iat, values, gradients, laplacians, spin);
  }
  void evaluateVGL_spin(const ParticleSet& p, int iat, ValueVector& values, GradVector& gradients,
                        ValueVector& laplacians, ValueVector& spin) override
  { evaluate(p, iat, values, gradients, laplacians, spin); }
private:
  void evaluate(const ParticleSet& p, int iat, ValueVector& values, GradVector& gradients,
                ValueVector& laplacians, ValueVector& spin) const
  {
    if (group_ >= 0)
      REQUIRE(p.GroupID[iat] == group_);
    const double x = p.activeR(iat)[axis_];
    const int context_group = group_ == -2 ? p.GroupID[iat] : group_;
    for (int b = 0; b < OrbitalSetSize; ++b)
    {
      gradients[b] = 0;
      laplacians[b] = 0;
      spin[b] = 0;
      if (kind_ == Kind::constant)
        values[b] = 1;
      else if (kind_ == Kind::polynomial)
      {
        if (context_group == 0)
        {
          values[b] = b == 0 ? 1 : std::sqrt(3.0) * x;
          gradients[b][axis_] = b == 0 ? 0 : std::sqrt(3.0);
        }
        else
        {
          values[b] = std::sqrt(3.0) * (1 - x);
          gradients[b][axis_] = -std::sqrt(3.0);
        }
      }
#ifdef QMC_COMPLEX
      else if (kind_ == Kind::spinor)
      {
        const double s = p.activeSpin(iat);
        const auto up = std::polar(1.0, s), down = 0.4 * std::polar(1.0, -s);
        values[b] = up + down;
        spin[b] = std::complex<double>(0, 1) * (up - down);
      }
      else
      {
        values[b] = std::polar(1.0, b * x);
        gradients[b][axis_] = std::complex<double>(0, b) * std::complex<double>(values[b]);
        laplacians[b] = -double(b * b) * std::complex<double>(values[b]);
      }
#else
      else
      {
        values[b] = b == 0 ? 1 : (b == 1 ? std::sqrt(2.0) * std::cos(x) : std::sqrt(2.0) * std::sin(x));
        gradients[b][axis_] = b == 0 ? 0 : (b == 1 ? -std::sqrt(2.0) * std::sin(x) : std::sqrt(2.0) * std::cos(x));
        laplacians[b] = b == 0 ? 0 : -values[b];
      }
#endif
    }
  }
  int axis_, group_;
  Kind kind_;
};

Lattice densityCell(double length)
{
  Lattice lattice;
  lattice.BoxBConds = true;
  lattice.R.diagonal(length);
  lattice.reset();
  return lattice;
}
void densityParticles(ParticleSet& particles, const std::vector<int>& counts, const std::vector<std::string>& names)
{
  particles.create(counts);
  auto& species = particles.getSpeciesSet();
  const int mass = species.addAttribute("mass");
  for (size_t s = 0; s < names.size(); ++s)
  {
    species.addSpecies(names[s]);
    species(mass, s) = 1;
  }
  particles.resetGroups();
  for (int p = 0; p < particles.getTotalNum(); ++p)
    particles.R[p] = {QMCTraits::RealType(0.25 + p * 0.1), QMCTraits::RealType(0.4 + p * 0.1), QMCTraits::RealType(0.5)};
  particles.update();
}
using Access = testing::OneBodyDensityMatricesAnalyticAccess;
}

TEST_CASE("1RDM separate bases preserve adjoint Fourier moments and output shapes", "[estimators][obdm_analytic]")
{
  for (const bool swapped : {false, true})
  for (const bool empty : {false, true})
  {
    const auto lattice = densityCell(2 * M_PI);
    SimulationCell cell(lattice);
    ParticleSet particles(cell);
    const std::vector<std::string> names = swapped ? std::vector<std::string>{"d", "u"} : std::vector<std::string>{"u", "d"};
    const std::vector<int> counts{empty ? 0 : 2, 1};
    densityParticles(particles, counts, names);
    SPOSet::SPOMap spos;
    for (int s = 0; s < 2; ++s)
      spos.emplace(names[s], std::make_unique<DensityAnalyticSPO>(names[s], names[s] == "u" ? 2 : 3,
                                                               names[s] == "u" ? 0 : 1, s, DensityAnalyticSPO::Kind::fourier));
    std::string xml = "<estimator type='OneBodyDensityMatrices' name='rdm'>";
    for (int s = 0; s < 2; ++s)
      if (counts[s])
        xml += "<basis species='" + names[s] + "' sposets='" + names[s] + "'/>";
    xml += "<parameter name='points'>8</parameter></estimator>";
    Libxml2Document doc;
    REQUIRE(doc.parseFromString(xml));
    OneBodyDensityMatrices estimator(OneBodyDensityMatricesInput(doc.getRoot()), lattice, particles.getSpeciesSet(), spos, particles);
    auto clone = estimator.spawnCrowdClone();
    auto& crowd = dynamic_cast<OneBodyDensityMatrices&>(*clone);
    RuntimeOptions options;
    TrialWaveFunction psi(options); // Constant product state: all spatial ratios are one.
    OperatorEstBase::MCPWalker walker(particles.getTotalNum());
    FakeRandom<double> rng;
    hdf_archive file;
    REQUIRE(file.create("rdm_separate_bases.h5"));
    file.push("parent", true);
    estimator.registerOperatorEstimator(file);
    const double tolerance = std::is_same_v<QMCTraits::RealType, float> ? 2e-6 : 1e-12;
    for (int block = 0; block < 3; ++block)
    {
      estimator.zero();
      crowd.zero();
      for (double weight : {0.5, 2.5})
      {
        walker.Weight = weight;
        crowd.accumulate({walker}, {particles}, {psi}, {}, rng);
      }
      estimator.collect({crowd});
      REQUIRE(estimator.get_walkers_weight() == 3);
      estimator.normalize(1.0 / 3);
      size_t offset = 0;
      for (int s = 0; s < 2; ++s)
      {
        if (!counts[s])
          continue;
        const int size = names[s] == "u" ? 2 : 3, axis = names[s] == "u" ? 0 : 1;
        for (int b = 0; b < size; ++b)
          for (int c = 0; c < size; ++c)
          {
            std::complex<double> expected = 0;
            if (c == 0)
              for (int p = particles.first(s); p < particles.last(s); ++p)
#ifdef QMC_COMPLEX
                expected += std::polar(1.0, -b * double(particles.R[p][axis]));
#else
                expected += b == 0 ? 1 : (b == 1 ? std::sqrt(2.0) * std::cos(particles.R[p][axis]) :
                                                                   std::sqrt(2.0) * std::sin(particles.R[p][axis]));
#endif
            CHECK(estimator.get_data()[offset++] == Approx(expected.real()).margin(tolerance));
#ifdef QMC_COMPLEX
            CHECK(estimator.get_data()[offset++] == Approx(expected.imag()).margin(tolerance));
#endif
          }
      }
      CHECK(offset == estimator.get_data().size());
      estimator.write(file);
    }
    CHECK(file.group_path_as_string() == "parent");
    file.close();
    REQUIRE(file.open("rdm_separate_bases.h5"));
    for (int s = 0; s < 2; ++s)
      if (counts[s])
      {
        const size_t size = names[s] == "u" ? 2 : 3;
        std::vector<double> data;
#ifdef QMC_COMPLEX
        const std::array<size_t, 4> shape{{3, size, size, 2}};
#else
        const std::array<size_t, 3> shape{{3, size, size}};
#endif
        REQUIRE_NOTHROW(file.readSlabReshaped(data, shape, "parent/rdm/number_matrix/" + names[s] + "/value"));
      }
    file.close();
    REQUIRE(file.create("rdm_separate_bases_second.h5"));
    estimator.registerOperatorEstimator(file);
    estimator.write(file);
    file.close();
    REQUIRE(file.open("rdm_separate_bases_second.h5"));
    const int active = counts[0] ? 0 : 1;
    const size_t size = names[active] == "u" ? 2 : 3;
    std::vector<double> data;
#ifdef QMC_COMPLEX
    const std::array<size_t, 4> shape{{1, size, size, 2}};
#else
    const std::array<size_t, 3> shape{{1, size, size}};
#endif
    REQUIRE_NOTHROW(file.readSlabReshaped(data, shape, "rdm/number_matrix/" + names[active] + "/value"));
    CHECK(data.size() == size * size * (IsComplex_t<QMCTraits::ValueType>::value ? 2 : 1));
  }
}

TEST_CASE("1RDM constant density samples use one warmup and a normalized measure", "[estimators][obdm_analytic]")
{
  for (const bool drift : {false, true})
  for (const int warmup : {0, 7})
  {
    const auto lattice = densityCell(2);
    SimulationCell cell(lattice);
    ParticleSet particles(cell);
    densityParticles(particles, {1, 1}, {"u", "d"});
    SPOSet::SPOMap spos;
    spos.emplace("constant", std::make_unique<DensityAnalyticSPO>("constant", 1, 0, -1, DensityAnalyticSPO::Kind::constant));
    const auto xml = std::string("<estimator type='OneBodyDensityMatrices' name='rdm'>") +
        "<parameter name='basis'>constant</parameter><parameter name='integrator'>density</parameter>"
        "<parameter name='samples'>65</parameter><parameter name='warmup'>" + std::to_string(warmup) +
        "</parameter><parameter name='use_drift'>" + (drift ? "yes" : "no") + "</parameter></estimator>";
    Libxml2Document doc;
    REQUIRE(doc.parseFromString(xml));
    OneBodyDensityMatrices estimator(OneBodyDensityMatricesInput(doc.getRoot()), lattice, particles.getSpeciesSet(), spos, particles);
    RuntimeOptions options;
    TrialWaveFunction psi(options);
    OperatorEstBase::MCPWalker walker(2);
    walker.Weight = 1.25;
    StdRandom<double> rng;
    rng.init(319);
    for (int sample = 0; sample < 3; ++sample)
    {
      estimator.accumulate({walker}, {particles}, {psi}, {}, rng);
      CHECK(Access::moves(estimator) == warmup + (sample + 1) * 65);
      Access::samples(estimator, lattice.Volume / 65);
      const auto& values = estimator.get_data();
      for (size_t offset = 0; offset < values.size(); ++offset)
#ifdef QMC_COMPLEX
        CHECK(values[offset] == Approx(offset % 2 == 0 ? (sample + 1) * 1.25 : 0).margin(1e-12));
#else
        CHECK(values[offset] == Approx((sample + 1) * 1.25).margin(1e-12));
#endif
    }
    auto clone = estimator.spawnCrowdClone();
    CHECK(Access::moves(dynamic_cast<OneBodyDensityMatrices&>(*clone)) == 0);
    CHECK(clone->get_walkers_weight() == 0);
    CHECK(std::all_of(clone->get_data().begin(), clone->get_data().end(), [](double v) { return v == 0; }));
  }
}

TEST_CASE("1RDM unequal basis mixture has consistent density and drift", "[estimators][obdm_analytic]")
{
  const auto lattice = densityCell(1);
  SimulationCell cell(lattice);
  ParticleSet particles(cell);
  densityParticles(particles, {1, 1}, {"u", "d"});
  SPOSet::SPOMap spos;
  spos.emplace("up", std::make_unique<DensityAnalyticSPO>("up", 2, 0, 0, DensityAnalyticSPO::Kind::polynomial));
  spos.emplace("down", std::make_unique<DensityAnalyticSPO>("down", 1, 0, 1, DensityAnalyticSPO::Kind::polynomial));
  Libxml2Document doc;
  REQUIRE(doc.parseFromString("<estimator type='OneBodyDensityMatrices' name='rdm'>"
    "<basis species='u' sposets='up'/><basis species='d' sposets='down'/>"
    "<parameter name='integrator'>density</parameter><parameter name='timestep'>0.25</parameter></estimator>"));
  OneBodyDensityMatrices estimator(OneBodyDensityMatricesInput(doc.getRoot()), lattice, particles.getSpeciesSet(), spos, particles);
  const double tolerance = std::is_same_v<QMCTraits::RealType, float> ? 2e-6 : 1e-12;
  for (double x : {0.01, 0.2, 0.5, 0.9, 0.99})
  {
    const auto [q, drift, spin] = Access::proposal(estimator, particles, {x, 0.5, 0.5});
    const double expected = 0.05 + 0.95 * 0.5 * ((1 + 3 * x * x) / 2 + 3 * (1 - x) * (1 - x));
    const double gradient = 0.95 * 0.5 * (3 * x - 6 * (1 - x));
    CHECK(q == Approx(expected).margin(tolerance));
    CHECK(drift[0] == Approx(0.25 * gradient / (2 * expected)).margin(tolerance));
    CHECK(drift[1] == 0);
    CHECK(drift[2] == 0);
    CHECK(spin == 0);
  }
  const auto [outside, drift, spin] = Access::proposal(estimator, particles, {-0.1, 0.5, 0.5});
  CHECK(outside == 0);
  CHECK(dot(drift, drift) == 0);
}

#ifdef QMC_COMPLEX
TEST_CASE("1RDM numerical spinor normalization integrates the spin circle", "[estimators][obdm_analytic]")
{
  const auto lattice = densityCell(2);
  SimulationCell cell(lattice);
  ParticleSet particles(cell);
  densityParticles(particles, {1}, {"spinor"});
  particles.setSpinor(true);
  particles.spins[0] = 0.3;
  SPOSet::SPOMap spos;
  spos.emplace("spinor", std::make_unique<DensityAnalyticSPO>("spinor", 1, 0, 0, DensityAnalyticSPO::Kind::spinor));
  Libxml2Document doc;
  REQUIRE(doc.parseFromString("<estimator type='OneBodyDensityMatrices' name='rdm'>"
    "<parameter name='basis'>spinor</parameter><parameter name='normalized'>no</parameter>"
    "<parameter name='normalization_points'>1</parameter><parameter name='integrator'>density</parameter>"
    "<parameter name='timestep'>0.25</parameter></estimator>"));
  OneBodyDensityMatrices estimator(OneBodyDensityMatricesInput(doc.getRoot()), lattice, particles.getSpeciesSet(), spos, particles);
  const double tolerance = std::is_same_v<QMCTraits::RealType, float> ? 2e-6 : 1e-12;
  CHECK(Access::norms(estimator)[0] == Approx(1 / std::sqrt(lattice.Volume * 1.16)).margin(tolerance));
  double integral = 0;
  for (int point = 0; point < 128; ++point)
  {
    const double s = 2 * M_PI * (point + 0.5) / 128;
    const auto [q, drift, spin_drift] = Access::proposal(estimator, particles, {0.5, 0.5, 0.5}, s);
    const double expected = (0.05 + 0.95 * (1.16 + 0.8 * std::cos(2 * s)) / 1.16) / lattice.Volume;
    const double gradient = -0.95 * 1.6 * std::sin(2 * s) / (1.16 * lattice.Volume);
    CHECK(q == Approx(expected).margin(tolerance));
    CHECK(spin_drift == Approx(0.25 * gradient / (2 * expected)).margin(tolerance));
    integral += q * lattice.Volume / 128;
  }
  CHECK(integral == Approx(1).margin(tolerance));
  CHECK(particles.spins[0] == Approx(0.3));
}
#endif

TEST_CASE("1RDM shared context-dependent SPOs keep species representatives", "[estimators][obdm_analytic]")
{
  const auto lattice = densityCell(1);
  SimulationCell cell(lattice);
  ParticleSet particles(cell);
  densityParticles(particles, {1, 1}, {"u", "d"});
  SPOSet::SPOMap spos;
  spos.emplace("context", std::make_unique<DensityAnalyticSPO>("context", 2, 0, -2, DensityAnalyticSPO::Kind::polynomial));
  REQUIRE_FALSE(spos.at("context")->isParticleContextIndependent());
  Libxml2Document doc;
  REQUIRE(doc.parseFromString("<estimator type='OneBodyDensityMatrices' name='rdm'>"
    "<parameter name='basis'>context</parameter><parameter name='integrator'>density</parameter>"
    "<parameter name='timestep'>0.25</parameter></estimator>"));
  OneBodyDensityMatrices estimator(OneBodyDensityMatricesInput(doc.getRoot()), lattice, particles.getSpeciesSet(), spos, particles);
  const double x = 0.2;
  const auto [q, drift, spin] = Access::proposal(estimator, particles, {x, 0.5, 0.5});
  const double expected = 0.05 + 0.95 * 0.5 * ((1 + 3 * x * x) / 2 + 3 * (1 - x) * (1 - x));
  const double tolerance = std::is_same_v<QMCTraits::RealType, float> ? 2e-6 : 1e-12;
  CHECK(q == Approx(expected).margin(tolerance));
}

#ifdef QMC_COMPLEX
namespace
{
class DensitySpinProduct : public WaveFunctionComponent
{
public:
  std::string getClassName() const override { return "DensitySpinProduct"; }
  PsiValue ratio(ParticleSet& p, int i) override
  {
    const auto orbital = [](double s) { return std::polar(1.0, s) + 0.4 * std::polar(1.0, -s); };
    return orbital(p.activeSpin(i)) / orbital(p.spins[i]);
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
  { return std::make_unique<DensitySpinProduct>(); }
};
}
TEST_CASE("1RDM spinor contraction matches the analytic spin integral", "[estimators][obdm_analytic]")
{
  for (const bool drift : {false, true})
  {
    const auto lattice = densityCell(2);
    SimulationCell cell(lattice);
    ParticleSet particles(cell);
    densityParticles(particles, {2}, {"spinor"});
    particles.setSpinor(true);
    particles.spins[0] = 0.3;
    particles.spins[1] = 1.7;
    SPOSet::SPOMap spos;
    spos.emplace("spinor", std::make_unique<DensityAnalyticSPO>("spinor", 1, 0, 0, DensityAnalyticSPO::Kind::spinor));
    Libxml2Document doc;
    const auto xml = std::string("<estimator type='OneBodyDensityMatrices' name='rdm'>") +
        "<parameter name='basis'>spinor</parameter><parameter name='normalized'>no</parameter>"
        "<parameter name='normalization_points'>1</parameter><parameter name='integrator'>density</parameter>"
        "<parameter name='samples'>65</parameter><parameter name='use_drift'>" + (drift ? "yes" : "no") +
        "</parameter></estimator>";
    REQUIRE(doc.parseFromString(xml));
    OneBodyDensityMatrices estimator(OneBodyDensityMatricesInput(doc.getRoot()), lattice, particles.getSpeciesSet(), spos, particles);
    RuntimeOptions options;
    TrialWaveFunction psi(options);
    psi.addComponent(std::make_unique<DensitySpinProduct>());
    OperatorEstBase::MCPWalker walker(2);
    walker.Weight = 1.5;
    StdRandom<double> rng;
    rng.init(719);
    const double tolerance = std::is_same_v<QMCTraits::RealType, float> ? 3e-6 : 1e-12;
    for (int block = 0; block < 3; ++block)
    {
      estimator.zero();
      estimator.accumulate({walker}, {particles}, {psi}, {}, rng);
      CHECK(estimator.get_data()[0] == Approx(3 * Access::spinIntegral(estimator)).margin(tolerance));
      CHECK(estimator.get_data()[1] == Approx(0).margin(tolerance));
      CHECK(particles.spins[0] == Approx(0.3));
      CHECK(particles.spins[1] == Approx(1.7));
    }
  }
}
#endif
} // namespace qmcplusplus
