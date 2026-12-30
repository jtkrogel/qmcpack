//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
// Copyright (c) 2026 QMCPACK developers.
//////////////////////////////////////////////////////////////////////////////////////
#include "QMCWaveFunctions/OrbitalSource.h"
#include "OneBodyDensityMatricesTest.h"
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include "Concurrency/OpenMP.h"
#include <exception>
#include "Utilities/for_testing/Catch2Approx.h"
#include "OneBodyDensityMatrices.h"
#include "TrialWaveFunction.h"
#include "QMCWaveFunctions/WaveFunctionComponent.h"
#include "OhmmsData/Libxml2Doc.h"
#include "Utilities/RuntimeOptions.h"
#include "Utilities/StdRandom.h"
#include "FakeRandom.h"
#include <tuple>
#include <fstream>
#include <numeric>
#include <sstream>
#include "MomentumDistribution.h"
#include "Particle/ParticleSetPool.h"
#include "Particle/DistanceTable.h"
#include "Message/CommOperators.h"
#include "WaveFunctionFactory.h"
#include "Fermion/MultiSlaterDetBase.h"
#include "LCAO/LCAOrbitalBuilder.h"
#include "LCAO/LCAOrbitalSet.h"

namespace qmcplusplus
{
using testing::densityCell;
using testing::densityParticles;
using testing::DensityAnalyticSPO;
using Access = testing::OneBodyDensityMatricesAnalyticAccess;

namespace
{
// The conservative wrapper uses identical real AO/MO kernels while disabling
// sharing, providing an independent estimator path and exact call-count oracle.
class CountedLocalizedSPO : public SPOSet
{
public:
  CountedLocalizedSPO(std::unique_ptr<SPOSet> inner, bool sharing, std::shared_ptr<size_t> calls)
      : SPOSet("counted_lcao", inner->getOrbitalSetSize()),
        inner_(std::move(inner)),
        sharing_(sharing),
        calls_(std::move(calls))
  {
    if (auto info = inner_->getOrbitalProvenance())
      setOrbitalProvenance(*info);
  }
  std::string getClassName() const override { return "CountedLocalizedSPO"; }
  bool isParticleContextIndependent() const override { return sharing_ && inner_->isParticleContextIndependent(); }
  std::unique_ptr<SPOSet> makeClone() const override
  {
    auto clone = std::make_unique<CountedLocalizedSPO>(inner_->makeClone(), sharing_, calls_);
    if (auto info = getOrbitalProvenance())
      clone->setOrbitalProvenance(*info);
    return clone;
  }
  void evaluateValue(const ParticleSet& particles, int p, ValueVector& values) override
  {
    ++*calls_;
    inner_->evaluateValue(particles, p, values);
  }
  void evaluateVGL(const ParticleSet& particles,
                   int p,
                   ValueVector& values,
                   GradVector& gradients,
                   ValueVector& laplacians) override
  {
    ++*calls_;
    inner_->evaluateVGL(particles, p, values, gradients, laplacians);
  }

private:
  std::unique_ptr<SPOSet> inner_;
  bool sharing_;
  std::shared_ptr<size_t> calls_;
};

} // namespace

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
      spos.emplace("constant",
                   std::make_unique<DensityAnalyticSPO>(lattice, "constant", 1, 0, -1,
                                                        DensityAnalyticSPO::Kind::constant));
      const auto xml = std::string("<estimator type='OneBodyDensityMatrices' name='rdm'>") +
          "<parameter name='basis'>constant</parameter><parameter name='integrator'>density</parameter>"
          "<parameter name='samples'>65</parameter><parameter name='warmup'>" +
          std::to_string(warmup) + "</parameter><parameter name='use_drift'>" + (drift ? "yes" : "no") +
          "</parameter></estimator>";
      Libxml2Document doc;
      REQUIRE(doc.parseFromString(xml));
      OneBodyDensityMatrices estimator(OneBodyDensityMatricesInput(doc.getRoot()), lattice, particles.getSpeciesSet(),
                                       spos, particles);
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
  spos.emplace("up",
               std::make_unique<DensityAnalyticSPO>(lattice, "up", 2, 0, 0, DensityAnalyticSPO::Kind::polynomial));
  spos.emplace("down",
               std::make_unique<DensityAnalyticSPO>(lattice, "down", 1, 0, 1, DensityAnalyticSPO::Kind::polynomial));
  Libxml2Document doc;
  REQUIRE(doc.parseFromString(
      "<estimator type='OneBodyDensityMatrices' name='rdm'>"
      "<basis species='u' sposets='up'/><basis species='d' sposets='down'/>"
      "<parameter name='integrator'>density</parameter><parameter name='timestep'>0.25</parameter></estimator>"));
  OneBodyDensityMatrices estimator(OneBodyDensityMatricesInput(doc.getRoot()), lattice, particles.getSpeciesSet(), spos,
                                   particles);
  const double tolerance = std::is_same_v<QMCTraits::RealType, float> ? 2e-6 : 1e-12;
  for (double x : {0.01, 0.2, 0.5, 0.9, 0.99})
  {
    const auto [q, drift, spin] = Access::proposal(estimator, particles, {x, 0.5, 0.5});
    const double expected       = 0.05 + 0.95 * 0.5 * ((1 + 3 * x * x) / 2 + 3 * (1 - x) * (1 - x));
    const double gradient       = 0.95 * 0.5 * (3 * x - 6 * (1 - x));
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
  spos.emplace("spinor",
               std::make_unique<DensityAnalyticSPO>(lattice, "spinor", 1, 0, 0, DensityAnalyticSPO::Kind::spinor));
  Libxml2Document doc;
  REQUIRE(doc.parseFromString(
      "<estimator type='OneBodyDensityMatrices' name='rdm'>"
      "<parameter name='basis'>spinor</parameter><parameter name='normalized'>no</parameter>"
      "<parameter name='normalization_points'>1</parameter><parameter name='integrator'>density</parameter>"
      "<parameter name='timestep'>0.25</parameter></estimator>"));
  OneBodyDensityMatrices estimator(OneBodyDensityMatricesInput(doc.getRoot()), lattice, particles.getSpeciesSet(), spos,
                                   particles);
  const double tolerance = std::is_same_v<QMCTraits::RealType, float> ? 2e-6 : 1e-12;
  CHECK(Access::norms(estimator)[0] == Approx(1 / std::sqrt(lattice.Volume * 1.16)).margin(tolerance));
  double integral = 0;
  for (int point = 0; point < 128; ++point)
  {
    const double s                    = 2 * M_PI * (point + 0.5) / 128;
    const auto [q, drift, spin_drift] = Access::proposal(estimator, particles, {0.5, 0.5, 0.5}, s);
    const double expected             = (0.05 + 0.95 * (1.16 + 0.8 * std::cos(2 * s)) / 1.16) / lattice.Volume;
    const double gradient             = -0.95 * 1.6 * std::sin(2 * s) / (1.16 * lattice.Volume);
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
  spos.emplace("context",
               std::make_unique<DensityAnalyticSPO>(lattice, "context", 2, 0, -2,
                                                    DensityAnalyticSPO::Kind::polynomial));
  REQUIRE_FALSE(spos.at("context")->isParticleContextIndependent());
  Libxml2Document doc;
  REQUIRE(
      doc.parseFromString("<estimator type='OneBodyDensityMatrices' name='rdm'>"
                          "<parameter name='basis'>context</parameter><parameter name='integrator'>density</parameter>"
                          "<parameter name='timestep'>0.25</parameter></estimator>"));
  OneBodyDensityMatrices estimator(OneBodyDensityMatricesInput(doc.getRoot()), lattice, particles.getSpeciesSet(), spos,
                                   particles);
  const double x              = 0.2;
  const auto [q, drift, spin] = Access::proposal(estimator, particles, {x, 0.5, 0.5});
  const double expected       = 0.05 + 0.95 * 0.5 * ((1 + 3 * x * x) / 2 + 3 * (1 - x) * (1 - x));
  const double tolerance      = std::is_same_v<QMCTraits::RealType, float> ? 2e-6 : 1e-12;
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
    return std::make_unique<DensitySpinProduct>();
  }
};
} // namespace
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
    spos.emplace("spinor",
                 std::make_unique<DensityAnalyticSPO>(lattice, "spinor", 1, 0, 0, DensityAnalyticSPO::Kind::spinor));
    Libxml2Document doc;
    const auto xml = std::string("<estimator type='OneBodyDensityMatrices' name='rdm'>") +
        "<parameter name='basis'>spinor</parameter><parameter name='normalized'>no</parameter>"
        "<parameter name='normalization_points'>1</parameter><parameter name='integrator'>density</parameter>"
        "<parameter name='samples'>65</parameter><parameter name='use_drift'>" +
        (drift ? "yes" : "no") + "</parameter></estimator>";
    REQUIRE(doc.parseFromString(xml));
    OneBodyDensityMatrices estimator(OneBodyDensityMatricesInput(doc.getRoot()), lattice, particles.getSpeciesSet(),
                                     spos, particles);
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

TEST_CASE("1RDM numerical normalization initializes cloned distance tables", "[estimators][obdm_analytic]")
{
  const auto lattice = densityCell(2);
  SimulationCell cell(lattice);
  ParticleSet particles(cell), ions(cell);
  particles.setName("e");
  densityParticles(particles, {1, 1}, {"u", "d"});
  ions.setName("ion0");
  ions.create({1});
  ions.R[0] = {0, 0, 0};
  ions.update();
  // Match driver construction: a new table can be added after the golden update.
  particles.addTable(ions);
  const auto original = particles.R;
  SPOSet::SPOMap bases;
  bases.emplace("constant",
                std::make_unique<DensityAnalyticSPO>(lattice, "constant", 1, 0, -1,
                                                     DensityAnalyticSPO::Kind::constant));
  Libxml2Document doc;
  REQUIRE(doc.parseFromString(
      "<estimator type='OneBodyDensityMatrices' name='norm_tables'>"
      "<parameter name='basis'>constant</parameter><parameter name='normalized'>no</parameter>"
      "<parameter name='normalization_points'>2</parameter><parameter name='points'>2</parameter></estimator>"));
  OneBodyDensityMatrices estimator(OneBodyDensityMatricesInput(doc.getRoot()), lattice, particles.getSpeciesSet(),
                                   bases, particles);
  CHECK(Access::norms(estimator)[0] == Approx(1 / std::sqrt(lattice.Volume)));
  for (int p = 0; p < particles.getTotalNum(); ++p)
    for (int d = 0; d < 3; ++d)
      CHECK(particles.R[p][d] == original[p][d]);
  particles.update();
  RuntimeOptions options;
  TrialWaveFunction psi(options);
  OperatorEstBase::MCPWalker walker(2);
  walker.Weight = 1;
  FakeRandom<double> rng;
  CHECK_NOTHROW(estimator.accumulate({walker}, {particles}, {psi}, {}, rng));
  CHECK(estimator.get_data()[0] == Approx(1));
}

TEST_CASE("1RDM density chains keep a fixed proposal across physical walker contexts",
          "[estimators][obdm_reference_context]")
{
  const auto lattice = densityCell(1);
  SimulationCell cell(lattice), ion_cell(lattice);
  ParticleSet first(cell), ions(ion_cell);
  first.setName("e");
  densityParticles(first, {1, 1}, {"u", "d"});
  first.R[0][0] = 0.2;
  first.R[1][0] = 0.8;
  first.R[1][1] = 0.1;
  ions.setName("ion0");
  ions.create({1});
  ions.getSpeciesSet().addSpecies("X");
  ions.R[0] = {0, 0, 0};
  ions.update();
  first.addTable(ions);
  first.update();
  ParticleSet second(first);
  second.R[1][1] = 0.9;
  second.update();
  SPOSet::SPOMap bases;
  bases.emplace("context",
                std::make_unique<DensityAnalyticSPO>(lattice, "context", 1, 0, -1,
                                                     DensityAnalyticSPO::Kind::environment));
  Libxml2Document doc;
  REQUIRE(
      doc.parseFromString("<estimator type='OneBodyDensityMatrices' name='reference_rdm'>"
                          "<parameter name='basis'>context</parameter><parameter name='integrator'>density</parameter>"
                          "<parameter name='samples'>65</parameter><parameter name='warmup'>7</parameter>"
                          "<parameter name='timestep'>0.08</parameter></estimator>"));
  OneBodyDensityMatrices estimator(OneBodyDensityMatricesInput(doc.getRoot()), lattice, first.getSpeciesSet(), bases,
                                   first);
  const double reference_theta = 2 * double(first.R[1][1]);
  const auto orbital           = [](double theta, double x) {
    return (1 + theta * x) / std::sqrt(1 + theta + theta * theta / 3);
  };
  const auto q_reference = [&](double x) { return 0.05 + 0.95 * std::pow(orbital(reference_theta, x), 2); };
  const double tolerance = std::is_same_v<QMCTraits::RealType, float> ? 4e-6 : 1e-11;
  for (ParticleSet& current : RefVector<ParticleSet>{first, second})
  {
    const auto [q, drift, spin] = Access::proposal(estimator, current, {0.3, 0.4, 0.5});
    CHECK(q == Approx(q_reference(0.3)).margin(tolerance));
  }
  RuntimeOptions options;
  TrialWaveFunction psi(options);
  OperatorEstBase::MCPWalker walker(2);
  walker.Weight = 1.25;
  StdRandom<double> rng;
  rng.init(8081);
  int calls          = 0;
  const auto measure = [&](ParticleSet& current, RandomBase<double>& random) {
    estimator.zero();
    estimator.accumulate({walker}, {current}, {psi}, {}, random);
    CHECK(Access::moves(estimator) == 7 + (++calls) * 65);
    const double theta    = 2 * double(current.R[1][1]);
    double integral       = 0;
    const auto& positions = Access::positions(estimator);
    const auto& weights   = Access::weights(estimator);
    for (size_t sample = 0; sample < positions.size(); ++sample)
    {
      const double weight = 1 / (positions.size() * q_reference(positions[sample][0]));
      CHECK(weights[sample] == Approx(weight).epsilon(tolerance));
      integral += weight * orbital(theta, positions[sample][0]);
    }
    for (int species = 0; species < 2; ++species)
    {
      const double expected = walker.Weight * orbital(theta, current.R[species][0]) * integral;
#ifdef QMC_COMPLEX
      CHECK(estimator.get_data()[2 * species] == Approx(expected).epsilon(tolerance).margin(tolerance));
      CHECK(estimator.get_data()[2 * species + 1] == Approx(0).margin(tolerance));
#else
      CHECK(estimator.get_data()[species] == Approx(expected).epsilon(tolerance).margin(tolerance));
#endif
    }
  };
  measure(first, rng);
  measure(second, rng);
  // Box-Muller near one proposes a point far outside the finite cell.
  const auto accepted = Access::accepted(estimator);
  const auto retained = Access::positions(estimator).back();
  FakeRandom<double> reject_rng;
  reject_rng.set_value(1 - 1e-12);
  measure(second, reject_rng);
  CHECK(Access::accepted(estimator) == accepted);
  CHECK(Access::chainDensity(estimator) == Approx(q_reference(retained[0])).epsilon(tolerance));
  for (const auto& r : Access::positions(estimator))
    for (int d = 0; d < 3; ++d)
      CHECK(r[d] == retained[d]);
  auto clone_base = estimator.spawnCrowdClone();
  auto& clone     = dynamic_cast<OneBodyDensityMatrices&>(*clone_base);
  REQUIRE(Access::reference(clone) != Access::reference(estimator));
  CHECK(Access::moves(clone) == 0);
  const auto original_moves = Access::moves(estimator);
  clone.accumulate({walker}, {second}, {psi}, {}, rng);
  CHECK(Access::moves(clone) == 72);
  CHECK(Access::moves(estimator) == original_moves);
  const auto original_boundary       = ion_cell.getLattice().BoxBConds;
  ion_cell.getLattice().BoxBConds[1] = false;
  // Deliberately leave SuperCellEnum unchanged: the explicit axis mask matters.
  CHECK_THROWS_AS(estimator.accumulate({walker}, {second}, {psi}, {}, rng), std::runtime_error);
  ion_cell.getLattice().BoxBConds = original_boundary;
  ions.getSpeciesSet().addAttribute("charge");
  CHECK_THROWS_AS(estimator.accumulate({walker}, {second}, {psi}, {}, rng), std::runtime_error);
  ions.getSpeciesSet().attribName.pop_back();
  ions.getSpeciesSet().d_attrib.pop_back();
  const auto original_twist = ions.getTwist();
  ions.setTwist({0.1, 0, 0});
  CHECK_THROWS_AS(estimator.accumulate({walker}, {second}, {psi}, {}, rng), std::runtime_error);
  ions.setTwist(original_twist);
  ions.R[0][0] = 0.1;
  ions.update();
  CHECK_THROWS_AS(estimator.accumulate({walker}, {second}, {psi}, {}, rng), std::runtime_error);
  CHECK(estimator.get_walkers_weight() == walker.Weight);
  ions.R[0][0] = 0;
  ions.update();
  hdf_archive file;
  REQUIRE(file.create("rdm_fixed_proposal_reference.h5"));
  estimator.registerOperatorEstimator(file);
  Matrix<double> stored_positions;
  REQUIRE_NOTHROW(
      file.readEntry(stored_positions, "reference_rdm/output_metadata/proposal_reference/target/positions"));
  REQUIRE(stored_positions.rows() == 2);
  CHECK(stored_positions(1, 1) == first.R[1][1]);
  CHECK(stored_positions(1, 1) != second.R[1][1]);
}

TEST_CASE("1RDM density reference and numerical norms agree across MPI ranks", "[estimators][obdm_reference_mpi]")
{
  auto& comm         = *OHMMS::Controller;
  const auto lattice = densityCell(1);
  SimulationCell cell(lattice);
  ParticleSet particles(cell), ions(cell);
  particles.setName("e");
  densityParticles(particles, {1, 1}, {"u", "d"});
  particles.R[1][1]   = 0.125 + 0.25 * comm.rank();
  particles.spins[0]  = 0.123456789012345 + comm.rank();
  const auto original = particles.R;
  ions.setName("ion0");
  ions.create({1});
  ions.getSpeciesSet().addSpecies("X");
  ions.R[0] = {0, 0, 0};
  ions.update();
  particles.addTable(ions);
  particles.update();
  SPOSet::SPOMap bases;
  bases.emplace("context",
                std::make_unique<DensityAnalyticSPO>(lattice, "context", 1, 0, -1,
                                                     DensityAnalyticSPO::Kind::environment));
  Libxml2Document doc;
  REQUIRE(doc.parseFromString(
      "<estimator type='OneBodyDensityMatrices' name='reference_rdm_mpi'>"
      "<parameter name='basis'>context</parameter><parameter name='integrator'>density</parameter>"
      "<parameter name='normalized'>no</parameter><parameter name='normalization_points'>3</parameter>"
      "<parameter name='samples'>2</parameter><parameter name='warmup'>0</parameter></estimator>"));
  OneBodyDensityMatrices estimator(OneBodyDensityMatricesInput(doc.getRoot()), lattice, particles.getSpeciesSet(),
                                   bases, particles, &comm);
  REQUIRE(Access::reference(estimator));
  CHECK(Access::reference(estimator)->R[1][1] == 0.125);
  CHECK(Access::reference(estimator)->spins[0] == 0.123456789012345);
  CHECK(particles.R[1][1] == original[1][1]);
  const auto [q, drift, spin] = Access::proposal(estimator, particles, {0.3, 0.4, 0.5});
  const double norm           = Access::norms(estimator)[0];
  double root_q = q, root_norm = norm;
  comm.bcast(root_q);
  comm.bcast(root_norm);
  CHECK(q == root_q);
  CHECK(norm == root_norm);
  if (comm.size() > 1)
  {
    if (comm.rank() == comm.size() - 1)
      ions.R[0][0] = 0.1;
    ions.update();
    CHECK_THROWS_AS(OneBodyDensityMatrices(OneBodyDensityMatricesInput(doc.getRoot()), lattice,
                                           particles.getSpeciesSet(), bases, particles, &comm),
                    UniformCommunicateError);
    ions.R[0][0] = 0;
    ions.update();
    ParticleSet different(cell);
    different.setName("e");
    densityParticles(different, {1, comm.rank() == comm.size() - 1 ? 2 : 1}, {"u", "d"});
    different.addTable(ions);
    different.update();
    CHECK_THROWS_AS(OneBodyDensityMatrices(OneBodyDensityMatricesInput(doc.getRoot()), lattice,
                                           different.getSpeciesSet(), bases, different, &comm),
                    UniformCommunicateError);
  }
}

TEST_CASE("1RDM normalized mixtures cover disjoint orbital supports and the gap", "[estimators][obdm_analytic]")
{
  for (const bool drift_enabled : {false, true})
  {
    CAPTURE(drift_enabled);
    const auto lattice = densityCell(1);
    SimulationCell cell(lattice);
    ParticleSet particles(cell);
    densityParticles(particles, {1, 1}, {"u", "d"});
    particles.R[0][0] = 0.2;
    particles.R[1][0] = 0.8;
    particles.update();
    SPOSet::SPOMap bases;
    bases.emplace("up",
                  std::make_unique<DensityAnalyticSPO>(lattice, "up", 1, 0, 0, DensityAnalyticSPO::Kind::compact));
    bases.emplace("down",
                  std::make_unique<DensityAnalyticSPO>(lattice, "down", 1, 0, 1, DensityAnalyticSPO::Kind::compact));
    Libxml2Document doc;
    const std::string xml = std::string("<estimator type='OneBodyDensityMatrices' name='disjoint'>") +
        "<basis species='u' sposets='up'/><basis species='d' sposets='down'/>"
        "<parameter name='integrator'>density</parameter><parameter name='samples'>32</parameter>"
        "<parameter name='warmup'>8</parameter><parameter name='timestep'>0.08</parameter>"
        "<parameter name='use_drift'>" + (drift_enabled ? "yes" : "no") + "</parameter></estimator>";
    REQUIRE(doc.parseFromString(xml));
    OneBodyDensityMatrices estimator(OneBodyDensityMatricesInput(doc.getRoot()), lattice, particles.getSpeciesSet(),
                                     bases, particles);
    const double tolerance = std::is_same_v<QMCTraits::RealType, float> ? 4e-6 : 1e-11;
    CHECK(Access::norms(estimator, 0)[0] == Approx(1).margin(tolerance));
    CHECK(Access::norms(estimator, 1)[0] == Approx(1).margin(tolerance));
    const auto oracle = [](double x) {
      const double local = x < 0.4 ? x : x > 0.6 ? x - 0.6 : 0;
      return 0.05 + 0.95 * 2.5 * std::pow(std::sin(M_PI * local / 0.4), 2);
    };
    double integral = 0;
    for (int point = 0; point < 200; ++point)
    {
      const double x              = (point + 0.5) / 200;
      const auto [q, drift, spin] = Access::proposal(estimator, particles, {x, 0.5, 0.5});
      CHECK(q == Approx(oracle(x)).epsilon(tolerance).margin(tolerance));
      integral += q / 200;
    }
    CHECK(integral == Approx(1).margin(tolerance));
    const auto [gap_q, gap_drift, gap_spin] = Access::proposal(estimator, particles, {0.5, 0.5, 0.5});
    CHECK(gap_q == Approx(0.05));
    CHECK(dot(gap_drift, gap_drift) == 0);
    RuntimeOptions options;
    TrialWaveFunction psi(options);
    OperatorEstBase::MCPWalker walker(2);
    walker.Weight = 1;
    StdRandom<double> rng;
    rng.init(1197);
    estimator.accumulate({walker}, {particles}, {psi}, {}, rng);
    const auto& positions = Access::positions(estimator);
    const auto& weights   = Access::weights(estimator);
    for (size_t sample = 0; sample < positions.size(); ++sample)
    {
      const double x = positions[sample][0];
      CHECK(weights[sample] == Approx(1 / (positions.size() * oracle(x))).epsilon(tolerance));
    }
  }
}

TEST_CASE("Ordinary localized orbital bases safely share species sampling",
          "[estimators][obdm_analytic][obdm_lcao_reuse]")
{
  const auto lattice = densityCell(6);
  SimulationCell cell(lattice);
  ParticleSet particles(cell), ions(cell);
  particles.setName("e");
  densityParticles(particles, {2, 2}, {"u", "d"});
  particles.R         = {{0.5, 0.125, 0.25}, {-0.75, 0.5, 0.625}, {1, -0.25, 0.375}, {-0.25, -0.375, 1.25}};
  const auto original = particles.R;
  ions.setName("ion0");
  ions.create({1});
  ions.getSpeciesSet().addSpecies("C");
  ions.R[0] = {0, 0, 0};
  ions.update();
  Libxml2Document basis_xml;
  REQUIRE(basis_xml.parseFromString(R"(<tmp PBCimages='0 0 0' twist='0 0 0'>
    <basisset keyword='GTO' name='LCAOBSet' transform='no'>
      <atomicBasisSet angular='cartesian' elementType='C' normalized='no' type='Gaussian'>
        <basisGroup rid='s0' l='0' n='0' type='Gaussian'><radfunc contraction='1' exponent='0.5'/></basisGroup>
        <basisGroup rid='s1' l='0' n='1' type='Gaussian'><radfunc contraction='1' exponent='1.5'/></basisGroup>
      </atomicBasisSet>
    </basisset></tmp>)"));
#ifdef QMC_COMPLEX
  xmlSetProp(basis_xml.getRoot(), BAD_CAST "twist", BAD_CAST "0.125 0.25 0");
#endif
  LCAOrbitalBuilder builder(particles, ions, *OHMMS::Controller, basis_xml.getRoot());
  const auto& ao = builder.getBasissetMap().at("LCAOBSet");
  REQUIRE(ao->getBasisSetSize() == 2);
  CHECK(ao->isParticleContextIndependent());
  particles.update();
  const double tolerance = std::is_same_v<QMCTraits::RealType, float> ? 6e-5 : 2e-10;
  for (const bool identity : {true, false})
  {
    INFO("identity coefficients=" << identity);
    auto prototype =
        std::make_unique<LCAOrbitalSet>("lcao", std::unique_ptr<LCAOrbitalSet::basis_type>(ao->makeClone()), 2,
                                        identity, false);
    if (!identity)
    {
      (*prototype->C)(0, 0) = 1;
      (*prototype->C)(0, 1) = -0.25;
      (*prototype->C)(1, 0) = 0.3;
      (*prototype->C)(1, 1) = 0.8;
#ifdef QMC_COMPLEX
      (*prototype->C)(0, 1) += QMCTraits::ValueType(0, 0.15);
      (*prototype->C)(1, 0) += QMCTraits::ValueType(0, 0.2);
#endif
      prototype->finalizeConstruction();
    }
    REQUIRE(prototype->isParticleContextIndependent());
    // Full value/VGL equivalence for both groups, with stored and active
    // positions on different periodic images and a nonzero complex twist.
    for (const bool move : {false, true})
    {
      const ParticleSet::PosType point{6.25, 0.5, 0.75};
      const ParticleSet::PosType delta = move ? ParticleSet::PosType(0.125, 0.25, -0.125) : ParticleSet::PosType(0);
      particles.R[0] = particles.R[2] = point - delta;
      particles.update();
      std::array<SPOSet::ValueVector, 2> values{SPOSet::ValueVector(2), SPOSet::ValueVector(2)};
      std::array<SPOSet::ValueVector, 2> laps{SPOSet::ValueVector(2), SPOSet::ValueVector(2)};
      std::array<SPOSet::GradVector, 2> grads{SPOSet::GradVector(2), SPOSet::GradVector(2)};
      for (int group = 0; group < 2; ++group)
      {
        if (move)
          particles.makeMove(2 * group, delta);
        prototype->evaluateVGL(particles, 2 * group, values[group], grads[group], laps[group]);
        if (move)
          particles.rejectMove(2 * group);
      }
      for (int b = 0; b < 2; ++b)
      {
        CHECK(std::complex<double>(values[0][b]) ==
              ComplexApprox(std::complex<double>(values[1][b])).epsilon(tolerance));
        CHECK(std::complex<double>(laps[0][b]) == ComplexApprox(std::complex<double>(laps[1][b])).epsilon(tolerance));
        for (int d = 0; d < 3; ++d)
          CHECK(std::complex<double>(grads[0][b][d]) ==
                ComplexApprox(std::complex<double>(grads[1][b][d])).epsilon(tolerance));
      }
    }
    particles.R = original;
    particles.update();
    // Exercise both input forms once across the AO and MO cases.
    const bool species_input = !identity;
    INFO("explicit identical species bases=" << species_input);
    auto shared_calls = std::make_shared<size_t>(0), separate_calls = std::make_shared<size_t>(0);
    SPOSet::SPOMap shared, separate;
    shared.emplace("lcao", std::make_unique<CountedLocalizedSPO>(prototype->makeClone(), true, shared_calls));
    separate.emplace("lcao", std::make_unique<CountedLocalizedSPO>(prototype->makeClone(), false, separate_calls));
    Libxml2Document input;
    const std::string names = species_input ? "<basis species='u' sposets='lcao'/><basis species='d' sposets='lcao'/>"
                                            : "<parameter name='basis'>lcao</parameter>";
    REQUIRE(input.parseFromString(
        "<estimator type='OneBodyDensityMatrices' name='lcao_reuse'>" + names +
        "<parameter name='integrator'>uniform</parameter><parameter name='samples'>5</parameter>"
        "<parameter name='normalized'>no</parameter><parameter name='normalization_points'>4</parameter>"
        "<parameter name='corner'>-3 -3 -3</parameter></estimator>"));
    OneBodyDensityMatrices fast(OneBodyDensityMatricesInput(input.getRoot()), lattice, particles.getSpeciesSet(),
                                shared, particles);
    OneBodyDensityMatrices control(OneBodyDensityMatricesInput(input.getRoot()), lattice, particles.getSpeciesSet(),
                                   separate, particles);
    CHECK(Access::basisCount(fast) == 1);
    CHECK(Access::basisCount(control) == 2);
    *shared_calls = *separate_calls = 0;
    RuntimeOptions options;
    TrialWaveFunction psi(options);
    OperatorEstBase::MCPWalker walker(4);
    walker.Weight = 1.25;
    FakeRandom<double> rng;
    rng.set_value(0.137);
    fast.accumulate({walker}, {particles}, {psi}, {}, rng);
    control.accumulate({walker}, {particles}, {psi}, {}, rng);
    CHECK(*shared_calls < *separate_calls);
    REQUIRE(fast.get_data().size() == control.get_data().size());
    for (size_t element = 0; element < fast.get_data().size(); ++element)
      CHECK(fast.get_data()[element] == Approx(control.get_data()[element]).epsilon(tolerance).margin(tolerance));
    // Independent scalar contraction at the exact generated sample point.
    SPOSet::ValueVector sample(2), row(2);
    const auto norms = Access::norms(fast);
    const auto point = Access::positions(fast)[0];
    particles.makeMove(0, ParticleSet::PosType(point) - particles.R[0]);
    prototype->evaluateValue(particles, 0, sample);
    particles.rejectMove(0);
    for (int species = 0; species < 2; ++species)
    {
      std::array<std::complex<double>, 2> sum{};
      for (int p = 2 * species; p < 2 * species + 2; ++p)
      {
        particles.makeMove(p, ParticleSet::PosType(0));
        prototype->evaluateValue(particles, p, row);
        particles.rejectMove(p);
        for (int b = 0; b < 2; ++b)
          sum[b] += std::complex<double>(row[b]) * norms[b];
      }
      for (int a = 0; a < 2; ++a)
        for (int b = 0; b < 2; ++b)
        {
          const auto expected =
              walker.Weight * lattice.Volume * std::conj(std::complex<double>(sample[a])) * norms[a] * sum[b];
          const int index = species * 4 + 2 * a + b;
#ifdef QMC_COMPLEX
          const std::complex<double> measured(fast.get_data()[2 * index], fast.get_data()[2 * index + 1]);
#else
          const std::complex<double> measured(fast.get_data()[index]);
#endif
          CHECK(measured == ComplexApprox(expected).epsilon(tolerance));
        }
    }
  }
}

TEST_CASE("Density and momentum ratios prepare real multideterminant spin groups", "[estimators][ci_estimator_ratios]")
{
  using Complex = std::complex<double>;
  for (const std::string algorithm : {"table_method", "precomputed_table_method", "adjoint"})
  {
    INFO("multideterminant algorithm: " << algorithm);
    ParticleSetPool pool(*OHMMS::Controller);
    pool.createSimulationCellByLattice(densityCell(6));
    auto ions = std::make_unique<ParticleSet>(pool.getSimulationCell());
    ions->setName("ion0");
    ions->create({1});
    ions->getSpeciesSet().addSpecies("Be");
    ions->getSpeciesSet()(ions->getSpeciesSet().addAttribute("charge"), 0) = 4;
    ions->R[0]                                                             = {0, 0, 0};
    ions->update();
    pool.addParticleSet(std::move(ions));
    auto owner      = std::make_unique<ParticleSet>(pool.getSimulationCell());
    auto& particles = *owner;
    particles.setName("e");
    densityParticles(particles, {2, 2}, {"u", "d"});
    particles.R = {{0.5, 0.1, 0.2}, {-0.7, 0.4, 0.6}, {0.9, -0.2, 0.3}, {-0.2, -0.3, 1.2}};
    particles.update();
    pool.addParticleSet(std::move(owner));
    std::ifstream input("rot_multi_2det_Be_STO.wfnoj.xml");
    REQUIRE(input.good());
    std::ostringstream text;
    text << input.rdbuf();
    Libxml2Document document;
    REQUIRE(document.parseFromString(text.str()));
    xmlNodePtr wavefunction = document.getRoot()->children;
    while (wavefunction && !xmlStrEqual(wavefunction->name, BAD_CAST "wavefunction"))
      wavefunction = wavefunction->next;
    REQUIRE(wavefunction);
    for (xmlNodePtr set = wavefunction->children; set; set = set->next)
      if (xmlStrEqual(set->name, BAD_CAST "determinantset"))
        for (xmlNodePtr msd = set->children; msd; msd = msd->next)
          if (xmlStrEqual(msd->name, BAD_CAST "multideterminant"))
          {
            xmlSetProp(msd, BAD_CAST "algorithm", BAD_CAST algorithm.c_str());
            xmlSetProp(msd, BAD_CAST "optimize", BAD_CAST "no");
#ifdef QMC_COMPLEX
            for (xmlNodePtr list = msd->children; list; list = list->next)
              if (xmlStrEqual(list->name, BAD_CAST "detlist"))
                for (xmlNodePtr ci = list->children; ci; ci = ci->next)
                  if (xmlStrEqual(ci->name, BAD_CAST "ci"))
                  {
                    xmlChar* id = xmlGetProp(ci, BAD_CAST "id");
                    if (id && xmlStrEqual(id, BAD_CAST "CI1"))
                      xmlSetProp(ci, BAD_CAST "coeff_imag", BAD_CAST "0.2");
                    xmlFree(id);
                  }
#endif
          }
    WaveFunctionFactory factory(particles, pool.getPool(), *OHMMS::Controller);
    RuntimeOptions runtime;
    auto psi  = factory.buildTWF(wavefunction, runtime);
    auto& spo = const_cast<SPOSet&>(psi->getSPOSet("rot-spo-up"));
    particles.update();
    psi->evaluateLog(particles);
    const auto coefficients = psi->findMSD()[0].get().getLinearExpansionCoefs();
    REQUIRE(coefficients.size() == 2);
    const auto expansion = [&](const Matrix<Complex>& values) {
      Complex total = 0;
      for (int determinant = 0; determinant < 2; ++determinant)
      {
        const int b = determinant + 1;
        total += Complex(coefficients[determinant]) * (values(0, 0) * values(1, b) - values(0, b) * values(1, 0)) *
            (values(2, 0) * values(3, b) - values(2, b) * values(3, 0));
      }
      return total;
    };
    SPOSet::SPOMap bases;
    bases.emplace("constant",
                  std::make_unique<DensityAnalyticSPO>(particles.getLattice(), "constant", 1, 0, -1,
                                                       DensityAnalyticSPO::Kind::constant));
    Libxml2Document rdm_input, momentum_input;
    REQUIRE(rdm_input.parseFromString(
        "<estimator type='OneBodyDensityMatrices' name='ci_rdm'>"
        "<parameter name='basis'>constant</parameter><parameter name='integrator'>uniform</parameter>"
        "<parameter name='samples'>65</parameter></estimator>"));
    REQUIRE(momentum_input.parseFromString("<estimator type='MomentumDistribution' name='ci_momentum' "
                                           "samples='3' kmax='2'/>"));
    OneBodyDensityMatrices rdm(OneBodyDensityMatricesInput(rdm_input.getRoot()), particles.getLattice(),
                               particles.getSpeciesSet(), bases, particles);
    MomentumDistribution momentum(MomentumDistributionInput(momentum_input.getRoot()), particles);
    FakeRandom<double> rng;
    rng.set_value(0.137);
    const ParticleSet::PosType sampled = particles.getLattice().toCart(ParticleSet::PosType(0.137));
    const double tolerance             = std::is_same_v<QMCTraits::RealType, float> ? 3e-4 : 2e-9;
    for (int block = 0; block < 6; ++block)
    {
      // An accepted down move makes up-group precomputed/adjoint caches stale.
      psi->prepareGroup(particles, 1);
      particles.makeMove(3, {0.11, -0.03, 0.02});
      psi->calcRatio(particles, 3);
      psi->acceptMove(particles, 3);
      particles.acceptMove(3);
      const auto saved_positions = particles.R;
      const double saved_log = psi->getLogPsi(), saved_phase = psi->getPhase();
      Matrix<Complex> values(4, spo.getOrbitalSetSize());
      SPOSet::ValueVector row(spo.getOrbitalSetSize());
      for (int particle = 0; particle < 4; ++particle)
      {
        particles.makeMove(particle, ParticleSet::PosType(0));
        spo.evaluateValue(particles, particle, row);
        particles.rejectMove(particle);
        for (int b = 0; b < row.size(); ++b)
          values(particle, b) = row[b];
      }
      const auto denominator = expansion(values);
      REQUIRE(std::abs(denominator) > 1e-12);
      std::array<Complex, 4> expected_ratios;
      for (int particle = 0; particle < 4; ++particle)
      {
        auto replaced = values;
        particles.makeMove(particle, sampled - particles.R[particle]);
        spo.evaluateValue(particles, particle, row);
        particles.rejectMove(particle);
        for (int b = 0; b < row.size(); ++b)
          replaced(particle, b) = row[b];
        expected_ratios[particle] = expansion(replaced) / denominator;
      }
      OperatorEstBase::MCPWalker walker(4);
      walker.Weight = 1.25;
      if (block % 2 == 0)
      {
        rdm.zero();
        rdm.accumulate({walker}, {particles}, {*psi}, {}, rng);
        rdm.normalize(1 / walker.Weight);
        for (int species = 0; species < 2; ++species)
        {
          const auto expected = expected_ratios[2 * species] + expected_ratios[2 * species + 1];
#ifdef QMC_COMPLEX
          CHECK(Complex(rdm.get_data()[2 * species], rdm.get_data()[2 * species + 1]) ==
                ComplexApprox(expected).epsilon(tolerance));
#else
          CHECK(rdm.get_data()[species] == Approx(expected.real()).epsilon(tolerance));
#endif
        }
      }
      else
      {
        momentum.zero();
        momentum.accumulate({walker}, {particles}, {*psi}, {}, rng);
        momentum.normalize(1 / walker.Weight);
        const auto& kpoints = momentum.getGrid().cartesian;
        const size_t nk     = kpoints.size();
        for (size_t k = 0; k < nk; ++k)
        {
          for (int species = 0; species < 2; ++species)
          {
            double expected = 0;
            for (int particle = 2 * species; particle < 2 * species + 2; ++particle)
              expected += std::real(
                  std::polar(1.0, dot(kpoints[k], EstimatorKSpaceGrid::Position(particles.R[particle] - sampled))) *
                  expected_ratios[particle]);
            CHECK(momentum.get_data()[species * nk + k] == Approx(expected).margin(tolerance));
          }
        }
      }
      for (int particle = 0; particle < 4; ++particle)
        for (int d = 0; d < 3; ++d)
          CHECK(particles.R[particle][d] == saved_positions[particle][d]);
      CHECK(psi->getLogPsi() == Approx(saved_log).margin(tolerance));
      CHECK(psi->getPhase() == Approx(saved_phase).margin(tolerance));
      // The next driver group can still evaluate ordinary rejected moves correctly.
      for (int group = 0; group < 2; ++group)
      {
        psi->prepareGroup(particles, group);
        const int particle = 2 * group;
        particles.makeMove(particle, sampled - particles.R[particle]);
        CHECK(Complex(psi->calcRatio(particles, particle)) ==
              ComplexApprox(expected_ratios[particle]).epsilon(tolerance));
        psi->rejectMove(particle);
        particles.rejectMove(particle);
      }
    }
  }
}

TEST_CASE("1RDM contraction orders preserve weighted species entries and partial tiles",
          "[estimators][obdm_analytic][obdm_association]")
{
  struct Scenario
  {
    bool density;
    bool swapped;
    bool empty;
  };
  const std::array scenarios{Scenario{false, false, false}, Scenario{true, true, false}, Scenario{false, true, true}};
  for (const auto& [density, swapped, empty] : scenarios)
    for (const bool basis_first : {false, true})
    {
      CAPTURE(density, swapped, empty, basis_first);
      const double length = density ? 1 : 2 * M_PI;
      const auto lattice  = densityCell(length);
      const SimulationCell cell(lattice);
      ParticleSet particles(cell);
      const std::vector<std::string> names =
          swapped ? std::vector<std::string>{"d", "u"} : std::vector<std::string>{"u", "d"};
      const std::vector<int> counts{9, empty ? 0 : 2};
      densityParticles(particles, counts, names);
      for (int p = 0; p < particles.getTotalNum(); ++p)
        particles.R[p] = {QMCTraits::RealType(length * (.1 + .7 * p / (particles.getTotalNum() + 1))),
                          QMCTraits::RealType(length * (.12 + .6 * (p % 3) / 4)), QMCTraits::RealType(.4 * length)};
      ParticleSet moved(particles);
      for (auto& position : moved.R)
        position += QMCTraits::PosType(.017 * length, .023 * length, 0);
      particles.update();
      moved.update();
      SPOSet::SPOMap bases;
      std::string xml = "<estimator type='OneBodyDensityMatrices' name='association'>";
      for (int s = 0; s < 2; ++s)
        if (counts[s])
        {
          const int size = names[s] == "u" ? 3 : 2, axis = names[s] == "u" ? 0 : 1;
          bases.emplace(names[s],
                        std::make_unique<DensityAnalyticSPO>(lattice, names[s], size, axis, s,
                                                             density ? DensityAnalyticSPO::Kind::polynomial
                                                                     : DensityAnalyticSPO::Kind::fourier));
          xml += "<basis species='" + names[s] + "' sposets='" + names[s] + "'/>";
        }
      xml += "<parameter name='integrator'>" + std::string(density ? "density" : "uniform") +
          "</parameter><parameter name='samples'>5</parameter><parameter name='warmup'>4</parameter>"
          "<parameter name='timestep'>.02</parameter><parameter name='use_drift'>no</parameter></estimator>";
      Libxml2Document doc;
      REQUIRE(doc.parseFromString(xml));
      OneBodyDensityMatrices estimator(OneBodyDensityMatricesInput(doc.getRoot()), lattice, particles.getSpeciesSet(),
                                       bases, particles);
      Access::tile(estimator, 3);
      Access::forceAssociation(estimator, basis_first);
      RuntimeOptions options;
      TrialWaveFunction psi(options);
      OperatorEstBase::MCPWalker walker(particles.getTotalNum());
      StdRandom<double> rng;
      rng.init(1367);
      const auto orbital = [&](int species, int basis, const auto& position) -> std::complex<double> {
        const double x = position[names[species] == "u" ? 0 : 1];
        if (density)
          return species == 0 ? (basis == 0 ? 1 : std::sqrt(3.) * x) : std::sqrt(3.) * (1 - x);
#ifdef QMC_COMPLEX
        return std::polar(1., basis * x);
#else
        if (basis == 0)
          return 1;
        const int frequency = (basis + 1) / 2;
        return std::sqrt(2.) * (basis % 2 ? std::cos(frequency * x) : std::sin(frequency * x));
#endif
      };
      bool variable_weights  = false;
      const double tolerance = std::is_same_v<QMCTraits::RealType, float> ? 5e-5 : 5e-10;
      for (int block = 0; block < 2; ++block)
      {
        estimator.zero();
        std::vector<double> expected(estimator.get_data().size(), 0);
        for (int sample = 0; sample < 2; ++sample)
        {
          walker.Weight = sample == 0 ? .5 : 2.5;
          auto& state   = sample == 0 ? particles : moved;
          estimator.accumulate({walker}, {state}, {psi}, {}, rng);
          const auto& positions = Access::positions(estimator);
          const auto& weights   = Access::weights(estimator);
          variable_weights |=
              *std::max_element(weights.begin(), weights.end()) - *std::min_element(weights.begin(), weights.end()) >
              1e-8;
          std::size_t offset = 0, active = 0;
          for (int s = 0; s < 2; ++s)
            if (counts[s])
            {
              const int size   = names[s] == "u" ? 3 : 2;
              const auto norms = Access::norms(estimator, active++);
              for (int row = 0; row < size; ++row)
                for (int col = 0; col < size; ++col)
                {
                  std::complex<double> value = 0;
                  // Independent explicit particle/sample contraction; unit
                  // wavefunction ratios leave the two orbital phases observable.
                  for (int particle = state.first(s); particle < state.last(s); ++particle)
                    for (std::size_t m = 0; m < positions.size(); ++m)
                      value += walker.Weight * weights[m] * norms[row] * norms[col] *
                          std::conj(orbital(s, row, positions[m])) * orbital(s, col, state.R[particle]);
                  expected[offset++] += value.real();
#ifdef QMC_COMPLEX
                  expected[offset++] += value.imag();
#endif
                }
            }
          REQUIRE(offset == expected.size());
          for (std::size_t element = 0; element < expected.size(); ++element)
            CHECK(estimator.get_data()[element] == Approx(expected[element]).epsilon(tolerance).margin(tolerance));
        }
        CHECK(estimator.get_walkers_weight() == 3);
      }
      if (density)
        CHECK(variable_weights);
    }
}

TEST_CASE("1RDM basis-first workspaces remain independent in active OpenMP crowds",
          "[estimators][obdm_association][estimator_crowd_threads]")
{
  const auto lattice = densityCell(2 * M_PI);
  const SimulationCell cell(lattice);
  ParticleSet prototype(cell);
  densityParticles(prototype, {9, 2}, {"u", "d"});
  prototype.update();
  SPOSet::SPOMap bases;
  bases.emplace("fourier",
                std::make_unique<DensityAnalyticSPO>(lattice, "fourier", 3, 0, -1, DensityAnalyticSPO::Kind::fourier));
  Libxml2Document doc;
  REQUIRE(doc.parseFromString(
      "<estimator type='OneBodyDensityMatrices' name='parallel_association'><parameter name='basis'>fourier</parameter>"
      "<parameter name='integrator'>uniform</parameter><parameter name='samples'>5</parameter></estimator>"));
  const int threads = std::min(4, omp_get_max_threads());
  std::vector<std::unique_ptr<OneBodyDensityMatrices>> estimators;
  std::vector<std::unique_ptr<ParticleSet>> states;
  std::vector<std::unique_ptr<TrialWaveFunction>> wavefunctions;
  std::vector<int> observed(threads, -1);
  std::vector<std::exception_ptr> failures(threads);
  RuntimeOptions options;
  OneBodyDensityMatrices rank(OneBodyDensityMatricesInput(doc.getRoot()), lattice, prototype.getSpeciesSet(), bases,
                              prototype);
  Access::tile(rank, 3);
  Access::forceAssociation(rank, true);
  estimators.reserve(threads);
  for (int thread = 0; thread < threads; ++thread)
  {
    states.push_back(std::make_unique<ParticleSet>(prototype));
    states.back()->update();
    wavefunctions.push_back(std::make_unique<TrialWaveFunction>(options));
    auto clone = rank.spawnCrowdClone();
    estimators.emplace_back(static_cast<OneBodyDensityMatrices*>(clone.release()));
  }
#pragma omp parallel num_threads(threads)
  {
    const int thread = omp_get_thread_num();
#pragma omp barrier
    try
    {
      observed[thread] = thread;
      StdRandom<double> rng;
      rng.init(945);
      OperatorEstBase::MCPWalker walker(prototype.getTotalNum());
      walker.Weight = 1.25;
      estimators[thread]->accumulate({walker}, {*states[thread]}, {*wavefunctions[thread]}, {}, rng);
    }
    catch (...)
    {
      failures[thread] = std::current_exception();
    }
#pragma omp barrier
  }
  for (int thread = 0; thread < threads; ++thread)
  {
    CHECK(observed[thread] == thread);
    if (failures[thread])
      std::rethrow_exception(failures[thread]);
    CHECK(Access::associations(*estimators[thread])[0]);
    CHECK(Access::associations(*estimators[thread])[1]);
    CHECK(estimators[thread]->get_data() == estimators[0]->get_data());
  }
}

#ifdef QMC_COMPLEX
TEST_CASE("1RDM basis-first contraction preserves complex spin ratios", "[estimators][obdm_analytic][obdm_association]")
{
  for (const bool basis_first : {false, true})
  {
    const auto lattice = densityCell(2);
    const SimulationCell cell(lattice);
    ParticleSet particles(cell);
    densityParticles(particles, {9}, {"spinor"});
    particles.setSpinor(true);
    for (int p = 0; p < 9; ++p)
      particles.spins[p] = .13 + .31 * p;
    const auto initial_spins = particles.spins;
    SPOSet::SPOMap bases;
    bases.emplace("spinor",
                  std::make_unique<DensityAnalyticSPO>(lattice, "spinor", 3, 0, 0, DensityAnalyticSPO::Kind::spinor));
    Libxml2Document doc;
    REQUIRE(doc.parseFromString(
        "<estimator type='OneBodyDensityMatrices' name='spin_association'>"
        "<parameter name='basis'>spinor</parameter><parameter name='integrator'>density</parameter>"
        "<parameter name='normalized'>no</parameter><parameter name='normalization_points'>1</parameter>"
        "<parameter name='samples'>5</parameter><parameter name='warmup'>4</parameter></estimator>"));
    OneBodyDensityMatrices estimator(OneBodyDensityMatricesInput(doc.getRoot()), lattice, particles.getSpeciesSet(),
                                     bases, particles);
    Access::tile(estimator, 3);
    Access::forceAssociation(estimator, basis_first);
    RuntimeOptions options;
    TrialWaveFunction psi(options);
    psi.addComponent(std::make_unique<DensitySpinProduct>());
    OperatorEstBase::MCPWalker walker(9);
    walker.Weight = 1.25;
    StdRandom<double> rng;
    rng.init(6571);
    estimator.accumulate({walker}, {particles}, {psi}, {}, rng);
    const auto norms = Access::norms(estimator);
    const double expected =
        walker.Weight * 9 * 1.16 * lattice.Volume * norms[0] * norms[0] * Access::spinIntegral(estimator);
    const double tolerance = std::is_same_v<QMCTraits::RealType, float> ? 5e-5 : 2e-10;
    for (std::size_t element = 0; element < estimator.get_data().size(); element += 2)
    {
      CHECK(estimator.get_data()[element] == Approx(expected).epsilon(tolerance).margin(tolerance));
      CHECK(estimator.get_data()[element + 1] == Approx(0).margin(tolerance));
    }
    for (int particle = 0; particle < particles.getTotalNum(); ++particle)
      CHECK(particles.spins[particle] == initial_spins[particle]);
  }
}
#endif

TEST_CASE("1RDM mixture has the requested normalized density and drift", "[estimators][obdm_density_fraction]")
{
  const auto lattice = densityCell(1.);
  SimulationCell cell(lattice);
  ParticleSet particles(cell);
  densityParticles(particles, {1}, {"u"});
  for (double fraction : {0., .35, .95, 1.})
  {
    CAPTURE(fraction);
    auto calls = std::make_shared<size_t>(0);
    SPOSet::SPOMap spos;
    spos.emplace("compact",
                 std::make_unique<
                     CountedLocalizedSPO>(std::make_unique<DensityAnalyticSPO>(lattice, "compact", 1, 0, 0,
                                                                               DensityAnalyticSPO::Kind::compact),
                                          true, calls));
    std::ostringstream xml;
    xml << "<estimator type='OneBodyDensityMatrices' name='mixture'><parameter name='basis'>compact</parameter>"
           "<parameter name='integrator'>density</parameter><parameter name='density_fraction'>"
        << fraction
        << "</parameter><parameter name='timestep'>.1</parameter><parameter name='warmup'>0</parameter></estimator>";
    Libxml2Document document;
    REQUIRE(document.parseFromString(xml.str()));
    OneBodyDensityMatrices estimator(OneBodyDensityMatricesInput(document.getRoot()), lattice,
                                     particles.getSpeciesSet(), spos, particles);
    *calls                            = 0;
    auto [density, drift, spin_drift] = Access::proposal(estimator, particles, {.1, .3, .4});
    CHECK(density == Approx(1 + 1.5 * fraction));
    CHECK(drift[0] == Approx(.1 * fraction * (2.5 * M_PI / .4) / (1 + 1.5 * fraction)).margin(2e-13));
    CHECK(drift[1] == 0);
    CHECK(drift[2] == 0);
    CHECK(spin_drift == 0);
    if (fraction == 0)
      CHECK(*calls == 0); // Pure uniform target needs no orbital evaluation.
    auto [outside, outside_drift, outside_spin_drift] = Access::proposal(estimator, particles, {.8, .3, .4});
    CHECK(outside == Approx(1 - fraction));
    for (int d = 0; d < 3; ++d)
      CHECK(outside_drift[d] == 0);
    CHECK(outside_spin_drift == 0);
    double integral = 0;
    for (int point = 0; point < 200; ++point)
      integral += std::get<0>(Access::proposal(estimator, particles, {(point + .5) / 200., .3, .4})) / 200;
    CHECK(integral == Approx(1).margin(2e-12));
    auto clone  = estimator.spawnCrowdClone();
    auto& crowd = dynamic_cast<OneBodyDensityMatrices&>(*clone);
    CHECK(std::get<0>(Access::proposal(crowd, particles, {.1, .3, .4})) == Approx(density));
  }
}

TEST_CASE("1RDM pure density initialization is bounded and requires positive support",
          "[estimators][obdm_density_fraction]")
{
  const auto lattice = densityCell(1.);
  SimulationCell cell(lattice);
  ParticleSet particles(cell);
  densityParticles(particles, {1}, {"u"});
  SPOSet::SPOMap spos;
  spos.emplace("compact",
               std::make_unique<DensityAnalyticSPO>(lattice, "compact", 1, 0, 0, DensityAnalyticSPO::Kind::compact));
  Libxml2Document document;
  REQUIRE(document.parseFromString(
      "<estimator type='OneBodyDensityMatrices'><parameter name='basis'>compact</parameter>"
      "<parameter name='integrator'>density</parameter><parameter name='density_fraction'>1</parameter>"
      "<parameter name='warmup'>0</parameter></estimator>"));
  OneBodyDensityMatrices estimator(OneBodyDensityMatricesInput(document.getRoot()), lattice, particles.getSpeciesSet(),
                                   spos, particles);
  FakeRandom<double> outside;
  outside.set_value(.7);
  CHECK_THROWS_AS(Access::warmup(estimator, particles, outside), std::runtime_error);
  FakeRandom<double> inside;
  inside.set_value(.2);
  CHECK_NOTHROW(Access::warmup(estimator, particles, inside));
  CHECK(Access::chainDensity(estimator) == Approx(5));
  CHECK_NOTHROW(Access::warmup(estimator, particles, outside));
  CHECK(Access::chainDensity(estimator) == Approx(5));
}

TEST_CASE("1RDM source norm consumer respects the established domain and never evaluates a fallback",
          "[estimators][obdm_source_normalization]")
{
  const auto lattice = densityCell(2.);
  auto count         = std::make_shared<size_t>(0);
  auto native =
      std::make_unique<CountedLocalizedSPO>(std::make_unique<DensityAnalyticSPO>(lattice, "known", 1, 0, -1,
                                                                                 DensityAnalyticSPO::Kind::constant),
                                            true, count);
  auto info = std::make_shared<OrbitalProvenance>();
  orbital_provenance::Function function;
  function.sposet      = "known";
  function.local_index = 0;
  orbital_provenance::Cell frame;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      frame[3 * i + j] = lattice.R(i, j);
  function.normalization = {32., orbital_provenance::NormDomain::simulation_cell, frame,
                            "independent fixture source amplitude"};
  info->functions.push_back(function);
  native->setOrbitalProvenance(*info);
  const auto norms = orbital_source::deriveNativeNormalization(*native, lattice);
  REQUIRE(norms.size() == 1);
  CHECK(*norms[0].squared_norm == Approx(32.));
  CHECK(norms[0].factor() == Approx(1 / std::sqrt(32.)));
  CHECK_THROWS_AS(orbital_source::deriveNativeNormalization(*native, densityCell(3.)), std::runtime_error);
  CHECK(*count == 0);
  native->invalidateOrbitalProvenance();
  CHECK_THROWS_AS(orbital_source::deriveNativeNormalization(*native, lattice), std::runtime_error);
  CHECK(*count == 0);
}

TEST_CASE("1RDM applies automatic source norms and explicit numerical checks",
          "[estimators][obdm_normalization_integration]")
{
  auto lattice               = densityCell(2.);
  lattice.explicitly_defined = true;
  SimulationCell cell(lattice);
  ParticleSet particles(cell);
  densityParticles(particles, {1}, {"u"});
  const auto count = std::make_shared<size_t>(0);
  SPOSet::SPOMap spos;
  auto counted =
      std::make_unique<CountedLocalizedSPO>(std::make_unique<DensityAnalyticSPO>(lattice, "constant", 1, 0, -1,
                                                                                 DensityAnalyticSPO::Kind::constant),
                                            true, count);
  OrbitalProvenance info;
  orbital_provenance::Function function;
  orbital_provenance::Cell frame;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      frame[3 * i + j] = lattice.R(i, j);
  function.normalization = {8., orbital_provenance::NormDomain::simulation_cell, frame, "analytic fixture integral"};
  info.functions.push_back(function);
  counted->setOrbitalProvenance(info);
  spos.emplace("constant", std::move(counted));
  for (const std::string mode : {"", "source", "numerical"})
    for (bool check : {false, true})
    {
      *count              = 0;
      const auto selected = mode.empty() ? "" : "<parameter name='normalization'>" + mode + "</parameter>";
      const auto checking =
          std::string("<parameter name='check_normalization'>") + (check ? "yes" : "no") + "</parameter>";
      Libxml2Document doc;
      REQUIRE(doc.parseFromString(
          "<estimator type='OneBodyDensityMatrices'><parameter name='basis'>constant</parameter>"
          "<parameter name='volume_normed'>no</parameter><parameter name='normalization_points'>4</parameter>" +
          selected + checking + "</estimator>"));
      OneBodyDensityMatrices estimator(OneBodyDensityMatricesInput(doc.getRoot()), lattice, particles.getSpeciesSet(),
                                       spos, particles, OHMMS::Controller.get());
      const auto factors = testing::OneBodyDensityMatricesAnalyticAccess::norms(estimator);
      REQUIRE(factors.size() == 1);
      CHECK(factors[0] == Approx(1 / std::sqrt(8.)));
      CHECK((*count == 0) == (mode != "numerical" && !check));
      if (!check && mode != "source")
      {
        hdf_archive file;
        const auto filename = "normalization_mode_rank" + std::to_string(OHMMS::Controller->rank()) + ".h5";
        REQUIRE(file.create(filename));
        estimator.registerOperatorEstimator(file);
        file.close();
        REQUIRE(file.open(filename));
        std::string recorded;
        REQUIRE_NOTHROW(file.read(recorded, "OneBodyDensityMatrices/input/normalization"));
        CHECK(recorded == (mode == "numerical" ? "numerical" : "source"));
      }

      auto absent               = lattice;
      absent.explicitly_defined = false;
      if (check || mode == "numerical")
        CHECK_THROWS_AS(OneBodyDensityMatrices(OneBodyDensityMatricesInput(doc.getRoot()), absent,
                                               particles.getSpeciesSet(), spos, particles, OHMMS::Controller.get()),
                        UniformCommunicateError);
    }
}

TEST_CASE("1RDM requested check rejects a wrong source factor", "[estimators][obdm_normalization_integration]")
{
  auto lattice               = densityCell(1.);
  lattice.explicitly_defined = true;
  SimulationCell cell(lattice);
  ParticleSet particles(cell);
  densityParticles(particles, {1}, {"u"});
  SPOSet::SPOMap spos;
  auto spo = std::make_unique<DensityAnalyticSPO>(lattice, "bad_record", 1, 0, -1, DensityAnalyticSPO::Kind::constant);
  OrbitalProvenance info;
  orbital_provenance::Function f;
  orbital_provenance::Cell frame{};
  frame[0] = frame[4] = frame[8] = 1.;
  f.normalization = {2., orbital_provenance::NormDomain::simulation_cell, frame, "deliberately incorrect test record"};
  info.functions.push_back(f);
  spo->setOrbitalProvenance(info);
  spos.emplace("bad_record", std::move(spo));
  for (bool numerical : {false, true})
  {
    Libxml2Document doc;
    REQUIRE(doc.parseFromString(
        std::string("<estimator type='OneBodyDensityMatrices'><parameter name='basis'>bad_record</parameter>") +
        "<parameter name='check_normalization'>yes</parameter><parameter name='normalization_points'>4</parameter>"
        "<parameter name='normalization'>" +
        (numerical ? "numerical" : "source") + "</parameter></estimator>"));
    if (!numerical)
      CHECK_THROWS_AS(OneBodyDensityMatrices(OneBodyDensityMatricesInput(doc.getRoot()), lattice,
                                             particles.getSpeciesSet(), spos, particles, OHMMS::Controller.get()),
                      UniformCommunicateError);
    else
      CHECK_NOTHROW(OneBodyDensityMatrices(OneBodyDensityMatricesInput(doc.getRoot()), lattice,
                                           particles.getSpeciesSet(), spos, particles, OHMMS::Controller.get()));
  }
  if (OHMMS::Controller->size() > 1)
  {
    auto inconsistent               = lattice;
    inconsistent.explicitly_defined = OHMMS::Controller->rank() == 0;
    Libxml2Document doc;
    REQUIRE(doc.parseFromString(
        "<estimator type='OneBodyDensityMatrices'><parameter name='basis'>bad_record</parameter></estimator>"));
    CHECK_THROWS_AS(OneBodyDensityMatrices(OneBodyDensityMatricesInput(doc.getRoot()), inconsistent,
                                           particles.getSpeciesSet(), spos, particles, OHMMS::Controller.get()),
                    UniformCommunicateError);
  }
}

namespace
{
class GaussianDensityProduct : public WaveFunctionComponent
{
  bool spinor_;
  static ValueType spinValue(double s)
  {
#ifdef QMC_COMPLEX
    return QMCTraits::ValueType(std::polar(1., s) + .4 * std::polar(1., -s));
#else
    return 1;
#endif
  }

public:
  explicit GaussianDensityProduct(bool spinor = false) : spinor_(spinor) {}
  std::string getClassName() const override { return "GaussianDensityProduct"; }
  PsiValue ratio(ParticleSet& p, int i) override
  {
    const auto r    = p.activeR(i);
    PsiValue result = std::exp(-.7 * (dot(r, r) - dot(p.R[i], p.R[i])));
    if (spinor_)
      result *= spinValue(p.activeSpin(i)) / spinValue(p.spins[i]);
    return result;
  }
  void evaluateRatiosAlltoOne(ParticleSet& p, std::vector<ValueType>& ratios) override
  {
    const auto r = p.getActivePos();
    for (std::size_t i = 0; i < ratios.size(); ++i)
      ratios[i] = std::exp(-.7 * (dot(r, r) - dot(p.R[i], p.R[i])));
  }
  LogValue evaluateLog(const ParticleSet& p, ParticleSet::ParticleGradient&, ParticleSet::ParticleLaplacian&) override
  {
    LogValue result = 0;
    for (int i = 0; i < p.getTotalNum(); ++i)
    {
      result -= .7 * dot(p.R[i], p.R[i]);
#ifdef QMC_COMPLEX
      if (spinor_)
        result += std::log(spinValue(p.spins[i]));
#endif
    }
    return result;
  }
  void acceptMove(ParticleSet&, int, bool) override {}
  void restore(int) override {}
  void registerData(ParticleSet&, WFBufferType&) override {}
  LogValue updateBuffer(ParticleSet&, WFBufferType&, bool) override { return 0; }
  void copyFromBuffer(ParticleSet&, WFBufferType&) override {}
  void evaluateDerivatives(ParticleSet&, const OptVariables&, Vector<ValueType>&, Vector<ValueType>&) override {}
  std::unique_ptr<WaveFunctionComponent> makeClone(ParticleSet&) const override
  {
    return std::make_unique<GaussianDensityProduct>(spinor_);
  }
};
} // namespace
TEST_CASE("OBC 1RDM samples all space independently of bookkeeping cell", "[estimators][obdm_obc]")
{
  using A = testing::OneBodyDensityMatricesAnalyticAccess;
  std::vector<OneBodyDensityMatrices::Position> first_path;
  for (double length : {.25, 20.})
  {
    auto lattice               = densityCell(length);
    lattice.BoxBConds          = 0;
    lattice.explicitly_defined = false;
    lattice.reset();
    SimulationCell cell(lattice);
    ParticleSet particles(cell);
    densityParticles(particles, {1}, {"u"});
    SPOSet::SPOMap bases;
    bases.emplace("g",
                  std::make_unique<DensityAnalyticSPO>(lattice, "g", 1, 0, -1, DensityAnalyticSPO::Kind::gaussian));
    Libxml2Document doc;
    REQUIRE(doc.parseFromString(
        "<estimator type='OneBodyDensityMatrices' name='obc'><parameter name='basis'>g</parameter>"
        "<parameter name='samples'>4096</parameter><parameter name='warmup'>128</parameter>"
        "<parameter name='timestep'>.08</parameter><parameter name='use_drift'>yes</parameter></estimator>"));
    OneBodyDensityMatrices estimator(OneBodyDensityMatricesInput(doc.getRoot()), lattice, particles.getSpeciesSet(),
                                     bases, particles, OHMMS::Controller.get());
    const double tolerance = std::is_same_v<QMCTraits::RealType, float> ? 5e-5 : 2e-11;
    const OneBodyDensityMatrices::Position outside{-1.2, .3, 1.1};
    const auto [q, drift, spin_drift] = A::proposal(estimator, particles, outside);
    CHECK(q == Approx(std::pow(1.4 / M_PI, 1.5) * std::exp(-1.4 * dot(outside, outside))).epsilon(tolerance));
    for (int d = 0; d < 3; ++d)
      CHECK(drift[d] == Approx(-1.4 * .08 * outside[d]).epsilon(tolerance));
    StdRandom<double> rng;
    rng.init(7719);
    A::sample(estimator, particles, rng);
    const auto& points = A::positions(estimator);
    if (first_path.empty())
      first_path.assign(points.begin(), points.end());
    else
      for (std::size_t i = 0; i < points.size(); ++i)
        for (int d = 0; d < 3; ++d)
          CHECK(points[i][d] == Approx(first_path[i][d]).margin(tolerance));
    std::array<double, 16> batches{};
    int outside_count = 0;
    for (std::size_t i = 0; i < points.size(); ++i)
    {
      batches[i / 256] += dot(points[i], points[i]) / 256.;
      outside_count += points[i][0] < 0 || points[i][0] > .25;
    }
    double mean = 0, variance = 0;
    for (double value : batches)
      mean += value / batches.size();
    for (double value : batches)
      variance += (value - mean) * (value - mean) / (batches.size() * (batches.size() - 1));
    CHECK(std::abs(mean - 3 / 2.8) <= 6 * std::sqrt(variance) + .02);
    CHECK(outside_count > 100);
    auto clone   = estimator.spawnCrowdClone();
    auto& copied = dynamic_cast<OneBodyDensityMatrices&>(*clone);
    CHECK(std::get<0>(A::proposal(copied, particles, outside)) == Approx(q).epsilon(tolerance));
    RuntimeOptions options;
    TrialWaveFunction psi(options);
    psi.addComponent(std::make_unique<GaussianDensityProduct>());
    OperatorEstBase::MCPWalker walker(1);
    walker.Weight = 1.3;
    estimator.zero();
    estimator.accumulate({walker}, {particles}, {psi}, {}, rng);
    CHECK(estimator.get_data()[0] == Approx(1.3).epsilon(tolerance));
    hdf_archive file;
    const auto filename = "obc_domain_rank" + std::to_string(OHMMS::Controller->rank()) + ".h5";
    REQUIRE(file.create(filename));
    estimator.registerOperatorEstimator(file);
    file.close();
    REQUIRE(file.open(filename));
    std::string domain, integrator;
    double fraction = 0;
    bool supplied   = true;
    file.read(domain, "obc/output_metadata/integration_domain");
    file.read(integrator, "obc/input/integrator");
    file.read(fraction, "obc/input/density_fraction");
    file.read(supplied, "obc/input/_provenance/density_fraction");
    CHECK(domain == "all_space");
    CHECK(integrator == "density");
    CHECK(fraction == 1);
    CHECK_FALSE(supplied);
    file.read(supplied, "obc/input/_provenance/integrator");
    CHECK_FALSE(supplied);
    CHECK_FALSE(file.is_dataset("obc/output_metadata/measurement_cell"));
  }
}
#ifdef QMC_COMPLEX
TEST_CASE("OBC whole-spinor Gaussian occupation is exact", "[estimators][obdm_obc]")
{
  using A                    = testing::OneBodyDensityMatricesAnalyticAccess;
  auto lattice               = densityCell(.25);
  lattice.BoxBConds          = 0;
  lattice.explicitly_defined = false;
  lattice.reset();
  SimulationCell cell(lattice);
  ParticleSet particles(cell);
  densityParticles(particles, {1}, {"spinor"});
  particles.setSpinor(true);
  particles.spins[0] = .3;
  SPOSet::SPOMap bases;
  bases.emplace("g",
                std::make_unique<DensityAnalyticSPO>(lattice, "g", 1, 0, -1,
                                                     DensityAnalyticSPO::Kind::gaussian_spinor));
  Libxml2Document doc;
  REQUIRE(doc.parseFromString("<estimator type='OneBodyDensityMatrices'><parameter name='basis'>g</parameter>"
                              "<parameter name='samples'>1024</parameter><parameter name='timestep'>.08</parameter>"
                              "<parameter name='use_drift'>yes</parameter></estimator>"));
  OneBodyDensityMatrices estimator(OneBodyDensityMatricesInput(doc.getRoot()), lattice, particles.getSpeciesSet(),
                                   bases, particles, OHMMS::Controller.get());
  const double tolerance = std::is_same_v<QMCTraits::RealType, float> ? 5e-5 : 2e-11;
  const OneBodyDensityMatrices::Position outside{-1.2, .3, 1.1};
  const double spin = .7, factor = 1.16 + .8 * std::cos(2 * spin);
  const auto [q, drift, spin_drift] = A::proposal(estimator, particles, outside, spin);
  CHECK(q ==
        Approx(std::pow(1.4 / M_PI, 1.5) * std::exp(-1.4 * dot(outside, outside)) * factor / 1.16).epsilon(tolerance));
  CHECK(spin_drift == Approx(-.8 * .08 * std::sin(2 * spin) / factor).epsilon(tolerance));
  RuntimeOptions options;
  TrialWaveFunction psi(options);
  psi.addComponent(std::make_unique<GaussianDensityProduct>(true));
  OperatorEstBase::MCPWalker walker(1);
  walker.Weight = 1.7;
  StdRandom<double> rng;
  rng.init(9127);
  estimator.accumulate({walker}, {particles}, {psi}, {}, rng);
  CHECK(estimator.get_data()[0] == Approx(1.7).epsilon(tolerance));
  CHECK(estimator.get_data()[1] == Approx(0).margin(tolerance));
}
#endif

TEST_CASE("OBC 1RDM rejects incompatible domains and normalization inputs", "[estimators][obdm_obc]")
{
  auto lattice               = densityCell(1.);
  lattice.BoxBConds          = 0;
  lattice.explicitly_defined = false;
  lattice.reset();
  SimulationCell cell(lattice);
  ParticleSet particles(cell);
  densityParticles(particles, {1}, {"u"});
  SPOSet::SPOMap bases;
  bases.emplace("g", std::make_unique<DensityAnalyticSPO>(lattice, "g", 1, 0, -1, DensityAnalyticSPO::Kind::gaussian));
  for (const std::string options :
       {"<parameter name='density_fraction'>.95</parameter>", "<parameter name='density_fraction'>0</parameter>",
        "<parameter name='integrator'>uniform</parameter>", "<parameter name='integrator'>uniform_grid</parameter>",
        "<parameter name='normalization'>numerical</parameter>",
        "<parameter name='check_normalization'>yes</parameter>"})
  {
    Libxml2Document doc;
    REQUIRE(doc.parseFromString("<estimator type='OneBodyDensityMatrices'><parameter name='basis'>g</parameter>" +
                                options + "</estimator>"));
    CHECK_THROWS_AS(OneBodyDensityMatrices(OneBodyDensityMatricesInput(doc.getRoot()), lattice,
                                           particles.getSpeciesSet(), bases, particles, OHMMS::Controller.get()),
                    UniformCommunicateError);
  }
  Libxml2Document doc;
  REQUIRE(doc.parseFromString(
      "<estimator type='OneBodyDensityMatrices'><parameter name='basis'>g</parameter></estimator>"));
  auto mixed         = lattice;
  mixed.BoxBConds[0] = 1;
  mixed.reset();
  CHECK_THROWS_AS(OneBodyDensityMatrices(OneBodyDensityMatricesInput(doc.getRoot()), mixed, particles.getSpeciesSet(),
                                         bases, particles, OHMMS::Controller.get()),
                  UniformCommunicateError);
  bases.emplace("plane",
                std::make_unique<DensityAnalyticSPO>(lattice, "plane", 1, 0, -1, DensityAnalyticSPO::Kind::fourier));
  REQUIRE(doc.parseFromString(
      "<estimator type='OneBodyDensityMatrices'><parameter name='basis'>plane</parameter></estimator>"));
  CHECK_THROWS_AS(OneBodyDensityMatrices(OneBodyDensityMatricesInput(doc.getRoot()), lattice, particles.getSpeciesSet(),
                                         bases, particles, OHMMS::Controller.get()),
                  UniformCommunicateError);
}
TEST_CASE("OBC numerical factors preserve the normalized all-space proposal", "[estimators][obdm_obc]")
{
  using A           = testing::OneBodyDensityMatricesAnalyticAccess;
  auto lattice      = densityCell(2.);
  lattice.BoxBConds = 0;
  lattice.reset();
  SimulationCell cell(lattice);
  ParticleSet particles(cell);
  densityParticles(particles, {1}, {"u"});
  SPOSet::SPOMap bases;
  bases.emplace("g", std::make_unique<DensityAnalyticSPO>(lattice, "g", 1, 0, -1, DensityAnalyticSPO::Kind::gaussian));
  Libxml2Document doc;
  REQUIRE(doc.parseFromString(
      "<estimator type='OneBodyDensityMatrices'><parameter name='basis'>g</parameter>"
      "<parameter name='normalization'>numerical</parameter><parameter name='center'>0 0 0</parameter>"
      "<parameter name='normalization_points'>32</parameter><parameter "
      "name='normalization_tolerance'>0.0008</parameter>"
      "<parameter name='samples'>32</parameter></estimator>"));
  OneBodyDensityMatrices estimator(OneBodyDensityMatricesInput(doc.getRoot()), lattice, particles.getSpeciesSet(),
                                   bases, particles, OHMMS::Controller.get());
  const double mass        = std::pow(std::erf(std::sqrt(1.4)), 3);
  const double source_norm = std::pow(M_PI / 1.4, 1.5);
  const double tolerance   = std::is_same_v<QMCTraits::RealType, float> ? 5e-5 : 2e-11;
  CHECK(A::proposalNorms(estimator)[0] == Approx(1 / std::sqrt(source_norm)).epsilon(tolerance));
  const double numerical_factor = A::norms(estimator)[0];
  CHECK(numerical_factor == Approx(1 / std::sqrt(source_norm * mass)).epsilon(1e-4));
  const double all_space_mass = source_norm * numerical_factor * numerical_factor;
  const OneBodyDensityMatrices::Position outside{2., 0, 0};
  CHECK(std::get<0>(A::proposal(estimator, particles, outside)) ==
        Approx(std::exp(-1.4 * 4) / source_norm).epsilon(tolerance));
  RuntimeOptions options;
  TrialWaveFunction psi(options);
  psi.addComponent(std::make_unique<GaussianDensityProduct>());
  OperatorEstBase::MCPWalker walker(1);
  walker.Weight = 1;
  StdRandom<double> rng;
  rng.init(8271);
  estimator.accumulate({walker}, {particles}, {psi}, {}, rng);
  // Explicit finite-cell replacement estimates a different factor; all-space
  // inverse-q weighting must still be correct for that effective basis.
  CHECK(estimator.get_data()[0] == Approx(all_space_mass).epsilon(tolerance));
  {
    hdf_archive file;
    const auto filename = "obc_numerical_rank" + std::to_string(OHMMS::Controller->rank()) + ".h5";
    REQUIRE(file.create(filename));
    estimator.registerOperatorEstimator(file);
    file.close();
    REQUIRE(file.open(filename));
    Vector<double> full_norms;
    file.read(full_norms, "OneBodyDensityMatrices/output_metadata/species/0/effective_all_space_squared_norms");
    REQUIRE(full_norms.size() == 1);
    CHECK(full_norms[0] == Approx(all_space_mass).epsilon(tolerance));
    CHECK(file.is_dataset("OneBodyDensityMatrices/output_metadata/normalization_cell"));
    CHECK_FALSE(file.is_dataset("OneBodyDensityMatrices/output_metadata/measurement_cell"));
  }

  Libxml2Document checked;
  REQUIRE(checked.parseFromString(
      "<estimator type='OneBodyDensityMatrices'><parameter name='basis'>g</parameter>"
      "<parameter name='normalization'>numerical</parameter><parameter name='check_normalization'>yes</parameter>"
      "<parameter name='normalization_points'>32</parameter><parameter "
      "name='normalization_tolerance'>0.0008</parameter>"
      "<parameter name='center'>0 0 0</parameter></estimator>"));
  CHECK_THROWS_AS(OneBodyDensityMatrices(OneBodyDensityMatricesInput(checked.getRoot()), lattice,
                                         particles.getSpeciesSet(), bases, particles, OHMMS::Controller.get()),
                  UniformCommunicateError);

  constexpr int points = 16;
  REQUIRE(doc.parseFromString("<estimator type='OneBodyDensityMatrices'><parameter name='basis'>g</parameter>"
                              "<parameter name='integrator'>uniform_grid</parameter><parameter name='points'>" +
                              std::to_string(points) +
                              "</parameter><parameter name='center'>0 0 0</parameter></estimator>"));
  OneBodyDensityMatrices window(OneBodyDensityMatricesInput(doc.getRoot()), lattice, particles.getSpeciesSet(), bases,
                                particles, OHMMS::Controller.get());
  FakeRandom<double> midpoint;
  midpoint.set_value(0.5);
  window.accumulate({walker}, {particles}, {psi}, {}, midpoint);

  // The Gaussian separates into three identical midpoint quadratures.
  const double step = 2.0 / points;
  double axis_mass  = 0;
  for (int i = 0; i < points; ++i)
  {
    const double x = -1 + (i + 0.5) * step;
    axis_mass += step * std::exp(-1.4 * x * x);
  }
  CHECK(window.get_data()[0] == Approx(std::pow(axis_mass, 3) / source_norm).epsilon(tolerance));
}
} // namespace qmcplusplus
