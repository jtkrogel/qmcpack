//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
//
// Copyright (c) 2021 QMCPACK developers.
//
// File developed by: Jaron T. Krogel, krogeljt@ornl.gov, Oak Ridge National Lab
//
// File created by: Jaron T. Krogel, krogeljt@ornl.gov, Oak Ridge National Lab
//////////////////////////////////////////////////////////////////////////////////////
#include <catch2/catch_test_macros.hpp>
#include "Utilities/for_testing/Catch2Approx.h"

#include "MomentumDistribution.h"
#include "ValidOneBodyDensityMatricesInput.h"
#include "InvalidOneBodyDensityMatricesInput.h"
#include "EstimatorTesting.h"
#include "ParticleSet.h"
#include "TrialWaveFunction.h"
#include "OhmmsData/Libxml2Doc.h"
#include "Message/UniformCommunicateError.h"
#include <MinimalParticlePool.h>
#include <MinimalWaveFunctionPool.h>
#include "Utilities/StdRandom.h"
#include "Utilities/StlPrettyPrint.hpp"
#include "Utilities/ProjectData.h"

#include <stdio.h>
#include <sstream>
#include "QMCWaveFunctions/WaveFunctionComponent.h"
#include "CPU/e2iphi.h"
#include "Utilities/RuntimeOptions.h"


namespace qmcplusplus
{
using RealType = QMCTraits::RealType;
using PosType  = QMCTraits::PosType;

namespace testing
{
/** class to preserve access control in MomentumDistribution
 */
class MomentumDistributionTests
{
public:
  static void kernel(MomentumDistribution& md, bool blas)
  { md.kernel_ = blas ? MomentumDistribution::Kernel::blas : MomentumDistribution::Kernel::direct; }
  static void directPhases(MomentumDistribution& md) { md.phase_tables_.reset(); }
  void testCopyConstructor(const MomentumDistribution& md)
  {
    MomentumDistribution md2(md);

    CHECK(md2.twist[0] == Approx(md.twist[0]));
    CHECK(md2.twist[1] == Approx(md.twist[1]));
    CHECK(md2.twist[2] == Approx(md.twist[2]));
    CHECK(md2.getGrid().cartesian.size() == md.getGrid().cartesian.size());
    CHECK(md.data_ != md2.data_);

    MomentumDistribution md3(md, DataLocality::crowd);
    CHECK(md3.get_data_locality() == DataLocality::crowd);
  }
};
} // namespace testing

TEST_CASE("MomentumDistribution::MomentumDistribution", "[estimators]")
{
  // clang-format: off
  const char* xml = R"(
<estimator type="MomentumDistribution" name="nofk" samples="5" kmax="3"/>
)";
  // clang-format: on

  // Read xml into input object
  Libxml2Document doc;
  REQUIRE(doc.parseFromString(xml));
  xmlNodePtr node = doc.getRoot();
  MomentumDistributionInput mdi(node);

  // Instantiate other dependencies (internal QMCPACK objects)
  auto lattice = testing::makeTestLattice();
  ProjectData test_project;
  Communicate& comm(*OHMMS::Controller);

  auto particle_pool = MinimalParticlePool::make_diamondC_1x1x1(comm);
  auto wavefunction_pool =
      MinimalWaveFunctionPool::make_diamondC_1x1x1(test_project.getRuntimeOptions(), comm, particle_pool);
  auto& pset      = *(particle_pool.getParticleSet("e"));
  DataLocality dl = DataLocality::crowd;

  // Build from input
  MomentumDistribution md(std::move(mdi), pset.getTotalNum(), pset.getTwist(), pset.getLattice(), dl);

  CHECK(md.twist[0] == Approx(0.0));
  CHECK(md.twist[1] == Approx(0.0));
  CHECK(md.twist[2] == Approx(0.0));
  CHECK(md.getGrid().cartesian.size() == 27);

  // make sure there is something in mds data
  using namespace testing;
  OEBAccessor oeba(md);
  oeba[0] = 1.0;

  MomentumDistributionTests mdt;
  mdt.testCopyConstructor(md);
}


TEST_CASE("MomentumDistribution::accumulate", "[estimators]")
{
  using MCPWalker = OperatorEstBase::MCPWalker;

  // clang-format: off
  const char* xml = R"(
<estimator type="MomentumDistribution" name="nofk" samples="5" kmax="3"/>
)";
  // clang-format: on

  // Read xml into input object
  Libxml2Document doc;
  REQUIRE(doc.parseFromString(xml));
  xmlNodePtr node = doc.getRoot();
  MomentumDistributionInput mdi(node);

  // Instantiate other dependencies (internal QMCPACK objects)
  auto lattice = testing::makeTestLattice();
  ProjectData test_project;
  Communicate& comm(*OHMMS::Controller);
  outputManager.pause();
  auto particle_pool = MinimalParticlePool::make_diamondC_1x1x1(comm);
  auto wavefunction_pool =
      MinimalWaveFunctionPool::make_diamondC_1x1x1(test_project.getRuntimeOptions(), comm, particle_pool);
  auto& pset      = *(particle_pool.getParticleSet("e"));
  DataLocality dl = DataLocality::crowd;

  // Setup particleset
  pset.R = ParticleSet::ParticlePos{{1.751870349, 4.381521229, 2.865202269}, {3.244515371, 4.382273176, 4.21105285},
                                    {3.000459944, 3.329603408, 4.265030556}, {3.748660329, 3.63420622, 5.393637791},
                                    {3.033228526, 3.391869137, 4.654413566}, {3.114198787, 2.654334594, 5.231075822},
                                    {3.657151589, 4.883870516, 4.201243939}, {2.97317591, 4.245644974, 4.284564732}};

  // Build from input
  MomentumDistribution md(std::move(mdi), pset.getTotalNum(), pset.getTwist(), pset.getLattice(), dl);

  // Test accumulate

  //   Setup walker, particleset, wavefunction ref vectors
  //     Make clones
  std::vector<MCPWalker> walkers;
  int nwalkers = 4;
  for (int iw = 0; iw < nwalkers; ++iw)
    walkers.emplace_back(8);

  std::vector<ParticleSet> psets;
  for (int iw = 0; iw < nwalkers; ++iw)
    psets.emplace_back(pset);

  TrialWaveFunction& psi(wavefunction_pool.getWaveFunction().value());
  std::vector<UPtr<TrialWaveFunction>> wfns(nwalkers);
  for (int iw = 0; iw < nwalkers; ++iw)
    wfns[iw] = psi.makeClone(psets[iw]);

  //     Initialize walker, pset, wfn
  for (int iw = 0; iw < nwalkers; ++iw)
  {
    auto& walker = walkers[iw];
    auto& pset   = psets[iw];
    pset.update(true);
    pset.donePbyP();
    wfns[iw]->evaluateLog(pset);
    pset.saveWalker(walker);
  }

  //     Create ref vectors
  std::vector<QMCHamiltonian> hams;

  auto ref_walkers = makeRefVector<MCPWalker>(walkers);
  auto ref_psets   = makeRefVector<ParticleSet>(psets);
  auto ref_wfns    = convertUPtrToRefVector(wfns);
  auto ref_hams    = makeRefVector<QMCHamiltonian>(hams);

  //   Setup RNG
  FakeRandom<OHMMS_PRECISION_FULL> rng;

  //   Perform accumulate
  md.accumulate(ref_walkers, ref_psets, ref_wfns, ref_hams, rng);

  //   Check data
  auto& data = md.get_data();

  using Data = MomentumDistribution::Data;
  Data ref_data;

  ref_data = {3.92261216,    -5.752141485, 4.78276286,    8.307662762,   -5.130834919, 0.08942598353, 0.9716326509,
              21.82310933,   -9.177741101, -0.2024849597, -2.520417488,  -9.470020717, -9.4969045,    3.866360129,
              -9.4969045,    -9.470020717, -2.520417488,  -0.2024849597, -9.177741101, 21.82310933,   0.9716326509,
              0.08942598353, -5.130834919, 8.307662762,   4.78276286,    -5.752141485, 3.92261216};

  //app_log()<<"\n\n\nn(k) data:\n{";
  //for(int i=0;i<data.size();++i)
  //  app_log()<<data[i]<<", ";
  //app_log()<<"}\n\n\n";

  for (size_t id = 0; id < ref_data.size(); ++id)
  {
#ifdef MIXED_PRECISION
    CHECK(data[id] == Approx(ref_data[id]).epsilon(2.e-05));
#else
    // default Catch2 epsilon std::numeric_limits<float>::epsilon()*100
    // set value for x86_64
    CHECK(data[id] == Approx(ref_data[id]).epsilon(1.192092896e-05));
#endif
  }

  outputManager.resume();
}

TEST_CASE("MomentumDistribution::spawnCrowdClone", "[estimators]")
{
  // clang-format: off
  const char* xml = R"(
<estimator type="MomentumDistribution" name="nofk" samples="5" kmax="3"/>
)";
  // clang-format: on

  // Read xml into input object
  Libxml2Document doc;
  REQUIRE(doc.parseFromString(xml));
  xmlNodePtr node = doc.getRoot();
  MomentumDistributionInput mdi(node);

  // Instantiate other dependencies (internal QMCPACK objects)
  auto lattice = testing::makeTestLattice();
  ProjectData test_project;
  Communicate& comm(*OHMMS::Controller);

  auto particle_pool = MinimalParticlePool::make_diamondC_1x1x1(comm);
  auto wavefunction_pool =
      MinimalWaveFunctionPool::make_diamondC_1x1x1(test_project.getRuntimeOptions(), comm, particle_pool);
  auto& pset      = *(particle_pool.getParticleSet("e"));
  DataLocality dl = DataLocality::crowd;

  // Build from input
  MomentumDistribution md(std::move(mdi), pset.getTotalNum(), pset.getTwist(), pset.getLattice(), dl);

  auto clone = md.spawnCrowdClone();
  REQUIRE(clone != nullptr);
  REQUIRE(clone.get() != &md);
  REQUIRE(dynamic_cast<decltype(&md)>(clone.get()) != nullptr);

  // This check can be removed once a rank locality memory scheme is implemented
  // for MomentumDistribution.  Then checks relevant to that should be added.
  MomentumDistributionInput fail_mdi(node);
  dl = DataLocality::rank;
  MomentumDistribution fail_md(std::move(fail_mdi), pset.getTotalNum(), pset.getTwist(), pset.getLattice(), dl);
  CHECK_THROWS_AS(clone = fail_md.spawnCrowdClone(), std::runtime_error);
}


TEST_CASE("MomentumDistributionInput rejects invalid sampling and cutoffs", "[estimators][momentum_input_contract]")
{
  for (const auto& invalid : {"samples=\"0\"", "samples=\"-1\"", "kmax=\"-0.1\"", "kmax1=\"-2\""})
  {
    const std::string xml = std::string("<estimator type=\"MomentumDistribution\" ") + invalid + "/>";
    Libxml2Document doc;
    REQUIRE(doc.parseFromString(xml));
    CAPTURE(invalid);
    CHECK_THROWS_AS(MomentumDistributionInput(doc.getRoot()), UniformCommunicateError);
  }
}


namespace
{
// Midpoint tensor quadrature integrates every Fourier mode used below exactly.
class MomentumQuadrature : public FakeRandom<double>
{
public:
  double operator()() override
  {
    const size_t sample = calls_ / 3;
    const size_t divisor = calls_ % 3 == 0 ? 1 : (calls_ % 3 == 1 ? 8 : 64);
    ++calls_;
    return (0.5 + (sample / divisor) % 8) / 8;
  }
private:
  size_t calls_ = 0;
};

// Independent product of one-particle Fourier orbitals. No production determinant
// or phase kernel is used to construct the analytic reference.
class MomentumProductState : public WaveFunctionComponent
{
public:
  explicit MomentumProductState(bool spinor) : spinor_(spinor) {}
  std::string getClassName() const override { return "MomentumProductState"; }
  ValueType orbital(const ParticleSet& p, const ParticleSet::PosType& r, double spin, int species) const
  {
    const double x = p.getLattice().toUnit(EstimatorKSpaceGrid::Position(r))[0] * 2 * M_PI;
#ifdef QMC_COMPLEX
    const auto twist_phase = std::polar(1.0, double(p.getTwist()[0]) * x);
    if (spinor_)
      return ValueType(twist_phase * (std::polar(1.0, spin) + 0.4 * std::polar(1.0, x - spin)));
    return ValueType(twist_phase * std::polar(1.0, species == 0 ? 0.0 : x));
#else
    return species == 0 ? 1.0 : std::cos(x);
#endif
  }
  PsiValue ratio(ParticleSet& p, int i) override
  { return orbital(p, p.activeR(i), p.activeSpin(i), p.GroupID[i]) /
        orbital(p, p.R[i], p.spins[i], p.GroupID[i]); }
  void evaluateRatiosAlltoOne(ParticleSet& p, std::vector<ValueType>& ratios) override
  {
    REQUIRE_FALSE(spinor_);
    ++all_to_one_calls;
    for (int i = 0; i < p.getTotalNum(); ++i)
      ratios[i] = orbital(p, p.activeR(-1), p.spins[i], p.GroupID[i]) /
          orbital(p, p.R[i], p.spins[i], p.GroupID[i]);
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
  { return std::make_unique<MomentumProductState>(*this); }
  int all_to_one_calls = 0;
private:
  bool spinor_;
};
}

TEST_CASE("MomentumDistribution Fourier occupations and species reconstruction", "[estimators][momentum_analytic]")
{
  const std::vector<std::pair<std::vector<int>, bool>> cases{
      {{2, 1}, false}, {{2, 1}, true}, {{2}, false}, {{0, 2}, true}};
  for (const auto& [populations, blas] : cases)
  {
    CAPTURE(populations, blas);
    Lattice lattice;
    lattice.BoxBConds = true;
    lattice.R.diagonal(2 * M_PI);
    lattice.reset();
    SimulationCell cell(lattice);
    ParticleSet particles(cell);
    particles.create(populations);
    auto& species = particles.getSpeciesSet();
    for (size_t s = 0; s < populations.size(); ++s)
      species.addSpecies(s == 0 ? "u" : "d");
    const int mass = species.addAttribute("mass");
    for (size_t s = 0; s < populations.size(); ++s)
      species(mass, s) = 1;
    particles.resetGroups();
    for (int i = 0; i < particles.getTotalNum(); ++i)
      particles.R[i] = {RealType(0.3 + i * 0.2), RealType(1.3 + i * 0.3), RealType(2.1 - i * 0.1)};
#ifdef QMC_COMPLEX
    particles.setTwist({0.25, 0, 0});
#endif
    particles.update();
    RuntimeOptions options;
    TrialWaveFunction psi(options);
    auto product = std::make_unique<MomentumProductState>(false);
    auto* spy = product.get();
    psi.addComponent(std::move(product));
    Libxml2Document doc;
    REQUIRE(doc.parseFromString("<estimator type='MomentumDistribution' name='mom' samples='512' kmax='3.1'/>"));
    MomentumDistribution estimator(MomentumDistributionInput(doc.getRoot()), particles);
    testing::MomentumDistributionTests::kernel(estimator, blas);
    auto clone = estimator.spawnCrowdClone();
    auto& crowd = dynamic_cast<MomentumDistribution&>(*clone);
    if (blas)
      testing::MomentumDistributionTests::directPhases(crowd); // Independent fallback phases, same observable.
    OperatorEstBase::MCPWalker walker(particles.getTotalNum());
    hdf_archive file;
    REQUIRE(file.create("momentum_analytic.h5"));
    file.push("parent", true);
    estimator.registerOperatorEstimator(file);
    const auto nk = estimator.getGrid().cartesian.size();
    REQUIRE(nk > 64); // Multiple tiles, including a partial final tile.
    const double tolerance = std::is_same_v<RealType, float> ? 5e-6 : 2e-12;
    for (int block = 0; block < 2; ++block)
    {
      estimator.zero();
      crowd.zero();
      for (double weight : {0.75, 2.25})
      {
        walker.Weight = weight;
        MomentumQuadrature rng;
        crowd.accumulate({walker}, {particles}, {psi}, {}, rng);
      }
      REQUIRE(spy->all_to_one_calls == (block + 1) * 1024);
      estimator.collect({crowd});
      REQUIRE(estimator.get_walkers_weight() == 3);
      estimator.normalize(1.0 / estimator.get_walkers_weight());
      const auto& values = estimator.get_data();
      for (size_t k = 0; k < nk; ++k)
      {
        const auto n = estimator.getGrid().integers[k];
        for (size_t s = 0; s < populations.size(); ++s)
        {
          double expected = 0;
          if (n[1] == 0 && n[2] == 0)
          {
#ifdef QMC_COMPLEX
            expected = n[0] == (s == 0 ? 0 : 1) ? populations[s] : 0;
#else
            expected = s == 0 ? (n[0] == 0 ? populations[s] : 0) :
                (std::abs(n[0]) == 1 ? 0.5 * populations[s] : 0);
#endif
          }
          CHECK(values[s * nk + k] == Approx(expected).margin(tolerance));
        }
      }
      estimator.write(file);
      auto fresh = estimator.spawnCrowdClone();
      CHECK(fresh->get_walkers_weight() == 0);
      CHECK(std::all_of(fresh->get_data().begin(), fresh->get_data().end(), [](double v) { return v == 0; }));
    }
    CHECK(file.group_path_as_string() == "parent");
    file.close();
    REQUIRE(file.open("momentum_analytic.h5"));
    std::vector<double> output;
    std::array<size_t, 2> shape{{2, nk}};
    REQUIRE_NOTHROW(file.readSlabReshaped(output, shape, "parent/mom/species/0/value"));
    CHECK(output.size() == 2 * nk);
    file.close();
    REQUIRE(file.create("momentum_analytic_second.h5"));
    estimator.registerOperatorEstimator(file);
    estimator.write(file);
    file.close();
    REQUIRE(file.open("momentum_analytic_second.h5"));
    output.clear();
    shape = {{1, nk}};
    REQUIRE_NOTHROW(file.readSlabReshaped(output, shape, "mom/species/0/value"));
    CHECK(output.size() == nk);
  }
}

#ifdef QMC_COMPLEX
TEST_CASE("MomentumDistribution total retains individual spinor spins", "[estimators][momentum_analytic]")
{
  Lattice lattice;
  lattice.BoxBConds = true;
  lattice.R.diagonal(2 * M_PI);
  lattice.reset();
  SimulationCell cell(lattice);
  ParticleSet particles(cell);
  particles.create({2});
  particles.getSpeciesSet().addSpecies("spinor");
  particles.getSpeciesSet()(particles.getSpeciesSet().addAttribute("mass"), 0) = 1;
  particles.resetGroups();
  particles.setSpinor(true);
  particles.setTwist({0.25, 0, 0});
  particles.R = {{0.3, 0.4, 0.2}, {1.2, 0.3, 0.4}};
  particles.spins[0] = 0.3;
  particles.spins[1] = 1.7;
  particles.update();
  RuntimeOptions options;
  TrialWaveFunction psi(options);
  psi.addComponent(std::make_unique<MomentumProductState>(true));
  Libxml2Document doc;
  REQUIRE(doc.parseFromString("<estimator type='MomentumDistribution' samples='512' kmax='3.1'/>"));
  MomentumDistribution estimator(MomentumDistributionInput(doc.getRoot()), particles);
  OperatorEstBase::MCPWalker walker(2);
  for (const bool blas : {false, true})
  {
    estimator.zero();
    testing::MomentumDistributionTests::kernel(estimator, blas);
    MomentumQuadrature rng;
    walker.Weight = 1;
    estimator.accumulate({walker}, {particles}, {psi}, {}, rng);
    const double tolerance = std::is_same_v<RealType, float> ? 5e-6 : 2e-12;
    for (size_t k = 0; k < estimator.getGrid().cartesian.size(); ++k)
    {
      const auto n = estimator.getGrid().integers[k];
      double expected = 0;
      if (n[1] == 0 && n[2] == 0 && (n[0] == 0 || n[0] == 1))
        for (int p = 0; p < 2; ++p)
        {
          const double x = particles.getLattice().toUnit(EstimatorKSpaceGrid::Position(particles.R[p]))[0] * 2 * M_PI;
          const double spin = particles.spins[p];
          const auto up = std::polar(1.0, spin);
          const auto down = 0.4 * std::polar(1.0, x - spin);
          expected += std::real((n[0] == 0 ? up : down) / (up + down));
        }
      CHECK(estimator.get_data()[k] == Approx(expected).margin(tolerance));
    }
    CHECK(particles.spins[0] == Approx(0.3));
    CHECK(particles.spins[1] == Approx(1.7));
  }
  REQUIRE(doc.parseFromString("<estimator type='MomentumDistribution' spin_resolved='yes'/>"));
  CHECK_THROWS_AS(MomentumDistribution(MomentumDistributionInput(doc.getRoot()), particles), UniformCommunicateError);
}
#endif

TEST_CASE("MomentumDistribution rejects changed physical metadata", "[estimators][momentum_analytic]")
{
  auto pool = MinimalParticlePool::make_diamondC_1x1x1(*OHMMS::Controller);
  auto& particles = *pool.getParticleSet("e");
  Libxml2Document doc;
  REQUIRE(doc.parseFromString("<estimator type='MomentumDistribution' kmax='3'/>"));
  MomentumDistribution estimator(MomentumDistributionInput(doc.getRoot()), particles);
  particles.setTwist({0.25, 0, 0});
  RuntimeOptions options;
  TrialWaveFunction psi(options);
  OperatorEstBase::MCPWalker walker(8);
  FakeRandom<double> rng;
  CHECK_THROWS_AS(estimator.accumulate({walker}, {particles}, {psi}, {}, rng), std::runtime_error);
  Lattice open;
  open.R.diagonal(2 * M_PI);
  open.reset();
  CHECK_THROWS_AS(MomentumDistribution(MomentumDistributionInput(doc.getRoot()), 1, {}, open), UniformCommunicateError);
}

} // namespace qmcplusplus

namespace qmcplusplus
{
TEST_CASE("MomentumDistribution recovers the occupied HEG mode across periodic translations", "[estimators][momentum_production]")
{
  Communicate& comm(*OHMMS::Controller);
  ProjectData project;
  Libxml2Document doc;
  REQUIRE(doc.parseFromString(R"(<simulation><qmcsystem>
      <simulationcell><parameter name="lattice">6 0 0 0 6 0 0 0 6</parameter>
      <parameter name="bconds">p p p</parameter></simulationcell>
      <particleset name="e"><group name="u" size="1"><parameter name="mass">1</parameter></group>
      <group name="d" size="1"><parameter name="mass">1</parameter></group></particleset>
      <wavefunction name="psi0" target="e"><sposet_collection type="heg">
      <sposet name="spo" size="1"/></sposet_collection><determinantset><slaterdeterminant>
      <determinant group="u" sposet="spo"/><determinant group="d" sposet="spo"/>
      </slaterdeterminant></determinantset></wavefunction></qmcsystem></simulation>)"));
  auto* system = xmlFirstElementChild(doc.getRoot());
  ParticleSetPool particles_pool(comm);
  WaveFunctionPool wavefunctions(project.getRuntimeOptions(), particles_pool, comm);
  for (auto* node = xmlFirstElementChild(system); node; node = xmlNextElementSibling(node))
  {
    const std::string tag(reinterpret_cast<const char*>(node->name));
    if (tag == "simulationcell") particles_pool.readSimulationCellXML(node);
    if (tag == "particleset") REQUIRE(particles_pool.put(node));
    if (tag == "wavefunction")
    {
#ifdef QMC_COMPLEX
      xmlSetProp(xmlFirstElementChild(xmlFirstElementChild(node)), BAD_CAST "twist", BAD_CAST "0.19 -0.27 0.11");
#endif
      REQUIRE(wavefunctions.put(node));
    }
  }
  auto& particles = *particles_pool.getParticleSet("e");
  auto& psi = wavefunctions.getWaveFunction("psi0").value().get();
  particles.R[0] = {RealType(0.37), RealType(0.61), RealType(0.93)};
  particles.R[1] = {RealType(1.17), RealType(2.31), RealType(3.13)};
  const auto shift = particles.getLattice().toCart(PosType{1, -1, 0});
#ifdef QMC_COMPLEX
  const PosType twist{RealType(0.19), RealType(-0.27), RealType(0.11)};
  for (int d = 0; d < 3; ++d)
    CHECK(particles.getTwist()[d] == Approx(twist[d]).margin(2e-6));
#endif
  const double tolerance = std::is_same_v<RealType, float> ? 3e-4 : 2e-6;
  Libxml2Document input;
  REQUIRE(input.parseFromString("<estimator type='MomentumDistribution' name='phase' samples='512' kmax='3.2'/>"));
  for (bool translate : {false, true})
  {
    if (translate)
      for (auto& position : particles.R)
        position += shift;
    particles.update();
    psi.evaluateLog(particles);
    MomentumDistribution md(MomentumDistributionInput(input.getRoot()), particles);
    OperatorEstBase::MCPWalker walker(particles.getTotalNum());
    walker.Weight = 1;
    MomentumQuadrature rng;
    md.accumulate({walker}, {particles}, {psi}, {}, rng);
    const auto& modes = md.getGrid().integers;
    REQUIRE_FALSE(modes.empty());
    for (size_t k = 0; k < modes.size(); ++k)
    {
      const auto& n = modes[k];
      const bool occupied = n[0] == 0 && n[1] == 0 && n[2] == 0;
      for (int species = 0; species < particles.groups(); ++species)
        CHECK(md.get_data()[species * modes.size() + k] == Approx(occupied ? 1. : 0.).margin(tolerance));
    }
  }
}

} // namespace qmcplusplus
