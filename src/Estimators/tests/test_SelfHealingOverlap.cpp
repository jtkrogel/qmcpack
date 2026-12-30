//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
// Copyright (c) 2026 QMCPACK developers.
//////////////////////////////////////////////////////////////////////////////////////
#include <catch2/catch_test_macros.hpp>
#include "Utilities/for_testing/Catch2Approx.h"
#include "SelfHealingOverlap.h"
#include "SelfHealingOverlapTesting.h"
#include "EstimatorWeightTesting.h"
#include "OhmmsData/Libxml2Doc.h"
#include "Particle/ParticleSetPool.h"
#include "WaveFunctionFactory.h"
#include "Fermion/MultiSlaterDetBase.h"
#include "FakeRandom.h"
#include <algorithm>
#include <array>
#include <fstream>
#include <sstream>

namespace qmcplusplus
{
TEST_CASE("SelfHealingOverlap matches independent two-determinant contractions", "[estimators][selfhealing]")
{
  std::ifstream input_file("rot_multi_2det_Be_STO.wfnoj.xml");
  REQUIRE(input_file.good());
  std::ostringstream contents;
  contents << input_file.rdbuf();
  const auto wavefunction_xml = contents.str();
  enum class Population
  {
    balanced,
    polarized,
    unequal
  };
  for (const auto population : {Population::balanced, Population::polarized, Population::unequal})
  {
    const bool polarized  = population == Population::polarized;
    const bool unequal    = population == Population::unequal;
    const bool correlated = unequal;
    CAPTURE(polarized, unequal);
    ParticleSetPool pool(*OHMMS::Controller);
    auto ions = std::make_unique<ParticleSet>(pool.getSimulationCell());
    ions->setName("ion0");
    ions->create({1});
    ions->getSpeciesSet().addSpecies("Be");
    ions->getSpeciesSet()(ions->getSpeciesSet().addAttribute("charge"), 0) = 4;
    ions->R[0]                                                             = {0, 0, 0};
    ions->update();
    pool.addParticleSet(std::move(ions));
    auto electron_owner = std::make_unique<ParticleSet>(pool.getSimulationCell());
    auto& particles     = *electron_owner;
    particles.setName("e");
    if (polarized)
      particles.create({2});
    else if (unequal)
      particles.create({2, 1});
    else
      particles.create({2, 2});
    auto& species = particles.getSpeciesSet();
    species.addSpecies("u");
    if (!polarized)
      species.addSpecies("d");
    const int mass = species.addAttribute("mass"), charge = species.addAttribute("charge");
    species(mass, 0)   = 1;
    species(charge, 0) = -1;
    if (!polarized)
    {
      species(mass, 1)   = 1;
      species(charge, 1) = -1;
    }
    particles.resetGroups();
    pool.addParticleSet(std::move(electron_owner));

    Libxml2Document doc;
    REQUIRE(doc.parseFromString(wavefunction_xml));
    xmlNodePtr wavefunction_node = doc.getRoot()->children;
    while (wavefunction_node && !xmlStrEqual(wavefunction_node->name, BAD_CAST "wavefunction"))
      wavefunction_node = wavefunction_node->next;
    REQUIRE(wavefunction_node);
    // The CI optimizer currently represents only real coefficient parameters.
    // Preserve the intentionally complex coefficient for this estimator test.
    for (xmlNodePtr detset = wavefunction_node->children; detset; detset = detset->next)
      if (xmlStrEqual(detset->name, BAD_CAST "determinantset"))
        for (xmlNodePtr msd = detset->children; msd; msd = msd->next)
          if (xmlStrEqual(msd->name, BAD_CAST "multideterminant"))
            xmlSetProp(msd, BAD_CAST "optimize", BAD_CAST "no");
    if (polarized)
      for (xmlNodePtr detset = wavefunction_node->children; detset; detset = detset->next)
        if (xmlStrEqual(detset->name, BAD_CAST "determinantset"))
          for (xmlNodePtr msd = detset->children; msd; msd = msd->next)
            if (xmlStrEqual(msd->name, BAD_CAST "multideterminant"))
            {
              xmlUnsetProp(msd, BAD_CAST "spo_1");
              for (xmlNodePtr list = msd->children; list; list = list->next)
                if (xmlStrEqual(list->name, BAD_CAST "detlist"))
                {
                  xmlUnsetProp(list, BAD_CAST "ne1");
                  xmlUnsetProp(list, BAD_CAST "nc1");
                  for (xmlNodePtr ci = list->children; ci; ci = ci->next)
                    if (xmlStrEqual(ci->name, BAD_CAST "ci"))
                      xmlUnsetProp(ci, BAD_CAST "occ1");
                }
            }
    if (unequal)
      for (xmlNodePtr detset = wavefunction_node->children; detset; detset = detset->next)
        if (xmlStrEqual(detset->name, BAD_CAST "determinantset"))
          for (xmlNodePtr msd = detset->children; msd; msd = msd->next)
            if (xmlStrEqual(msd->name, BAD_CAST "multideterminant"))
              for (xmlNodePtr list = msd->children; list; list = list->next)
                if (xmlStrEqual(list->name, BAD_CAST "detlist"))
                {
                  xmlSetProp(list, BAD_CAST "ne1", BAD_CAST "1");
                  for (xmlNodePtr ci = list->children; ci; ci = ci->next)
                    if (xmlStrEqual(ci->name, BAD_CAST "ci"))
                    {
                      xmlChar* id = xmlGetProp(ci, BAD_CAST "id");
                      xmlSetProp(ci, BAD_CAST "occ1",
                                 BAD_CAST(id && xmlStrEqual(id, BAD_CAST "CI0") ? "1000" : "0100"));
                      xmlFree(id);
                    }
                }
#ifdef QMC_COMPLEX
    // A complex CI coefficient gives a nontrivial phase even for these real STOs.
    for (xmlNodePtr detset = wavefunction_node->children; detset; detset = detset->next)
      if (xmlStrEqual(detset->name, BAD_CAST "determinantset"))
        for (xmlNodePtr msd = detset->children; msd; msd = msd->next)
          if (xmlStrEqual(msd->name, BAD_CAST "multideterminant"))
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
    if (correlated)
    {
      Libxml2Document jdoc;
      REQUIRE(jdoc.parseFromString(R"(<jastrow name="J2" type="Two-Body" function="pade">
        <correlation speciesA="u" speciesB="u"><var id="Buu" name="B">0.8</var></correlation>
        <correlation speciesA="u" speciesB="d"><var id="Bud" name="B">0.9</var></correlation>
        <correlation speciesA="d" speciesB="d"><var id="Bdd" name="B">0.8</var></correlation>
      </jastrow>)"));
      if (unequal)
        for (xmlNodePtr node = jdoc.getRoot()->children; node;)
        {
          xmlNodePtr next = node->next;
          const auto a = getXMLAttributeValue(node, "speciesA"), b = getXMLAttributeValue(node, "speciesB");
          if (a == "d" && b == "d")
          {
            xmlUnlinkNode(node);
            xmlFreeNode(node);
          }
          node = next;
        }
      xmlAddChild(wavefunction_node, xmlDocCopyNode(jdoc.getRoot(), doc.getRoot()->doc, 1));
    }
    WaveFunctionFactory factory(particles, pool.getPool(), *OHMMS::Controller);
    RuntimeOptions runtime;
    auto psi                = factory.buildTWF(wavefunction_node, runtime);
    auto& spo               = const_cast<SPOSet&>(psi->getSPOSet("rot-spo-up"));
    const auto coefficients = psi->findMSD()[0].get().getLinearExpansionCoefs();
    REQUIRE(coefficients.size() == 2);
#ifdef QMC_COMPLEX
    REQUIRE(std::imag(coefficients[1]) == Approx(0.2));
#endif
    Libxml2Document estimator_doc;
    REQUIRE(estimator_doc.parseFromString("<estimator type='SelfHealingOverlap' name='overlap_first'/>"));
    SelfHealingOverlap first(SelfHealingOverlapInput(estimator_doc.getRoot()), *psi);
    REQUIRE(estimator_doc.parseFromString("<estimator type='SelfHealingOverlap' param_deriv='yes'/>"));
    CHECK_THROWS_AS(SelfHealingOverlap(SelfHealingOverlapInput(estimator_doc.getRoot()), *psi),
                    UniformCommunicateError);
    REQUIRE(estimator_doc.parseFromString("<estimator type='SelfHealingOverlap' name='overlap_second'/>"));
    SelfHealingOverlap second(SelfHealingOverlapInput(estimator_doc.getRoot()), *psi);
    FakeRandom<OHMMS_PRECISION_FULL> rng;
    std::array<std::complex<double>, 2> expected{};
    const double tolerance = std::is_same_v<QMCTraits::RealType, float> ? 2e-4 : 1e-10;
    for (int block = 0; block < 2; ++block)
    {
      first.zero();
      second.zero();
      for (int sample = 0; sample < 2; ++sample)
      {
        if (polarized)
          particles.R = {{0.5, 0.1, 0.2}, {-0.7, 0.4, 0.6}};
        else if (unequal)
          particles.R = {{0.5, 0.1, 0.2}, {-0.7, 0.4, 0.6}, {0.9, -0.2, 0.3}};
        else
          particles.R = {{0.5, 0.1, 0.2}, {-0.7, 0.4, 0.6}, {0.9, -0.2, 0.3}, {-0.2, -0.3, 1.2}};
        particles.R[0][0] += sample * 0.25;
        particles.update();
        psi->evaluateLog(particles);
        Matrix<QMCTraits::ValueType> orbitals(particles.getTotalNum(), spo.getOrbitalSetSize());
        SPOSet::ValueVector values(spo.getOrbitalSetSize());
        for (int particle = 0; particle < particles.getTotalNum(); ++particle)
        {
          particles.makeMove(particle, ParticleSet::PosType(0));
          spo.evaluateValue(particles, particle, values);
          particles.rejectMove(particle);
          std::copy(values.begin(), values.end(), orbitals[particle]);
        }
        std::array<std::complex<double>, 2> determinants;
        for (int determinant = 0; determinant < 2; ++determinant)
        {
          const int orbital = determinant + 1;
          const auto up     = orbitals(0, 0) * orbitals(1, orbital) - orbitals(0, orbital) * orbitals(1, 0);
          const QMCTraits::ValueType down = polarized ? QMCTraits::ValueType(1)
              : unequal                               ? orbitals(2, determinant)
                        : orbitals(2, 0) * orbitals(3, orbital) - orbitals(2, orbital) * orbitals(3, 0);
          determinants[determinant]       = up * down;
        }
        const auto phi = std::complex<double>(coefficients[0]) * determinants[0] +
            std::complex<double>(coefficients[1]) * determinants[1];
        REQUIRE(std::abs(phi) > 1e-12);
        double correlation_log = 0;
        for (const auto& component : psi->getOrbitals())
          if (!component->isFermionic())
            correlation_log += component->get_log_value().real();
        double independent_log_j = 0;
        if (correlated)
          for (int i = 0; i < particles.getTotalNum(); ++i)
            for (int j = 0; j < i; ++j)
            {
              const auto separation = particles.R[i] - particles.R[j];
              const double distance = std::sqrt(dot(separation, separation));
              const bool like       = particles.GroupID[i] == particles.GroupID[j];
              const double cusp = like ? 0.25 : 0.5, range = like ? 0.8 : 0.9;
              // The Padé convention subtracts A/B so u(infinity)=0;
              // J=exp(-sum(u)) retains that physical wavefunction gauge.
              independent_log_j += cusp * (distance / (1 + range * distance) - 1 / range);
            }
        CHECK(correlation_log == Approx(independent_log_j).epsilon(tolerance));
        if (correlated)
          CHECK(std::abs(correlation_log) > 0.1);
        OperatorEstBase::MCPWalker walker(particles.getTotalNum());
        walker.Weight = sample ? 3.25 : 0.75;
        first.accumulate({walker}, {particles}, {*psi}, {}, rng);
        second.accumulate({walker}, {particles}, {*psi}, {}, rng);
        if (block == 0)
          for (int determinant = 0; determinant < 2; ++determinant)
            expected[determinant] +=
                walker.Weight * std::exp(-2 * correlation_log) * std::conj(determinants[determinant] / phi);
      }
      REQUIRE(first.get_walkers_weight() == Approx(4));
      first.normalize(0.25);
      second.normalize(0.25);
      for (int determinant = 0; determinant < 2; ++determinant)
      {
#ifdef QMC_COMPLEX
        const std::complex<double> measured(first.get_data()[2 * determinant], first.get_data()[2 * determinant + 1]);
        CHECK(std::abs(expected[determinant].imag()) > 1e-5);
#else
        const std::complex<double> measured(first.get_data()[determinant], 0);
#endif
        CHECK(measured == ComplexApprox(expected[determinant] / 4.0).epsilon(tolerance));
      }
      auto clone = first.spawnCrowdClone();
      CHECK(clone->get_walkers_weight() == 0);
      CHECK(std::all_of(clone->get_data().begin(), clone->get_data().end(), [](double value) { return value == 0; }));
    }
    hdf_archive file;
    REQUIRE(file.create("self_healing_instances.h5"));
    file.push("parent", true);
    const auto parent = file.group_path_as_string();
    first.registerOperatorEstimator(file);
    second.registerOperatorEstimator(file);
    first.write(file);
    second.write(file);
    CHECK(file.group_path_as_string() == parent);
    CHECK(file.is_group("overlap_first"));
    CHECK(file.is_group("overlap_second"));
    file.pop();
    testing::checkEstimatorWeightErrors(first, particles, *psi);
    TrialWaveFunction undefined(runtime);
    testing::checkZeroWeight(first, particles, undefined);
  }
}
TEST_CASE("SelfHealingOverlap rejects a nonfinite tail and accepts the next sample",
          "[estimators][selfhealing][weight_contract]")
{
  RuntimeOptions runtime;
  TrialWaveFunction psi(runtime);
  constexpr std::size_t determinants = 65;
  auto ratios                        = std::make_unique<testing::PresetDeterminantRatios>(determinants);
  auto& values                       = ratios->values;
  psi.addComponent(std::move(ratios));
  Libxml2Document input;
  REQUIRE(input.parseFromString("<estimator type='SelfHealingOverlap' name='finite_overlap'/>"));
  SelfHealingOverlap estimator(SelfHealingOverlapInput(input.getRoot()), psi);
  OperatorEstBase::MCPWalker walker(1);
  walker.Weight = 0.5;
  FakeRandom<double> rng;

  const auto nan = qmcplusplus::numeric_limits<QMCTraits::RealType>::quiet_NaN();
  values         = 1;
#ifdef QMC_COMPLEX
  values[determinants - 1] = QMCTraits::ValueType(1, nan);
#else
  values[determinants - 1] = nan;
#endif
  CHECK_THROWS_AS(estimator.accumulate({walker}, {}, {psi}, {}, rng), std::runtime_error);
  CHECK(estimator.get_walkers_weight() == 0);
  const auto& data = estimator.get_data();
  CHECK(std::all_of(data.begin(), data.end(), [](double value) { return value == 0; }));

  values[determinants - 1] = 3;
  REQUIRE_NOTHROW(estimator.accumulate({walker}, {}, {psi}, {}, rng));
  CHECK(estimator.get_walkers_weight() == 0.5);
  CHECK(data.front() == 0.5);
#ifdef QMC_COMPLEX
  CHECK(data[2 * (determinants - 1)] == 1.5);
  CHECK(data.back() == 0);
#else
  CHECK(data.back() == 1.5);
#endif
}
} // namespace qmcplusplus

#ifdef QMC_COMPLEX
namespace qmcplusplus
{
TEST_CASE("SelfHealingOverlap actual spinor CI survives accepted spatial and spin moves",
          "[estimators][selfhealing][spin_contract]")
{
  using Complex = std::complex<double>;
  const std::array<Complex, 2> up{{{.25, .75}, {.75, .25}}}, down{{{-.2, .8}, {.8, -.2}}},
      coefficients{{{.8, .1}, {-.25, .35}}};
  for (const std::string algorithm : {"table_method", "precomputed_table_method", "adjoint"})
  {
    CAPTURE(algorithm);
    ParticleSetPool pool(*OHMMS::Controller);
    auto ions = std::make_unique<ParticleSet>(pool.getSimulationCell());
    ions->setName("ion");
    ions->create({1});
    ions->getSpeciesSet().addSpecies("H");
    ions->R[0] = {0, 0, 0};
    ions->update();
    pool.addParticleSet(std::move(ions));
    auto owner      = std::make_unique<ParticleSet>(pool.getSimulationCell());
    auto& particles = *owner;
    particles.setName("e");
    particles.create({1});
    particles.setSpinor(true);
    auto& species = particles.getSpeciesSet();
    species.addSpecies("u");
    species(species.addAttribute("mass"), 0)   = 1;
    species(species.addAttribute("charge"), 0) = -1;
    particles.resetGroups();
    particles.R[0]     = {.2, .1, -.1};
    particles.spins[0] = .37;
    pool.addParticleSet(std::move(owner));
    Libxml2Document doc;
    REQUIRE(doc.parseFromString(
        "<wavefunction name='psi0' target='e'>"
        "<sposet_builder name='spinorb' type='molecularorbital' source='ion' href='lcao_spinor.h5' precision='double'>"
        "<basisset transform='yes'/><sposet name='spinors' size='2'/></sposet_builder><determinantset>"
        "<multideterminant optimize='no' spo_0='spinors' algorithm='" +
        algorithm +
        "'>"
        "<detlist size='2' type='DETS' nc0='0' ne0='1' nstates='2' cutoff='1e-20'>"
        "<ci coeff_real='.8' coeff_imag='.1' occ0='10'/><ci coeff_real='-.25' coeff_imag='.35' occ0='01'/>"
        "</detlist></multideterminant></determinantset></wavefunction>"));
    WaveFunctionFactory factory(particles, pool.getPool(), *OHMMS::Controller);
    RuntimeOptions runtime;
    auto psi = factory.buildTWF(doc.getRoot(), runtime);
    particles.update();
    psi->evaluateLog(particles);
    REQUIRE(doc.parseFromString("<estimator type='SelfHealingOverlap' name='actual_spinor'/>"));
    SelfHealingOverlap estimator(SelfHealingOverlapInput(doc.getRoot()), *psi);
    OperatorEstBase::MCPWalker walker(1);
    FakeRandom<QMCTraits::FullPrecRealType> rng;
    auto orbitals = [&](double spin) {
      return std::array<Complex, 2>{{up[0] * std::polar(1.0, spin) + down[0] * std::polar(1.0, -spin),
                                     up[1] * std::polar(1.0, spin) + down[1] * std::polar(1.0, -spin)}};
    };
    const double tolerance = std::is_same_v<QMCTraits::RealType, float> ? 2e-4 : 2e-10;
    for (int move = 0; move < 6; ++move)
    {
      const double ds = move % 2 ? -.43 : .61;
      const ParticleSet::PosType displacement(.04, -.03, .02);
      const auto before = orbitals(particles.spins[0]), after = orbitals(particles.spins[0] + ds);
      const auto old_position = particles.R[0];
      const auto new_position = old_position + displacement;
      const Complex expected_ratio =
          std::exp(-2.5 * (dot(new_position, new_position) - dot(old_position, old_position))) *
          (coefficients[0] * after[0] + coefficients[1] * after[1]) /
          (coefficients[0] * before[0] + coefficients[1] * before[1]);
      psi->prepareGroup(particles, 0);
      particles.makeMoveWithSpin(0, displacement, ds);
      const Complex ratio = psi->calcRatio(particles, 0);
      CHECK(ratio.real() == Approx(expected_ratio.real()).margin(tolerance));
      CHECK(ratio.imag() == Approx(expected_ratio.imag()).margin(tolerance));
      psi->acceptMove(particles, 0);
      particles.acceptMove(0);
      psi->completeUpdates();
      estimator.zero();
      estimator.accumulate({walker}, {particles}, {*psi}, {}, rng);
      const Complex phi = coefficients[0] * after[0] + coefficients[1] * after[1];
      for (int i = 0; i < 2; ++i)
      {
        const auto expected = std::conj(after[i] / phi);
        CHECK(estimator.get_data()[2 * i] == Approx(expected.real()).margin(tolerance));
        CHECK(estimator.get_data()[2 * i + 1] == Approx(expected.imag()).margin(tolerance));
      }
    }
  }
}
} // namespace qmcplusplus
#endif
