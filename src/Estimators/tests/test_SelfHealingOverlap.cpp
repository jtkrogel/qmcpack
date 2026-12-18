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
  for (const bool polarized : {false, true})
  for (const bool correlated : {false, true})
  {
    if (polarized && correlated)
      continue;
    ParticleSetPool pool(*OHMMS::Controller);
    auto ions = std::make_unique<ParticleSet>(pool.getSimulationCell());
    ions->setName("ion0");
    ions->create({1});
    ions->getSpeciesSet().addSpecies("Be");
    ions->getSpeciesSet()(ions->getSpeciesSet().addAttribute("charge"), 0) = 4;
    ions->R[0] = {0, 0, 0};
    ions->update();
    pool.addParticleSet(std::move(ions));
    auto electron_owner = std::make_unique<ParticleSet>(pool.getSimulationCell());
    auto& particles = *electron_owner;
    particles.setName("e");
    if (polarized)
      particles.create({2});
    else
      particles.create({2, 2});
    auto& species = particles.getSpeciesSet();
    species.addSpecies("u");
    if (!polarized)
      species.addSpecies("d");
    const int mass = species.addAttribute("mass");
    species(mass, 0) = 1;
    if (!polarized)
      species(mass, 1) = 1;
    particles.resetGroups();
    pool.addParticleSet(std::move(electron_owner));

    std::ifstream input_file("rot_multi_2det_Be_STO.wfnoj.xml");
    REQUIRE(input_file.good());
    std::ostringstream contents;
    contents << input_file.rdbuf();
    Libxml2Document doc;
    REQUIRE(doc.parseFromString(contents.str()));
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
      xmlAddChild(wavefunction_node, xmlDocCopyNode(jdoc.getRoot(), doc.getRoot()->doc, 1));
    }
    WaveFunctionFactory factory(particles, pool.getPool(), *OHMMS::Controller);
    RuntimeOptions runtime;
    auto psi = factory.buildTWF(wavefunction_node, runtime);
    auto& spo = const_cast<SPOSet&>(psi->getSPOSet("rot-spo-up"));
    const auto coefficients = psi->findMSD()[0].get().getLinearExpansionCoefs();
    REQUIRE(coefficients.size() == 2);
#ifdef QMC_COMPLEX
    REQUIRE(std::imag(coefficients[1]) == Approx(0.2));
#endif
    Libxml2Document estimator_doc;
    REQUIRE(estimator_doc.parseFromString("<estimator type='SelfHealingOverlap' name='overlap_first'/>"));
    SelfHealingOverlap first(SelfHealingOverlapInput(estimator_doc.getRoot()), *psi);
    REQUIRE(estimator_doc.parseFromString("<estimator type='SelfHealingOverlap' param_deriv='yes'/>"));
    CHECK_THROWS_AS(SelfHealingOverlap(SelfHealingOverlapInput(estimator_doc.getRoot()), *psi), UniformCommunicateError);
    REQUIRE(estimator_doc.parseFromString("<estimator type='SelfHealingOverlap' name='overlap_second'/>"));
    SelfHealingOverlap second(SelfHealingOverlapInput(estimator_doc.getRoot()), *psi);
    FakeRandom<OHMMS_PRECISION_FULL> rng;
    std::array<std::complex<double>, 2> expected{};
    const double tolerance = std::is_same_v<QMCTraits::RealType, float> ? 2e-4 : 1e-10;
    for (int block = 0; block < 3; ++block)
    {
      first.zero();
      second.zero();
      for (int sample = 0; sample < 2; ++sample)
      {
        if (polarized)
          particles.R = {{0.5, 0.1, 0.2}, {-0.7, 0.4, 0.6}};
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
          const auto up = orbitals(0, 0) * orbitals(1, orbital) - orbitals(0, orbital) * orbitals(1, 0);
          const QMCTraits::ValueType down = polarized ? QMCTraits::ValueType(1) :
              orbitals(2, 0) * orbitals(3, orbital) - orbitals(2, orbital) * orbitals(3, 0);
          determinants[determinant] = up * down;
        }
        const auto phi = std::complex<double>(coefficients[0]) * determinants[0] +
                         std::complex<double>(coefficients[1]) * determinants[1];
        REQUIRE(std::abs(phi) > 1e-12);
        double correlation_log = 0;
        for (const auto& component : psi->getOrbitals())
          if (!component->isFermionic())
            correlation_log += component->get_log_value().real();
        OperatorEstBase::MCPWalker walker(particles.getTotalNum());
        walker.Weight = sample ? 3.25 : 0.75;
        first.accumulate({walker}, {particles}, {*psi}, {}, rng);
        second.accumulate({walker}, {particles}, {*psi}, {}, rng);
        if (block == 0)
          for (int determinant = 0; determinant < 2; ++determinant)
            expected[determinant] += walker.Weight * std::exp(-2 * correlation_log) * std::conj(determinants[determinant] / phi);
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
TEST_CASE("SelfHealingOverlap rejects undefined coefficients before accumulating the sample", "[estimators][selfhealing][weight_contract]")
{
  RuntimeOptions runtime;
  TrialWaveFunction psi(runtime);
  auto ratios = std::make_unique<testing::PresetDeterminantRatios>();
  auto& values = ratios->values;
  psi.addComponent(std::move(ratios));
  Libxml2Document input;
  REQUIRE(input.parseFromString("<estimator type='SelfHealingOverlap' name='finite_overlap'/>"));
  SelfHealingOverlap estimator(SelfHealingOverlapInput(input.getRoot()), psi);
  OperatorEstBase::MCPWalker walker(1);
  walker.Weight = 0.5;
  FakeRandom<double> rng;
  for (const double bad : {qmcplusplus::numeric_limits<QMCTraits::RealType>::quiet_NaN(),
                           qmcplusplus::numeric_limits<QMCTraits::RealType>::infinity()})
  {
    values[0] = 2; values[1] = bad;
    CHECK_THROWS_AS(estimator.accumulate({walker}, {}, {psi}, {}, rng), std::runtime_error);
    CHECK(estimator.get_walkers_weight() == 0);
    for (const double value : estimator.get_data()) CHECK(value == 0);
  }
#ifdef QMC_COMPLEX
  values[1] = QMCTraits::ValueType(1, qmcplusplus::numeric_limits<QMCTraits::RealType>::quiet_NaN());
  CHECK_THROWS_AS(estimator.accumulate({walker}, {}, {psi}, {}, rng), std::runtime_error);
  CHECK(estimator.get_walkers_weight() == 0);
  for (const double value : estimator.get_data()) CHECK(value == 0);
#endif
  values[0] = values[1] = 2;
  walker.Weight = std::numeric_limits<double>::max();
  CHECK_THROWS_AS(estimator.accumulate({walker}, {}, {psi}, {}, rng), std::runtime_error);
  CHECK(estimator.get_walkers_weight() == 0);
  for (const double value : estimator.get_data()) CHECK(value == 0);
  walker.Weight = 0.5;
  values[0] = 2; values[1] = 3;
  CHECK_NOTHROW(estimator.accumulate({walker}, {}, {psi}, {}, rng));
  CHECK(estimator.get_walkers_weight() == 0.5);
  CHECK(estimator.get_data()[0] == 1);
#ifdef QMC_COMPLEX
  CHECK(estimator.get_data()[1] == 0);
  CHECK(estimator.get_data()[2] == 1.5);
  CHECK(estimator.get_data()[3] == 0);
#else
  CHECK(estimator.get_data()[1] == 1.5);
#endif
}
} // namespace qmcplusplus
