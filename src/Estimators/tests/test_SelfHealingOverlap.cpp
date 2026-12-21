//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
// Copyright (c) 2026 QMCPACK developers.
//////////////////////////////////////////////////////////////////////////////////////
#include <catch2/catch_test_macros.hpp>
#include "EstimatorBenchmark.h"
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
#include <iomanip>
#include <sstream>

namespace qmcplusplus
{
TEST_CASE("SelfHealingOverlap matches independent two-determinant contractions", "[estimators][selfhealing]")
{
  for (const int population_mode : {0, 1, 2})
  for (const bool correlated : {false, true})
  {
    const bool polarized = population_mode == 1, unequal = population_mode == 2;
    CAPTURE(population_mode, correlated);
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
    else if (unequal)
      particles.create({2, 1});
    else
      particles.create({2, 2});
    auto& species = particles.getSpeciesSet();
    species.addSpecies("u");
    if (!polarized)
      species.addSpecies("d");
    const int mass = species.addAttribute("mass"), charge = species.addAttribute("charge");
    species(mass, 0) = 1; species(charge, 0) = -1;
    if (!polarized)
    { species(mass, 1) = 1; species(charge, 1) = -1; }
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
                      xmlSetProp(ci, BAD_CAST "occ1", BAD_CAST (id && xmlStrEqual(id, BAD_CAST "CI0") ? "1000" : "0100"));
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
          if (a == "d" && b == "d") { xmlUnlinkNode(node); xmlFreeNode(node); }
          node = next;
        }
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
          const auto up = orbitals(0, 0) * orbitals(1, orbital) - orbitals(0, orbital) * orbitals(1, 0);
          const QMCTraits::ValueType down = polarized ? QMCTraits::ValueType(1) : unequal ? orbitals(2, determinant) :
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
        double independent_log_j = 0;
        if (correlated)
          for (int i = 0; i < particles.getTotalNum(); ++i)
            for (int j = 0; j < i; ++j)
            {
              const auto separation = particles.R[i] - particles.R[j];
              const double distance = std::sqrt(dot(separation, separation));
              const bool like = particles.GroupID[i] == particles.GroupID[j];
              const double cusp = like ? 0.25 : 0.5, range = like ? 0.8 : 0.9;
              // The Padé convention subtracts A/B so u(infinity)=0;
              // J=exp(-sum(u)) retains that physical wavefunction gauge.
              independent_log_j += cusp * (distance / (1 + range * distance) - 1 / range);
            }
        CHECK(correlation_log == Approx(independent_log_j).epsilon(tolerance));
        if (correlated) CHECK(std::abs(correlation_log) > 0.1);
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
    if (std::getenv("QMC_ESTIMATOR_BENCH_SH_ACTUAL"))
    {
      namespace bench = testing::benchmark;
      constexpr int calls = 256;
      Vector<QMCTraits::ValueType> ratios(coefficients.size());
      auto& msd = psi->findMSD()[0].get();
      const auto ratio_times = bench::measure([]() {}, [&]() { msd.calcIndividualDetRatios(ratios); }, calls);
      OperatorEstBase::MCPWalker measured(particles.getTotalNum()); measured.Weight = 1.25;
      const RefVector<OperatorEstBase::MCPWalker> measured_refs{measured};
      const RefVector<ParticleSet> particle_refs{particles};
      const RefVector<TrialWaveFunction> psi_refs{*psi};
      const auto total_times = bench::measure([&]() { first.zero(); },
          [&]() { first.accumulate(measured_refs, particle_refs, psi_refs, {}, rng); }, calls);
      double log_j = 0;
      for (const auto& component : psi->getOrbitals()) if (!component->isFermionic()) log_j += component->get_log_value().real();
      for (size_t coefficient = 0; coefficient < ratios.size(); ++coefficient)
      {
        const auto expected_value = calls * measured.Weight * std::exp(-2 * log_j) * std::conj(std::complex<double>(ratios[coefficient]));
#ifdef QMC_COMPLEX
        const std::complex<double> actual(first.get_data()[2 * coefficient], first.get_data()[2 * coefficient + 1]);
#else
        const std::complex<double> actual(first.get_data()[coefficient], 0);
#endif
        CHECK(actual == ComplexApprox(expected_value).epsilon(tolerance));
      }
      const int index = int(polarized) + 2 * int(correlated) + 3 * int(unequal);
      bench::print("SH_ACTUAL_BENCH", index, "unchanged_two_determinant_ratio_API", ratio_times);
      bench::print("SH_ACTUAL_BENCH", index, "complete_estimator", total_times);
    }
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

TEST_CASE("SelfHealingOverlap cached consumer versus corrected dynamic discovery", "[.][selfhealing_benchmark]")
{
  namespace bench = testing::benchmark;
  const std::array<int, 4> sizes{{2, 32, 256, 4096}};
  for (int shape = 0; shape < sizes.size(); ++shape)
  {
    if (bench::selectedCase() >= 0 && shape != bench::selectedCase()) continue;
    const int count = sizes[shape], calls = 256;
    RuntimeOptions runtime;
    TrialWaveFunction psi(runtime);
    auto component = std::make_unique<testing::PresetDeterminantRatios>(count);
    for (int c = 0; c < count; ++c)
    {
#ifdef QMC_COMPLEX
      component->values[c] = QMCTraits::ValueType(0.125 * (c % 11 - 5), 0.0625 * (c % 7 - 3));
#else
      component->values[c] = 0.125 * (c % 11 - 5);
#endif
    }
    auto& msd = *component;
    psi.addComponent(std::move(component));
    Libxml2Document doc;
    REQUIRE(doc.parseFromString("<estimator type='SelfHealingOverlap' name='consumer'/>"));
    SelfHealingOverlap estimator(SelfHealingOverlapInput(doc.getRoot()), psi);
    Vector<QMCTraits::ValueType> ratios(count);
    std::vector<double> reference(estimator.get_data().size()), contribution(reference.size());
    OperatorEstBase::MCPWalker walker(1);
    walker.Weight = 1.25;
    FakeRandom<double> rng;
    auto uncached = [&]() {
      if (!qmcplusplus::isfinite(walker.Weight) || walker.Weight < 0) throw std::runtime_error("bad weight");
      const auto determinants = psi.findMSD(); // Original dynamic classification/allocation.
      if (determinants.size() != 1 || determinants[0].get().hasCSF() ||
          determinants[0].get().getLinearExpansionCoefs().size() != count)
        throw std::runtime_error("bad expansion");
      WaveFunctionComponent::LogValue log_j = 0;
      std::vector<WaveFunctionComponent*> correlations;
      for (const auto& component : psi.getOrbitals())
        if (!component->isFermionic()) correlations.push_back(component.get());
      for (const auto* correlation : correlations) log_j += correlation->get_log_value();
      const double scale = walker.Weight * std::exp(-2 * log_j.real());
      if (!qmcplusplus::isfinite(scale)) throw std::runtime_error("bad prefactor");
      determinants[0].get().calcIndividualDetRatios(ratios);
      for (int c = 0; c < count; ++c)
      {
#ifdef QMC_COMPLEX
        const auto value = scale * std::conj(std::complex<double>(ratios[c]));
        if (!qmcplusplus::isfinite(std::real(ratios[c])) || !qmcplusplus::isfinite(std::imag(ratios[c])) ||
            !qmcplusplus::isfinite(value.real()) || !qmcplusplus::isfinite(value.imag()))
          throw std::runtime_error("bad ratio");
        contribution[2 * c] = value.real(); contribution[2 * c + 1] = value.imag();
#else
        contribution[c] = scale * ratios[c];
        if (!qmcplusplus::isfinite(ratios[c]) || !qmcplusplus::isfinite(contribution[c])) throw std::runtime_error("bad ratio");
#endif
      }
      for (size_t c = 0; c < reference.size(); ++c) reference[c] += contribution[c];
    };
    const RefVector<OperatorEstBase::MCPWalker> walker_refs{walker};
    const RefVector<TrialWaveFunction> wavefunction_refs{psi};
    auto cached = [&]() { estimator.accumulate(walker_refs, {}, wavefunction_refs, {}, rng); };
    for (const bool first : {true, false})
    {
      const bool control = first != bench::reverse();
      const auto times = control ? bench::measure([&]() { std::fill(reference.begin(), reference.end(), 0); }, uncached, calls) :
                                   bench::measure([&]() { estimator.zero(); }, cached, calls);
      bench::print("SH_BENCH", shape, control ? "corrected_dynamic_discovery" : "cached_validated_consumer", times,
                   count * sizeof(QMCTraits::ValueType) + 2 * reference.size() * sizeof(double));
    }
    for (size_t element = 0; element < reference.size(); ++element)
      CHECK(estimator.get_data()[element] == reference[element]);
    CHECK(estimator.get_walkers_weight() == calls * walker.Weight);
    const auto api_times = bench::measure([]() {}, [&]() { msd.calcIndividualDetRatios(ratios); }, calls);
    for (int c = 0; c < count; ++c) CHECK(ratios[c] == msd.values[c]);
    bench::print("SH_BENCH", shape, "preset_ratio_copy_only", api_times, count * sizeof(QMCTraits::ValueType));
    if (!bench::verifyOnly()) std::cout << "SH_SHAPE," << shape << ',' << count << ',' << calls << ",synthetic_ratios\n";
  }
}

TEST_CASE("SelfHealingOverlap finite guards cover SIMD blocks and tails", "[estimators][selfhealing][weight_contract]")
{
  RuntimeOptions options;
  TrialWaveFunction psi(options);
  auto component = std::make_unique<testing::PresetDeterminantRatios>(65);
  auto& values = component->values;
  psi.addComponent(std::move(component));
  Libxml2Document doc;
  REQUIRE(doc.parseFromString("<estimator type='SelfHealingOverlap' name='vector_finite'/>"));
  SelfHealingOverlap estimator(SelfHealingOverlapInput(doc.getRoot()), psi);
  OperatorEstBase::MCPWalker walker(1); walker.Weight = 0.5;
  FakeRandom<double> rng;
  for (const int coefficient : {0, 17, 64})
  {
    values = 1;
    values[coefficient] = qmcplusplus::numeric_limits<QMCTraits::RealType>::quiet_NaN();
    CHECK_THROWS_AS(estimator.accumulate({walker}, {}, {psi}, {}, rng), std::runtime_error);
    CHECK(estimator.get_walkers_weight() == 0);
    for (const double value : estimator.get_data()) CHECK(value == 0);
#ifdef QMC_COMPLEX
    values[coefficient] = QMCTraits::ValueType(1, qmcplusplus::numeric_limits<QMCTraits::RealType>::infinity());
    CHECK_THROWS_AS(estimator.accumulate({walker}, {}, {psi}, {}, rng), std::runtime_error);
    CHECK(estimator.get_walkers_weight() == 0);
    for (const double value : estimator.get_data()) CHECK(value == 0);
#endif
  }
  values = 1; values[32] = 8;
  walker.Weight = std::numeric_limits<double>::max() / 4;
  CHECK_THROWS_AS(estimator.accumulate({walker}, {}, {psi}, {}, rng), std::runtime_error);
  CHECK(estimator.get_walkers_weight() == 0);
  for (const double value : estimator.get_data()) CHECK(value == 0);
}
} // namespace qmcplusplus

#ifdef QMC_COMPLEX
namespace qmcplusplus
{
TEST_CASE("SelfHealingOverlap actual spinor CI survives accepted spatial and spin moves", "[estimators][selfhealing][spin_contract]")
{
  using Complex = std::complex<double>;
  const std::array<Complex,2> up{{{.25,.75},{.75,.25}}}, down{{{-.2,.8},{.8,-.2}}}, coefficients{{{.8,.1},{-.25,.35}}};
  for (const std::string algorithm : {"table_method", "precomputed_table_method", "adjoint"})
  {
    CAPTURE(algorithm);
    std::ofstream trace("selfhealing_spinor_" + algorithm + "_rank" + std::to_string(OHMMS::Controller->rank()) + "_trace.dat");
    trace << std::setprecision(17) << "# move spin expected_ratio_real expected_ratio_imag measured_ratio_real measured_ratio_imag overlap0_real overlap0_imag overlap1_real overlap1_imag\n";
    ParticleSetPool pool(*OHMMS::Controller);
    auto ions = std::make_unique<ParticleSet>(pool.getSimulationCell());
    ions->setName("ion"); ions->create({1}); ions->getSpeciesSet().addSpecies("H"); ions->R[0]={0,0,0};
    ions->update(); pool.addParticleSet(std::move(ions));
    auto owner = std::make_unique<ParticleSet>(pool.getSimulationCell());
    auto& particles = *owner;
    particles.setName("e"); particles.create({1}); particles.setSpinor(true);
    auto& species = particles.getSpeciesSet(); species.addSpecies("u");
    species(species.addAttribute("mass"),0)=1; species(species.addAttribute("charge"),0)=-1;
    particles.resetGroups(); particles.R[0]={.2,.1,-.1}; particles.spins[0]=.37;
    pool.addParticleSet(std::move(owner));
    Libxml2Document doc;
    REQUIRE(doc.parseFromString("<wavefunction name='psi0' target='e'>"
      "<sposet_builder name='spinorb' type='molecularorbital' source='ion' href='lcao_spinor.h5' precision='double'>"
      "<basisset transform='yes'/><sposet name='spinors' size='2'/></sposet_builder><determinantset>"
      "<multideterminant optimize='no' spo_0='spinors' algorithm='"+algorithm+"'>"
      "<detlist size='2' type='DETS' nc0='0' ne0='1' nstates='2' cutoff='1e-20'>"
      "<ci coeff_real='.8' coeff_imag='.1' occ0='10'/><ci coeff_real='-.25' coeff_imag='.35' occ0='01'/>"
      "</detlist></multideterminant></determinantset></wavefunction>"));
    WaveFunctionFactory factory(particles,pool.getPool(),*OHMMS::Controller);
    RuntimeOptions runtime; auto psi=factory.buildTWF(doc.getRoot(),runtime);
    particles.update(); psi->evaluateLog(particles);
    REQUIRE(doc.parseFromString("<estimator type='SelfHealingOverlap' name='actual_spinor'/>"));
    SelfHealingOverlap estimator(SelfHealingOverlapInput(doc.getRoot()),*psi);
    OperatorEstBase::MCPWalker walker(1); FakeRandom<QMCTraits::FullPrecRealType> rng;
    auto orbitals = [&](double spin) {
      return std::array<Complex,2>{{up[0]*std::polar(1.0,spin)+down[0]*std::polar(1.0,-spin),
                                   up[1]*std::polar(1.0,spin)+down[1]*std::polar(1.0,-spin)}};
    };
    const double tolerance = std::is_same_v<QMCTraits::RealType,float> ? 2e-4 : 2e-10;
    for (int move=0;move<6;++move)
    {
      const double ds=move%2 ? -.43 : .61;
      const ParticleSet::PosType displacement(.04,-.03,.02);
      const auto before=orbitals(particles.spins[0]),after=orbitals(particles.spins[0]+ds);
      const auto old_position=particles.R[0]; const auto new_position=old_position+displacement;
      const Complex expected_ratio=std::exp(-2.5*(dot(new_position,new_position)-dot(old_position,old_position)))*
          (coefficients[0]*after[0]+coefficients[1]*after[1])/(coefficients[0]*before[0]+coefficients[1]*before[1]);
      psi->prepareGroup(particles,0); particles.makeMoveWithSpin(0,displacement,ds);
      const Complex ratio=psi->calcRatio(particles,0);
      CHECK(ratio.real()==Approx(expected_ratio.real()).margin(tolerance));
      CHECK(ratio.imag()==Approx(expected_ratio.imag()).margin(tolerance));
      psi->acceptMove(particles,0); particles.acceptMove(0); psi->completeUpdates();
      estimator.zero(); estimator.accumulate({walker},{particles},{*psi},{},rng);
      trace << move << ' ' << particles.spins[0] << ' ' << expected_ratio.real() << ' ' << expected_ratio.imag()
            << ' ' << ratio.real() << ' ' << ratio.imag();
      for (const auto value : estimator.get_data()) trace << ' ' << value;
      trace << '\n';
      const Complex phi=coefficients[0]*after[0]+coefficients[1]*after[1];
      for (int i=0;i<2;++i)
      {
        const auto expected=std::conj(after[i]/phi);
        CHECK(estimator.get_data()[2*i]==Approx(expected.real()).margin(tolerance));
        CHECK(estimator.get_data()[2*i+1]==Approx(expected.imag()).margin(tolerance));
      }
    }
  }
}
}
#endif

#ifdef QMC_COMPLEX
namespace qmcplusplus
{
TEST_CASE("Spinor CI derivatives remain finite at a zero reference-gradient pivot", "[estimators][selfhealing][spin_contract]")
{
  using Complex = std::complex<double>;
  const double inv_sqrt_two = 1 / std::sqrt(2.0);
  const std::array<Complex,4> up{{inv_sqrt_two, inv_sqrt_two, inv_sqrt_two, inv_sqrt_two}};
  const std::array<Complex,4> down{{Complex(0,inv_sqrt_two), Complex(0,-inv_sqrt_two),
                                   inv_sqrt_two, Complex(0,-inv_sqrt_two)}};
  const std::array<int,4> axis{{0,1,2,0}};
  const std::array<Complex,2> coefficients{{Complex(.8,.1),Complex(-.25,.35)}};
  const std::array<ParticleSet::PosType,2> positions{{{.5,.25,.25},{-.25,.5,.375}}};
  const std::array<double,2> spins{{.37,1.8}};
  auto orbital = [&](int j, const ParticleSet::PosType& position, double spin) {
    return double(position[axis[j]]) * (up[j]*std::polar(1.0,spin) + down[j]*std::polar(1.0,-spin));
  };
  auto determinants = [&](const ParticleSet::PosType& position, double spin) {
    std::array<Complex,2> values;
    for (int det=0;det<2;++det)
      values[det]=orbital(2*det,position,spin)*orbital(2*det+1,positions[1],spins[1])-
                  orbital(2*det+1,position,spin)*orbital(2*det,positions[1],spins[1]);
    return values;
  };
  auto polynomial = [&](const std::array<Complex,2>& dets) {
    return coefficients[0]*dets[0]+coefficients[1]*dets[1];
  };
  for (const auto proposed : {ParticleSet::PosType(.5,.25,0), ParticleSet::PosType(1,0,0)})
  {
  CAPTURE(proposed);
  const double proposed_spin=spins[0]+.13;
  const auto dets=determinants(proposed,proposed_spin);
  const auto phi=polynomial(dets);
  std::array<Complex,3> expected_gradient{};
  Complex expected_spin_gradient=0;
  for (int det=0;det<2;++det)
    for (int term=0;term<2;++term)
    {
      const int j=2*det+term, other=2*det+1-term;
      const auto partner=orbital(other,positions[1],spins[1]);
      const auto sign=term==0 ? 1.0 : -1.0;
      expected_gradient[axis[j]]+=coefficients[det]*sign*partner*
          (up[j]*std::polar(1.0,proposed_spin)+down[j]*std::polar(1.0,-proposed_spin));
      expected_spin_gradient+=coefficients[det]*sign*partner*double(proposed[axis[j]])*Complex(0,1)*
          (up[j]*std::polar(1.0,proposed_spin)-down[j]*std::polar(1.0,-proposed_spin));
    }
  for (int d=0;d<3;++d) expected_gradient[d]=expected_gradient[d]/phi-5.0*proposed[d];
  expected_spin_gradient/=phi;
  REQUIRE(std::abs(expected_gradient[2])>1e-3);
  const auto expected_ratio=std::exp(-2.5*(dot(proposed,proposed)-dot(positions[0],positions[0])))*
      phi/polynomial(determinants(positions[0],spins[0]));
  const double tolerance=std::is_same_v<QMCTraits::RealType,float> ? 5e-4 : 2e-9;
  for (const std::string algorithm : {"table_method","precomputed_table_method","adjoint"})
  {
    CAPTURE(algorithm);
    ParticleSetPool pool(*OHMMS::Controller);
    auto ions=std::make_unique<ParticleSet>(pool.getSimulationCell());
    ions->setName("ion");ions->create({1});ions->getSpeciesSet().addSpecies("H");ions->R[0]={0,0,0};ions->update();pool.addParticleSet(std::move(ions));
    auto owner=std::make_unique<ParticleSet>(pool.getSimulationCell());auto& particles=*owner;
    particles.setName("e");particles.create({2});particles.setSpinor(true);
    auto& species=particles.getSpeciesSet();species.addSpecies("u");species(species.addAttribute("mass"),0)=1;species(species.addAttribute("charge"),0)=-1;
    particles.resetGroups();
    for (int i=0;i<2;++i){particles.R[i]=positions[i];particles.spins[i]=spins[i];}
    pool.addParticleSet(std::move(owner));
    Libxml2Document doc;
    REQUIRE(doc.parseFromString("<wavefunction name='psi0' target='e'><sposet_builder name='spinorb' type='molecularorbital' source='ion' href='lcao_spinor_p_shell.h5' precision='double'><basisset transform='yes'/><sposet name='spinors' size='4'/></sposet_builder><determinantset><multideterminant optimize='no' spo_0='spinors' algorithm='"+algorithm+"'><detlist size='2' type='DETS' nc0='0' ne0='2' nstates='4' cutoff='1e-20'><ci coeff_real='.8' coeff_imag='.1' occ0='1100'/><ci coeff_real='-.25' coeff_imag='.35' occ0='0011'/></detlist></multideterminant></determinantset></wavefunction>"));
    WaveFunctionFactory factory(particles,pool.getPool(),*OHMMS::Controller);RuntimeOptions runtime;auto psi=factory.buildTWF(doc.getRoot(),runtime);
    particles.update();psi->evaluateLog(particles);psi->prepareGroup(particles,0);
    particles.makeMoveWithSpin(0,proposed-positions[0],.13);
    TrialWaveFunction::GradType gradient;TrialWaveFunction::ComplexType spin_gradient;
    const Complex ratio=psi->calcRatioGradWithSpin(particles,0,gradient,spin_gradient);
    CHECK(ratio.real()==Approx(expected_ratio.real()).margin(tolerance));
    CHECK(ratio.imag()==Approx(expected_ratio.imag()).margin(tolerance));
    auto check_gradient=[&](const auto& grad, const auto& sg) {
      for (int d=0;d<3;++d)
      {
        CHECK(grad[d].real()==Approx(expected_gradient[d].real()).margin(tolerance));
        CHECK(grad[d].imag()==Approx(expected_gradient[d].imag()).margin(tolerance));
      }
      CHECK(sg.real()==Approx(expected_spin_gradient.real()).margin(tolerance));
      CHECK(sg.imag()==Approx(expected_spin_gradient.imag()).margin(tolerance));
    };
    check_gradient(gradient,spin_gradient);
    psi->acceptMove(particles,0);particles.acceptMove(0);psi->completeUpdates();
    gradient=psi->evalGradWithSpin(particles,0,spin_gradient);check_gradient(gradient,spin_gradient);
    psi->evaluateLog(particles);
    Complex expected_laplacian=-25.0+25.0*double(dot(proposed,proposed));
    for (const auto value : expected_gradient) expected_laplacian-=value*value;
    CHECK(particles.L[0].real()==Approx(expected_laplacian.real()).margin(tolerance));
    CHECK(particles.L[0].imag()==Approx(expected_laplacian.imag()).margin(tolerance));
    gradient=psi->evalGradWithSpin(particles,0,spin_gradient);check_gradient(gradient,spin_gradient);
    REQUIRE(doc.parseFromString("<estimator type='SelfHealingOverlap' name='zero_pivot'/>"));
    SelfHealingOverlap estimator(SelfHealingOverlapInput(doc.getRoot()),*psi);OperatorEstBase::MCPWalker walker(2);FakeRandom<QMCTraits::FullPrecRealType> rng;
    estimator.accumulate({walker},{particles},{*psi},{},rng);
    for (int det=0;det<2;++det)
    {
      const auto expected=std::conj(dets[det]/phi);
      CHECK(estimator.get_data()[2*det]==Approx(expected.real()).margin(tolerance));
      CHECK(estimator.get_data()[2*det+1]==Approx(expected.imag()).margin(tolerance));
    }
  }
  }
}
}
#endif

#ifdef QMC_COMPLEX
namespace qmcplusplus
{
TEST_CASE("Spinor CI preserves finite spin derivatives at s zero", "[estimators][selfhealing][spin_contract]")
{
  using Complex=std::complex<double>;
  const std::array<Complex,2> coefficients{{Complex(.8,.1),Complex(-.25,.35)}};
  const auto initial=ParticleSet::PosType(.5,.25,.25), proposed=ParticleSet::PosType(.5,.375,.25);
  const Complex chi_x=std::sqrt(2.0), chi_minus=Complex(1,-1)/std::sqrt(2.0);
  const std::array<Complex,2> orbitals{{double(initial[2])*chi_x,double(initial[0])*chi_minus}};
  const Complex phi=coefficients[0]*orbitals[0]+coefficients[1]*orbitals[1];
  const Complex expected_spin_gradient=-coefficients[1]*orbitals[1]/phi;
  REQUIRE(std::abs(expected_spin_gradient)>1e-3);
  const double tolerance=std::is_same_v<QMCTraits::RealType,float> ? 5e-4 : 2e-9;
  for (const std::string algorithm : {"table_method","precomputed_table_method","adjoint"})
  {
    CAPTURE(algorithm);
    ParticleSetPool pool(*OHMMS::Controller);
    auto ions=std::make_unique<ParticleSet>(pool.getSimulationCell());
    ions->setName("ion");ions->create({1});ions->getSpeciesSet().addSpecies("H");ions->R[0]={0,0,0};ions->update();pool.addParticleSet(std::move(ions));
    auto owner=std::make_unique<ParticleSet>(pool.getSimulationCell());auto& particles=*owner;
    particles.setName("e");particles.create({1});particles.setSpinor(true);
    auto& species=particles.getSpeciesSet();species.addSpecies("u");species(species.addAttribute("mass"),0)=1;species(species.addAttribute("charge"),0)=-1;
    particles.resetGroups();particles.R[0]=initial;particles.spins[0]=0;pool.addParticleSet(std::move(owner));
    Libxml2Document doc;
    REQUIRE(doc.parseFromString("<wavefunction name='psi0' target='e'><sposet_builder name='spinorb' type='molecularorbital' source='ion' href='lcao_spinor_p_shell.h5' precision='double'><basisset transform='yes'/><sposet name='spinors' size='4'/></sposet_builder><determinantset><multideterminant optimize='no' spo_0='spinors' algorithm='"+algorithm+"'><detlist size='2' type='DETS' nc0='0' ne0='1' nstates='4' cutoff='1e-20'><ci coeff_real='.8' coeff_imag='.1' occ0='0010'/><ci coeff_real='-.25' coeff_imag='.35' occ0='0001'/></detlist></multideterminant></determinantset></wavefunction>"));
    WaveFunctionFactory factory(particles,pool.getPool(),*OHMMS::Controller);RuntimeOptions runtime;auto psi=factory.buildTWF(doc.getRoot(),runtime);
    auto check_state=[&](const ParticleSet::PosType& position, const auto& gradient, const auto& spin_gradient) {
      std::array<Complex,3> expected{{coefficients[1]*chi_minus/phi,Complex(0),coefficients[0]*chi_x/phi}};
      for (int d=0;d<3;++d)
      {
        expected[d]-=5.0*double(position[d]);
        CHECK(gradient[d].real()==Approx(expected[d].real()).margin(tolerance));
        CHECK(gradient[d].imag()==Approx(expected[d].imag()).margin(tolerance));
      }
      CHECK(spin_gradient.real()==Approx(expected_spin_gradient.real()).margin(tolerance));
      CHECK(spin_gradient.imag()==Approx(expected_spin_gradient.imag()).margin(tolerance));
    };
    particles.update();psi->evaluateLog(particles);
    TrialWaveFunction::ComplexType spin_gradient;
    auto gradient=psi->evalGradWithSpin(particles,0,spin_gradient);check_state(initial,gradient,spin_gradient);
    psi->prepareGroup(particles,0);particles.makeMoveWithSpin(0,proposed-initial,0.0);
    const Complex ratio=psi->calcRatioGradWithSpin(particles,0,gradient,spin_gradient);
    const auto expected_ratio=std::exp(-2.5*double(dot(proposed,proposed)-dot(initial,initial)));
    CHECK(ratio.real()==Approx(expected_ratio).margin(tolerance));CHECK(ratio.imag()==Approx(0).margin(tolerance));
    check_state(proposed,gradient,spin_gradient);
    psi->acceptMove(particles,0);particles.acceptMove(0);psi->completeUpdates();
    gradient=psi->evalGradWithSpin(particles,0,spin_gradient);check_state(proposed,gradient,spin_gradient);
    psi->evaluateLog(particles);gradient=psi->evalGradWithSpin(particles,0,spin_gradient);check_state(proposed,gradient,spin_gradient);
    REQUIRE(doc.parseFromString("<estimator type='SelfHealingOverlap' name='zero_spin_pivot'/>"));
    SelfHealingOverlap estimator(SelfHealingOverlapInput(doc.getRoot()),*psi);OperatorEstBase::MCPWalker walker(1);FakeRandom<QMCTraits::FullPrecRealType> rng;
    estimator.accumulate({walker},{particles},{*psi},{},rng);
    for (int det=0;det<2;++det)
    {
      const auto expected=std::conj(orbitals[det]/phi);
      CHECK(estimator.get_data()[2*det]==Approx(expected.real()).margin(tolerance));CHECK(estimator.get_data()[2*det+1]==Approx(expected.imag()).margin(tolerance));
    }
  }
}
}
#endif
