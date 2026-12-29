//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
//
// Copyright (c) 2022 QMCPACK developers.
//
// File developed by: Peter Doak, doakpw@ornl.gov, Oak Ridge National Laboratory
//
// File created by: Peter Doak, doakpw@ornl.gov, Oak Ridge National Laboratory
//////////////////////////////////////////////////////////////////////////////////////
#include <catch2/catch_test_macros.hpp>
#include "Utilities/for_testing/Catch2Approx.h"

#include <iostream>
#include <stdio.h>
#include <string>
#include <sstream>
#include "Utilities/RandomGenerator.h"
#include "Message/Communicate.h"
#include "Message/UniformCommunicateError.h"
#include "OhmmsData/Libxml2Doc.h"
#include "QMCDrivers/QMCDriverFactory.h"
#include "QMCDrivers/QMCDriverInterface.h"
#include "QMCDrivers/tests/ValidQMCInputSections.h"
#include <MinimalParticlePool.h>
#include <MinimalWaveFunctionPool.h>
#include <MinimalHamiltonianPool.h>
#include "ProjectData.h"
#include "Message/Communicate.h"
#include "QMCDrivers/VMC/VMC.h"
#include "QMCDrivers/DMC/DMC.h"
#include "QMCDrivers/VMC/VMCBatched.h"
#include "QMCDrivers/DMC/DMCBatched.h"
#include "EstimatorInputDelegates.h"
#include "Estimators/EstimatorManagerNew.h"
#include "Estimators/EstimatorManagerInput.h"
#include "QMCDrivers/WFOpt/WFOptDriver.h"
#include "QMCDrivers/tests/QMCDriverNewTestWrapper.h"
#include "QMCWaveFunctions/Jastrow/RadialJastrowBuilder.h"
#include "QMCWaveFunctions/TrialWaveFunction.h"
#include "Utilities/RandomNumberControl.h"
#include "hdf/hdf_archive.h"


namespace qmcplusplus
{
namespace testing
{
class QMCDriverPools
{
public:
  QMCDriverPools(const RuntimeOptions& runtime_options, Communicate& comm)
      : particle(MinimalParticlePool::make_diamondC_1x1x1(comm)),
        wavefunction(MinimalWaveFunctionPool::make_diamondC_1x1x1(runtime_options, comm, particle)),
        hamiltonian(MinimalHamiltonianPool::make_hamWithEE(comm, particle, wavefunction))
  {}
  ParticleSetPool particle;
  WaveFunctionPool wavefunction;
  HamiltonianPool hamiltonian;
};

class WFOptDriverInputTest
{
public:
  static VMCBatched* sampler(WFOptDriver& driver) { return driver.vmcEngine.get(); }
};

auto createDriver(const RuntimeOptions& runtime_options,
                  Communicate& comm,
                  QMCDriverFactory& driver_factory,
                  xmlNodePtr node,
                  QMCDriverFactory::DriverAssemblyState& das)
{
  QMCDriverPools dr_pools(runtime_options, comm);
  std::string target("e");
  MCWalkerConfiguration* qmc_system = dr_pools.particle.getWalkerSet(target);
  return driver_factory.createQMCDriver(node, das, std::nullopt, *qmc_system, dr_pools.particle, dr_pools.wavefunction,
                                        dr_pools.hamiltonian, comm);
}

} // namespace testing

TEST_CASE("QMCDriverFactory create VMC Driver", "[qmcapp]")
{
  using namespace testing;
  Communicate& comm(*OHMMS::Controller);

  using DV = ProjectData::DriverVersion;
  ProjectData test_project(DV::LEGACY);
  QMCDriverFactory driver_factory(test_project);

  Libxml2Document doc;
  REQUIRE(doc.parseFromString(valid_vmc_input_sections[valid_vmc_input_vmc_index]));
  xmlNodePtr node                           = doc.getRoot();
  QMCDriverFactory::DriverAssemblyState das = driver_factory.readSection(node);
  REQUIRE(das.new_run_type == QMCRunType::VMC);

  auto qmc_driver = testing::createDriver(test_project.getRuntimeOptions(), comm, driver_factory, node, das);

  REQUIRE(qmc_driver != nullptr);
  REQUIRE_THROWS(dynamic_cast<VMCBatched&>(*qmc_driver));
  REQUIRE_NOTHROW(dynamic_cast<VMC&>(*qmc_driver));
  CHECK(qmc_driver->getEngineName() == "VMC");
}

TEST_CASE("QMCDriverFactory create VMCBatched driver", "[qmcapp]")
{
  Communicate& comm(*OHMMS::Controller);
  using namespace testing;

  SECTION("driver version behavior")
  {
    ProjectData test_project;
    QMCDriverFactory driver_factory(test_project);

    Libxml2Document doc;
    REQUIRE(doc.parseFromString(valid_vmc_input_sections[valid_vmc_input_vmc_batch_index]));
    xmlNodePtr node                           = doc.getRoot();
    QMCDriverFactory::DriverAssemblyState das = driver_factory.readSection(node);
    REQUIRE(das.new_run_type == QMCRunType::VMC_BATCH);

    auto qmc_driver = testing::createDriver(test_project.getRuntimeOptions(), comm, driver_factory, node, das);
    REQUIRE(qmc_driver != nullptr);
    REQUIRE_NOTHROW(dynamic_cast<VMCBatched&>(*qmc_driver));
    REQUIRE_THROWS(dynamic_cast<VMC&>(*qmc_driver));
    CHECK(qmc_driver->getEngineName() == "VMCBatched");
  }
  SECTION("Deprecated _batch behavior")
  {
    using namespace testing;
    ProjectData test_project;
    QMCDriverFactory driver_factory(test_project);

    Libxml2Document doc;
    REQUIRE(doc.parseFromString(valid_vmc_input_sections[valid_vmc_batch_input_vmc_batch_index]));
    xmlNodePtr node                           = doc.getRoot();
    QMCDriverFactory::DriverAssemblyState das = driver_factory.readSection(node);
    REQUIRE(das.new_run_type == QMCRunType::VMC_BATCH);

    auto qmc_driver = testing::createDriver(test_project.getRuntimeOptions(), comm, driver_factory, node, das);

    REQUIRE(qmc_driver != nullptr);
    REQUIRE_NOTHROW(dynamic_cast<VMCBatched&>(*qmc_driver));
    REQUIRE_THROWS(dynamic_cast<VMC&>(*qmc_driver));
    CHECK(qmc_driver->getEngineName() == "VMCBatched");
  }
}

TEST_CASE("QMCDriverFactory all-particle method support", "[qmcapp]")
{
  ProjectData project;
  QMCDriverFactory factory(project);
  Libxml2Document doc;

  SECTION("batched DMC rejects all-particle moves")
  {
    REQUIRE(doc.parseFromString("<qmc method=\"dmc\" move=\"allp\"/>"));
    REQUIRE_THROWS(factory.readSection(doc.getRoot()));
  }
  SECTION("batched optimization rejects all-particle moves")
  {
    REQUIRE(doc.parseFromString("<qmc method=\"linear\" move=\"allp\"/>"));
    REQUIRE_THROWS(factory.readSection(doc.getRoot()));
  }
  SECTION("legacy DMC retains all-particle support")
  {
    ProjectData legacy_project(ProjectData::DriverVersion::LEGACY);
    QMCDriverFactory legacy_factory(legacy_project);
    REQUIRE(doc.parseFromString("<qmc method=\"dmc\" move=\"allp\"/>"));
    REQUIRE_NOTHROW(legacy_factory.readSection(doc.getRoot()));
  }
  SECTION("legacy optimization is rejected")
  {
    ProjectData legacy_project(ProjectData::DriverVersion::LEGACY);
    QMCDriverFactory legacy_factory(legacy_project);
    REQUIRE(doc.parseFromString("<qmc method=\"linear\" move=\"pbyp\"/>"));
    REQUIRE_THROWS_AS(legacy_factory.readSection(doc.getRoot()), UniformCommunicateError);
  }
}

TEST_CASE("QMCDriverFactory validates batched VMC all-particle options before construction", "[qmcapp]")
{
  using namespace testing;
  Communicate& comm(*OHMMS::Controller);
  ProjectData project;
  QMCDriverFactory factory(project);

  QMCDriverPools pools(project.getRuntimeOptions(), comm);
  MCWalkerConfiguration* qmc_system = pools.particle.getWalkerSet("e");
  const auto create_from_xml = [&](const char* xml, bool spinor = false) {
    qmc_system->setSpinor(spinor);
    Libxml2Document doc;
    REQUIRE(doc.parseFromString(xml));
    xmlNodePtr node = doc.getRoot();
    auto das        = factory.readSection(node);
    return factory.createQMCDriver(node, das, std::nullopt, *qmc_system, pools.particle, pools.wavefunction,
                                   pools.hamiltonian, comm);
  };
  const auto require_error = [&](const char* xml, const char* expected_message, bool spinor = false) {
    try
    {
      create_from_xml(xml, spinor);
      FAIL("Expected factory validation to throw");
    }
    catch (const UniformCommunicateError& error)
    {
      CHECK(std::string(error.what()) == expected_message);
    }
  };

  SECTION("supported all-particle mode constructs batched VMC")
  {
    auto driver = create_from_xml("<qmc method=\"vmc_batch\" move=\"allp\"><parameter name=\"usedrift\">no</parameter></qmc>");
    REQUIRE(driver != nullptr);
    CHECK(driver->getEngineName() == "VMCBatched");
  }
  SECTION("drift is rejected")
  {
    require_error("<qmc method=\"vmc_batch\" move=\"allp\"><parameter name=\"usedrift\">yes</parameter></qmc>",
                  "VMCBatched all-particle moves do not support drift.");
  }
  SECTION("serialized walkers are rejected through the parsed public input")
  {
    require_error("<qmc method=\"vmc_batch\" move=\"allp\"><parameter name=\"usedrift\">no</parameter><parameter "
                  "name=\"crowd_serialize_walkers\">yes</parameter></qmc>",
                  "VMCBatched all-particle moves do not support serialized crowd walkers.");
  }
  SECTION("spinor particle systems are rejected")
  {
    require_error("<qmc method=\"vmc_batch\" move=\"allp\"><parameter name=\"usedrift\">no</parameter></qmc>",
                  "VMCBatched all-particle moves support position coordinates only.", true);
  }
}

TEST_CASE("QMCDriverFactory create DMC driver", "[qmcapp]")
{
  using namespace testing;
  Communicate& comm(*OHMMS::Controller);

  using DV = ProjectData::DriverVersion;
  ProjectData test_project(DV::LEGACY);
  QMCDriverFactory driver_factory(test_project);

  Libxml2Document doc;
  REQUIRE(doc.parseFromString(valid_dmc_input_sections[valid_dmc_input_dmc_index]));
  xmlNodePtr node                           = doc.getRoot();
  QMCDriverFactory::DriverAssemblyState das = driver_factory.readSection(node);
  REQUIRE(das.new_run_type == QMCRunType::DMC);

  auto qmc_driver = testing::createDriver(test_project.getRuntimeOptions(), comm, driver_factory, node, das);

  REQUIRE(qmc_driver != nullptr);
  REQUIRE_THROWS(dynamic_cast<DMCBatched&>(*qmc_driver));
  REQUIRE_NOTHROW(dynamic_cast<DMC&>(*qmc_driver));
  CHECK(qmc_driver->getEngineName() == "DMC");
}

TEST_CASE("QMCDriverFactory create DMCBatched driver", "[qmcapp]")
{
  using namespace testing;
  Communicate& comm(*OHMMS::Controller);

  SECTION("driver version behavior")
  {
    ProjectData test_project;
    QMCDriverFactory driver_factory(test_project);

    Libxml2Document doc;
    REQUIRE(doc.parseFromString(valid_dmc_input_sections[valid_dmc_input_dmc_batch_index]));
    xmlNodePtr node                           = doc.getRoot();
    QMCDriverFactory::DriverAssemblyState das = driver_factory.readSection(node);
    REQUIRE(das.new_run_type == QMCRunType::DMC_BATCH);

    auto qmc_driver = testing::createDriver(test_project.getRuntimeOptions(), comm, driver_factory, node, das);
    REQUIRE(qmc_driver != nullptr);
    REQUIRE_NOTHROW(dynamic_cast<DMCBatched&>(*qmc_driver));
    REQUIRE_THROWS(dynamic_cast<DMC&>(*qmc_driver));
    CHECK(qmc_driver->getEngineName() == "DMCBatched");
  }
  SECTION("Deprecated _batch behavior")
  {
    ProjectData test_project;
    QMCDriverFactory driver_factory(test_project);

    Libxml2Document doc;
    REQUIRE(doc.parseFromString(valid_dmc_input_sections[valid_dmc_batch_input_dmc_batch_index]));
    xmlNodePtr node                           = doc.getRoot();
    QMCDriverFactory::DriverAssemblyState das = driver_factory.readSection(node);
    REQUIRE(das.new_run_type == QMCRunType::DMC_BATCH);

    auto qmc_driver = testing::createDriver(test_project.getRuntimeOptions(), comm, driver_factory, node, das);

    REQUIRE(qmc_driver != nullptr);
    REQUIRE_NOTHROW(dynamic_cast<DMCBatched&>(*qmc_driver));
    REQUIRE_THROWS(dynamic_cast<DMC&>(*qmc_driver));
    CHECK(qmc_driver->getEngineName() == "DMCBatched");
  }
}

} // namespace qmcplusplus

#if !defined(QMC_MIXED_PRECISION) && !defined(MIXED_PRECISION)
namespace qmcplusplus
{
TEST_CASE("Batched optimization excludes 1RDM while production retains it", "[qmcapp][obdm_optimization_lifecycle]")
{
  using namespace testing;
  Communicate& comm(*OHMMS::Controller);
  for (bool global : {false, true})
    for (bool local : {false, true})
    {
      CAPTURE(global, local);
      ProjectData project("obdm_optimizer_lifecycle_" + std::to_string(global) + std::to_string(local));
      QMCDriverFactory factory(project);
      QMCDriverPools pools(project.getRuntimeOptions(), comm);
      auto* electrons = pools.particle.getWalkerSet("e");
      REQUIRE(electrons != nullptr);
      if (global && local)
      {
        auto psi = pools.wavefunction.getWaveFunction("psi0");
        REQUIRE(psi);

        // Use a real optimizable production component so optimizer setup can
        // complete and the VMC sampler can take a step.
        Libxml2Document jastrow_xml;
        REQUIRE(jastrow_xml.parseFromString(
            "<jastrow name='lifecycle_J2' type='Two-Body' function='Bspline' gpu='no'>"
            "<correlation speciesA='u' speciesB='u' size='4' rcut='1.0'>"
            "<coefficients id='lifecycle_uu' type='Array' optimize='yes'>.1 .04 .01 0</coefficients></correlation>"
            "<correlation speciesA='u' speciesB='d' size='4' rcut='1.0'>"
            "<coefficients id='lifecycle_ud' type='Array' optimize='yes'>.2 .08 .02 0</coefficients></correlation>"
            "</jastrow>"));
        RadialJastrowBuilder jastrow_builder(comm, *electrons);
        auto jastrow = jastrow_builder.buildComponent(jastrow_xml.getRoot());
        REQUIRE(jastrow != nullptr);
        (*psi).get().addComponent(std::move(jastrow));
      }

      const auto estimator_xml = [](const std::string& name, const std::string& basis) {
        return "<estimators><estimator type='OneBodyDensityMatrices' name='" + name +
            "'><parameter name='basis'>" + basis + "</parameter></estimator></estimators>";
      };
      Libxml2Document global_xml;
      REQUIRE(global_xml.parseFromString(estimator_xml("ignored_global", "must_not_construct_this_basis")));
      const std::optional<EstimatorManagerInput> poison_global{EstimatorManagerInput(global_xml.getRoot())};
      std::ostringstream qmc_xml;
      const auto crowds = std::min<std::size_t>(2, RandomNumberControl::getChildrenRefs().size());
      REQUIRE(crowds > 0);
      qmc_xml << "<qmc method='linear' move='pbyp'><parameter name='walkers_per_rank'>4</parameter>"
              << "<parameter name='crowds'>" << crowds << "</parameter><parameter name='samples'>"
              << 4 * comm.size() << "</parameter><parameter name='blocks'>1</parameter>"
              << "<parameter name='steps'>1</parameter><parameter name='substeps'>1</parameter>"
              << "<parameter name='warmupsteps'>0</parameter><parameter name='usedrift'>no</parameter>";
      if (local)
        qmc_xml << estimator_xml("ignored_local", "must_not_construct_this_basis");
      qmc_xml << "</qmc>";
      Libxml2Document opt_xml;
      REQUIRE(opt_xml.parseFromString(qmc_xml.str()));
      auto assembly = factory.readSection(opt_xml.getRoot());
      const std::optional<EstimatorManagerInput> requested_global = global ? poison_global : std::nullopt;
      auto driver = factory.createQMCDriver(opt_xml.getRoot(), assembly, requested_global, *electrons,
                                            pools.particle, pools.wavefunction, pools.hamiltonian, comm);
      auto* optimizer = dynamic_cast<WFOptDriver*>(driver.get());
      REQUIRE(optimizer != nullptr);
      CHECK(QMCDriverNewTestWrapper::estimatorManager(*optimizer).getNumEstimators() == 0);
      CHECK(QMCDriverNewTestWrapper::estimatorManager(*optimizer).getNumScalarEstimators() == 0);
      if (!global || !local)
        continue;
      optimizer->process(opt_xml.getRoot());
      auto* sampler = WFOptDriverInputTest::sampler(*optimizer);
      REQUIRE(sampler != nullptr);
      auto& sampling_manager = QMCDriverNewTestWrapper::estimatorManager(*sampler);
      CHECK(sampling_manager.getNumEstimators() == 0);
      CHECK(sampling_manager.getNumScalarEstimators() == 0);
      optimizer->generateSamples();
      CHECK(QMCDriverNewTestWrapper::crowdCount(*sampler) == crowds);
      CHECK(sampling_manager.getNumEstimators() == 0);
      CHECK(sampling_manager.getNumScalarEstimators() == 0);
      if (comm.rank() == 0)
      {
        hdf_archive statistics;
        REQUIRE(statistics.open(project.currentMainRoot() + ".stat.h5", H5F_ACC_RDONLY));
        // Main LocalEnergy is stored separately from the additional scalar
        // estimator vector counted above.
        REQUIRE(statistics.is_group("LocalEnergy"));
        Matrix<QMCTraits::FullPrecRealType> energy;
        REQUIRE_NOTHROW(statistics.read(energy,"LocalEnergy/value"));
        REQUIRE(energy.rows() == 1);
        REQUIRE(energy.cols() == 1);
        CHECK(orbital_provenance::finite(energy(0,0)));
        CHECK_FALSE(statistics.is_group("ignored_global"));
        CHECK_FALSE(statistics.is_group("ignored_local"));
      }

      // The same invalid definition is rejected in a production phase. Valid
      // production measurement is enabled despite the optimizable wavefunction.
      project.advance();
      Libxml2Document production_xml;
      REQUIRE(production_xml.parseFromString("<qmc method='vmc' move='pbyp'/>"));
      auto production_assembly = factory.readSection(production_xml.getRoot());
      CHECK_THROWS_WITH(factory.createQMCDriver(production_xml.getRoot(), production_assembly, poison_global,
                                                *electrons, pools.particle, pools.wavefunction, pools.hamiltonian, comm),
                        Catch::Matchers::ContainsSubstring("unknown SPOSet must_not_construct_this_basis"));
      Libxml2Document valid_global_xml;
      REQUIRE(valid_global_xml.parseFromString(estimator_xml("production_rdm", "spo_ud")));
      const std::optional<EstimatorManagerInput> valid_global{EstimatorManagerInput(valid_global_xml.getRoot())};
      auto production = factory.createQMCDriver(production_xml.getRoot(), production_assembly, valid_global,
                                                *electrons, pools.particle, pools.wavefunction, pools.hamiltonian, comm);
      REQUIRE(production != nullptr);
      auto& production_manager = QMCDriverNewTestWrapper::estimatorManager(dynamic_cast<QMCDriverNew&>(*production));
      CHECK(production_manager.getNumEstimators() == 1);
      CHECK(production_manager.getNumScalarEstimators() == 0);
    }
}
} // namespace qmcplusplus
#endif
