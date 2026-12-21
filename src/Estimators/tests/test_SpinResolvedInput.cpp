#include <catch2/catch_test_macros.hpp>
#include "Message/Communicate.h"
#include "hdf/hdf_archive.h"
#include "OhmmsData/Libxml2Doc.h"
#include "SpinDensityInput.h"
#include "PairCorrelationInput.h"
#include "MomentumDistributionInput.h"
#include "StructureFactorInput.h"
#include "OneBodyDensityMatricesInput.h"
#include "EnergyDensityInput.h"

namespace qmcplusplus
{
template<class Input> void checkSpinSelection(const std::string& geometry = "")
{
  for (const std::string option : {"", "yes", "no"})
    for (const bool parameter : {false, true})
    {
      Libxml2Document doc;
      const auto attribute = option.empty() || parameter ? "" : " spin_resolved='" + option + "'";
      const auto child = option.empty() || !parameter ? "" : "<parameter name='spin_resolved'>" + option + "</parameter>";
      REQUIRE(doc.parseFromString("<estimator type='" + std::string(Input::type_tag) + "' name='test'" + attribute + ">" + geometry + child + "</estimator>"));
      Input input(doc.getRoot());
      CHECK(input.get_spin_resolved() == (option != "no"));
      CHECK(input.has_spin_resolved() == !option.empty());
      input.resolveSpin(false, "test");
      CHECK(input.get_spin_resolved() == (option != "no"));
      if (option.empty())
      {
        input.resolveSpin(true, "test");
        CHECK_FALSE(input.get_spin_resolved());
        CHECK_FALSE(input.has_spin_resolved());
      }
      else
        CHECK_THROWS_AS(input.resolveSpin(true, "test"), UniformCommunicateError);
    }
}
TEST_CASE("Six estimator spin defaults and explicit provenance", "[estimators][spin_contract]")
{
  checkSpinSelection<SpinDensityInput>("<parameter name='grid'>2 2 2</parameter>");
  checkSpinSelection<PairCorrelationInput>();
  checkSpinSelection<MomentumDistributionInput>();
  checkSpinSelection<StructureFactorInput>();
  checkSpinSelection<OneBodyDensityMatricesInput>("<parameter name='basis'>spo</parameter>");
  checkSpinSelection<EnergyDensityInput>("<parameter name='grid'>2 2 2</parameter>");
}
}


namespace qmcplusplus
{
template<class Input> void checkEffectiveSpinMetadata(const std::string& geometry = "")
{
  Libxml2Document doc;
  REQUIRE(doc.parseFromString("<estimator type='" + std::string(Input::type_tag) + "' name='test'>" + geometry + "</estimator>"));
  Input input(doc.getRoot());
  input.resolveSpin(true, "test");
  const std::string filename = "effective_spin_" + std::string(Input::type_tag) + ".h5";
  hdf_archive archive;
  REQUIRE(archive.create(filename));
  input.writeHDF(archive);
  archive.close();
  REQUIRE(archive.open(filename));
  bool resolved = true;
  bool supplied = true;
  archive.read(resolved, "spin_resolved");
  archive.read(supplied, "_provenance/spin_resolved");
  CHECK_FALSE(resolved);
  CHECK_FALSE(supplied);
}
TEST_CASE("Effective spin metadata follows automatic spinor resolution", "[estimators][metadata][spin_contract]")
{
  if (OHMMS::Controller->rank() != 0) return;
  checkEffectiveSpinMetadata<SpinDensityInput>("<parameter name='grid'>2 2 2</parameter>");
  checkEffectiveSpinMetadata<PairCorrelationInput>();
  checkEffectiveSpinMetadata<MomentumDistributionInput>();
  checkEffectiveSpinMetadata<StructureFactorInput>();
  checkEffectiveSpinMetadata<OneBodyDensityMatricesInput>("<parameter name='basis'>spo</parameter>");
  checkEffectiveSpinMetadata<EnergyDensityInput>("<parameter name='grid'>2 2 2</parameter>");
}
}
