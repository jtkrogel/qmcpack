#include <catch2/catch_test_macros.hpp>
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
