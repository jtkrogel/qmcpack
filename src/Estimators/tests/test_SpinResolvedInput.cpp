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
template<class Input>
void checkObsoleteSpinSelection(const std::string& geometry = "")
{
  for (const bool parameter : {false, true})
  {
    Libxml2Document doc;
    const auto attribute = parameter ? "" : " spin_resolved='yes'";
    const auto child = parameter ? "<parameter name='spin_resolved'>no</parameter>" : "";
    REQUIRE(doc.parseFromString("<estimator type='" + std::string(Input::type_tag) + "'" + attribute + ">" +
                                geometry + child + "</estimator>"));
    CHECK_THROWS_AS(Input(doc.getRoot()), UniformCommunicateError);
  }
}

TEST_CASE("Removed spin_resolved inputs are diagnosed", "[estimators][spin_contract]")
{
  const std::string geometry = "<parameter name='grid'>2 2 2</parameter>";
  checkObsoleteSpinSelection<SpinDensityInput>(geometry);
  checkObsoleteSpinSelection<PairCorrelationInput>();
  checkObsoleteSpinSelection<MomentumDistributionInput>();
  checkObsoleteSpinSelection<StructureFactorInput>();
  checkObsoleteSpinSelection<EnergyDensityInput>(geometry);
}
}
