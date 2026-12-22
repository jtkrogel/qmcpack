//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
// Copyright (c) 2026 QMCPACK developers.
//////////////////////////////////////////////////////////////////////////////////////
#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>
#include "QMCWaveFunctions/ElectronGas/FreeOrbitalBuilder.h"
#include "QMCWaveFunctions/CompositeSPOSet.h"
#include "OhmmsData/Libxml2Doc.h"
#include "Message/Communicate.h"
#include "Particle/SimulationCell.h"

namespace qmcplusplus
{
TEST_CASE("Native HEG and composite clones retain exact source construction", "[wavefunction][orbital_provenance]")
{
  Lattice lattice;
  lattice.R = Tensor<QMCTraits::FullPrecRealType,3>(4,0,0,0,4,0,0,0,4);
  lattice.BoxBConds = 1;
  lattice.reset();
  SimulationCell cell(lattice);
  ParticleSet particles(cell);
  particles.create({1});
  particles.R[0] = ParticleSet::PosType(.31,.47,.53);
  Libxml2Document xml;
  REQUIRE(xml.parseFromString("<sposet name='plane' size='3'/>"));
  FreeOrbitalBuilder builder(particles,*OHMMS::Controller,xml.getRoot());
  auto functions = builder.createSPOSetFromXML(xml.getRoot());
  auto info = functions->getOrbitalProvenance();
  REQUIRE(info);
  REQUIRE(info->functions.size() == 3);
  auto clone = functions->makeClone();
  CHECK(clone->getOrbitalProvenance().get() == info.get());
  SPOSet::ValueVector values(3), copied(3);
  functions->evaluateValue(particles,0,values);
  clone->evaluateValue(particles,0,copied);
  // Native free orbital values and their Cartesian k vectors use base precision.
  const double tolerance = std::max(1e-12, 8.0 * std::numeric_limits<SPOSet::RealType>::epsilon());
  for (std::size_t i = 0; i < 3; ++i)
  {
    std::complex<double> expected{};
    for (const auto& term : info->functions[i].expansion)
    {
      const auto& k = *info->sources[term.source].cartesian_k;
      const double phase = k[0]*particles.R[0][0]+k[1]*particles.R[0][1]+k[2]*particles.R[0][2];
      expected += term.coefficient * std::exp(std::complex<double>(0,phase));
    }
    CHECK(std::abs(std::complex<double>(values[i])-expected) < tolerance);
    CHECK(std::abs(std::complex<double>(copied[i])-expected) < tolerance);
#ifdef QMC_COMPLEX
    CHECK(*info->functions[i].normalization.squared_norm == Catch::Approx(64));
#else
    CHECK(*info->functions[i].normalization.squared_norm == Catch::Approx(i == 0 ? 64 : 32));
#endif
  }
  std::vector<std::unique_ptr<SPOSet>> components;
  components.push_back(std::move(clone));
  components.push_back(functions->makeClone());
  CompositeSPOSet<QMCTraits::ValueType> composite("joined",std::move(components));
  auto construction = composite.getOrbitalProvenance();
  REQUIRE(construction);
  REQUIRE(construction->functions.size() == 6);
  auto composite_clone = composite.makeClone();
  CHECK(composite_clone->getOrbitalProvenance().get() == construction.get());
  CHECK(construction->functions[3].expansion[0].source == info->sources.size());
  CHECK(construction->functions[3].sposet == "plane");
  // The description follows clones sharing orbital data, while old immutable
  // snapshots retain the construction they described.
  functions->invalidateOrbitalProvenance();
  CHECK_FALSE(functions->getOrbitalProvenance());
  CHECK_FALSE(composite.components[0]->getOrbitalProvenance());
  const auto changed = composite.getOrbitalProvenance();
  CHECK(changed.get() != construction.get());
  CHECK_FALSE(changed->functions[0].normalization.squared_norm);
  CHECK_FALSE(composite_clone->getOrbitalProvenance()->functions[0].normalization.squared_norm);
  CHECK(construction->functions[0].normalization.squared_norm.has_value());
  functions->setOrbitalProvenance(*info);
  CHECK(composite.components[0]->getOrbitalProvenance() == functions->getOrbitalProvenance());
  CHECK(composite_clone->getOrbitalProvenance()->functions[0].normalization.squared_norm.has_value());
  REQUIRE(xml.parseFromString("<sposet name='bad' size='0'/>"));
  CHECK_THROWS_AS(builder.createSPOSetFromXML(xml.getRoot()),std::runtime_error);
}
}
