//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
// Copyright (c) 2026 QMCPACK developers.
//////////////////////////////////////////////////////////////////////////////////////
#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>
#include "QMCWaveFunctions/OrbitalProvenance.h"
#include "QMCWaveFunctions/ElectronGas/FreeOrbitalBuilder.h"
#include "QMCWaveFunctions/CompositeSPOSet.h"
#include "OhmmsData/Libxml2Doc.h"
#include "Message/Communicate.h"
#include "Particle/SimulationCell.h"

namespace qmcplusplus
{
using namespace orbital_provenance;
namespace
{
const Cell reference_cell{2, 0, 0, 0, 3, 0, 0, 0, 5};
const double pi = std::acos(-1.0);
std::complex<double> evaluate(const OrbitalProvenance& info, std::size_t orbital, const Position& r)
{
  std::complex<double> value{};
  for (const auto& term : info.functions[orbital].expansion)
  {
    const auto& k = *info.sources[term.source].cartesian_k;
    value += term.coefficient * std::exp(std::complex<double>(0, k[0] * r[0] + k[1] * r[1] + k[2] * r[2]));
  }
  return value;
}
} // namespace
TEST_CASE("HEG provenance reproduces native real functions and independent cell norms",
          "[wavefunction][orbital_provenance]")
{
  const auto info = makePlaneWaveProvenance("real", {{0, 0, 0}, {pi, 0, 0}, {0, 2 * pi / 3, 0}}, reference_cell,
                                            {0, 0, 0}, false, true);
  REQUIRE(info.functions.size() == 5);
  info.validate(5);
  CHECK(info.functions[0].normalization.factor() == Catch::Approx(1 / std::sqrt(30.0)));
  for (std::size_t i = 1; i < 5; ++i)
    CHECK(info.functions[i].normalization.factor() == Catch::Approx(1 / std::sqrt(15.0)));
  const Position r{.37, .41, .29};
  CHECK(evaluate(info, 0, r).real() == Catch::Approx(1));
  CHECK(evaluate(info, 1, r).real() == Catch::Approx(std::cos(pi * r[0])));
  CHECK(evaluate(info, 2, r).real() == Catch::Approx(std::sin(pi * r[0])));
  CHECK(evaluate(info, 3, r).real() == Catch::Approx(std::cos(2 * pi * r[1] / 3)));
  CHECK(evaluate(info, 4, r).real() == Catch::Approx(std::sin(2 * pi * r[1] / 3)));
  // Reference functions are evaluated directly, independently of source expansions.
  double gram[5][5]{};
  constexpr int n = 24;
  for (int x = 0; x < n; ++x)
    for (int y = 0; y < n; ++y)
    {
      const double a = 2 * pi * (x + .5) / n, b = 2 * pi * (y + .5) / n;
      const double values[]{1, std::cos(a), std::sin(a), std::cos(b), std::sin(b)};
      for (int i = 0; i < 5; ++i)
        for (int j = 0; j < 5; ++j)
          gram[i][j] += 30.0 / (n * n) * values[i] * values[j];
    }
  for (int i = 0; i < 5; ++i)
    for (int j = 0; j < 5; ++j)
    {
      const double normalized =
          gram[i][j] * info.functions[i].normalization.factor() * info.functions[j].normalization.factor();
      CHECK(std::abs(normalized - (i == j ? 1.0 : 0.0)) < 2e-14);
    }
}
TEST_CASE("Complex HEG retains physical phase, twist and full cell normalization", "[wavefunction][orbital_provenance]")
{
  const auto info =
      makePlaneWaveProvenance("complex", {{pi / 4, 0, 0}, {5 * pi / 4, 0, 0}}, reference_cell, {.25, 0, 0}, true, true);
  REQUIRE(info.functions.size() == 2);
  const Position r{.37, .41, .29};
  CHECK(std::abs(evaluate(info, 1, r) - std::exp(std::complex<double>(0, 5 * pi * r[0] / 4))) < 1e-14);
  CHECK(info.functions[1].normalization.factor() == Catch::Approx(1 / std::sqrt(30.0)));
  REQUIRE(info.functions[1].sector.reduced_k);
  CHECK((*info.functions[1].sector.reduced_k)[0] == .25);
  CHECK(info.functions[1].sector.cell == reference_cell);
  CHECK(info.sources[1].phase_convention == "exp(+i k.r)");
  CHECK(info.functions[1].complex_valued);
}
TEST_CASE("Missing normalization and incompatible analytic provenance are diagnosed",
          "[wavefunction][orbital_provenance]")
{
  auto info = makePlaneWaveProvenance("open", {{0, 0, 0}, {pi, 0, 0}}, reference_cell, {0, 0, 0}, false, false);
  CHECK_FALSE(info.functions[0].normalization.squared_norm);
  CHECK_THROWS_AS(info.functions[0].normalization.factor(), std::runtime_error);
  for (double value : {0.0, -1.0, std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
  {
    Normalization norm{value, NormDomain::all_space, {}, "controlled invalid input"};
    CHECK_THROWS_AS(norm.factor(), std::invalid_argument);
  }
  CHECK_THROWS_AS(makePlaneWaveProvenance("bad", {}, reference_cell, {0, 0, 0}, true, true), std::invalid_argument);
  CHECK_THROWS_AS(makePlaneWaveProvenance("bad", {{0, 0, 0}, {0, 0, 0}}, reference_cell, {0, 0, 0}, false, true),
                  std::invalid_argument);
  CHECK_THROWS_AS(makePlaneWaveProvenance("bad", {{0, 0, 0}, {pi, 0, 0}, {-pi, 0, 0}}, reference_cell, {0, 0, 0}, false,
                                          true),
                  std::invalid_argument);
  CHECK_THROWS_AS(makePlaneWaveProvenance("bad", {{.4, 0, 0}}, reference_cell, {0, 0, 0}, true, true),
                  std::invalid_argument);
  CHECK_THROWS_AS(makePlaneWaveProvenance("bad", {{0, 0, 0}}, Cell{}, {0, 0, 0}, false, true), std::invalid_argument);
  info.functions[0].expansion[0].source = 99;
  CHECK_THROWS_AS(info.validate(3), std::invalid_argument);
}
TEST_CASE("Composite provenance preserves source indices, factors and unknown components",
          "[wavefunction][orbital_provenance]")
{
  auto first = std::make_shared<const OrbitalProvenance>(
      makePlaneWaveProvenance("first", {{0, 0, 0}}, reference_cell, {0, 0, 0}, true, true));
  auto second = std::make_shared<const OrbitalProvenance>(
      makePlaneWaveProvenance("second", {{pi, 0, 0}}, reference_cell, {0, 0, 0}, true, true));
  auto combined = concatenateOrbitalProvenance({{"first", 1, first}, {"unknown", 2, nullptr}, {"second", 1, second}});
  combined.validate(4);
  REQUIRE(combined.sources.size() == 2);
  CHECK(combined.functions[0].expansion[0].source == 0);
  CHECK(combined.functions[3].expansion[0].source == 1);
  CHECK(combined.functions[3].sposet == "second");
  CHECK(combined.functions[1].sposet == "unknown");
  CHECK(combined.functions[2].local_index == 1);
  CHECK_FALSE(combined.functions[1].normalization.squared_norm);
  CHECK_THROWS_AS(combined.functions[1].normalization.factor(), std::runtime_error);
  CHECK(combined.functions[3].normalization.factor() == first->functions[0].normalization.factor());
  CHECK_THROWS_AS(concatenateOrbitalProvenance({{"wrong", 2, first}}), std::invalid_argument);
}

TEST_CASE("Native HEG and composite clones retain exact source construction", "[wavefunction][orbital_provenance]")
{
  Lattice lattice;
  lattice.R         = Tensor<QMCTraits::FullPrecRealType, 3>(4, 0, 0, 0, 4, 0, 0, 0, 4);
  lattice.BoxBConds = 1;
  lattice.reset();
  SimulationCell cell(lattice);
  ParticleSet particles(cell);
  particles.create({1});
  particles.R[0] = ParticleSet::PosType(.31, .47, .53);
  Libxml2Document xml;
  REQUIRE(xml.parseFromString("<sposet name='plane' size='3'/>"));
  FreeOrbitalBuilder builder(particles, *OHMMS::Controller, xml.getRoot());
  auto functions = builder.createSPOSetFromXML(xml.getRoot());
  auto info      = functions->getOrbitalProvenance();
  REQUIRE(info);
  REQUIRE(info->functions.size() == 3);
  auto clone = functions->makeClone();
  CHECK(clone->getOrbitalProvenance().get() == info.get());
  SPOSet::ValueVector values(3), copied(3);
  functions->evaluateValue(particles, 0, values);
  clone->evaluateValue(particles, 0, copied);
  // Native free orbital values and their Cartesian k vectors use base precision.
  const double tolerance = std::max(1e-12, 8.0 * std::numeric_limits<SPOSet::RealType>::epsilon());
  for (std::size_t i = 0; i < 3; ++i)
  {
    std::complex<double> expected{};
    for (const auto& term : info->functions[i].expansion)
    {
      const auto& k      = *info->sources[term.source].cartesian_k;
      const double phase = k[0] * particles.R[0][0] + k[1] * particles.R[0][1] + k[2] * particles.R[0][2];
      expected += term.coefficient * std::exp(std::complex<double>(0, phase));
    }
    CHECK(std::abs(std::complex<double>(values[i]) - expected) < tolerance);
    CHECK(std::abs(std::complex<double>(copied[i]) - expected) < tolerance);
#ifdef QMC_COMPLEX
    CHECK(*info->functions[i].normalization.squared_norm == Catch::Approx(64));
#else
    CHECK(*info->functions[i].normalization.squared_norm == Catch::Approx(i == 0 ? 64 : 32));
#endif
  }
  std::vector<std::unique_ptr<SPOSet>> components;
  components.push_back(std::move(clone));
  components.push_back(functions->makeClone());
  CompositeSPOSet<QMCTraits::ValueType> composite("joined", std::move(components));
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
  CHECK_THROWS_AS(builder.createSPOSetFromXML(xml.getRoot()), std::runtime_error);
}
} // namespace qmcplusplus
