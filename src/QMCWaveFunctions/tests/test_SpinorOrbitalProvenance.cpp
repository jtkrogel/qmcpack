//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
// Copyright (c) 2026 QMCPACK developers.
//////////////////////////////////////////////////////////////////////////////////////
#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>
#include "QMCWaveFunctions/SpinorOrbitalProvenance.h"
#ifdef QMC_COMPLEX
#include "QMCWaveFunctions/SpinorSet.h"
#include "QMCWaveFunctions/ElectronGas/FreeOrbitalBuilder.h"
#include "OhmmsData/Libxml2Doc.h"
#include "Message/Communicate.h"
#endif
namespace qmcplusplus
{
using namespace orbital_provenance;
namespace
{
std::shared_ptr<const OrbitalProvenance> component(double amplitude, Position sector = {0, 0, 0})
{
  auto info = makePlaneWaveProvenance("scalar", {{0, 0, 0}}, {4, 0, 0, 0, 4, 0, 0, 0, 4}, {0, 0, 0}, true, true);
  info.functions[0].normalization.squared_norm = 64 * amplitude * amplitude;
  info.functions[0].expansion[0].coefficient   = amplitude;
  info.functions[0].sector.reduced_k           = sector;
  return std::make_shared<const OrbitalProvenance>(std::move(info));
}
} // namespace
TEST_CASE("Whole spinor construction uses the joint component norm and explicit spin harmonics",
          "[wavefunction][orbital_provenance]")
{
  const auto info = makeSpinorOrbitalProvenance("spinor", {"u", 1, component(.8)}, {"d", 1, component(.6)});
  REQUIRE(info.functions.size() == 1);
  const auto& function = info.functions[0];
  CHECK(function.spinor);
  CHECK(function.complex_valued);
  CHECK(*function.normalization.squared_norm == Catch::Approx(64));
  CHECK(function.expansion[0].spin_harmonic == 1);
  CHECK(function.expansion[1].spin_harmonic == -1);
  double integral = 0;
  for (int sample = 0; sample < 32; ++sample)
  {
    const double s = 2 * std::acos(-1.) * sample / 32;
    std::complex<double> value{};
    for (const auto& term : function.expansion)
      value += term.coefficient * std::exp(std::complex<double>(0, term.spin_harmonic * s));
    integral += std::norm(value) * 64 / 32;
  }
  CHECK(integral == Catch::Approx(*function.normalization.squared_norm).epsilon(2e-14));
  CHECK(integral * std::pow(function.normalization.factor(), 2) == Catch::Approx(1));
  REQUIRE(function.sector.reduced_k);
  const auto zero = makeSpinorOrbitalProvenance("pure", {"u", 1, component(0, {.25, 0, 0})}, {"d", 1, component(1)});
  CHECK(*zero.functions[0].normalization.squared_norm == Catch::Approx(64));
  CHECK(zero.functions[0].sector.reduced_k == Position{0, 0, 0});
  const auto sectors =
      makeSpinorOrbitalProvenance("mixed", {"u", 1, component(.8)}, {"d", 1, component(.6, {.25, 0, 0})});
  CHECK_FALSE(sectors.functions[0].sector.reduced_k);
  const auto unknown = makeSpinorOrbitalProvenance("unknown", {"u", 1, nullptr}, {"d", 1, component(1)});
  CHECK_FALSE(unknown.functions[0].normalization.squared_norm);
  CHECK_THROWS_AS(unknown.functions[0].normalization.factor(), std::runtime_error);
  CHECK_THROWS_AS(makeSpinorOrbitalProvenance("bad", {"u", 1, component(1)}, {"d", 2, nullptr}), std::invalid_argument);
  auto nested = std::make_shared<const OrbitalProvenance>(info);
  CHECK_THROWS_AS(makeSpinorOrbitalProvenance("bad", {"u", 1, nested}, {"d", 1, component(1)}), std::invalid_argument);
}
#ifdef QMC_COMPLEX
TEST_CASE("Native spinor values and clones agree with whole-spinor normalization", "[wavefunction][orbital_provenance]")
{
  Lattice lattice;
  lattice.R.diagonal(4.);
  lattice.BoxBConds = 1;
  lattice.reset();
  SimulationCell cell(lattice);
  ParticleSet particles(cell);
  particles.setSpinor(true);
  particles.create({1});
  particles.R[0] = {.31, .47, .53};
  Libxml2Document xml;
  REQUIRE(xml.parseFromString("<sposet name='constant' size='1'/>"));
  FreeOrbitalBuilder builder(particles, *OHMMS::Controller, xml.getRoot());
  auto scalar = builder.createSPOSetFromXML(xml.getRoot());
  SpinorSet spinor("whole", scalar->makeClone(), scalar->makeClone());
  const auto info = spinor.getOrbitalProvenance();
  REQUIRE(info);
  CHECK(*info->functions[0].normalization.squared_norm == Catch::Approx(128));
  auto clone = spinor.makeClone();
  CHECK(clone->getOrbitalProvenance() == info);
  SPOSet::ValueVector values(1), copied(1);
  double integral = 0;
  for (int sample = 0; sample < 32; ++sample)
  {
    particles.spins[0] = 2 * std::acos(-1.) * sample / 32;
    spinor.evaluateValue(particles, 0, values);
    clone->evaluateValue(particles, 0, copied);
    CHECK(std::abs(values[0] - copied[0]) < 1e-14);
    CHECK(std::abs(values[0] - std::complex<double>(2 * std::cos(particles.spins[0]), 0)) < 1e-14);
    integral += std::norm(values[0]) * 64 / 32;
  }
  CHECK(integral * std::pow(info->functions[0].normalization.factor(), 2) == Catch::Approx(1));
  scalar->invalidateOrbitalProvenance();
  CHECK_FALSE(spinor.getOrbitalProvenance()->functions[0].normalization.squared_norm);
  CHECK_FALSE(clone->getOrbitalProvenance()->functions[0].normalization.squared_norm);
  CHECK(info->functions[0].normalization.squared_norm.has_value());
}
#endif
} // namespace qmcplusplus
