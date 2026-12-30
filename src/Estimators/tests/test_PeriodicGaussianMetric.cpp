//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
// Copyright (c) 2026 QMCPACK developers.
//////////////////////////////////////////////////////////////////////////////////////
#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>
#include "QMCWaveFunctions/LCAO/PeriodicGaussianMetric.h"

#include "OneBodyDensityMatricesTest.h"
#include "QMCWaveFunctions/OrbitalSource.h"
#include <catch2/matchers/catch_matchers.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include "OhmmsData/Libxml2Doc.h"
#include "LCAO/LCAOrbitalBuilder.h"
#include "LCAO/LCAOrbitalSet.h"
#include "LCAO/SoaLocalizedBasisSet.h"
#include "LCAO/SoaAtomicBasisSet.h"
#include "QMCWaveFunctions/LCAO/MultiQuinticSpline1D.h"
#include "LCAO/MultiFunctorAdapter.h"
#include "Numerics/GaussianBasisSet.h"
#include "Numerics/SoaSphericalTensor.h"

namespace qmcplusplus
{
TEST_CASE("Periodic Gaussian metric matches independent Fourier coefficients", "[estimators][obdm_periodic_gaussian]")
{
  using namespace gaussian_metric;
  using Complex = std::complex<double>;
  const orbital_provenance::Cell cell{3.1, 0, 0, .4, 3.7, 0, .2, -.3, 4.2};
  const double volume = 3.1 * 3.7 * 4.2, pi = std::acos(-1.);
  const std::array<Position, 2> centers{{{.23, -.17, .11}, {.77, .31, -.24}}};
  const std::array<double, 2> alpha{.7, .4};
  const std::array<double, 2> normalization{std::pow(2 * .7 / pi, .75), 2 * std::sqrt(.4) * std::pow(2 * .4 / pi, .75)};
  std::vector<AtomicFunction> functions{{centers[0], {{alpha[0], normalization[0]}}, {{{0, 0, 0}, 1}}},
                                        {centers[1], {{alpha[1], normalization[1]}}, {{{1, 0, 0}, 1}}}};
  for (const Position reduced : {Position{0, 0, 0}, Position{.125, .2, -.15}, Position{.5, 0, 0}})
  {
    const auto cartesian = [&](const Position& q) {
      Position p;
      p[0] = 2 * pi * q[0] / 3.1;
      p[1] = (2 * pi * q[1] - .4 * p[0]) / 3.7;
      p[2] = (2 * pi * q[2] - .2 * p[0] + .3 * p[1]) / 4.2;
      return p;
    };
    const auto k = cartesian(reduced);
    orbital_source::PeriodicGaussianMetric metric(functions, cell, k);
    std::array<Complex, 4> reference{};
    const std::array<Complex, 2> coefficients{{{1.2, .3}, {-.4, .7}}};
    double reference_norm = 0;
    for (int x = -8; x <= 8; ++x)
      for (int y = -8; y <= 8; ++y)
        for (int z = -8; z <= 8; ++z)
        {
          const auto p = cartesian({reduced[0] + x, reduced[1] + y, reduced[2] + z});
          double p2    = 0;
          for (double value : p)
            p2 += value * value;
          std::array<Complex, 2> fourier;
          for (int a = 0; a < 2; ++a)
          {
            double phase = 0;
            for (int d = 0; d < 3; ++d)
              phase -= p[d] * centers[a][d];
            fourier[a] = normalization[a] * std::pow(pi / alpha[a], 1.5) * std::exp(-p2 / (4 * alpha[a])) *
                std::polar(1., phase);
          }
          fourier[1] *= Complex(0, -p[0] / (2 * alpha[1])); // Analytic transform of x exp(-alpha r^2).
          for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j)
              reference[2 * i + j] += std::conj(fourier[i]) * fourier[j] / volume;
          reference_norm += std::norm(coefficients[0] * fourier[0] + coefficients[1] * fourier[1]) / volume;
        }
    for (int i = 0; i < 2; ++i)
      for (int j = 0; j < 2; ++j)
        CHECK(std::abs(metric(i, j) - reference[2 * i + j]) < 2e-11);
    CHECK(metric.squaredNorm(coefficients) == Catch::Approx(reference_norm).epsilon(2e-11));
    auto translated = functions;
    for (auto& function : translated)
      for (int d = 0; d < 3; ++d)
        function.center[d] += .19 * (d + 1);
    const orbital_source::PeriodicGaussianMetric shifted(translated, cell, k);
    for (int i = 0; i < 2; ++i)
      for (int j = 0; j < 2; ++j)
        CHECK(std::abs(shifted(i, j) - metric(i, j)) < 2e-12);
    auto sheared_cell = cell;
    for (int d = 0; d < 3; ++d)
      sheared_cell[3 + d] += 32 * cell[d];
    const orbital_source::PeriodicGaussianMetric sheared(functions, sheared_cell, k);
    for (int i = 0; i < 2; ++i)
      for (int j = 0; j < 2; ++j)
        CHECK(std::abs(sheared(i, j) - metric(i, j)) < 2e-11);
    auto separated       = functions;
    double shifted_angle = 0;
    for (int d = 0; d < 3; ++d)
    {
      const double translation = 17 * cell[d] - 9 * cell[3 + d];
      separated[1].center[d] += translation;
      shifted_angle -= k[d] * translation;
    }
    const orbital_source::PeriodicGaussianMetric translated_ao(separated, cell, k);
    const std::array<Complex, 2> phases{Complex(1., 0.), std::polar(1., shifted_angle)};
    for (int i = 0; i < 2; ++i)
      for (int j = 0; j < 2; ++j)
        CHECK(std::abs(translated_ao(i, j) - std::conj(phases[i]) * phases[j] * metric(i, j)) < 2e-11);
    const auto reciprocal = cartesian({1, 0, 0});
    Position equivalent   = k;
    for (int d = 0; d < 3; ++d)
      equivalent[d] += reciprocal[d];
    const orbital_source::PeriodicGaussianMetric same_sector(functions, cell, equivalent);
    CHECK(same_sector.squaredNorm(coefficients) == Catch::Approx(reference_norm).epsilon(2e-11));
  }
  CHECK_THROWS_AS(orbital_source::PeriodicGaussianMetric(functions, cell, {0, 0, 0}, 1e-15, 2), std::runtime_error);
}

TEST_CASE("1RDM periodic Gaussian source normalization matches native functions",
          "[estimators][obdm_periodic_gaussian_native]")
{
  using Real   = QMCTraits::RealType;
  using Value  = QMCTraits::ValueType;
  using Atomic = SoaAtomicBasisSet<MultiFunctorAdapter<GaussianCombo<Real>>, SoaSphericalTensor<Real>>;
  using Basis  = SoaLocalizedBasisSet<Atomic, Value>;
  using InterpolatedBasis =
      SoaLocalizedBasisSet<SoaAtomicBasisSet<MultiQuinticSpline1D<Real>, SoaSphericalTensor<Real>>, Value>;
  // Cover both radial builders, with asymmetric complex twist on the analytic path.
  const std::vector<std::pair<bool, bool>> cases{{true, false},
#ifdef QMC_COMPLEX
                                                 {false, true}
#else
                                                 {false, false},
                                                 {false, true}
#endif
  };
  for (const auto& [interpolate, twisted] : cases)
  {
    CAPTURE(interpolate, twisted);
    Lattice lattice;
    lattice.R                  = 0.;
    lattice.R(0, 0)            = 3.1;
    lattice.R(1, 1)            = 3.7;
    lattice.R(2, 2)            = 4.2;
    lattice.BoxBConds          = 1;
    lattice.explicitly_defined = true;
    lattice.reset();
    SimulationCell cell(lattice);
    ParticleSet ions(cell), electrons(cell);
    ions.setName("ion0");
    electrons.setName("e");
    ions.getSpeciesSet().addSpecies("He");
    ions.create({1});
    testing::densityParticles(electrons, {1}, {"u"});
    ions.R[0] = {.23, .17, -.31};
    ions.update();
    const std::string xml = "<tmp><basisset name='LCAOBSet' keyword='GTO' transform='" +
        std::string(interpolate ? "yes" : "no") +
        "'>"
        "<atomicBasisSet angular='spherical' elementType='He' normalized='no' type='Gaussian'>"
        "<grid type='log' ri='1e-6' rf='100' npts='2001'/>"
        "<basisGroup rid='s1' n='1' l='0' type='Gaussian'><radfunc exponent='.7' contraction='1'/></basisGroup>"
        "<basisGroup rid='s2' n='2' l='0' type='Gaussian'><radfunc exponent='.18' contraction='1'/></basisGroup>"
        "</atomicBasisSet></basisset></tmp>";
    Libxml2Document document;
    REQUIRE(document.parseFromString(xml));
    LCAOrbitalBuilder builder(electrons, ions, *OHMMS::Controller, document.getRoot());
    Libxml2Document selection;
    REQUIRE(selection.parseFromString("<sposet name='raw' size='2'/>"));
    auto raw                 = builder.createSPOSetFromXML(selection.getRoot());
    auto& source             = dynamic_cast<LCAOrbitalSet&>(*raw);
    auto* analytic_basis     = dynamic_cast<Basis*>(source.myBasisSet.get());
    auto* interpolated_basis = dynamic_cast<InterpolatedBasis*>(source.myBasisSet.get());
    REQUIRE((interpolate ? interpolated_basis != nullptr : analytic_basis != nullptr));
    auto check_numerical_guard = [&](const std::string& expected) {
      SPOSet::SPOMap spos;
      spos.emplace("raw", raw->makeClone());
      Libxml2Document input_xml;
      REQUIRE(input_xml.parseFromString(
          "<estimator type='OneBodyDensityMatrices' name='guard'>"
          "<parameter name='basis'>raw</parameter><parameter name='normalization'>numerical</parameter>"
          "<parameter name='integrator'>uniform_grid</parameter></estimator>"));
      bool rejected = false;
      try
      {
        OneBodyDensityMatricesInput input(input_xml.getRoot());
        OneBodyDensityMatrices estimator(std::move(input), lattice, electrons.getSpeciesSet(), spos, electrons,
                                         OHMMS::Controller.get());
      }
      catch (const std::exception& error)
      {
        rejected = true;
        CHECK(std::string(error.what()).find(expected) != std::string::npos);
      }
      CHECK(rejected);
    };
    TinyVector<int, 3> counts(8, 8, 8);
    TinyVector<double, 3> k(0.);
    if (twisted)
      k = {2 * std::acos(-1.) * .125 / 3.1, 2 * std::acos(-1.) * .2 / 3.7, -2 * std::acos(-1.) * .15 / 4.2};
    Vector<Value, OffloadPinnedAllocator<Value>> phases(729);
    Array<Real, 2, OffloadPinnedAllocator<Real>> displacements(729, 3);
    std::size_t index = 0;
    for (int i = 0; i <= 8; ++i)
      for (int j = 0; j <= 8; ++j)
        for (int l = 0; l <= 8; ++l, ++index)
        {
          const std::array<int, 3> n{((i % 2) * 2 - 1) * ((i + 1) / 2), ((j % 2) * 2 - 1) * ((j + 1) / 2),
                                     ((l % 2) * 2 - 1) * ((l + 1) / 2)};
          double angle = 0;
          for (int d = 0; d < 3; ++d)
          {
            displacements(index, d) = n[d] * lattice.R(d, d);
            angle += k[d] * displacements(index, d);
          }
#ifdef QMC_COMPLEX
          phases[index] = std::polar(1., angle);
#else
          phases[index] = 1.; // Actual native real-builder convention; non-Gamma is rejected below.
#endif
        }
    if (interpolate)
      interpolated_basis->setPBCParams(counts, k, phases, displacements);
    else
      analytic_basis->setPBCParams(counts, k, phases, displacements);
#ifndef QMC_COMPLEX
    if (twisted)
    {
      CHECK_THROWS_WITH(orbital_source::deriveNativeNormalization(*raw, lattice),
                        "1RDM source normalization: native real non-Gamma Gaussian Bloch phases are unsupported");
      check_numerical_guard("native real non-Gamma Gaussian Bloch phases are unsupported");
      continue;
    }
#endif
    auto measured =
        std::make_unique<LCAOrbitalSet>("periodic_measured",
                                        std::unique_ptr<LCAOrbitalSet::basis_type>(source.myBasisSet->makeClone()), 2,
                                        false, false);
    (*measured->C)(0, 0) = 1.2;
    (*measured->C)(0, 1) = -.4;
    (*measured->C)(1, 0) = .3;
    (*measured->C)(1, 1) = .7;
#ifdef QMC_COMPLEX
    (*measured->C)(0, 0) += Value(0., .3);
    (*measured->C)(0, 1) += Value(0., .7);
#endif
    const auto norms = orbital_source::deriveNativeNormalization(*measured, lattice);
    REQUIRE(norms.size() == 2);
    {
      SPOSet::SPOMap spos;
      spos.emplace("raw", raw->makeClone());
      Libxml2Document estimator_xml;
      REQUIRE(estimator_xml.parseFromString("<estimator type='OneBodyDensityMatrices' name='valid'>"
                                            "<parameter name='basis'>raw</parameter></estimator>"));
      OneBodyDensityMatricesInput input(estimator_xml.getRoot());
      CHECK_NOTHROW(OneBodyDensityMatrices(std::move(input), lattice, electrons.getSpeciesSet(), spos, electrons,
                                           OHMMS::Controller.get()));
    }

    std::array<double, 2> reference{}, native{};
    // Independent reciprocal-space coefficients of normalized source s AOs.
    for (int gx = -8; gx <= 8; ++gx)
      for (int gy = -8; gy <= 8; ++gy)
        for (int gz = -8; gz <= 8; ++gz)
        {
          const std::array<int, 3> g{gx, gy, gz};
          double p2 = 0;
          for (int d = 0; d < 3; ++d)
          {
            const double p = 2 * std::acos(-1.) * g[d] / lattice.R(d, d) + k[d];
            p2 += p * p;
          }
          std::array<double, 2> f;
          for (int a = 0; a < 2; ++a)
          {
            const double alpha = a == 0 ? .7 : .18;
            f[a]               = std::pow(2 * alpha / std::acos(-1.), .75) * std::pow(std::acos(-1.) / alpha, 1.5) *
                std::exp(-p2 / (4 * alpha));
          }
          for (int o = 0; o < 2; ++o)
            reference[o] += std::norm(std::complex<double>((*measured->C)(o, 0)) * f[0] +
                                      std::complex<double>((*measured->C)(o, 1)) * f[1]) /
                lattice.Volume;
        }
    // A separate spatial check of the actual native finite-image evaluator.
    constexpr int grid = 10;
    SPOSet::ValueVector values(2);
    for (int x = 0; x < grid; ++x)
      for (int y = 0; y < grid; ++y)
        for (int z = 0; z < grid; ++z)
        {
          electrons.R[0] = {Real(lattice.R(0, 0) * (x + .37) / grid), Real(lattice.R(1, 1) * (y + .29) / grid),
                            Real(lattice.R(2, 2) * (z + .43) / grid)};
          electrons.update();
          measured->evaluateValue(electrons, 0, values);
          for (int o = 0; o < 2; ++o)
            native[o] += std::norm(values[o]) * lattice.Volume / (grid * grid * grid);
        }
    const double tolerance = std::is_same_v<Real, float> ? 3e-5 : 3e-10;
    for (int o = 0; o < 2; ++o)
    {
      CHECK(*norms[o].squared_norm == Approx(reference[o]).epsilon(tolerance));
      // The native radial builder uses a hard-coded 1001-point logarithmic
      // interpolant, ignoring the XML grid. Its source-approximation error is
      // distinct from the accuracy of the analytic source norm above.
      const double native_tolerance = interpolate ? 1e-4 : tolerance;
      CHECK(native[o] == Approx(reference[o]).epsilon(native_tolerance));
      CHECK(norms[o].domain == orbital_provenance::NormDomain::simulation_cell);
    }
    electrons.R[0] = {.81, .63, .44};
    electrons.update();
    measured->evaluateValue(electrons, 0, values);
    const auto first = values;
    electrons.R[0][0] += lattice.R(0, 0);
    electrons.update();
    measured->evaluateValue(electrons, 0, values);
    const std::complex<double> boundary_phase = std::polar(1., k[0] * lattice.R(0, 0));
    for (int o = 0; o < 2; ++o)
      CHECK(std::abs(std::complex<double>(values[o]) - boundary_phase * std::complex<double>(first[o])) < tolerance);
    phases[1] *= -1;
    if (interpolate)
      interpolated_basis->setPBCParams(counts, k, phases, displacements);
    else
      analytic_basis->setPBCParams(counts, k, phases, displacements);
    CHECK_THROWS_WITH(orbital_source::deriveNativeNormalization(*raw, lattice),
                      "1RDM source normalization: Gaussian image phases differ from positive Bloch convention");
    check_numerical_guard("Gaussian image phases differ from positive Bloch convention");
    phases[1] *= -1;
    displacements(1, 0) += .5;
    if (interpolate)
      interpolated_basis->setPBCParams(counts, k, phases, displacements);
    else
      analytic_basis->setPBCParams(counts, k, phases, displacements);
    CHECK_THROWS_WITH(orbital_source::deriveNativeNormalization(*raw, lattice),
                      "1RDM source normalization: Gaussian image frame differs from simulation cell");
    check_numerical_guard("Gaussian image frame differs from simulation cell");
  }
}
} // namespace qmcplusplus
