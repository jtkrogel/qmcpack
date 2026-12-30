//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
// Copyright (c) 2026 QMCPACK developers.
//////////////////////////////////////////////////////////////////////////////////////
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_approx.hpp>
#include "Configuration.h"
#include "QMCWaveFunctions/BsplineFactory/SplineSourceMetrics.h"
#include "OneBodyDensityMatrixBasis.h"
#include "QMCWaveFunctions/BsplineFactory/SplineOrbitalProvenance.h"
#include "einspline/bspline_create.h"
#include "spline2/MultiBspline.hpp"
#include "spline2/MultiBsplineSetter.hpp"

namespace qmcplusplus
{
TEMPLATE_TEST_CASE("1RDM coefficient norms match independently evaluated cubic splines",
                   "[estimators][obdm_source_norm]",
                   float,
                   double)
{
  for (const std::array<int, 3> mesh : {std::array<int, 3>{3, 4, 5}, std::array<int, 3>{4, 3, 2}})
    for (const std::array<bool, 3> anti :
         {std::array<bool, 3>{false, false, false}, std::array<bool, 3>{true, false, true}})
    {
      Ugrid grids[3]{};
      BCtype_d boundary[3]{};
      for (int d = 0; d < 3; ++d)
      {
        grids[d].start    = 0;
        grids[d].end      = 1;
        grids[d].num      = mesh[d];
        boundary[d].lCode = boundary[d].rCode = anti[d] ? ANTIPERIODIC : PERIODIC;
      }
      MultiBspline<TestType> native(grids, boundary, 4);
      const auto* table = native.getSplinePtr();
      REQUIRE(table);
      const int points = mesh[0] * mesh[1] * mesh[2];
      std::vector<double> data(points);
      for (int slot = 0; slot < 4; ++slot)
      {
        for (int point = 0; point < points; ++point)
          data[point] = .3 * (slot + 1) + std::sin((.17 + .03 * slot) * (point + 1));
        auto* single =
            create_UBspline_3d_d(grids[0], grids[1], grids[2], boundary[0], boundary[1], boundary[2], data.data());
        REQUIRE(single);
        {
          MultiBsplineSetter<TestType> setter(native, 4);
          setter.setOneSpline(*single, slot);
        }
        destroy_Bspline(single);
      }
      const std::array<std::size_t, 3> strides{std::size_t(table->x_stride), std::size_t(table->y_stride),
                                               std::size_t(table->z_stride)};
      constexpr double volume = 33.7;
      const auto real    = orbital_source::cubicSplineSquaredNorms(table->coefs, mesh, strides, 4, 1, anti, volume);
      const auto complex = orbital_source::cubicSplineSquaredNorms(table->coefs, mesh, strides, 2, 2, anti, volume);
      constexpr double nodes[]{-.9602898564975363, -.7966664774136267, -.5255324099163290, -.1834346424956498,
                               .1834346424956498,  .5255324099163290,  .7966664774136267,  .9602898564975363};
      constexpr double weights[]{.1012285362903763, .2223810344533745, .3137066458778873, .3626837833783620,
                                 .3626837833783620, .3137066458778873, .2223810344533745, .1012285362903763};
      std::array<long double, 4> reference{};
      Vector<double, aligned_allocator<double>> values(getAlignedSize<double>(4));
      for (int x = 0; x < mesh[0]; ++x)
        for (int y = 0; y < mesh[1]; ++y)
          for (int z = 0; z < mesh[2]; ++z)
            for (int a = 0; a < 8; ++a)
              for (int b = 0; b < 8; ++b)
                for (int c = 0; c < 8; ++c)
                {
                  native.evaluate_v(TinyVector<double, 3>{(x + .5 * (1 + nodes[a])) / mesh[0],
                                                          (y + .5 * (1 + nodes[b])) / mesh[1],
                                                          (z + .5 * (1 + nodes[c])) / mesh[2]},
                                    values);
                  const double weight = volume * weights[a] * weights[b] * weights[c] / (8 * points);
                  for (int slot = 0; slot < 4; ++slot)
                    reference[slot] += double(values[slot]) * values[slot] * weight;
                }
      const double tolerance = std::is_same_v<TestType, float> ? 2e-6 : 3e-12;
      for (int slot = 0; slot < 4; ++slot)
        CHECK(real[slot] == Catch::Approx(double(reference[slot])).epsilon(tolerance));
      CHECK(complex[0] == Catch::Approx(double(reference[0] + reference[1])).epsilon(tolerance));
      CHECK(complex[1] == Catch::Approx(double(reference[2] + reference[3])).epsilon(tolerance));
    }
}
TEST_CASE("1RDM coefficient mass weights preserve a constant and reject invalid views",
          "[estimators][obdm_source_norm]")
{
  constexpr auto weights = orbital_source::detail::cubicMassWeights();
  CHECK(weights[0] + 2 * (weights[1] + weights[2] + weights[3]) == Catch::Approx(1));
  std::vector<double> coefficients(4 * 4 * 4, 2.5);
  const std::array<int, 3> mesh{1, 1, 1};
  const std::array<std::size_t, 3> strides{16, 4, 1};
  auto norms =
      orbital_source::cubicSplineSquaredNorms(coefficients.data(), mesh, strides, 1, 1, {false, false, false}, 8);
  CHECK(norms[0] == Catch::Approx(50));
  CHECK_THROWS_AS(orbital_source::cubicSplineSquaredNorms(coefficients.data(), mesh, strides, 2, 1,
                                                          {false, false, false}, 8),
                  std::invalid_argument);
  coefficients[0] = std::numeric_limits<double>::quiet_NaN();
  CHECK_THROWS_AS(orbital_source::cubicSplineSquaredNorms(coefficients.data(), mesh, strides, 1, 1,
                                                          {false, false, false}, 8),
                  std::invalid_argument);
}
} // namespace qmcplusplus

namespace qmcplusplus
{
TEST_CASE("1RDM real spline pair reconstructs the file orbital and derived conjugate", "[estimators][obdm_basis]")
{
  const orbital_provenance::Cell cell{{4, 0, 0, 0, 3, 0, 0, 0, 2}};
  SplineBandConstruction band;
  band.source.format        = "eshdf_plane_wave";
  band.source.file          = "explicit_source.h5";
  band.source.dataset       = "/electrons/kpoint_3/spin_0/state_7/psi_g";
  band.source.band          = 7;
  band.source.kpoint        = 3;
  band.source.spin          = 0;
  band.source.reduced_k     = orbital_provenance::Position{{.25, 0, 0}};
  band.source.defining_cell = cell;
  band.moments              = {4, std::complex<double>{0, 0}};
  band.phase                = std::polar(1., .37);
  band.two_copies           = true;
  const auto native         = makeSplineOrbitalProvenance("chosen", {band}, cell, true, false, 2);
  std::vector<orbital_provenance::Normalization> norms;
  for (const auto& function : native.functions)
    norms.push_back(function.normalization);
  const obdm::BasisConstruction construction(native, norms);
  REQUIRE(construction.reconstructed());
  CHECK(construction.requiresComplex());
  REQUIRE(construction.logical().functions.size() == 2);
  CHECK(construction.roles()[1] == "derived_conjugate");
  CHECK(*construction.logical().functions[0].normalization.squared_norm == Catch::Approx(96));
  CHECK((*construction.logical().functions[1].sector.reduced_k == orbital_provenance::Position{{-.25, 0, 0}}));
  // The partner refers to conjugation of the SAME exported band, not an
  // independently exported band at minus k.
  const auto source = construction.logical().functions[1].expansion.front().source;
  CHECK(construction.logical().sources[source].dataset == band.source.dataset);
  CHECK(construction.logical().sources[source].conjugated);
  for (double angle : {-.91, .13, 1.6, 3.72})
  {
    const auto file_value = std::polar(2., angle);
    const auto evaluated  = band.phase * file_value;
    const std::vector<double> real_contributors{evaluated.real(), evaluated.imag()};
    CHECK(std::abs(construction.evaluate(0, real_contributors) - file_value) < 1e-12);
    CHECK(std::abs(construction.evaluate(1, real_contributors) - std::conj(file_value)) < 1e-12);
  }
  const auto row = construction.normalizedRow(0, 1 / std::sqrt(96.));
  REQUIRE(row.size() == 2);
  CHECK(std::abs(row[0].coefficient - std::conj(band.phase) / std::sqrt(2.)) < 1e-12);
  CHECK(std::abs(row[1].coefficient - std::complex<double>(0, 1) * std::conj(band.phase) / std::sqrt(2.)) < 1e-12);

  auto permuted = native;
  std::swap(permuted.functions[0], permuted.functions[1]);
  const obdm::BasisConstruction reversed(permuted, norms);
  const auto value     = std::polar(2., -.51);
  const auto evaluated = band.phase * value;
  const std::vector<double> reversed_values{evaluated.imag(), evaluated.real()};
  CHECK(std::abs(reversed.evaluate(0, reversed_values) - value) < 1e-12);
  CHECK(std::abs(reversed.evaluate(1, reversed_values) - std::conj(value)) < 1e-12);

  auto single = native;
  single.functions.resize(1);
  CHECK_THROWS_AS(obdm::BasisConstruction(single, {norms.front()}), std::runtime_error);
  // An explicitly real, single-function basis still has one untransformed axis.
  single = OrbitalProvenance{};
  orbital_provenance::Function real_function;
  real_function.sposet      = "explicit_real";
  real_function.local_index = 0;
  single.functions.push_back(real_function);
  const obdm::BasisConstruction selected_single(single, {norms.front()});
  CHECK_FALSE(selected_single.reconstructed());
  CHECK_FALSE(selected_single.requiresComplex());
  CHECK(selected_single.logical().functions.size() == 1);
  CHECK(selected_single.evaluate(0, std::vector<double>{.61}) == std::complex<double>(.61, 0));

  const obdm::BasisConstruction source_only(native, norms, {0});
  CHECK(source_only.requiresComplex());
  CHECK(source_only.contributors().functions.size() == 2);
  REQUIRE(source_only.logical().functions.size() == 1);
  CHECK(source_only.roles().front() == "source_orbital");
  const std::complex<double> source_value = std::polar(2., .29);
  const auto native_value                 = band.phase * source_value;
  CHECK(std::abs(source_only.evaluate(0, std::vector<double>{native_value.real(), native_value.imag()}) -
                 source_value) < 1e-12);
  auto truncated = native;
  truncated.functions.resize(1);
  auto partner = obdm::BasisConstruction::omittedImaginaryPartner(truncated, truncated.functions.front());
  REQUIRE(partner);
  truncated.functions.push_back(*partner);
  const obdm::BasisConstruction completed(truncated, norms, {0});
  REQUIRE(completed.logical().functions.size() == 1);
  CHECK(std::abs(completed.evaluate(0, std::vector<double>{native_value.real(), native_value.imag()}) - source_value) <
        1e-12);
  CHECK_THROWS_AS(obdm::BasisConstruction(native, norms, {0, 0}), std::invalid_argument);

  auto zero_norm            = norms;
  zero_norm[1].squared_norm = 0;
  CHECK_THROWS_AS(obdm::BasisConstruction(native, zero_norm), std::runtime_error);
}

TEST_CASE("1RDM self-conjugate real splines retain the input complex phase", "[estimators][obdm_basis]")
{
  using namespace orbital_provenance;
  const Cell cell{{4, 0, 0, 0, 3, 0, 0, 0, 2}};
  for (double k : {0., .5})
    for (double source_phase : {0., .41, -1.2, 1.5707963267948966})
      for (double construction_phase : {.37, -.29})
      {
        SplineBandConstruction band;
        band.source.format        = "eshdf_plane_wave";
        band.source.file          = "selected_gamma.h5";
        band.source.dataset       = "/electrons/kpoint_0/spin_0/state_2/psi_g";
        band.source.reduced_k     = Position{{k, 0, 0}};
        band.source.defining_cell = cell;
        band.phase                = std::polar(1., construction_phase);
        band.moments              = {4., std::polar(4., 2 * source_phase)};
        const auto native         = makeSplineOrbitalProvenance("input_phase", {band}, cell, true, false, 1);
        const obdm::BasisConstruction construction(native, {native.functions.front().normalization});
        REQUIRE(construction.logical().functions.size() == 1);
        REQUIRE(construction.row(0).size() == 1);
        CHECK(construction.roles()[0] == "source_orbital");
        CHECK(*construction.logical().functions[0].normalization.squared_norm == Catch::Approx(96));
        CHECK(construction.requiresComplex() == (std::abs(std::sin(source_phase)) > 1e-10));
        const auto& expansion = construction.logical().functions[0].expansion;
        REQUIRE(expansion.size() == 1);
        CHECK_FALSE(construction.logical().sources[expansion[0].source].conjugated);
        for (double real_value : {-1.7, .2, 2.1})
        {
          const auto input_value = std::polar(1., source_phase) * real_value;
          const auto contributor = (band.phase * input_value).real();
          CHECK(std::abs(construction.evaluate(0, std::vector<double>{contributor}) - input_value) < 1e-12);
        }
        const auto conjugate_moment = native.sources[1].square_per_volume;
        REQUIRE(conjugate_moment);
        CHECK(std::abs(*conjugate_moment - std::conj(*band.moments.square_per_volume)) < 1e-12);
      }
  SplineBandConstruction band;
  band.source.format        = "eshdf_plane_wave";
  band.source.reduced_k     = Position{{0, 0, 0}};
  band.source.defining_cell = cell;
  band.phase                = {1, 0};
  band.moments              = {4., std::complex<double>{1., 0}};
  const auto independent    = makeSplineOrbitalProvenance("independent", {band}, cell, true, false, 1);
  CHECK_THROWS_AS(obdm::BasisConstruction(independent, {independent.functions[0].normalization}), std::runtime_error);
  auto recovered = independent;
  auto imaginary = obdm::BasisConstruction::independentImaginaryPartner(independent, independent.functions.front());
  REQUIRE(imaginary);
  CHECK(imaginary->measurement_auxiliary);
  CHECK(imaginary->local_index == -1);
  auto imaginary_norm         = independent.functions[0].normalization;
  imaginary_norm.squared_norm = 96 - *imaginary_norm.squared_norm;
  imaginary->normalization    = imaginary_norm;
  recovered.functions.push_back(*imaginary);
  const obdm::BasisConstruction complete(recovered, {independent.functions[0].normalization, imaginary_norm}, {0});
  CHECK(complete.logical().functions.size() == 1);
  CHECK(*complete.logical().functions[0].normalization.squared_norm == Catch::Approx(96));
  CHECK(std::abs(complete.evaluate(0, std::vector<double>{1.2, -.7}) - std::complex<double>(1.2, -.7)) < 1e-12);
  auto missing = independent;
  for (auto& source : missing.sources)
    source.square_per_volume.reset();
  CHECK_THROWS_AS(obdm::BasisConstruction(missing, {missing.functions[0].normalization}), std::runtime_error);
}

TEST_CASE("1RDM direct complex splines undo only their internal construction phase", "[estimators][obdm_basis]")
{
  using namespace orbital_provenance;
  const Cell cell{{4, 0, 0, 0, 3, 0, 0, 0, 2}};
  SplineBandConstruction band;
  band.source.format        = "eshdf_plane_wave";
  band.source.reduced_k     = Position{{.25, 0, 0}};
  band.source.defining_cell = cell;
  band.phase                = std::polar(.7, .37);
  band.moments              = {4., std::nullopt};
  const auto native         = makeSplineOrbitalProvenance("selected", {band}, cell, true, true, 1);
  const obdm::BasisConstruction construction(native, {native.functions[0].normalization});
  REQUIRE(construction.logical().functions.size() == 1);
  CHECK(*construction.logical().functions[0].normalization.squared_norm == Catch::Approx(96));
  CHECK(construction.logical().functions[0].expansion[0].coefficient == std::complex<double>(1, 0));
  for (double phase : {-.61, 0., 1.2})
  {
    const auto input = std::polar(1.7, phase);
    CHECK(std::abs(construction.evaluate(0, std::vector<std::complex<double>>{band.phase * input}) - input) < 1e-12);
  }
}


TEST_CASE("1RDM source conjugation retains tiny independent components", "[estimators][obdm_basis]")
{
  using Complex  = std::complex<double>;
  using Position = orbital_provenance::Position;
  const std::array<int, 3> mesh{8, 8, 8};
  const std::vector<std::array<int, 3>> vectors{{0, 0, 0}, {1, 0, 0}, {-1, 0, 0}};
  for (double angle : {0., .41, -1.2, 1.5707963267948966})
  {
    const auto phase = std::polar(1., angle);
    std::vector<Complex> real{phase * .7, phase * Complex(.3, -.2), phase * Complex(.3, .2)};
    CHECK(orbital_source::sourceIsRealUpToPhase(vectors, real, mesh, Position{0, 0, 0}));
  }
  for (double small : {2e-8, 1e-20})
  {
    std::vector<Complex> independent{{1, 0}, {0, small}, {0, small}};
    const double A = 1 + 2 * small * small;
    const double B = 1 - 2 * small * small;
    CHECK(std::abs(A - B) < 1e-10 * A); // moments alone cannot decide
    CHECK_FALSE(orbital_source::sourceIsRealUpToPhase(vectors, independent, mesh, Position{0, 0, 0}));
  }
  const std::vector<std::array<int, 3>> half_vectors{{0, 0, 0}, {-1, 0, 0}};
  for (const auto& coefficients : {std::vector<Complex>{{1, 0}, {1, 0}}, std::vector<Complex>{{0, .7}, {0, -.7}}})
    CHECK(orbital_source::sourceIsRealUpToPhase(half_vectors, coefficients, mesh, Position{.5, 0, 0}));
  CHECK_FALSE(orbital_source::sourceIsRealUpToPhase(half_vectors, std::vector<Complex>{{1, 0}, {0, 1}}, mesh,
                                                    Position{0, 0, 0}));
  CHECK_FALSE(orbital_source::sourceIsRealUpToPhase(half_vectors, std::vector<Complex>{{1, 0}, {1, 0}}, mesh,
                                                    Position{.25, 0, 0}));
  // Follow native even-mesh Nyquist filtering and conjugation exactly.
  CHECK(orbital_source::sourceIsRealUpToPhase(std::vector<std::array<int, 3>>{{0, 0, 0}, {4, 0, 0}},
                                              std::vector<Complex>{{1, 0}, {0, 3}}, mesh, Position{0, 0, 0}));
  CHECK(orbital_source::sourceIsRealUpToPhase(std::vector<std::array<int, 3>>{{-4, 0, 0}},
                                              std::vector<Complex>{{.3, .2}}, mesh, Position{0, 0, 0}));
  CHECK_THROWS_AS(orbital_source::sourceIsRealUpToPhase(vectors, std::vector<Complex>(3, {0, 0}), mesh,
                                                        Position{0, 0, 0}),
                  std::invalid_argument);
}

} // namespace qmcplusplus
