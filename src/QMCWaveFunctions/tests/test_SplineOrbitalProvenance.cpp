//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
// Copyright (c) 2026 QMCPACK developers.
//////////////////////////////////////////////////////////////////////////////////////
#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>
#include "QMCWaveFunctions/BsplineFactory/SplineOrbitalProvenance.h"
#include "QMCWaveFunctions/BsplineFactory/einspline_helper.hpp"
#include "Message/Communicate.h"
#include "hdf/hdf_archive.h"
#include "QMCWaveFunctions/OrbitalProvenance.h"

namespace qmcplusplus
{
using namespace orbital_provenance;
namespace
{
const Cell primitive{2, 0, 0, 0, 3, 0, 0, 0, 5};
const Cell supercell{8, 0, 0, 0, 3, 0, 0, 0, 5};
SplineBandConstruction band(const Position& k,
                            double a,
                            std::complex<double> square,
                            std::complex<double> phase,
                            bool two)
{
  SourceOrbital source;
  source.format        = "eshdf_plane_wave";
  source.file          = "orbitals.h5";
  source.dataset       = "/electrons/kpoint_0/spin_0/state_0/psi_g";
  source.reduced_k     = k;
  source.defining_cell = primitive;
  source.fourier_mesh  = {{8, 8, 8}};
  return {source, {a, square}, phase, two};
}
} // namespace
TEST_CASE("Spline construction distinguishes source sectors and native real ordering",
          "[wavefunction][orbital_provenance]")
{
  const auto z   = std::exp(std::complex<double>(0, .37));
  const double h = std::sqrt(.5);
  const std::vector<SplineBandConstruction> bands{band({.25, 0, 0}, 2, {0, 0}, z, true),
                                                  band({0, 0, 0}, 1, {1, 0}, {h, -h}, false)};
  const auto info = makeSplineOrbitalProvenance("folded", bands, supercell, true, false, 3);
  REQUIRE(info.functions.size() == 3);
  CHECK(*info.functions[0].normalization.squared_norm == Catch::Approx(120));
  CHECK(*info.functions[1].normalization.squared_norm == Catch::Approx(120));
  CHECK(*info.functions[2].normalization.squared_norm == Catch::Approx(60));
  CHECK_FALSE(info.functions[0].sector.reduced_k);
  CHECK_FALSE(info.functions[1].sector.reduced_k);
  REQUIRE(info.functions[2].sector.reduced_k);
  CHECK((*info.functions[2].sector.reduced_k)[0] == 0);
  CHECK(info.functions[0].storage_index == 0);
  CHECK(info.functions[1].storage_index == 0);
  CHECK(info.functions[2].storage_index == 1);
  const std::complex<double> psi = std::sqrt(2.0) * std::exp(std::complex<double>(0, .61));
  auto native                    = [&](int index) {
    std::complex<double> value{};
    for (auto term : info.functions[index].expansion)
      value += term.coefficient * (info.sources[term.source].conjugated ? std::conj(psi) : psi);
    return value;
  };
  CHECK(std::abs(native(0) - (z * psi).real()) < 1e-14);
  CHECK(std::abs(native(1) - (z * psi).imag()) < 1e-14);
  CHECK(info.sources[0].file == "orbitals.h5");
  CHECK(info.sources[1].conjugated);
  CHECK(info.sources[0].fourier_mesh == std::optional<std::array<int, 3>>{{8, 8, 8}});
  const auto partial = makeSplineOrbitalProvenance("partial", bands, supercell, true, false, 1);
  CHECK(partial.functions.size() == 1);
  CHECK(partial.sources.size() == 2);
  auto reversed = bands;
  std::reverse(reversed.begin(), reversed.end());
  CHECK_THROWS_AS(makeSplineOrbitalProvenance("bad", reversed, supercell, true, false, 3), std::invalid_argument);
}
TEST_CASE("Complex spline normalization retains phase and an explicit primitive frame",
          "[wavefunction][orbital_provenance]")
{
  const auto z = std::exp(std::complex<double>(0, .37));
  const std::vector<SplineBandConstruction> bands{band({.25, 0, 0}, 2, {0, 0}, z, false)};
  const auto info = makeSplineOrbitalProvenance("complex", bands, supercell, true, true, 1);
  CHECK(*info.functions[0].normalization.squared_norm == Catch::Approx(240));
  REQUIRE(info.functions[0].sector.reduced_k);
  CHECK((*info.functions[0].sector.reduced_k)[0] == .25);
  CHECK(info.functions[0].sector.cell == primitive);
  CHECK(info.functions[0].complex_valued);
  CHECK(std::abs(info.functions[0].expansion[0].coefficient - z) < 1e-15);
  const auto open = makeSplineOrbitalProvenance("open", bands, supercell, false, true, 1);
  CHECK_FALSE(open.functions[0].normalization.squared_norm);
}
TEST_CASE("Native unpack and provenance use identical even-mesh truncation", "[wavefunction][orbital_provenance]")
{
  const TinyVector<int, 3> mesh{4, 5, 6};
  std::vector<TinyVector<int, 3>> g{{0, 0, 0}, {1, 0, 0}, {2, 0, 0}, {-2, 0, 0}};
  Vector<std::complex<double>> coefficients(4);
  coefficients[0] = 1;
  coefficients[1] = .5;
  coefficients[2] = 7;
  coefficients[3] = 2;
  Array<std::complex<double>, 3> packed(4, 5, 6);
  unpack4fftw(coefficients, g, mesh, packed);
  double retained = 0;
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 5; ++j)
      for (int k = 0; k < 6; ++k)
        retained += std::norm(packed(i, j, k));
  CHECK(retained == Catch::Approx(5.25));
  FourierMeshBounds bounds({4, 5, 6});
  CHECK(bounds.contains(TinyVector<int, 3>{-2, -2, -3}));
  CHECK(bounds.contains(TinyVector<int, 3>{1, 2, 2}));
  CHECK_FALSE(bounds.contains(TinyVector<int, 3>{2, 0, 0}));
  CHECK_FALSE(bounds.contains(TinyVector<int, 3>{0, 0, 3}));
  CHECK_THROWS_AS(FourierMeshBounds({4, 0, 6}), std::invalid_argument);
}
TEST_CASE("Spline metric cache round trip retains norms and construction phases", "[wavefunction][orbital_provenance]")
{
  if (OHMMS::Controller->rank() != 0)
    return;
  SplineConstructionData data(2);
  const auto z = std::exp(std::complex<double>(0, .37));
  data.record(0, {1, std::complex<double>{1, 0}}, z);
  data.record(1, {2, std::complex<double>{0, 0}}, {1, 0});
  REQUIRE(data.valid(2));
  hdf_archive archive;
  REQUIRE(archive.create("spline_metric_cache.h5"));
  int schema = SplineConstructionData::schema_version;
  archive.write(schema, "orbital_metric_schema");
  archive.write(data.values, "orbital_metric_values");
  archive.close();
  SplineConstructionData restored(2);
  REQUIRE(archive.open("spline_metric_cache.h5"));
  REQUIRE(archive.readEntry(schema, "orbital_metric_schema"));
  REQUIRE(archive.readEntry(restored.values, "orbital_metric_values"));
  CHECK(schema == SplineConstructionData::schema_version);
  CHECK(restored.valid(2));
  CHECK(restored.values == data.values);
  CHECK_FALSE(restored.valid(3));
  restored.values[0] = -1;
  CHECK_FALSE(restored.valid(2));
  restored           = data;
  restored.values[3] = 2;
  CHECK_FALSE(restored.valid(2));
  CHECK_THROWS_AS(data.record(2, {1, std::nullopt}, {1, 0}), std::out_of_range);
}

TEST_CASE("Balanced orthogonal spline components retain a finite unit construction phase",
          "[wavefunction][spline_phase_normalization]")
{
  using Complex = std::complex<double>;
  Array<Complex, 3> values(4, 1, 1);
  const Complex source[]{Complex(1, 0), Complex(0, 1), Complex(-1, 0), Complex(0, -1)};
  for (int i = 0; i < 4; ++i)
    values(i, 0, 0) = source[i];
  Array<double, 3> real(4, 1, 1), imag(4, 1, 1);
  double pr = 0, pi = 0;
  fix_phase_rotate_c2c(values, real, imag, TinyVector<double, 3>{0, 0, 0}, pr, pi);
  REQUIRE(orbital_provenance::finite(pr));
  REQUIRE(orbital_provenance::finite(pi));
  CHECK(pr * pr + pi * pi == Catch::Approx(1));
  for (int i = 0; i < 4; ++i)
    CHECK(std::abs(Complex(real(i, 0, 0), imag(i, 0, 0)) - Complex(pr, pi) * source[i]) < 1e-14);
  fix_phase_rotate_c2r(values, real, TinyVector<double, 3>{0, 0, 0}, pr, pi);
  REQUIRE(orbital_provenance::finite(pr));
  REQUIRE(orbital_provenance::finite(pi));
  double norm = 0;
  for (int i = 0; i < 4; ++i)
    norm += real(i, 0, 0) * real(i, 0, 0) / 4;
  CHECK(norm == Catch::Approx(.5));
}
TEST_CASE("Real spline source retains the existing balanced construction factor",
          "[wavefunction][spline_phase_normalization]")
{
  Array<std::complex<double>, 3> values(4, 1, 1);
  values = std::complex<double>(1, 0);
  Array<double, 3> real(4, 1, 1);
  double pr = 0, pi = 0;
  fix_phase_rotate_c2r(values, real, TinyVector<double, 3>{0, 0, 0}, pr, pi);
  CHECK(pr == Catch::Approx(std::sqrt(.5)));
  CHECK(pi == Catch::Approx(-std::sqrt(.5)));
  for (int i = 0; i < 4; ++i)
    CHECK(real(i, 0, 0) == Catch::Approx(std::sqrt(.5)));
}
} // namespace qmcplusplus
