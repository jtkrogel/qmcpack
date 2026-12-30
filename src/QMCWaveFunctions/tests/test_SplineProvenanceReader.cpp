//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
// Copyright (c) 2026 QMCPACK developers.
//////////////////////////////////////////////////////////////////////////////////////
#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>
#include <filesystem>
#include <cstdlib>
#include "Message/CommOperators.h"
#include "Message/Communicate.h"
#include "QMCWaveFunctions/BsplineFactory/SplineSetReader.h"
#include "io/hdf/hdf_archive.h"

namespace qmcplusplus
{
namespace
{
class SourceFixture
{
  std::filesystem::path directory_;

public:
  SourceFixture()
  {
    auto name = (std::filesystem::temp_directory_path() / "qmcpack-spline-source-XXXXXX").string();
    if (!::mkdtemp(name.data()))
      throw std::runtime_error("Cannot create spline source fixture");
    directory_ = name;
  }
  ~SourceFixture()
  {
    std::error_code ec;
    std::filesystem::remove_all(directory_, ec);
  }
  const auto& directory() const { return directory_; }
  std::string input(bool cosine) const { return (directory_ / (cosine ? "cos.h5" : "constant.h5")).string(); }
#ifdef QMC_COMPLEX
  std::string crossKInput() const { return (directory_ / "cross-k.h5").string(); }

  void writeCrossK()
  {
    hdf_archive archive;
    if (!archive.create(crossKInput()))
      throw std::runtime_error("Cannot create cross-k spline source fixture");
    archive.push("electrons");
    for (int k = 0; k < 2; ++k)
    {
      archive.push("kpoint_" + std::to_string(k));
      archive.push("spin_0");
      archive.push("state_0");
      Vector<std::complex<double>> coefficients(2);
      coefficients[0] = k == 0 ? std::complex<double>(1, 0) : std::complex<double>(0, 0);
      coefficients[1] = k == 0 ? std::complex<double>(0, 0) : std::complex<double>(.6, .8);
      archive.write(coefficients, "psi_g");
      archive.pop();
      archive.pop();
      archive.pop();
    }
  }
#endif

  void write(bool cosine)
  {
    hdf_archive archive;
    if (!archive.create(input(cosine)))
      throw std::runtime_error("Cannot create source HDF fixture");
    archive.push("electrons");
    archive.push("kpoint_0");
    archive.push("spin_0");
    archive.push("state_0");
    Vector<std::complex<double>> coefficients(cosine ? 2 : 1);
    if (cosine)
      coefficients[0] = coefficients[1] = std::sqrt(.5);
    else
      coefficients[0] = 1;
    archive.write(coefficients, "psi_g");
  }
};

// Independent integration of the *evaluated* SPO, rather than its source coefficients.
// Eight-point Gauss integrates each squared cubic exactly; the fixture has no y/z dependence.
double evaluatedSquaredNorm(SPOSet& spo, ParticleSet& electrons)
{
  constexpr double nodes[]{-.9602898564975363, -.7966664774136267, -.5255324099163290, -.1834346424956498,
                           .1834346424956498,  .5255324099163290,  .7966664774136267,  .9602898564975363};
  constexpr double weights[]{.1012285362903763, .2223810344533745, .3137066458778873, .3626837833783620,
                             .3626837833783620, .3137066458778873, .2223810344533745, .1012285362903763};
  SPOSet::ValueVector values(1);
  double integral = 0;
  for (int cell = 0; cell < 4; ++cell)
    for (int node = 0; node < 8; ++node)
    {
      electrons.R[0] = {QMCTraits::RealType(cell + .5 * (1 + nodes[node])), .73, 1.17};
      spo.evaluateValue(electrons, 0, values);
      integral += weights[node] * std::norm(std::complex<double>(values[0])) / 8;
    }
  return 64 * integral;
}
} // namespace

TEST_CASE("Spline reader derives native norms and uniformly validates cached construction",
          "[wavefunction][spline_source]")
{
  auto& world = *OHMMS::Controller;
  std::unique_ptr<SourceFixture> fixture;
  int failures = 0;
  try
  {
    fixture = std::make_unique<SourceFixture>();
    fixture->write(false);
    fixture->write(true);
  }
  catch (const std::exception& error)
  {
    failures = 1;
    WARN(error.what());
  }
  world.allreduce(failures);
  REQUIRE(failures == 0);

  Lattice lattice;
  lattice.R.diagonal(4.0);
  lattice.BoxBConds = 1;
  lattice.reset();
  SimulationCell cell(lattice);
  ParticleSet electrons(cell);
  electrons.create({1});
  EinsplineSetBuilder::PSetMap psets;
  EinsplineSetBuilder builder(electrons, psets, world, nullptr);
  builder.PrimCell = lattice;
  builder.TileMatrix.diagonal(1);
  builder.MeshSize         = {4, 4, 4};
  builder.primcell_kpoints = {{0, 0, 0}};
  builder.Gvecs            = {{{0, 0, 0}}};
  builder.H5FileName       = fixture->input(false);
  builder.states.resize(1);
  builder.FullBands.resize(1);
  builder.FullBands[0]                 = std::make_unique<std::vector<BandInfo>>(1);
  (*builder.FullBands[0])[0].BandIndex = 0;
  (*builder.FullBands[0])[0].Energy    = 0;
#ifdef MIXED_PRECISION
  using Storage              = float;
  constexpr double tolerance = 2e-6;
#else
  using Storage              = double;
  constexpr double tolerance = 2e-12;
#endif
#ifdef QMC_COMPLEX
  constexpr bool duplex          = true;
  constexpr double constant_norm = 64;
  constexpr double cosine_norm   = 64 * 34.0 / 35;
#else
  constexpr bool duplex          = false;
  constexpr double constant_norm = 32;
  constexpr double cosine_norm   = 64 * 17.0 / 35;
#endif
  SplineSetReader<Storage> reader(&builder, duplex);
  const std::string xml = "<sposet gpu='no' save_coefs='yes'/>";
  xmlDocPtr document    = xmlReadMemory(xml.c_str(), xml.size(), "sposet.xml", nullptr, 0);
  REQUIRE(document);
  reader.setCommon(xmlDocGetRootElement(document));
  xmlFreeDoc(document);
  reader.setRotate(false);
  BsplineReader& base    = reader;
  const std::string name = (fixture->directory() / "selected").string();
  const SplineMemDistribution distribution{1, 1, 1};
  auto check = [&](bool cached, std::optional<double> expected_norm) {
    auto spo = base.create_spline_set(name, 0, distribution, std::size_t(1));
    CHECK(reader.wasCacheRestored() == cached);
    const auto info = spo->getOrbitalProvenance();
    REQUIRE(info);
    REQUIRE(info->functions.size() == 1);
    REQUIRE(info->functions[0].normalization.squared_norm);
    const auto& normalization = info->functions[0].normalization;
    if (expected_norm)
      CHECK(*normalization.squared_norm == Catch::Approx(*expected_norm).epsilon(tolerance));
    const double evaluated = evaluatedSquaredNorm(*spo, electrons);
    CHECK(evaluated == Catch::Approx(*normalization.squared_norm).epsilon(tolerance));
    if (expected_norm)
      CHECK(evaluated == Catch::Approx(*expected_norm).epsilon(tolerance));
    CHECK(evaluated * std::pow(normalization.factor(), 2) == Catch::Approx(1).epsilon(tolerance));
    CHECK(info->sources[0].file == std::filesystem::absolute(builder.H5FileName).string());
    CHECK(info->sources[0].dataset == "/electrons/kpoint_0/spin_0/state_0/psi_g");
    auto clone = spo->makeClone();
    CHECK(clone->getOrbitalProvenance() == info);
    spo->storeParamsBeforeRotation();
    SPOSet::ValueMatrix rotation(1, 1);
    rotation(0, 0) = -1;
    spo->applyRotation(rotation, true);
    const auto rotated = spo->getOrbitalProvenance();
    REQUIRE(rotated);
    CHECK(clone->getOrbitalProvenance() == rotated);
    CHECK_FALSE(rotated->functions[0].normalization.squared_norm);
    CHECK(rotated->functions[0].storage_index == -1);
    REQUIRE(rotated->functions[0].expansion.size() == info->functions[0].expansion.size());
    for (const auto& term : rotated->functions[0].expansion)
    {
      const auto& original = info->functions[0].expansion;
      const auto match     = std::find_if(original.begin(), original.end(),
                                          [&](const auto& source) { return source.source == term.source; });
      REQUIRE(match != original.end());
      CHECK(term.coefficient == -match->coefficient);
    }
    spo->applyRotation(rotation, false);
    const auto twice = spo->getOrbitalProvenance();
    REQUIRE(twice->functions[0].expansion.size() == rotated->functions[0].expansion.size());
    for (std::size_t i = 0; i < twice->functions[0].expansion.size(); ++i)
      CHECK(twice->functions[0].expansion[i].coefficient == -rotated->functions[0].expansion[i].coefficient);
    spo->applyRotation(rotation, true);
    CHECK(spo->getOrbitalProvenance()->functions[0].expansion.front().coefficient ==
          twice->functions[0].expansion.front().coefficient);
    CHECK(info->functions[0].normalization.squared_norm.has_value());
  };
  check(false, constant_norm);
  check(true, constant_norm);
  // A cache that passes the filename/class lookup but fails metadata validation must
  // take the fresh branch on every MPI rank, and be replaced with the current schema.
  failures = 0;
  if (world.rank() == 0)
    try
    {
      int modified = 0;
      for (const auto& entry : std::filesystem::directory_iterator(fixture->directory()))
        if (entry.path().string().find(".g4x4x4.h5") != std::string::npos)
        {
          hdf_archive archive;
          if (!archive.open(entry.path(), H5F_ACC_RDWR))
            throw std::runtime_error("Cannot edit spline cache");
          int old_schema = 0;
          archive.write(old_schema, "orbital_metric_schema");
          ++modified;
        }
      if (modified != 1)
        throw std::runtime_error("Expected exactly one fixture cache");
    }
    catch (const std::exception& error)
    {
      failures = 1;
      WARN(error.what());
    }
  world.allreduce(failures);
  REQUIRE(failures == 0);
  world.barrier();
  check(false, constant_norm);
  check(true, constant_norm);
  // Same cache name and band index, different source. Do not attach the new source
  // manifest/norm to coefficients restored from the earlier source.
  builder.H5FileName = fixture->input(true);
  builder.Gvecs      = {{{1, 0, 0}, {-1, 0, 0}}};
  check(false, cosine_norm);
  check(true, cosine_norm);
  // A real half-twist is interpolated with anti-periodic boundary conditions,
  // whereas the complex build interpolates the periodic part and applies Bloch phase.
  builder.primcell_kpoints = {{.5, 0, 0}};
  builder.Gvecs            = {{{0, 0, 0}, {-1, 0, 0}}};
  check(false, std::nullopt);
  check(true, std::nullopt);
}
#ifdef QMC_COMPLEX
TEST_CASE("Rotated spline provenance reconstructs native cross-k values", "[wavefunction][spline_source]")
{
  auto& world = *OHMMS::Controller;
  std::unique_ptr<SourceFixture> fixture;
  int failures = 0;
  try
  {
    fixture = std::make_unique<SourceFixture>();
    fixture->writeCrossK();
  }
  catch (const std::exception& error)
  {
    WARN(error.what());
    failures = 1;
  }
  world.allreduce(failures);
  REQUIRE(failures == 0);

  Lattice primitive;
  primitive.R.diagonal(4.0);
  primitive.BoxBConds = 1;
  primitive.reset();
  Lattice simulation = primitive;
  simulation.R(0, 0) *= 4;
  simulation.reset();
  SimulationCell cell(simulation);
  ParticleSet electrons(cell);
  electrons.create({1});
  EinsplineSetBuilder::PSetMap psets;
  EinsplineSetBuilder builder(electrons, psets, world, nullptr);
  builder.PrimCell = primitive;
  builder.TileMatrix.diagonal(1);
  builder.TileMatrix(0, 0) = 4;
  builder.MeshSize         = {8, 8, 8};
  builder.primcell_kpoints = {{0, 0, 0}, {.25, 0, 0}};
  builder.Gvecs            = {{{0, 0, 0}, {1, 0, 0}}};
  builder.H5FileName       = fixture->crossKInput();
  builder.states.resize(1);
  builder.FullBands.resize(1);
  builder.FullBands[0] = std::make_unique<std::vector<BandInfo>>(2);
  for (int i = 0; i < 2; ++i)
  {
    auto& band      = (*builder.FullBands[0])[i];
    band.TwistIndex = i;
    band.BandIndex  = 0;
    band.Energy     = i;
  }
#ifdef MIXED_PRECISION
  using Storage              = float;
  constexpr double tolerance = 3e-6;
#else
  using Storage              = double;
  constexpr double tolerance = 3e-12;
#endif
  SplineSetReader<Storage> reader(&builder, true);
  const std::string xml = "<sposet gpu='no' save_coefs='no'/>";
  xmlDocPtr document    = xmlReadMemory(xml.c_str(), xml.size(), "sposet.xml", nullptr, 0);
  REQUIRE(document);
  reader.setCommon(xmlDocGetRootElement(document));
  xmlFreeDoc(document);
  reader.setRotate(false);
  BsplineReader& base = reader;
  auto spo            = base.create_spline_set("cross_k", 0, SplineMemDistribution{1, 1, 1}, std::size_t(2));
  const auto original = spo->getOrbitalProvenance();
  REQUIRE(original);
  REQUIRE(original->sources.size() == 2);
  REQUIRE(original->functions.size() == 2);
  SPOSet::ValueVector values(2);
  std::array<std::array<std::complex<double>, 2>, 3> source_values;
  const double x[] = {.31, 2.7, 9.1};
  for (int p = 0; p < 3; ++p)
  {
    electrons.R[0] = {QMCTraits::RealType(x[p]), .73, 1.17};
    spo->evaluateValue(electrons, 0, values);
    for (int i = 0; i < 2; ++i)
    {
      const auto& axis = original->functions[i];
      REQUIRE(axis.expansion.size() == 1);
      const auto& term              = axis.expansion.front();
      source_values[p][term.source] = std::complex<double>(values[i]) / term.coefficient;
    }
  }

  SPOSet::ValueMatrix rotation(2, 2);
  rotation(0, 0) = rotation(1, 1) = .8;
  rotation(0, 1) = rotation(1, 0) = SPOSet::ValueType(0, .6);
  spo->storeParamsBeforeRotation();
  spo->applyRotation(rotation, true);
  const auto measured = spo->getOrbitalProvenance();
  REQUIRE(measured);
  const double delta_k = std::acos(-1.) / 8.;
  for (int j = 0; j < 2; ++j)
  {
    const auto& axis = measured->functions[j];
    CHECK(axis.sector.reduced_k == original->functions[j].sector.reduced_k);
    REQUIRE(axis.expansion.size() == 2);
    for (const auto& term : axis.expansion)
    {
      const int source_k = measured->sources[term.source].kpoint;
      REQUIRE((source_k == 0 || source_k == 1));
      const int target_k = original->sources[original->functions[j].expansion.front().source].kpoint;
      CHECK(term.phase_shift[0] == Catch::Approx((target_k - source_k) * delta_k).margin(tolerance));
      CHECK(term.phase_shift[1] == 0);
      CHECK(term.phase_shift[2] == 0);
    }
    for (int p = 0; p < 3; ++p)
    {
      electrons.R[0] = {QMCTraits::RealType(x[p]), .73, 1.17};
      spo->evaluateValue(electrons, 0, values);
      std::complex<double> reconstructed{};
      for (const auto& term : axis.expansion)
        reconstructed += term.coefficient * std::polar(1., term.phase_shift[0] * x[p]) * source_values[p][term.source];
      CHECK(std::abs(reconstructed - std::complex<double>(values[j])) < tolerance);
    }
  }
}
#endif
} // namespace qmcplusplus
