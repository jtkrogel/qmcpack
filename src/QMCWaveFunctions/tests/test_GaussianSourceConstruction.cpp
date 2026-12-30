//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
// Copyright (c) 2026 QMCPACK developers.
//////////////////////////////////////////////////////////////////////////////////////
#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>
#include "QMCWaveFunctions/LCAO/LCAOrbitalBuilder.h"
#include "QMCWaveFunctions/LCAO/LCAOrbitalSet.h"
#include "QMCWaveFunctions/LCAO/GaussianOrbitalMetric.h"
#include "OhmmsData/Libxml2Doc.h"
#include "Message/Communicate.h"
#include "Message/CommOperators.h"
#include "io/hdf/hdf_archive.h"
#include <filesystem>
#include <cstdlib>

namespace qmcplusplus
{
namespace
{
double sourceValue(const gaussian_metric::AtomicFunction& function, const ParticleSet::PosType& position)
{
  orbital_provenance::Position displacement;
  double r2 = 0;
  for (int d = 0; d < 3; ++d)
  {
    displacement[d] = position[d] - function.center[d];
    r2 += displacement[d] * displacement[d];
  }
  double radial = 0, angular = 0;
  for (const auto& primitive : function.radial)
    radial += primitive.coefficient * std::exp(-primitive.exponent * r2);
  for (const auto& term : function.angular)
  {
    double value = term.coefficient;
    for (int d = 0; d < 3; ++d)
      value *= std::pow(displacement[d], term.powers[d]);
    angular += value;
  }
  return radial * angular;
}
} // namespace
TEST_CASE("Gaussian builders retain actual radial factors angular conventions and ion positions",
          "[wavefunction][gaussian_source]")
{
  for (bool numerical : {false, true})
    for (bool normalized : {false, true})
      for (bool cartesian : {false, true})
      {
        CAPTURE(numerical, normalized, cartesian);
        Lattice lattice;
        lattice.R.diagonal(20.);
        lattice.BoxBConds = 0;
        lattice.reset();
        SimulationCell cell(lattice);
        ParticleSet ions(cell), electrons(cell);
        ions.setName("ion0");
        electrons.setName("e");
        ions.getSpeciesSet().addSpecies("He");
        ions.create({1});
        electrons.create({1});
        ions.R[0] = {.23, .17, -.31};
        ions.update();
        const std::string xml = "<tmp><basisset name='LCAOBSet' keyword='GTO' transform='" +
            std::string(numerical ? "yes" : "no") + "'><atomicBasisSet angular='" +
            std::string(cartesian ? "cartesian" : "spherical") + "' elementType='He' normalized='" +
            std::string(normalized ? "yes" : "no") +
            "' type='Gaussian' expandYlm='pyscf'>"
            "<grid type='log' ri='1e-6' rf='100' npts='1001'/>"
            "<basisGroup rid='s1' n='1' l='0' type='Gaussian'><radfunc exponent='.7' contraction='1'/></basisGroup>"
            "<basisGroup rid='s2' n='2' l='0' type='Gaussian'><radfunc exponent='.18' contraction='1'/></basisGroup>"
            "<basisGroup rid='p1' n='2' l='1' type='Gaussian'><radfunc exponent='.4' contraction='1'/></basisGroup>"
            "</atomicBasisSet></basisset></tmp>";
        // PySCF ordering applies only to spherical functions; cartesian has its native order.
        std::string input = xml;
        if (cartesian)
        {
          const auto start = input.find(" expandYlm='pyscf'");
          input.erase(start, std::string(" expandYlm='pyscf'").size());
        }
        Libxml2Document document;
        REQUIRE(document.parseFromString(input));
        LCAOrbitalBuilder builder(electrons, ions, *OHMMS::Controller, document.getRoot());
        Libxml2Document selection;
        REQUIRE(selection.parseFromString("<sposet name='selected' size='5'/>"));
        auto spo       = builder.createSPOSetFromXML(selection.getRoot());
        auto& lcao     = dynamic_cast<LCAOrbitalSet&>(*spo);
        auto functions = lcao.myBasisSet->getSourceGaussianFunctions();
        REQUIRE(functions);
        REQUIRE(functions->size() == 5);
        for (const auto& function : *functions)
        {
          CHECK(function.radial_interpolated == numerical);
          REQUIRE(function.radial_cutoff);
          CHECK(*function.radial_cutoff > 0);
          for (int d = 0; d < 3; ++d)
            CHECK(function.center[d] == ions.R[0][d]);
        }
        const gaussian_metric::MolecularMetric metric(*functions);
        // AO coefficients, center positions and radial evaluation use base precision.
        const double arithmetic_tolerance = std::max(2e-12, 16.0 * std::numeric_limits<SPOSet::RealType>::epsilon());
        if (!normalized)
        {
          for (int i = 0; i < 5; ++i)
            CHECK(metric(i, i) == Catch::Approx(1).epsilon(arithmetic_tolerance));
          CHECK(metric(0, 1) == Catch::Approx(.7246009416928816).epsilon(arithmetic_tolerance));
        }
        else
          CHECK(std::abs(metric(0, 0) - 1) > .1);
        const double tolerance = std::max(arithmetic_tolerance, numerical ? 5e-8 : 2e-12);
        SPOSet::ValueVector values(5);
        for (const auto& point :
             std::vector<ParticleSet::PosType>{{.53, .81, .23}, {-.77, .31, .64}, {.94, -.42, .73}, {.37, .63, -.82}})
        {
          electrons.R[0] = point;
          electrons.update();
          spo->evaluateValue(electrons, 0, values);
          for (int i = 0; i < 5; ++i)
            CHECK(std::abs(std::complex<double>(values[i]) - sourceValue((*functions)[i], point)) < tolerance);
        }
        auto clone   = spo->makeClone();
        auto& cloned = dynamic_cast<LCAOrbitalSet&>(*clone);
        CHECK(cloned.myBasisSet->getSourceGaussianFunctions()->size() == 5);
        ions.R[0][0] += .4;
        ions.update();
        const auto moved = cloned.myBasisSet->getSourceGaussianFunctions();
        REQUIRE(moved);
        CHECK((*moved)[0].center[0] == ions.R[0][0]);
        CHECK((*functions)[0].center[0] == Catch::Approx(.23));
      }
}
TEST_CASE("HDF Gaussian radial cutoff is invariant under basis group order", "[wavefunction][gaussian_cutoff]")
{
  auto& world = *OHMMS::Controller;
  std::filesystem::path directory;
  struct Cleanup
  {
    const std::filesystem::path& directory;
    ~Cleanup()
    {
      if (!directory.empty())
      {
        std::error_code error;
        std::filesystem::remove_all(directory, error);
      }
    }
  } cleanup{directory};
  int failures = 0;
  try
  {
    auto pattern = (std::filesystem::temp_directory_path() / "qmcpack-gaussian-cutoff-XXXXXX").string();
    if (!::mkdtemp(pattern.data()))
      throw std::runtime_error("Cannot create Gaussian cutoff fixture");
    directory = pattern;
    for (int order = 0; order < 2; ++order)
    {
      hdf_archive output;
      if (!output.create(directory / ("basis" + std::to_string(order) + ".h5")))
        throw std::runtime_error("Cannot create Gaussian basis HDF");
      output.push("basisset");
      int elements = 1;
      output.write(elements, "NbElements");
      output.push("atomicBasisSet0");
      std::string name = "He-basis", element = "He", angular = "spherical", normalized = "no", expansion = "natural",
                  grid = "log";
      output.write(name, "name");
      output.write(element, "elementType");
      output.write(angular, "angular");
      output.write(normalized, "normalized");
      output.write(expansion, "expandYlm");
      output.write(grid, "grid_type");
      double ri = 1e-6, rf = 100;
      int nodes = 1001, groups = 3;
      output.write(ri, "grid_ri");
      output.write(rf, "grid_rf");
      output.write(nodes, "grid_npts");
      output.write(groups, "NbBasisGroups");
      const std::array<double, 3> exponents =
          order == 0 ? std::array<double, 3>{.18, .7, .4} : std::array<double, 3>{.7, .4, .18};
      for (int group = 0; group < 3; ++group)
      {
        output.push("basisGroup" + std::to_string(group));
        int n = group + 1, l = 0, radial = 1;
        std::string rid = "radial" + std::to_string(group), type = "Gaussian";
        output.write(n, "n");
        output.write(l, "l");
        output.write(rid, "rid");
        output.write(type, "type");
        output.write(radial, "NbRadFunc");
        output.push("radfunctions");
        output.push("DataRad0");
        double exponent = exponents[group], contraction = 1;
        output.write(exponent, "exponent");
        output.write(contraction, "contraction");
        output.pop();
        output.pop();
        output.pop();
      }
    }
  }
  catch (const std::exception& error)
  {
    failures = 1;
    WARN(error.what());
  }
  world.allreduce(failures);
  REQUIRE(failures == 0);
  Lattice lattice;
  lattice.R.diagonal(20.);
  lattice.BoxBConds = 0;
  lattice.reset();
  SimulationCell cell(lattice);
  ParticleSet ions(cell), electrons(cell);
  ions.setName("ion0");
  electrons.setName("e");
  ions.getSpeciesSet().addSpecies("He");
  ions.create({1});
  electrons.create({1});
  ions.update();
  std::array<double, 2> cutoffs{};
  for (int order = 0; order < 2; ++order)
  {
    const std::string xml = "<tmp href='" + (directory / ("basis" + std::to_string(order) + ".h5")).string() +
        "'><basisset name='LCAOBSet' keyword='GTO' transform='yes'/></tmp>";
    Libxml2Document document;
    REQUIRE(document.parseFromString(xml));
    LCAOrbitalBuilder builder(electrons, ions, world, document.getRoot());
    const auto functions = builder.getBasissetMap().at("LCAOBSet")->getSourceGaussianFunctions();
    REQUIRE(functions);
    REQUIRE(functions->size() == 3);
    REQUIRE((*functions)[0].radial_cutoff);
    cutoffs[order] = *(*functions)[0].radial_cutoff;
  }
  CHECK(cutoffs[0] == Catch::Approx(cutoffs[1]).epsilon(1e-14));
}

} // namespace qmcplusplus
