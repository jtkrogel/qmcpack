//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
// Copyright (c) 2026 QMCPACK developers.
//////////////////////////////////////////////////////////////////////////////////////
#include <catch2/catch_test_macros.hpp>
#include "Utilities/for_testing/Catch2Approx.h"
#include "EnergyDensityEstimator.h"
#include "NESpaceGrid.h"
#include "ValidEnergyDensityInput.h"
#include <MinimalParticlePool.h>
#include "OhmmsData/Libxml2Doc.h"
#include "FakeRandom.h"
#include <numeric>
#include <array>
#include <limits>

namespace qmcplusplus
{
namespace testing
{
class EnergyDensityAccess
{
public:
  using Real = NEEnergyDensityEstimator::Real;
  static void kinetic(NEEnergyDensityEstimator& estimator, int walker, const Vector<Real>& values)
  { estimator.getListener(estimator.kinetic_values_)(walker, "T", values); }
  static void potential(NEEnergyDensityEstimator& estimator, int walker, const Vector<Real>& values)
  { estimator.getListener(estimator.local_pot_values_)(walker, "V", values); }
  static void ionPotential(NEEnergyDensityEstimator& estimator, int walker, const Vector<Real>& values)
  { estimator.getListener(estimator.local_ion_pot_values_)(walker, "Vi", values); }
  static const auto& grid(const NEEnergyDensityEstimator& estimator, int index)
  { return estimator.direct_grids_.at(index).values; }
  static const auto& outside(const NEEnergyDensityEstimator& estimator) { return estimator.outside_union_; }
  static const auto& gridOutside(const NEEnergyDensityEstimator& estimator, int index)
  { return estimator.direct_grids_.at(index).outside; }
  static const auto& ions(const NEEnergyDensityEstimator& estimator) { return estimator.ion_values_; }
  static bool direct(const NEEnergyDensityEstimator& estimator)
  { return !estimator.legacy_ && !estimator.direct_grids_.empty(); }
};
}
namespace
{
ParticleSetPool energyPool()
{
  ParticleSetPool pool(*OHMMS::Controller);
  auto electrons = std::make_unique<ParticleSet>(pool.getSimulationCell());
  electrons->setName("e");
  electrons->create({2});
  electrons->R = {{0.25, 0.5, 0.5}, {0.75, 0.5, 0.5}};
  pool.addParticleSet(std::move(electrons));
  auto ions = std::make_unique<ParticleSet>(pool.getSimulationCell());
  ions->setName("ion");
  ions->create({1});
  ions->R[0] = {0.75, 0.5, 0.5};
  pool.addParticleSet(std::move(ions));
  return pool;
}
const std::string full_grid = R"(<parameter name="grid">2 1 1</parameter>
  <parameter name="cell">1 0 0 0 1 0 0 0 1</parameter><parameter name="corner">0 0 0</parameter>)";
using Access = testing::EnergyDensityAccess;
}

TEST_CASE("Direct EnergyDensity conserves weighted fields with independent grids and point ions", "[estimators][energy_direct]")
{
  for (const bool ion_points : {false, true})
  {
    auto pool = energyPool();
    auto& particles = *pool.getParticleSet("e");
    Libxml2Document doc;
    const std::string xml = std::string("<estimator type='EnergyDensity' name='ed' dynamic='e' static='ion' ion_points='") +
      (ion_points ? "yes" : "no") + "'>"
      "<measurement_grid name='left'><parameter name='grid'>2 1 1</parameter>"
      "<parameter name='cell'>0.5 0 0 0 1 0 0 0 1</parameter><parameter name='corner'>0 0 0</parameter></measurement_grid>"
      "<measurement_grid name='right'><parameter name='grid'>2 1 1</parameter>"
      "<parameter name='cell'>0.5 0 0 0 1 0 0 0 1</parameter><parameter name='corner'>0.5 0 0</parameter></measurement_grid>"
      "<measurement_grid name='all'>" + full_grid + "</measurement_grid></estimator>";
    REQUIRE(doc.parseFromString(xml));
    NEEnergyDensityEstimator estimator(EnergyDensityInput(doc.getRoot()), pool.getPool());
    REQUIRE(Access::direct(estimator));
    auto clone = estimator.spawnCrowdClone();
    auto& crowd = dynamic_cast<NEEnergyDensityEstimator&>(*clone);
    RefVector<OperatorEstBase> crowds{crowd};
    FakeRandom<OHMMS_PRECISION_FULL> rng;
    std::array<std::array<double, 6>, 3> reference{};
    std::array<std::array<double, 3>, 3> grid_outside{};
    std::array<double, 3> union_outside{}, ion_reference{};
    hdf_archive file;
    REQUIRE(file.create("energy_direct_blocks.h5"));
    file.push("parent", true);
    const auto parent = file.group_path_as_string();
    estimator.registerOperatorEstimator(file);
    for (int block = 0; block < 3; ++block)
    {
      estimator.zero();
      for (int sample = 0; sample < 2; ++sample)
      {
        const double weight = sample ? 2.75 : 1.25;
        particles.R[0][0] = sample ? 1.25 : 0.25;
        Access::kinetic(crowd, 0, {Access::Real(1 + sample), Access::Real(2 + 2 * sample)});
        Access::potential(crowd, 0, {Access::Real(3 + 3 * sample), Access::Real(4 + 4 * sample)});
        Access::ionPotential(crowd, 0, {Access::Real(5 + 5 * sample)});
        OperatorEstBase::MCPWalker walker(2);
        walker.Weight = weight;
        crowd.accumulate({walker}, {particles}, {}, {}, rng);
        if (block == 0)
          for (int particle = 0; particle < 3; ++particle)
          {
            const bool ion = particle == 2;
            const double x = ion ? 0.75 : particles.R[particle][0];
            const std::array<double, 3> values{{weight,
                ion ? 0 : weight * (particle ? 2 + 2 * sample : 1 + sample),
                weight * (ion ? 5 + 5 * sample : particle ? 4 + 4 * sample : 3 + 3 * sample)}};
            if (ion && ion_points)
            {
              for (int field = 0; field < 3; ++field)
                ion_reference[field] += values[field];
              continue;
            }
            bool inside_any = false;
            for (int grid = 0; grid < 3; ++grid)
            {
              const double corner = grid == 1 ? 0.5 : 0;
              const double extent = grid == 2 ? 1 : 0.5;
              const bool inside = x >= corner && x < corner + extent;
              inside_any = inside_any || inside;
              for (int field = 0; field < 3; ++field)
                if (inside)
                  reference[grid][3 * int(2 * (x - corner) / extent) + field] += values[field];
                else
                  grid_outside[grid][field] += values[field];
            }
            if (!inside_any)
              for (int field = 0; field < 3; ++field)
                union_outside[field] += values[field];
          }
      }
      estimator.collect(crowds);
      estimator.zero(crowds);
      REQUIRE(estimator.getSampleCount() == 2);
      REQUIRE(estimator.get_walkers_weight() == Approx(4));
      estimator.normalize(0.25);
      for (int grid = 0; grid < 3; ++grid)
      {
        for (int element = 0; element < 6; ++element)
          CHECK(Access::grid(estimator, grid).data()[element] == Approx(reference[grid][element] / 4));
        for (int field = 0; field < 3; ++field)
          CHECK(Access::gridOutside(estimator, grid)[field] == Approx(grid_outside[grid][field] / 4));
      }
      for (int field = 0; field < 3; ++field)
      {
        CHECK(Access::outside(estimator)[field] == Approx(union_outside[field] / 4));
        if (ion_points)
          CHECK(Access::ions(estimator)(0, field) == Approx(ion_reference[field] / 4));
      }
      const double total_count = Access::grid(estimator, 2)(0, 0) + Access::grid(estimator, 2)(1, 0) +
          Access::outside(estimator)[0] + (ion_points ? Access::ions(estimator)(0, 0) : 0);
      CHECK(total_count == Approx(3));
      PooledData<double> packet;
      estimator.packData(packet);
      CHECK(packet.size() == estimator.getFullDataSize());
      estimator.write(file);
      CHECK(file.group_path_as_string() == parent);
    }
    file.pop();
    file.close();
    REQUIRE(file.open("energy_direct_blocks.h5"));
    std::vector<double> values;
    std::array<std::size_t, 3> shape{{3, 2, 3}};
    REQUIRE_NOTHROW(file.readSlabReshaped(values, shape, "parent/ed/grids/all/value"));
    CHECK(values.size() == 18);
    CHECK(values[0] == Approx(reference[2][0] / 4));
    CHECK(file.is_dataset_of_type<std::uint64_t>("parent/ed/variables/nsamples"));
    std::vector<std::uint64_t> counts;
    std::array<std::size_t, 2> count_shape{{3, 1}};
    REQUIRE_NOTHROW(file.readSlabReshaped(counts, count_shape, "parent/ed/variables/nsamples"));
    CHECK((counts == std::vector<std::uint64_t>{2, 2, 2}));
    file.close();
    REQUIRE(file.create("energy_direct_new_file.h5"));
    estimator.registerOperatorEstimator(file);
    estimator.write(file);
    file.close();
    REQUIRE(file.open("energy_direct_new_file.h5"));
    shape[0] = 1;
    values.clear();
    REQUIRE_NOTHROW(file.readSlabReshaped(values, shape, "ed/grids/all/value"));
    CHECK(values.size() == 6);
  }
}

TEST_CASE("Direct EnergyDensity handles missing categories and changing active populations", "[estimators][energy_direct]")
{
  auto pool = energyPool();
  auto& particles = *pool.getParticleSet("e");
  Libxml2Document doc;
  REQUIRE(doc.parseFromString("<estimator type='EnergyDensity'>" + full_grid + "</estimator>"));
  NEEnergyDensityEstimator estimator(EnergyDensityInput(doc.getRoot()), pool.getPool());
  FakeRandom<OHMMS_PRECISION_FULL> rng;
  std::array<OperatorEstBase::MCPWalker, 4> walkers{{OperatorEstBase::MCPWalker(2), OperatorEstBase::MCPWalker(2),
                                                 OperatorEstBase::MCPWalker(2), OperatorEstBase::MCPWalker(2)}};
  for (const int active : {4, 1, 3})
  {
    estimator.zero();
    RefVector<OperatorEstBase::MCPWalker> walker_refs;
    RefVector<ParticleSet> particle_refs;
    for (int i = 0; i < active; ++i)
    {
      Access::kinetic(estimator, i, {Access::Real(active), Access::Real(2 * active)});
      if (active == 4)
        Access::potential(estimator, i, {10, 20});
      walker_refs.emplace_back(walkers[i]);
      particle_refs.emplace_back(particles);
    }
    estimator.accumulate(walker_refs, particle_refs, {}, {}, rng);
    estimator.normalize(1.0 / active);
    const auto& grid = Access::grid(estimator, 0);
    CHECK(grid(0, 0) + grid(1, 0) == Approx(2));
    CHECK(grid(0, 1) + grid(1, 1) == Approx(3 * active));
    CHECK(grid(0, 2) + grid(1, 2) == Approx(active == 4 ? 30 : 0));
    CHECK(estimator.getSampleCount() == active);
  }
}
TEST_CASE("EnergyDensity compatibility grids preserve parent groups and point-ion conservation", "[estimators][energy_direct]")
{
  for (const bool points : {false, true})
  {
    auto pool = MinimalParticlePool::make_diamondC_1x1x1(*OHMMS::Controller);
    auto& particles = *pool.getParticleSet("e");
    Libxml2Document doc;
    REQUIRE(doc.parseFromString(testing::EnergyDensityInputs::getXml(testing::EnergyDensityInputs::valid::ION)));
    xmlSetProp(doc.getRoot(), BAD_CAST "ion_points", BAD_CAST (points ? "yes" : "no"));
    NEEnergyDensityEstimator estimator(EnergyDensityInput(doc.getRoot()), pool.getPool());
    CHECK_FALSE(Access::direct(estimator));
    Vector<Access::Real> kinetic(particles.getTotalNum(), 1);
    Vector<Access::Real> potential(particles.getTotalNum(), 2);
    Vector<Access::Real> ion_potential(pool.getParticleSet("ion")->getTotalNum(), 3);
    Access::kinetic(estimator, 0, kinetic);
    Access::potential(estimator, 0, potential);
    Access::ionPotential(estimator, 0, ion_potential);
    OperatorEstBase::MCPWalker walker(particles.getTotalNum());
    walker.Weight = 2;
    FakeRandom<OHMMS_PRECISION_FULL> rng;
    estimator.accumulate({walker}, {particles}, {}, {}, rng);
    estimator.normalize(0.5);
    REQUIRE(estimator.getSpaceGrids().size() == 2);
    hdf_archive file;
    REQUIRE(file.create("energy_compatibility_groups.h5"));
    file.push("parent", true);
    const auto parent = file.group_path_as_string();
    estimator.registerOperatorEstimator(file);
    estimator.write(file);
    estimator.write(file);
    CHECK(file.group_path_as_string() == parent);
    CHECK(file.is_group("EDatom/spacegrid1"));
    CHECK(file.is_group("EDatom/spacegrid2"));
    file.pop();
    file.close();
    REQUIRE(file.open("energy_compatibility_groups.h5"));
    std::vector<double> values;
    std::array<std::size_t, 2> shape{{2, 3}};
    REQUIRE_NOTHROW(file.readSlabReshaped(values, shape, "parent/EDatom/spacegrid2/value"));
    // The compatibility sphere has an open radial lower bound: the ion at
    // its own center lies outside this grid but inside the other sphere.
    const double ions = points ? 0 : ion_potential.size() - 1;
    CHECK(Access::outside(estimator)[0] == 0);
    CHECK(values[0] == Approx(particles.getTotalNum() + ions));
    CHECK(values[1] == Approx(particles.getTotalNum()));
    CHECK(values[2] == Approx(2 * particles.getTotalNum() + 3 * ions));
    if (points)
    {
      CHECK(Access::ions(estimator).rows() == ion_potential.size());
      CHECK(Access::ions(estimator)(0, 0) == Approx(1));
      CHECK(Access::ions(estimator)(0, 2) == Approx(3));
    }
  }
}

TEST_CASE("Direct EnergyDensity static counts survive absent ion potentials", "[estimators][energy_direct]")
{
  auto pool = energyPool();
  auto& particles = *pool.getParticleSet("e");
  Libxml2Document doc;
  REQUIRE(doc.parseFromString("<estimator type='EnergyDensity' static='ion'>" + full_grid + "</estimator>"));
  NEEnergyDensityEstimator estimator(EnergyDensityInput(doc.getRoot()), pool.getPool());
  Access::kinetic(estimator, 0, {1, 2});
  OperatorEstBase::MCPWalker walker(2);
  walker.Weight = 2;
  FakeRandom<OHMMS_PRECISION_FULL> rng;
  estimator.accumulate({walker}, {particles}, {}, {}, rng);
  estimator.normalize(0.5);
  const auto& values = Access::grid(estimator, 0);
  CHECK(values(0, 0) + values(1, 0) == Approx(3));
  CHECK(values(0, 1) + values(1, 1) == Approx(3));
  CHECK(values(0, 2) + values(1, 2) == 0);
}


TEST_CASE("EnergyDensity local counts reject overflow before changing block data", "[estimators][energy_direct]")
{
  auto pool = energyPool();
  auto& particles = *pool.getParticleSet("e");
  Libxml2Document doc;
  REQUIRE(doc.parseFromString("<estimator type='EnergyDensity' name='ed' dynamic='e'>" + full_grid + "</estimator>"));
  NEEnergyDensityEstimator rank(EnergyDensityInput(doc.getRoot()), pool.getPool());
  auto clone = rank.spawnCrowdClone();
  auto& crowd = dynamic_cast<NEEnergyDensityEstimator&>(*clone);
  OperatorEstBase::MCPWalker walker(2);
  walker.Weight = 1;
  FakeRandom<double> rng;
  crowd.accumulate({walker}, {particles}, {}, {}, rng);
  REQUIRE(crowd.getSampleCount() == 1);
  constexpr auto maximum = std::numeric_limits<std::uint64_t>::max();
  rank.unpackCounters({maximum});
  CHECK_THROWS_AS(rank.collect({crowd}), std::runtime_error);
  CHECK(rank.get_walkers_weight() == 0);
  CHECK(rank.getSampleCount() == maximum);
  CHECK(Access::grid(rank, 0)(0, 0) == 0);
  CHECK(crowd.getSampleCount() == 1);
  CHECK_THROWS_AS(rank.accumulate({walker}, {particles}, {}, {}, rng), std::runtime_error);
  CHECK(rank.get_walkers_weight() == 0);
  CHECK(rank.getSampleCount() == maximum);
  rank.unpackCounters({maximum - 1});
  CHECK_NOTHROW(rank.collect({crowd}));
  CHECK(rank.getSampleCount() == maximum);
  CHECK(rank.get_walkers_weight() == 1);
}

} // namespace qmcplusplus

namespace qmcplusplus
{
TEST_CASE("Zero-weight energy measurements consume undefined reports and retain exact counts", "[estimators][energy_direct][weight_contract]")
{
  auto pool = energyPool();
  auto& particles = *pool.getParticleSet("e");
  Libxml2Document input;
  REQUIRE(input.parseFromString("<estimator type='EnergyDensity' name='zero_energy' dynamic='e' static='ion'>" + full_grid + "</estimator>"));
  NEEnergyDensityEstimator estimator(EnergyDensityInput(input.getRoot()), pool.getPool());
  const auto nan = std::numeric_limits<Access::Real>::quiet_NaN();
  Access::kinetic(estimator, 0, {nan, nan});
  Access::potential(estimator, 0, {nan, nan});
  Access::ionPotential(estimator, 0, {nan});
  OperatorEstBase::MCPWalker walker(2);
  walker.Weight = 0;
  FakeRandom<double> rng;
  CHECK_NOTHROW(estimator.accumulate({walker}, {particles}, {}, {}, rng));
  CHECK(estimator.getSampleCount() == 1);
  CHECK(estimator.get_walkers_weight() == 0);
  for (const auto value : Access::grid(estimator, 0))
    CHECK(value == 0);
  // Consumed/inactive rows cannot leak into the next report-free measurement.
  walker.Weight = 1;
  estimator.accumulate({walker}, {particles}, {}, {}, rng);
  CHECK(estimator.getSampleCount() == 2);
  CHECK(estimator.get_walkers_weight() == 1);
  const auto& values = Access::grid(estimator, 0);
  CHECK(values(0, 0) + values(1, 0) == 3);
  for (int cell = 0; cell < 2; ++cell)
  {
    CHECK(values(cell, 1) == 0);
    CHECK(values(cell, 2) == 0);
  }
}
TEST_CASE("EnergyDensity validates complete batches before consuming listener reports", "[estimators][energy_direct][weight_contract]")
{
  for (const bool malformed_report : {false, true})
  {
    auto pool = energyPool();
    auto& particles = *pool.getParticleSet("e");
    Lattice changed_lattice(particles.getLattice());
    changed_lattice.R(0, 0) *= 2;
    changed_lattice.reset();
    const SimulationCell changed_cell(changed_lattice);
    ParticleSet changed(changed_cell);
    changed.create({2});
    changed.R = particles.R;
    Libxml2Document input;
    REQUIRE(input.parseFromString("<estimator type='EnergyDensity' name='recover_energy' dynamic='e' static='ion'>" + full_grid + "</estimator>"));
    NEEnergyDensityEstimator estimator(EnergyDensityInput(input.getRoot()), pool.getPool());
    for (int walker = 0; walker < 2; ++walker)
    {
      Access::kinetic(estimator, walker, {1, 2});
      Access::potential(estimator, walker, {3, 4});
      Access::ionPotential(estimator, walker, {5});
    }
    if (malformed_report)
      Access::ionPotential(estimator, 1, {5, 6});
    OperatorEstBase::MCPWalker first(2), second(2);
    first.Weight = 1; second.Weight = 2;
    FakeRandom<double> rng;
    RefVector<ParticleSet> states{particles, malformed_report ? particles : changed};
    CHECK_THROWS_AS(estimator.accumulate({first, second}, states, {}, {}, rng), std::runtime_error);
    CHECK(estimator.getSampleCount() == 0);
    CHECK(estimator.get_walkers_weight() == 0);
    for (const auto value : Access::grid(estimator, 0)) CHECK(value == 0);
    // Repair only the invalid input. Every valid report must still be present.
    if (malformed_report) Access::ionPotential(estimator, 1, {5});
    CHECK_NOTHROW(estimator.accumulate({first, second}, {particles, particles}, {}, {}, rng));
    CHECK(estimator.getSampleCount() == 2);
    CHECK(estimator.get_walkers_weight() == 3);
    const auto& grid = Access::grid(estimator, 0);
    CHECK(grid(0, 0) + grid(1, 0) == 9);
    CHECK(grid(0, 1) + grid(1, 1) == 9);
    CHECK(grid(0, 2) + grid(1, 2) == 36);
  }
}
} // namespace qmcplusplus
