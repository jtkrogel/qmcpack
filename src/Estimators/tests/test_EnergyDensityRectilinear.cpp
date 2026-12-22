//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
// Copyright (c) 2026 QMCPACK developers.
//////////////////////////////////////////////////////////////////////////////////////
#include <catch2/catch_test_macros.hpp>
#include "EstimatorBenchmark.h"
#include "Utilities/for_testing/Catch2Approx.h"
#include "EnergyDensityEstimator.h"
#include "NESpaceGrid.h"
#include "ValidEnergyDensityInput.h"
#include <MinimalParticlePool.h>
#include "OhmmsData/Libxml2Doc.h"
#include "FakeRandom.h"
#include "EstimatorAppendTest.h"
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
ParticleSetPool energyPool(const Lattice* custom_cell = nullptr)
{
  ParticleSetPool pool(*OHMMS::Controller);
  if (custom_cell) pool.createSimulationCellByLattice(*custom_cell);
  auto electrons = std::make_unique<ParticleSet>(pool.getSimulationCell());
  electrons->setName("e");
  electrons->getSpeciesSet().addSpecies("u");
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

TEST_CASE("Direct EnergyDensity conserves weighted fields with independent grids and point ions", "[estimators][energy_direct][estimator_append]")
{
  if (OHMMS::Controller->rank() != 0) return;
  for (const bool ion_points : {false, true})
  {
    auto pool = energyPool();
    auto& particles = *pool.getParticleSet("e");
    Libxml2Document doc;
    const std::string xml = std::string("<estimator type='EnergyDensity' spin_resolved='no' name='ed' dynamic='e' static='ion' ion_points='") +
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
    std::vector<std::string> paths{"ed/outside/value"};
    for (const auto& name : {"left", "right", "all"})
    {
      paths.push_back(std::string("ed/grids/") + name + "/value");
      paths.push_back(std::string("ed/grids/") + name + "/outside");
    }
    if (ion_points) paths.push_back("ed/ions/value");
    testing::checkCustomOutputAppend(estimator, file, paths);
    file.pop();
    file.close();
    REQUIRE(file.open("energy_direct_blocks.h5"));
    std::vector<double> values;
    std::array<std::size_t, 3> shape{{4, 2, 3}};
    REQUIRE_NOTHROW(file.readSlabReshaped(values, shape, "parent/ed/grids/all/value"));
    CHECK(values.size() == 24);
    CHECK(values[0] == Approx(reference[2][0] / 4));
    CHECK(file.is_dataset_of_type<std::uint64_t>("parent/ed/variables/nsamples"));
    std::vector<std::uint64_t> counts;
    std::array<std::size_t, 2> count_shape{{4, 1}};
    REQUIRE_NOTHROW(file.readSlabReshaped(counts, count_shape, "parent/ed/variables/nsamples"));
    CHECK((counts == std::vector<std::uint64_t>{2, 2, 2, 0}));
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
  REQUIRE(doc.parseFromString("<estimator type='EnergyDensity' spin_resolved='no'>" + full_grid + "</estimator>"));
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
TEST_CASE("EnergyDensity compatibility grids preserve parent groups and point-ion conservation", "[estimators][energy_direct][estimator_append]")
{
  if (OHMMS::Controller->rank() != 0) return;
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
    const auto old_ion_values = Access::ions(estimator);
    std::vector<std::string> paths{"EDatom/outside/value", "EDatom/spacegrid1/value", "EDatom/spacegrid2/value"};
    if (points) paths.push_back("EDatom/ions/value");
    testing::checkCustomOutputAppend(estimator, file, paths);
    file.pop();
    file.close();
    REQUIRE(file.open("energy_compatibility_groups.h5"));
    std::vector<double> values;
    std::array<std::size_t, 2> shape{{3, 3}};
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
      CHECK(old_ion_values(0, 0) == Approx(1));
      CHECK(old_ion_values(0, 2) == Approx(3));
    }
  }
}

TEST_CASE("Direct EnergyDensity static counts survive absent ion potentials", "[estimators][energy_direct]")
{
  auto pool = energyPool();
  auto& particles = *pool.getParticleSet("e");
  Libxml2Document doc;
  REQUIRE(doc.parseFromString("<estimator type='EnergyDensity' spin_resolved='no' static='ion'>" + full_grid + "</estimator>"));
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
  REQUIRE(doc.parseFromString("<estimator type='EnergyDensity' spin_resolved='no' name='ed' dynamic='e'>" + full_grid + "</estimator>"));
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
  REQUIRE(input.parseFromString("<estimator type='EnergyDensity' spin_resolved='no' name='zero_energy' dynamic='e' static='ion'>" + full_grid + "</estimator>"));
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
    REQUIRE(input.parseFromString("<estimator type='EnergyDensity' spin_resolved='no' name='recover_energy' dynamic='e' static='ion'>" + full_grid + "</estimator>"));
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

TEST_CASE("Direct EnergyDensity and isolated Cartesian compatibility throughput", "[.][energy_benchmark]")
{
  namespace bench = testing::benchmark;
  const std::array<std::array<int, 3>, 3> shapes{{{{8, 1, 4}}, {{256, 32, 8}}, {{4096, 128, 8}}}};
  for (int shape = 0; shape < shapes.size(); ++shape)
  {
    if (bench::selectedCase() >= 0 && shape != bench::selectedCase()) continue;
    const auto [np, ni, nw] = shapes[shape];
    Lattice lattice; lattice.BoxBConds = true; lattice.R.diagonal(1); lattice.reset();
    auto pool = energyPool(&lattice);
    auto& particles = *pool.getParticleSet("e");
    auto& ions = *pool.getParticleSet("ion");
    particles.create({np}); ions.create({ni});
    for (int p = 0; p < np; ++p)
      particles.R[p] = {p % 17 == 0 ? 1.25 : ((7 * p + 1) % 32 + 0.5) / 32,
                         ((3 * p + 2) % 32 + 0.5) / 32, ((5 * p + 3) % 32 + 0.5) / 32};
    for (int i = 0; i < ni; ++i)
      ions.R[i] = {((7 * i + 3) % 32 + 0.5) / 32, ((3 * i + 4) % 32 + 0.5) / 32, ((5 * i + 5) % 32 + 0.5) / 32};
    Libxml2Document direct_doc, legacy_doc;
    REQUIRE(direct_doc.parseFromString("<estimator type='EnergyDensity' spin_resolved='no' name='bench' dynamic='e' static='ion'>"
      "<parameter name='grid'>8 8 8</parameter><parameter name='cell'>1 0 0 0 1 0 0 0 1</parameter>"
      "<parameter name='corner'>-0.5 -0.5 -0.5</parameter></estimator>"));
    REQUIRE(legacy_doc.parseFromString("<estimator type='EnergyDensity' spin_resolved='no' name='bench' dynamic='e' static='ion'>"
      "<spacegrid coord='cartesian'><origin p1='zero'/><axis p1='a1' scale='1' label='x' grid='-0.5 (.125) 0.5'/>"
      "<axis p1='a2' scale='1' label='y' grid='-0.5 (.125) 0.5'/><axis p1='a3' scale='1' label='z' grid='-0.5 (.125) 0.5'/>"
      "</spacegrid></estimator>"));
    const EnergyDensityInput direct_input(direct_doc.getRoot()), legacy_input(legacy_doc.getRoot());
    auto direct = std::make_unique<NEEnergyDensityEstimator>(direct_input, pool.getPool());
    auto legacy = std::make_unique<NEEnergyDensityEstimator>(legacy_input, pool.getPool());
    Vector<Access::Real> kinetic(np), potential(np), ion_potential(ni);
    for (int p = 0; p < np; ++p) { kinetic[p] = 0.125 * (p % 11 + 1); potential[p] = -0.25 * (p % 7 + 1); }
    for (int i = 0; i < ni; ++i) ion_potential[i] = -0.5 * (i % 5 + 1);
    std::vector<OperatorEstBase::MCPWalker> walkers;
    RefVector<ParticleSet> states;
    double weight = 0;
    for (int w = 0; w < nw; ++w)
    { walkers.emplace_back(np); walkers.back().Weight = 1 + 0.25 * (w % 5); weight += walkers.back().Weight; states.emplace_back(particles); }
    const auto walker_refs = makeRefVector<OperatorEstBase::MCPWalker>(walkers);
    FakeRandom<double> rng;
    auto fill = [&](NEEnergyDensityEstimator& estimator) {
      for (int w = 0; w < nw; ++w)
      { Access::kinetic(estimator, w, kinetic); Access::potential(estimator, w, potential); Access::ionPotential(estimator, w, ion_potential); }
    };
    auto evaluate = [&](NEEnergyDensityEstimator& estimator) { fill(estimator); estimator.accumulate(walker_refs, states, {}, {}, rng); };
    evaluate(*direct); evaluate(*legacy);
    const auto& direct_values = Access::grid(*direct, 0);
    const auto& legacy_values = legacy->getSpaceGrids()[0].get().getDataVector();
    REQUIRE(direct_values.size() == legacy_values.size());
    for (size_t point = 0; point < direct_values.size(); ++point)
      CHECK(direct_values.data()[point] == Approx(legacy_values[point]).epsilon(1e-12).margin(1e-10));
    for (int field = 0; field < 3; ++field)
      CHECK(Access::outside(*direct)[field] == Approx(Access::outside(*legacy)[field]).margin(1e-10));
    CHECK(direct->get_walkers_weight() == weight);
    for (const bool first : {true, false})
    {
      const bool is_direct = first != bench::reverse();
      const std::string path = is_direct ? "direct" : "compatibility";
      if (bench::mode() != "both" && bench::mode() != path) continue;
      auto& estimator = is_direct ? *direct : *legacy;
      std::unique_ptr<OperatorEstBase> clone;
      const auto clone_times = bench::measure([]() {}, [&]() { clone = estimator.spawnCrowdClone(); });
      // Reports are consumed by accumulate, so refill every measurement. This
      // includes the listener copy cost identically on both paths.
      const auto accumulate_times = bench::measure([&]() { estimator.zero(); }, [&]() { evaluate(estimator); });
      CHECK(estimator.get_walkers_weight() == weight);
      auto rank_erased = estimator.spawnCrowdClone();
      auto& rank = dynamic_cast<NEEnergyDensityEstimator&>(*rank_erased);
      RefVector<OperatorEstBase> refs{estimator};
      PooledData<double> packed;
      const auto pack_times = bench::measure([&]() { rank.zero(); }, [&]() {
        rank.collect(refs); rank.normalize(1 / weight); packed.clear(); rank.packData(packed);
      });
      CHECK(packed.size() == rank.getFullDataSize());
      CHECK(rank.getSampleCount() == nw);
      double count = Access::outside(rank)[0];
      if (is_direct) for (int voxel = 0; voxel < 512; ++voxel) count += Access::grid(rank, 0)(voxel, 0);
      else { const auto& values = rank.getSpaceGrids()[0].get().getDataVector(); for (int voxel = 0; voxel < 512; ++voxel) count += values[3 * voxel]; }
      CHECK(count == np + ni);
      const auto deposition = bench::measure([&]() { estimator.zero(); }, [&]() {
        for (int w = 0; w < nw; ++w) estimator.evaluate(particles, walkers[w], w);
      });
      CHECK(estimator.getSampleCount() == 0);
      // Direct calls isolate deposition; accumulate owns the sample count and
      // denominator, so those remain zero in this stage.
      CHECK(estimator.get_walkers_weight() == 0);
      const auto& deposited = is_direct ? Access::grid(estimator, 0).data() : estimator.getSpaceGrids()[0].get().getDataVector().data();
      for (size_t point = 0; point < legacy_values.size(); ++point)
      {
        const double reference = is_direct ? legacy_values[point] : direct_values.data()[point];
        CHECK(deposited[point] == Approx(reference).epsilon(1e-12).margin(1e-10));
      }
      bench::print("ENERGY_BENCH", shape, path + "_deposition_only", deposition, estimator.getFullDataSize() * sizeof(double));
      bench::print("ENERGY_BENCH", shape, path + "_clone_destroy", clone_times, estimator.getFullDataSize() * sizeof(double));
      bench::print("ENERGY_BENCH", shape, path + "_reports_accumulate", accumulate_times, estimator.getFullDataSize() * sizeof(double));
      bench::print("ENERGY_BENCH", shape, path + "_collect_normalize_pack", pack_times, estimator.getFullDataSize() * sizeof(double));
      if (!bench::verifyOnly()) std::cout << "ENERGY_SHAPE," << shape << ',' << np << ',' << ni << ',' << nw << '\n';
    }
  }
}

TEST_CASE("EnergyDensity refreshes static-ion bins when only boundary axes change", "[estimators][energy_direct][affine_cache]")
{
  Lattice lattice; lattice.BoxBConds = true; lattice.R.diagonal(1); lattice.reset();
  SimulationCell cell(lattice);
  NEEnergyDensityEstimator::PSPool pool;
  auto electrons = std::make_unique<ParticleSet>(cell);
  electrons->setName("e"); electrons->create({2});
  electrons->R = {{0.25, 0.5, 0.5}, {0.75, 0.5, 0.5}};
  pool.emplace("e", std::move(electrons));
  auto ions = std::make_unique<ParticleSet>(cell);
  ions->setName("ion"); ions->create({1}); ions->R[0] = {1.25, 0.5, 0.5};
  pool.emplace("ion", std::move(ions));
  Libxml2Document doc;
  REQUIRE(doc.parseFromString("<estimator type='EnergyDensity' spin_resolved='no' dynamic='e' static='ion'>" + full_grid + "</estimator>"));
  NEEnergyDensityEstimator estimator(EnergyDensityInput(doc.getRoot()), pool);
  auto& particles = *pool.at("e");
  OperatorEstBase::MCPWalker walker(2); walker.Weight = 1;
  FakeRandom<double> rng;
  for (const bool periodic_x : {true, false, true})
  {
    cell.getLattice().BoxBConds[0] = periodic_x;
    cell.getLattice().reset();
    estimator.zero();
    Access::kinetic(estimator, 0, {1, 2}); Access::potential(estimator, 0, {3, 4});
    Access::ionPotential(estimator, 0, {5});
    estimator.accumulate({walker}, {particles}, {}, {}, rng);
    const auto& grid = Access::grid(estimator, 0);
    CHECK(grid(0, 0) + grid(1, 0) == (periodic_x ? 3 : 2));
    CHECK(grid(0, 2) + grid(1, 2) == (periodic_x ? 12 : 7));
    CHECK(Access::outside(estimator)[0] == (periodic_x ? 0 : 1));
    CHECK(Access::outside(estimator)[2] == (periodic_x ? 0 : 5));
  }
}

TEST_CASE("EnergyDensity validates every crowd payload before collection", "[estimators][energy_direct][affine_cache]")
{
  auto pool = energyPool(); auto& particles = *pool.getParticleSet("e");
  Libxml2Document doc;
  REQUIRE(doc.parseFromString("<estimator type='EnergyDensity' spin_resolved='no' dynamic='e'>" + full_grid + "</estimator>"));
  NEEnergyDensityEstimator rank(EnergyDensityInput(doc.getRoot()), pool.getPool());
  auto good = rank.spawnCrowdClone();
  REQUIRE(doc.parseFromString("<estimator type='EnergyDensity' spin_resolved='no' dynamic='e'><parameter name='grid'>3 1 1</parameter>"
      "<parameter name='cell'>1 0 0 0 1 0 0 0 1</parameter><parameter name='corner'>0 0 0</parameter></estimator>"));
  NEEnergyDensityEstimator bad(EnergyDensityInput(doc.getRoot()), pool.getPool());
  OperatorEstBase::MCPWalker walker(2); walker.Weight = 1;
  FakeRandom<double> rng; good->accumulate({walker}, {particles}, {}, {}, rng);
  CHECK_THROWS_AS(rank.collect({*good, bad}), std::runtime_error);
  CHECK(rank.get_walkers_weight() == 0); CHECK(rank.getSampleCount() == 0);
  for (const auto value : Access::grid(rank, 0)) CHECK(value == 0);
  CHECK(good->get_walkers_weight() == 1);
  CHECK_NOTHROW(rank.collect({*good}));
  CHECK(rank.get_walkers_weight() == 1); CHECK(rank.getSampleCount() == 1);
}
} // namespace qmcplusplus

namespace qmcplusplus
{
TEST_CASE("Resolved electron energy fields exclude the ionic listener share", "[estimators][spin_contract]")
{
  auto pool = energyPool();
  auto& particles = *pool.getParticleSet("e");
  Libxml2Document doc;
  REQUIRE(doc.parseFromString("<estimator type='EnergyDensity' name='resolved' dynamic='e' static='ion'>" + full_grid + "</estimator>"));
  NEEnergyDensityEstimator estimator(EnergyDensityInput(doc.getRoot()), pool.getPool());
  Access::kinetic(estimator, 0, {2,3});
  Access::potential(estimator, 0, {5,7});
  Access::ionPotential(estimator, 0, {11});
  OperatorEstBase::MCPWalker walker(2);
  FakeRandom<QMCTraits::FullPrecRealType> rng;
  estimator.accumulate({walker}, {particles}, {}, {}, rng);
  const auto& grid = Access::grid(estimator, 0);
  REQUIRE(grid.cols() == 6);
  CHECK(grid(0, 0) + grid(1, 0) == 3);
  CHECK(grid(0, 3) + grid(1, 3) == 2);
  CHECK(grid(0, 1) + grid(1, 1) == grid(0, 4) + grid(1, 4));
  CHECK(grid(0, 2) + grid(1, 2) == grid(0, 5) + grid(1, 5) + 11);
}
}

#include "QMCHamiltonians/CoulombPotential.h"
#include "Utilities/ResourceCollection.h"
namespace qmcplusplus
{
TEST_CASE("Open Coulomb listener resources preserve scalar and ionic pair shares", "[estimators][spin_contract][energy_direct]")
{
  const SimulationCell cell;
  ParticleSet electrons(cell),ions(cell);
  electrons.setName("e"); electrons.create({2}); electrons.getSpeciesSet().addSpecies("u");
  electrons.getSpeciesSet()(electrons.getSpeciesSet().addAttribute("charge"),0)=-1;
  electrons.getSpeciesSet()(electrons.getSpeciesSet().addAttribute("mass"),0)=1;
  electrons.resetGroups(); electrons.R={{.2,.2,.2},{.8,.2,.2}};
  ions.setName("ion"); ions.create({2}); ions.getSpeciesSet().addSpecies("H");
  ions.getSpeciesSet()(ions.getSpeciesSet().addAttribute("charge"),0)=1;
  ions.resetGroups(); ions.R={{0,0,0},{1.2,0,0}}; ions.update();
  CoulombPotential ab(ions,electrons,true),ee(electrons,true,false),ii(ions,false,false);
  electrons.update();
  for (int mode=0;mode<3;++mode)
  {
    CoulombPotential& potential=mode==0 ? ab : mode==1 ? ee : ii;
    RefVectorWithLeader<OperatorBase> operators(potential,{potential});
    RefVectorWithLeader<ParticleSet> particles(electrons,{electrons});
    ResourceCollection resources("open_coulomb_listener"); potential.createResource(resources);
    ResourceCollectionTeamLock<OperatorBase> lock(resources,operators);
    Vector<QMCTraits::RealType> electron_values,ion_values;
    std::vector<ListenerVector<QMCTraits::RealType>> electron_listeners,ion_listeners;
    electron_listeners.emplace_back("electrons",[&](int,const std::string&,const auto& values){electron_values=values;});
    ion_listeners.emplace_back("ions",[&](int,const std::string&,const auto& values){ion_values=values;});
    for (int move=0;move<2;++move)
    {
      electrons.R[0][0]+=.03; electrons.update();
      double expected=0;
      auto inverse_distance=[](const auto& a,const auto& b){auto dr=a-b;return 1/std::sqrt(dot(dr,dr));};
      if (mode==0)
        for (int i=0;i<2;++i) for (int j=0;j<2;++j) expected-=inverse_distance(electrons.R[i],ions.R[j]);
      else if (mode==1) expected=inverse_distance(electrons.R[0],electrons.R[1]);
      else expected=inverse_distance(ions.R[0],ions.R[1]);
      potential.mw_evaluatePerParticle(operators,particles,electron_listeners,ion_listeners);
      const double electronic=std::accumulate(electron_values.begin(),electron_values.end(),0.0);
      const double ionic=std::accumulate(ion_values.begin(),ion_values.end(),0.0);
      const double tolerance=std::is_same_v<QMCTraits::RealType,float> ? 2e-5 : 1e-10;
      CHECK(potential.getValue()==Approx(expected).margin(tolerance));
      CHECK(electronic+ionic==Approx(expected).margin(tolerance));
      CHECK(electronic==Approx(mode==0 ? expected/2 : mode==1 ? expected : 0).margin(tolerance));
      CHECK(ionic==Approx(mode==0 ? expected/2 : mode==2 ? expected : 0).margin(tolerance));
    }
  }
}
}

namespace qmcplusplus
{
TEST_CASE("Resolved compatibility energy grids preserve species and outside allocation", "[estimators][spin_contract][energy_direct]")
{
  for (const bool point_ions : {false,true})
  {
    auto pool=energyPool(); auto& particles=*pool.getParticleSet("e");
    particles.getSpeciesSet().addSpecies("d"); particles.create({1,1});
    particles.R={{.25,.2,.2},{.75,.2,.2}};
    Libxml2Document doc;
    REQUIRE(doc.parseFromString(std::string(testing::EnergyDensityInputs::getXml(testing::EnergyDensityInputs::valid::CELL))));
    xmlSetProp(doc.getRoot(),BAD_CAST "spin_resolved",BAD_CAST "yes");
    xmlSetProp(doc.getRoot(),BAD_CAST "ion_points",BAD_CAST (point_ions ? "yes" : "no"));
    NEEnergyDensityEstimator estimator(EnergyDensityInput(doc.getRoot()),pool.getPool());
    Access::kinetic(estimator,0,{2,3}); Access::potential(estimator,0,{5,7}); Access::ionPotential(estimator,0,{11});
    OperatorEstBase::MCPWalker walker(2); FakeRandom<QMCTraits::FullPrecRealType> rng;
    estimator.accumulate({walker},{particles},{},{},rng);
    auto grids=estimator.getSpaceGrids(); REQUIRE(grids.size()==1);
    std::array<double,9> sum{};
    const auto& values=grids[0].get().getDataVector();
    for (size_t i=0;i<values.size();++i) sum[i%9]+=values[i];
    for (int field=0;field<9;++field) sum[field]+=Access::outside(estimator)[field];
    const std::array<double,9> expected{{point_ions ? 2.0 : 3.0,5,point_ions ? 12.0 : 23.0,1,2,5,1,3,7}};
    for (int field=0;field<9;++field) CHECK(sum[field]==Approx(expected[field]));
    if (point_ions) CHECK(Access::ions(estimator)(0,2)==11);
  }
}
}
