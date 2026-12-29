//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
// Copyright (c) 2026 QMCPACK developers.
//////////////////////////////////////////////////////////////////////////////////////
#include <catch2/catch_test_macros.hpp>
#include "Utilities/for_testing/Catch2Approx.h"
#include "EnergyDensityEstimator.h"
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
  static auto grid(const NEEnergyDensityEstimator& estimator, int group)
  {
    const auto voxels = estimator.geometry_.parameters().npoints;
    Matrix<NEEnergyDensityEstimator::FullPrecReal> snapshot(voxels, 3);
    std::copy_n(estimator.get_data().data() + group * estimator.species_stride_, snapshot.size(), snapshot.data());
    return snapshot;
  }
  static const auto* outside(const NEEnergyDensityEstimator& estimator, int group = 0)
  { return estimator.get_data().data() + (group + 1) * estimator.species_stride_ - 3; }
  static const auto* ions(const NEEnergyDensityEstimator& estimator)
  { return estimator.get_data().data() + estimator.ionOffset(); }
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
  ions->getSpeciesSet().addSpecies("H");
  ions->create({1});
  ions->R[0] = {0.75, 0.5, 0.5};
  pool.addParticleSet(std::move(ions));
  return pool;
}
const std::string full_grid = R"(<parameter name="grid">2 1 1</parameter>
  <parameter name="cell">1 0 0 0 1 0 0 0 1</parameter><parameter name="corner">0 0 0</parameter>)";
using Access = testing::EnergyDensityAccess;
}

TEST_CASE("EnergyDensity conserves weighted dynamic fields and fixed-site energies", "[estimators][energy_direct][estimator_append]")
{
  if (OHMMS::Controller->rank() != 0)
    return;
  auto pool = energyPool();
  auto& particles = *pool.getParticleSet("e");
  Libxml2Document doc;
  REQUIRE(doc.parseFromString("<estimator type='EnergyDensity' name='ed' static='ion'>" + full_grid + "</estimator>"));
  NEEnergyDensityEstimator estimator(EnergyDensityInput(doc.getRoot()), pool.getPool());
  auto clone = estimator.spawnCrowdClone();
  auto& crowd = dynamic_cast<NEEnergyDensityEstimator&>(*clone);
  RefVector<OperatorEstBase> crowds{crowd};
  FakeRandom<OHMMS_PRECISION_FULL> rng;
  hdf_archive file;
  REQUIRE(file.create("energy_direct_blocks.h5"));
  file.push("parent", true);
  estimator.registerOperatorEstimator(file);
  for (int block = 0; block < 2; ++block)
  {
    estimator.zero();
    for (int sample = 0; sample < 2; ++sample)
    {
      OperatorEstBase::MCPWalker walker(2);
      walker.Weight = sample ? 3 : 1;
      particles.R[0][0] = sample ? 1.25 : 0.25;
      Access::kinetic(crowd, 0, {1, 2});
      Access::potential(crowd, 0, {3, 4});
      Access::ionPotential(crowd, 0, {Access::Real(sample ? 7 : 3)});
      crowd.accumulate({walker}, {particles}, {}, {}, rng);
    }
    estimator.collect(crowds);
    estimator.zero(crowds);
    REQUIRE(estimator.getSampleCount() == 2);
    REQUIRE(estimator.get_walkers_weight() == 4);
    estimator.normalize(0.25);
    const auto grid = Access::grid(estimator, 0);
    CHECK(grid(0, 0) == Approx(.25));
    CHECK(grid(1, 0) == Approx(1));
    CHECK(grid(0, 1) + grid(1, 1) + Access::outside(estimator)[1] == Approx(3));
    CHECK(grid(0, 2) + grid(1, 2) + Access::outside(estimator)[2] == Approx(7));
    CHECK(Access::outside(estimator)[0] == Approx(.75));
    CHECK(Access::ions(estimator)[0] == Approx(6));
    estimator.write(file);
    CHECK(file.group_path_as_string() == "parent");
  }
  testing::checkCustomOutputAppend(estimator, file,
      {"ed/species/0/value", "ed/outside/species/0/value", "ed/fixed_species/0/value", "ed/variables/nsamples"});
  std::vector<int> grid_indices;
  REQUIRE(file.readEntry(grid_indices, "ed/output_metadata/fixed_species/0/grid_indices"));
  CHECK(grid_indices == std::vector<int>{1});
  std::vector<double> edges;
  REQUIRE(file.readEntry(edges, "ed/output_metadata/bin_edges/0"));
  CHECK(edges == std::vector<double>{0, .5, 1});
  file.pop();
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
TEST_CASE("EnergyDensity records zero fixed-site energy when no fixed listener reports", "[estimators][energy_direct]")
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
  CHECK(values(0, 0) + values(1, 0) == Approx(2));
  CHECK(Access::ions(estimator)[0] == 0);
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
  CHECK(values(0, 0) + values(1, 0) == 2);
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
    CHECK(grid(0, 0) + grid(1, 0) == 6);
    CHECK(grid(0, 1) + grid(1, 1) == 9);
    CHECK(grid(0, 2) + grid(1, 2) == 21);
    CHECK(Access::ions(estimator)[0] == 15);
  }
}

TEST_CASE("EnergyDensity records fixed-site grid indices across periodic and open axes", "[estimators][energy_direct]")
{
  if (OHMMS::Controller->rank() != 0)
    return;
  for (const bool periodic_x : {true, false})
  {
    Lattice lattice;
    lattice.BoxBConds = {periodic_x, true, true};
    lattice.R.diagonal(1);
    lattice.reset();
    auto pool = energyPool(&lattice);
    auto& particles = *pool.getParticleSet("e");
    particles.R[0][0] = 1.25;
    pool.getParticleSet("ion")->R[0][0] = 1.25;
    Libxml2Document doc;
    REQUIRE(doc.parseFromString("<estimator type='EnergyDensity' dynamic='e' static='ion'>" + full_grid + "</estimator>"));
    NEEnergyDensityEstimator estimator(EnergyDensityInput(doc.getRoot()), pool.getPool());
    OperatorEstBase::MCPWalker walker(2);
    FakeRandom<double> rng;
    Access::ionPotential(estimator, 0, {5});
    estimator.accumulate({walker}, {particles}, {}, {}, rng);
    CHECK(Access::outside(estimator)[0] == (periodic_x ? 0 : 1));
    CHECK(Access::ions(estimator)[0] == 5);
    hdf_archive file;
    REQUIRE(file.create(periodic_x ? "energy_periodic.h5" : "energy_mixed.h5"));
    estimator.registerOperatorEstimator(file);
    std::vector<int> indices;
    REQUIRE(file.readEntry(indices, "EnergyDensity/output_metadata/fixed_species/0/grid_indices"));
    CHECK(indices == std::vector<int>{periodic_x ? 0 : -1});
  }
}

TEST_CASE("EnergyDensity validates every crowd payload before collection", "[estimators][energy_direct][affine_cache]")
{
  auto pool = energyPool(); auto& particles = *pool.getParticleSet("e");
  Libxml2Document doc;
  REQUIRE(doc.parseFromString("<estimator type='EnergyDensity' dynamic='e'>" + full_grid + "</estimator>"));
  NEEnergyDensityEstimator rank(EnergyDensityInput(doc.getRoot()), pool.getPool());
  auto good = rank.spawnCrowdClone();
  REQUIRE(doc.parseFromString("<estimator type='EnergyDensity' dynamic='e'><parameter name='grid'>3 1 1</parameter>"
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
  REQUIRE(grid.cols() == 3);
  CHECK(grid(0, 0) + grid(1, 0) == 2);
  CHECK(grid(0, 1) + grid(1, 1) == 5);
  CHECK(grid(0, 2) + grid(1, 2) == 12);
  CHECK(Access::ions(estimator)[0] == 11);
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
