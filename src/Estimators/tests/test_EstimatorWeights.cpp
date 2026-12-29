// Copyright (c) 2026 QMCPACK developers. Distributed under the UIUC/NCSA license.
#include "EstimatorWeightTesting.h"
#include "CPU/finite.hpp"
#include "SpinDensityNew.h"
#include "StructureFactorEstimator.h"
#include "EnergyDensityEstimator.h"
#include "PairCorrelationEstimator.h"
#include "MomentumDistribution.h"
#include "OneBodyDensityMatrices.h"
#include "MagnetizationDensity.h"
#include "Particle/ParticleSetPool.h"
#include "QMCWaveFunctions/WaveFunctionComponent.h"
#include "OhmmsData/Libxml2Doc.h"
#include "Message/CommOperators.h"
#include "EstimatorManagerCrowd.h"
#include "EstimatorManagerNewTest.h"
#include "LocalEnergyEstimator.h"
#include "QMCHamiltonians/QMCHamiltonian.h"

namespace qmcplusplus
{
namespace
{
class WeightConstantSPO : public SPOSet
{
public:
  WeightConstantSPO(const Lattice& lattice) : SPOSet("constant", 1)
  {
    OrbitalProvenance info;
    orbital_provenance::Function f;
    orbital_provenance::Cell frame;
    for(int i=0;i<3;++i) for(int j=0;j<3;++j) frame[3*i+j]=lattice.R(i,j);
    f.normalization={lattice.Volume,orbital_provenance::NormDomain::simulation_cell,frame,
                     "analytic constant fixture integral"};
    info.functions.push_back(f); setOrbitalProvenance(std::move(info));
  }
  std::string getClassName() const override { return "WeightConstantSPO"; }
  bool isParticleContextIndependent() const override { return true; }
  std::unique_ptr<SPOSet> makeClone() const override { return std::make_unique<WeightConstantSPO>(*this); }
  void evaluateValue(const ParticleSet&, int, ValueVector& values) override { values = 1; }
  void evaluateVGL(const ParticleSet&, int, ValueVector& values, GradVector& gradients, ValueVector& laps) override
  { values = 1; gradients = 0; laps = 0; }
};
class UndefinedRatio : public WaveFunctionComponent
{
public:
  std::string getClassName() const override { return "UndefinedRatio"; }
  PsiValue ratio(ParticleSet&, int) override { throw std::runtime_error("undefined zero-weight ratio"); }
  void evaluateRatios(const VirtualParticleSet&, std::vector<ValueType>&) override
  { throw std::runtime_error("undefined zero-weight ratios"); }
  void evaluateRatiosAlltoOne(ParticleSet&, std::vector<ValueType>&) override
  { throw std::runtime_error("undefined zero-weight ratios"); }
  LogValue evaluateLog(const ParticleSet&, ParticleSet::ParticleGradient&, ParticleSet::ParticleLaplacian&) override
  { return 0; }
  void acceptMove(ParticleSet&, int, bool) override {}
  void restore(int) override {}
  void registerData(ParticleSet&, WFBufferType&) override {}
  LogValue updateBuffer(ParticleSet&, WFBufferType&, bool) override { return 0; }
  void copyFromBuffer(ParticleSet&, WFBufferType&) override {}
  void evaluateDerivatives(ParticleSet&, const OptVariables&, Vector<ValueType>&, Vector<ValueType>&) override {}
  std::unique_ptr<WaveFunctionComponent> makeClone(ParticleSet&) const override
  { return std::make_unique<UndefinedRatio>(*this); }
};
ParticleSetPool weightPool()
{
  ParticleSetPool pool(*OHMMS::Controller);
  Lattice lattice;
  lattice.BoxBConds = true;
  lattice.R.diagonal(2);
  lattice.reset();
  pool.createSimulationCellByLattice(lattice);
  auto particles = std::make_unique<ParticleSet>(pool.getSimulationCell());
  particles->setName("e");
  particles->create({1, 1});
  auto& species = particles->getSpeciesSet();
  species.addSpecies("u");
  species.addSpecies("d");
  const int mass = species.addAttribute("mass");
  species(mass, 0) = species(mass, 1) = 1;
  particles->resetGroups();
  particles->R = {{0.25, 0.25, 0.25}, {0.75, 0.75, 0.75}};
  particles->update();
  pool.addParticleSet(std::move(particles));
  auto ions = std::make_unique<ParticleSet>(pool.getSimulationCell());
  ions->setName("ion0");
  ions->create({1});
  ions->getSpeciesSet().addSpecies("C");
  ions->R[0] = {0.5, 0.5, 0.5};
  ions->update();
  pool.addParticleSet(std::move(ions));
  return pool;
}
}

TEST_CASE("Batched estimators preflight weights and ignore zero-weight wavefunctions", "[estimators][weight_contract]")
{
  auto pool = weightPool();
  auto& particles = *pool.getParticleSet("e");
  SPOSet::SPOMap bases;
  bases.emplace("constant", std::make_unique<WeightConstantSPO>(particles.getLattice()));
  RuntimeOptions options;
  TrialWaveFunction unit(options), undefined(options);
  undefined.addComponent(std::make_unique<UndefinedRatio>());
  Libxml2Document xml;
  std::vector<std::unique_ptr<OperatorEstBase>> estimators;
  REQUIRE(xml.parseFromString("<estimator type='SpinDensity' name='sd'><parameter name='grid'>2 2 2</parameter></estimator>"));
  SpinDensityNew density(SpinDensityInput(xml.getRoot()), particles.getLattice(), particles.getSpeciesSet());
  estimators.push_back(density.spawnCrowdClone());
  REQUIRE(xml.parseFromString("<estimator type='StructureFactor' name='sf' target='e'><parameter name='kpoints'>0 0 0</parameter></estimator>"));
  estimators.push_back(std::make_unique<StructureFactorEstimator>(StructureFactorInput(xml.getRoot()), pool.getPool()));
  REQUIRE(xml.parseFromString("<estimator type='EnergyDensity' name='ed' dynamic='e' static='ion0'><parameter name='grid'>2 2 2</parameter></estimator>"));
  estimators.push_back(std::make_unique<NEEnergyDensityEstimator>(EnergyDensityInput(xml.getRoot()), pool.getPool()));
  REQUIRE(xml.parseFromString("<estimator type='PairCorrelation' name='pair' num_bin='2' rmax='1'/>"));
  estimators.push_back(std::make_unique<PairCorrelationEstimator>(PairCorrelationInput(xml.getRoot()), pool.getPool(), particles));
  REQUIRE(xml.parseFromString("<estimator type='MomentumDistribution' name='md' samples='2' kmax='1'/>"));
  estimators.push_back(std::make_unique<MomentumDistribution>(MomentumDistributionInput(xml.getRoot()), particles));
  REQUIRE(xml.parseFromString("<estimator type='OneBodyDensityMatrices' name='rdm'><parameter name='basis'>constant</parameter>"
      "<parameter name='integrator'>uniform</parameter><parameter name='samples'>2</parameter></estimator>"));
  estimators.push_back(std::make_unique<OneBodyDensityMatrices>(OneBodyDensityMatricesInput(xml.getRoot()), particles.getLattice(),
                                                              particles.getSpeciesSet(), bases, particles));
  particles.update();
  for (auto& estimator : estimators)
  {
    testing::checkEstimatorWeightErrors(*estimator, particles, unit);
    testing::checkZeroWeight(*estimator, particles, undefined, estimator->getMyType() == "EnergyDensity");
  }
#ifdef QMC_COMPLEX
  ParticleSet spinor_particles(particles.getSimulationCell());
  spinor_particles.getSpeciesSet().addSpecies("e");
  spinor_particles.create({2});
  spinor_particles.setSpinor(true);
  spinor_particles.R = particles.R;
  spinor_particles.spins[0] = 0.3;
  spinor_particles.spins[1] = 1.7;
  REQUIRE(xml.parseFromString("<estimator type='MagnetizationDensity' name='mg'><parameter name='grid'>2 2 2</parameter>"
      "<parameter name='integrator'>montecarlo</parameter><parameter name='samples'>4</parameter></estimator>"));
  MagnetizationDensity magnetization(MagnetizationDensityInput(xml.getRoot()), spinor_particles);
  testing::checkEstimatorWeightErrors(magnetization, spinor_particles, unit);
  testing::checkZeroWeight(magnetization, spinor_particles, undefined);
#endif
}

TEST_CASE("A rank-local estimator weight error is not a collective exception", "[estimators][weight_contract_mpi]")
{
  auto& comm = *OHMMS::Controller;
  auto pool = weightPool();
  auto& particles = *pool.getParticleSet("e");
  Libxml2Document xml;
  REQUIRE(xml.parseFromString("<estimator type='SpinDensity' name='sd'><parameter name='grid'>2 2 2</parameter></estimator>"));
  SpinDensityNew rank(SpinDensityInput(xml.getRoot()), particles.getLattice(), particles.getSpeciesSet());
  auto crowd = rank.spawnCrowdClone();
  OperatorEstBase::MCPWalker walker(2);
  walker.Weight = comm.rank() == comm.size() - 1 ? -0.5 : 1;
  testing::WeightCountingRandom rng;
  int caught = 0;
  try { crowd->accumulate({walker}, {particles}, {}, {}, rng); }
  catch (const std::runtime_error& error)
  {
    caught = 1;
    CHECK(dynamic_cast<const UniformCommunicateError*>(&error) == nullptr);
    CHECK(crowd->get_walkers_weight() == 0);
  }
  comm.allreduce(caught);
  CHECK(caught == 1);
}
TEST_CASE("Crowd weight preflight preserves counters and all accumulators", "[estimators][weight_contract]")
{
  auto pool = weightPool();
  auto& particles = *pool.getParticleSet("e");
  QMCHamiltonian ham;
  EstimatorManagerNew manager(ham, *OHMMS::Controller);
  testing::EstimatorManagerNewTestAccess access(manager);
  access.addScalar(std::make_unique<LocalEnergyEstimator>(ham, false));
  Libxml2Document xml;
  REQUIRE(xml.parseFromString("<estimator type='SpinDensity' name='sd'><parameter name='grid'>2 2 2</parameter></estimator>"));
  manager.addEstOperator(std::make_unique<SpinDensityNew>(SpinDensityInput(xml.getRoot()), particles.getLattice(),
                                                       particles.getSpeciesSet()));
  EstimatorManagerCrowd crowd(manager);
  crowd.startBlock(4);
  OperatorEstBase::MCPWalker good(2), bad(2);
  good.Weight = 2;
  good.Properties(WalkerProperties::LOCALENERGY) = 3;
  good.Properties(WalkerProperties::LOCALPOTENTIAL) = 5;
  bad.Properties = good.Properties;
  testing::WeightCountingRandom rng;
  crowd.accumulate({good}, {particles}, {}, {}, rng);
  auto snapshot = [&]() {
    std::vector<double> state{double(crowd.get_block_num_samples()), crowd.get_block_weight()};
    auto append = [&](const ScalarEstimatorBase& estimator) {
      for (const auto& scalar : estimator.scalars)
      {
        state.push_back(scalar.result()); state.push_back(scalar.result2()); state.push_back(scalar.count());
      }
    };
    append(crowd.get_main_estimator());
    for (const ScalarEstimatorBase& estimator : crowd.get_scalar_estimators()) append(estimator);
    for (const OperatorEstBase& estimator : crowd.get_operator_estimators())
    {
      state.push_back(estimator.get_walkers_weight());
      PooledData<double> packed; estimator.packData(packed);
      for (std::size_t i = 0; i < packed.size(); ++i) state.push_back(packed.data()[i]);
    }
    return state;
  };
  const auto original = snapshot();
  for (const double invalid : {-0.5, qmcplusplus::numeric_limits<double>::infinity(),
                               qmcplusplus::numeric_limits<double>::quiet_NaN()})
  {
    bad.Weight = invalid;
    CHECK_THROWS_AS(crowd.accumulate({good, bad}, {particles, particles}, {}, {}, rng), std::runtime_error);
    CHECK(snapshot() == original);
  }
  // A zero-weight state contributes to the measurement count, but neither a
  // scalar estimator nor an operator should evaluate its undefined observable.
  bad.Weight = 0;
  std::fill(bad.Properties.begin(), bad.Properties.end(), qmcplusplus::numeric_limits<double>::quiet_NaN());
  CHECK_NOTHROW(crowd.accumulate({bad}, {particles}, {}, {}, rng));
  auto with_zero = snapshot();
  REQUIRE(with_zero.size() == original.size());
  CHECK(with_zero[0] == original[0] + 1);
  with_zero[0] = original[0];
  CHECK(with_zero == original);
  CHECK(rng.calls == 0);
}
TEST_CASE("Bulk finite classification preserves IEEE diagnostics in fast-math callers", "[estimators][weight_contract]")
{
  auto check = [](auto initial) {
    using T = decltype(initial);
    std::array<T, 65> values;
    values.fill(T(0.25));
    values[0] = std::numeric_limits<T>::max();
    values[1] = -std::numeric_limits<T>::max();
    values[2] = -T(0);
    values[3] = std::numeric_limits<T>::denorm_min();
    CHECK(qmcplusplus::allFinite(values.data(), values.size()));
    CHECK(qmcplusplus::allFinite(static_cast<const T*>(nullptr), 0));
    for (const T invalid : {qmcplusplus::numeric_limits<T>::quiet_NaN(),
                            qmcplusplus::numeric_limits<T>::infinity(), -qmcplusplus::numeric_limits<T>::infinity()})
      for (const int index : {0, 17, 64})
      {
        values.fill(T(0.25)); values[index] = invalid;
        CHECK_FALSE(qmcplusplus::allFinite(values.data(), values.size()));
        CHECK(qmcplusplus::allFinite(values.data(), index));
        CHECK(qmcplusplus::allFinite(values.data() + index + 1, values.size() - index - 1));
      }
  };
  check(float(0)); check(double(0));
}
} // namespace qmcplusplus
