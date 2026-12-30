//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
//
// Copyright (c) 2025 QMCPACK developers.
//
// File developed by: Peter Doak, doakpw@ornl.gov, Oak Ridge National Lab
//
// File created by: Peter Doak, doakpw@ornl.gov, Oak Ridge National Lab
//////////////////////////////////////////////////////////////////////////////////////

/** \file
 *  Tests for the OneBodyDensityMatrices.
 *  We can't reason about the state of the global Random in tests. A User can run only some tests,
 *  new tests will get added, other tests modified so global Random is called more times or fewer.
 *  Use of FakeRandom in unit tests in other tests of this executable can result in ambiguity
 *  about which global Random this test will have have access to as well.
 *  But several ParticleSet functions use the global Random so we have to avoid the normal
 *  sequence of particleset state transforms and set particle positions explicitly.
 */
#include <catch2/catch_test_macros.hpp>
#include "Utilities/for_testing/Catch2Approx.h"

#include <iostream>
#include "OneBodyDensityMatrices.h"
#include "QMCWaveFunctions/OrbitalSource.h"
#include "QMCWaveFunctions/BsplineFactory/SplineSourceMetrics.h"
#ifdef QMC_COMPLEX
#include "QMCWaveFunctions/BsplineFactory/SplineC2C.h"
#else
#include "QMCWaveFunctions/BsplineFactory/SplineR2R.h"
#endif

#include "ValidOneBodyDensityMatricesInput.h"
#include "InvalidOneBodyDensityMatricesInput.h"
#include "EstimatorTesting.h"
#include "GenerateRandomParticleSets.h"
#include "EstimatorInput.h"
#include "ParticleSet.h"
#include "TrialWaveFunction.h"
#include "OhmmsData/Libxml2Doc.h"
#include "Message/UniformCommunicateError.h"
#include <MinimalParticlePool.h>
#include <MinimalWaveFunctionPool.h>
#include "Utilities/StdRandom.h"
#include "Utilities/StlPrettyPrint.hpp"
#include "Utilities/ProjectData.h"
#include "Utilities/for_testing/NativeInitializerPrint.hpp"
#include "CPU/math.hpp"

#include "OneBodyDensityMatricesTest.h"
#include <catch2/matchers/catch_matchers.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include "EstimatorAppendTest.h"
#include "FakeRandom.h"

namespace qmcplusplus
{

/** set to true to generate new random R for particles.
 *  EXPECT all tests to fail in this case!
 */
constexpr bool generate_test_data = false;
// set to true to dump obdm for same R but perhaps different RNG effecting the integration.
constexpr bool dump_obdm = false;

namespace testing
{
using OBDMI = OneBodyDensityMatricesInput;

template<typename T>
class OneBodyDensityMatricesTests
{
public:
  using Evaluators  = OneBodyDensityMatricesInput::Evaluator;
  using Integrators = OneBodyDensityMatricesInput::Integrator;
  using Sampling    = OneBodyDensityMatrices::Sampling;
  using MCPWalker   = OneBodyDensityMatrices::MCPWalker;
  using Data        = OneBodyDensityMatrices::Data;
  using Real        = Data::value_type;

  void testCopyConstructor(const OneBodyDensityMatrices& obdm)
  {
    OneBodyDensityMatrices obdm2(obdm);
    CHECK(obdm.sampling_ == obdm2.sampling_);
    CHECK(obdm.data_ != obdm2.data_);
  }

  OneBodyDensityMatricesTests() = default;
  void testGenerateSamples(ValidOneBodyDensityMatricesInput::valid input,
                           OneBodyDensityMatrices& obdm,
                           ParticleSet& pset_target,
                           StdRandom<T>& rng)
  {
    using Input = ValidOneBodyDensityMatricesInput;
    switch (input)
    {
    case (Input::valid::VANILLA):
      {
        const auto before = obdm.nmoves_;
        const auto extra = obdm.warmed_up_ ? 0 : obdm.input_.get_warmup_samples();
        obdm.generateSamples(1.0, pset_target, rng);
        CHECK(obdm.nmoves_ == before + 64 + extra);
      }
      break;
    case (Input::valid::SCALE):
      obdm.generateSamples(1.0, pset_target, rng);
      CHECK(obdm.nmoves_ == 0);
      break;
    case (Input::valid::GRID):
      obdm.generateSamples(1.0, pset_target, rng);
      CHECK(obdm.nmoves_ == 0);
      CHECK(obdm.samples_ == pow(22, OHMMS_DIM));
      break;
    }
  }

  void testGenerateSamplesForSpinor(ValidOneBodyDensityMatricesInput::valid input,
                                    OneBodyDensityMatrices& obdm,
                                    ParticleSet& pset_target,
                                    StdRandom<T>& rng)
  {
    testGenerateSamples(input, obdm, pset_target, rng);
    //confirm that the spins were sampled, will be zero if not
    CHECK(obdm.is_spinor_ == true);
    CHECK(std::abs(obdm.spcur_) > 1e-8);
  }

  /** Checking approximate equality for complex valued data as
   *  two reals is not consistent with testing practices elsewhere in the code.
   *  Values that are slightly off may now fall in approximation limit properly.
   *
   *  The smell from OperatorEstBase continuing the tradition of
   *  packing everything into a Real buffer is not lost on me.
   */
  void checkData(Real* ref_in, Real* test_in, size_t size)
  {
    if constexpr (IsComplex_t<OneBodyDensityMatrices::Value>::value)
    {
      size /= 2;
      auto* ref_data  = reinterpret_cast<std::complex<Real>*>(ref_in);
      auto* test_data = reinterpret_cast<std::complex<Real>*>(test_in);
      for (size_t id = 0; id < size; ++id)
#if defined(MIXED_PRECISION)
        CHECK(ref_data[id] == ComplexApprox(test_data[id]).epsilon(6e-4));
#else
        CHECK(ref_data[id] == ComplexApprox(test_data[id]));
#endif
    }
    else
    {
      for (size_t id = 0; id < size; ++id)
#if defined(MIXED_PRECISION)
        CHECK(ref_in[id] == Approx(test_in[id]).epsilon(1e-4));
#else
        CHECK(ref_in[id] == Approx(test_in[id]));
#endif
    }
  }

  /** no change test for accumulate
   */
  void testAccumulate(OneBodyDensityMatrices& obdm,
                      RefVector<MCPWalker>& walkers,
                      RefVector<ParticleSet>& psets,
                      RefVector<TrialWaveFunction>& twfcs,
                      StdRandom<T>& rng)
  {
    auto reference = obdm.spawnCrowdClone();
    auto& separate = dynamic_cast<OneBodyDensityMatrices&>(*reference);
    auto separate_rng = rng;
    obdm.implAccumulate(walkers, psets, twfcs, rng);
    for (size_t iw = 0; iw < walkers.size(); ++iw)
      separate.implAccumulate({walkers[iw]}, {psets[iw]}, {twfcs[iw]}, separate_rng);
    checkData(separate.get_data().data(), obdm.get_data().data(), obdm.get_data().size());
  }

  /** no change test for evaluateMatrix.
   */
  void testEvaluateMatrix(OneBodyDensityMatrices& obdm,
                          ParticleSet& pset,
                          TrialWaveFunction& trial_wavefunction,
                          MCPWalker& walker,
                          StdRandom<T>& rng)
  {
    obdm.evaluateMatrix(pset, trial_wavefunction, walker, rng);
    Data data = directReference(obdm, pset, trial_wavefunction, walker.Weight);
    auto& returned_data = obdm.data_;
    if constexpr (generate_test_data)
      FAIL_CHECK("Test always fails when generating new test reference data.");
    else
    {
      const double tolerance=std::is_same_v<QMCTraits::RealType,float> ?
          (IsComplex_t<OneBodyDensityMatrices::Value>::value ? 6e-4 : 1e-4) : 2e-10;
      REQUIRE(returned_data.size()==data.size());
      for(std::size_t i=0;i<data.size();++i)
        CHECK(std::abs(returned_data[i]-data[i]) <= tolerance*std::max(1.,std::abs(data[i])));
    }
  }

  static Data directReference(OneBodyDensityMatrices& obdm, ParticleSet& particles, TrialWaveFunction& psi, double weight)
  {
    // The fixture contains two four-orbital Slater determinants and no Jastrow.
    // Evaluate ratios by explicit determinant permutations, independently of the
    // production inverse/cache/ratio code, and form the defining scalar product.
    // Samples and the selected basis evaluator are shared deliberately. Source
    // construction has independent source-file/analytic physical oracles; this
    // scalar determinant/permutation oracle checks ratios and contractions.
    using Value = OneBodyDensityMatrices::FullPrecValue;
    using Measurement = OneBodyDensityMatrices::MeasurementComplex;
    Data result(obdm.data_.size(), 0);
    auto bases = obdm.bases_;
    auto& trial=const_cast<SPOSet&>(psi.getSPOSet("spo_for_dets"));
    REQUIRE(trial.getOrbitalSetSize()==4);
    const auto determinant=[](const Matrix<Value>& matrix) {
      std::array<int,4> order{0,1,2,3};
      Value total=0;
      do
      {
        int inversions=0;
        Value term=1;
        for(int row=0;row<4;++row)
        {
          term*=matrix(row,order[row]);
          for(int j=0;j<row;++j) inversions+=order[j]>order[row];
        }
        total+=(inversions%2 ? -term : term);
      } while(std::next_permutation(order.begin(),order.end()));
      return total;
    };
    for (size_t s = 0; s < obdm.species_sizes_.size(); ++s)
    {
      if (obdm.species_basis_[s] < 0)
        continue;
      auto& basis = bases[obdm.species_basis_[s]];
      REQUIRE(obdm.species_sizes_[s]==4);
      Matrix<Value> slater(4,4);
      SPOSet::ValueVector trial_values(4);
      for(int row=0;row<4;++row)
      {
        const int electron=obdm.species_firsts_[s]+row;
        particles.makeMove(electron,QMCTraits::PosType(0));
        trial.evaluateValue(particles,electron,trial_values);
        particles.rejectMove(electron);
        for(int column=0;column<4;++column) slater(row,column)=trial_values[column];
      }
      const Value original=determinant(slater);
      REQUIRE(std::abs(original)>0);

      const auto size = basis.size();
      std::vector<Measurement> at_particle(size), at_sample(size);
      for (int n = 0; n < obdm.species_sizes_[s]; ++n)
      {
        const int p = obdm.species_firsts_[s] + n;
        basis.evaluate(particles, OneBodyDensityMatrices::Position(particles.R[p]),
                       particles.spins[p], obdm.is_spinor_, false, p);
        for (std::size_t orbital = 0; orbital < size; ++orbital)
          at_particle[orbital] = basis.template value<Measurement>(orbital);
        for (size_t m = 0; m < obdm.samples_; ++m)
        {
          const double spin = obdm.is_spinor_ ? obdm.ssamples_[m] : particles.spins[p];
          basis.evaluate(particles, obdm.rsamples_[m], spin, obdm.is_spinor_, false, p);
          for (std::size_t orbital = 0; orbital < size; ++orbital)
            at_sample[orbital] = basis.template value<Measurement>(orbital);
          particles.makeMoveWithSpin(p, QMCTraits::PosType(obdm.rsamples_[m]) - particles.R[p], spin - particles.spins[p]);
          trial.evaluateValue(particles,p,trial_values);
          auto replaced=slater;
          for(int column=0;column<4;++column) replaced(n,column)=trial_values[column];
          const Value ratio=determinant(replaced)/original;
          particles.rejectMove(p);
          for (size_t b = 0; b < size; ++b)
            for (size_t c = 0; c < size; ++c)
            {
              const auto value = std::conj(at_sample[b]) * Measurement(ratio) *
                  at_particle[c] * basis.norms[b] * basis.norms[c] * weight * obdm.samples_weights_[m];
              const size_t offset = (obdm.input_.separateSpeciesChannels() ? obdm.data_offsets_[s] : 0) +
                  (b * size + c) * (obdm.complex_output_ ? 2 : 1);
              result[offset] += std::real(value);
              if (obdm.complex_output_)
                result[offset + 1] += std::imag(value);
            }
        }
      }
    }
    return result;
  }

  void dumpData(OneBodyDensityMatrices& obdm)
  { app_log() << "Here is what is in your OneBodyDensityMatrices:\n" << NativePrint(obdm.data_) << '\n'; }

  void testProposalDetailedBalance()
  {
    for (const double timestep : {0.25, 0.5, 1.0, 2.0})
      for (const double noise : {-0.4, 0.0, 0.4})
      {
        const double old_drift = 0.2, new_drift = 0.1;
        const double displacement = noise + old_drift;
        const double reverse_noise = -displacement - new_drift;
        const double forward_log_density = -noise * noise / (2 * timestep);
        const double reverse_log_density = -reverse_noise * reverse_noise / (2 * timestep);
        const double drift_sum = old_drift + new_drift;
        CHECK(OneBodyDensityMatrices::logProposalRatio(noise * drift_sum, drift_sum * drift_sum,
                                                       1 / timestep) ==
              Approx(reverse_log_density - forward_log_density).margin(1e-7));
      }
  }

private:
  Data getAccumulateData();
  Data getUniqueSpinData();
};

} // namespace testing

TEST_CASE("OneBodyDensityMatrices Gaussian proposal detailed balance", "[estimators][obdm_input_contract]")
{
  testing::OneBodyDensityMatricesTests<QMCTraits::FullPrecRealType> tests;
  tests.testProposalDetailedBalance();
}

TEST_CASE("OneBodyDensityMatrices::OneBodyDensityMatrices", "[estimators]")
{
  using Input        = testing::ValidOneBodyDensityMatricesInput;
  using SpeciesCases = testing::SpeciesCases;
  Libxml2Document doc;
  REQUIRE(doc.parseFromString(Input::getXml(Input::valid::VANILLA)));
  xmlNodePtr node = doc.getRoot();
  OneBodyDensityMatricesInput obdmi(node);
  auto species_set = testing::makeSpeciesSet(SpeciesCases::GOOD);

  ProjectData test_project;
  Communicate& comm(*OHMMS::Controller);

  auto particle_pool = MinimalParticlePool::make_diamondC_1x1x1(comm);
  auto wavefunction_pool =
      MinimalWaveFunctionPool::make_diamondC_1x1x1(test_project.getRuntimeOptions(), comm, particle_pool);
  auto& pset_target = *(particle_pool.getParticleSet("e"));
  // The helper lattice uses a native Tensor_t, which rounds in mixed builds.
  // A valid constructor/copy fixture must use this ParticleSet's full-precision cell.
  const auto& lattice = pset_target.getLattice();
  TrialWaveFunction& psi(wavefunction_pool.getWaveFunction().value());
  auto& spo_map = psi.getSPOMap();

  species_set = pset_target.getSpeciesSet();
  // Good constructor
  OneBodyDensityMatrices obdm(std::move(obdmi), lattice, species_set, spo_map, pset_target);
  // make sure there is something in obdm's data
  testing::OEBAccessor oeba(obdm);
  oeba[0] = 1.0;
  testing::OneBodyDensityMatricesTests<QMCTraits::FullPrecRealType> obdmt;
  obdmt.testCopyConstructor(obdm);

  species_set = testing::makeSpeciesSet(SpeciesCases::NO_MEMBERSIZE);
  CHECK_THROWS_AS(OneBodyDensityMatrices(std::move(obdmi), lattice, species_set, spo_map, pset_target),
                  UniformCommunicateError);
}

TEST_CASE("OneBodyDensityMatrices::generateSamples", "[estimators]")
{
  using Input     = testing::ValidOneBodyDensityMatricesInput;
  using MCPWalker = OperatorEstBase::MCPWalker;

  ProjectData test_project;
  Communicate& comm(*OHMMS::Controller);

  auto particle_pool = MinimalParticlePool::make_diamondC_1x1x1(comm);
  auto wavefunction_pool =
      MinimalWaveFunctionPool::make_diamondC_1x1x1(test_project.getRuntimeOptions(), comm, particle_pool);
  auto& pset_target = *(particle_pool.getParticleSet("e"));
  auto& species_set = pset_target.getSpeciesSet();
  TrialWaveFunction& psi(wavefunction_pool.getWaveFunction().value());
  auto& spo_map = psi.getSPOMap();

  auto samplingCaseRunner = [&pset_target, &species_set, &spo_map](Input::valid test_case) {
    Libxml2Document doc;
    REQUIRE(doc.parseFromString(Input::getXml(test_case)));
    xmlNodePtr node = doc.getRoot();
    OneBodyDensityMatricesInput obdmi(node);

    OneBodyDensityMatrices obDenMat(std::move(obdmi), pset_target.getLattice(), species_set, spo_map, pset_target);

    testing::OneBodyDensityMatricesTests<QMCTraits::FullPrecRealType> obdmt;
    //Get control over which rng is used.
    //we don't want FakeRandom.
    StdRandom<OneBodyDensityMatrices::FullPrecRealType> rng;
    obdmt.testGenerateSamples(test_case, obDenMat, pset_target, rng);
  };

  samplingCaseRunner(Input::valid::VANILLA);
  samplingCaseRunner(Input::valid::SCALE);
  samplingCaseRunner(Input::valid::GRID);
}

#ifdef QMC_COMPLEX
TEST_CASE("OneBodyDensityMatrices::generateSamplesForSpinor", "[estimators]")
{
  using Input     = testing::ValidOneBodyDensityMatricesInput;
  using MCPWalker = OperatorEstBase::MCPWalker;

  ProjectData test_project;
  Communicate& comm(*OHMMS::Controller);

  auto particle_pool = MinimalParticlePool::make_O2_spinor(comm);
  auto wavefunction_pool =
      MinimalWaveFunctionPool::make_O2_spinor(test_project.getRuntimeOptions(), comm, particle_pool);
  auto& pset_target = *(particle_pool.getParticleSet("e"));
  auto& species_set = pset_target.getSpeciesSet();
  TrialWaveFunction& psi(wavefunction_pool.getWaveFunction().value());
  auto& spo_map = psi.getSPOMap();

  auto samplingCaseRunner = [&pset_target, &species_set, &spo_map](Input::valid test_case) {
    Libxml2Document doc;
    REQUIRE(doc.parseFromString(Input::getXml(test_case)));
    xmlNodePtr node = doc.getRoot();
    OneBodyDensityMatricesInput obdmi(node);

    OneBodyDensityMatrices obDenMat(std::move(obdmi), pset_target.getLattice(), species_set, spo_map, pset_target);

    testing::OneBodyDensityMatricesTests<QMCTraits::FullPrecRealType> obdmt;
    //Get control over which rng is used.
    //we don't want FakeRandom.
    StdRandom<OneBodyDensityMatrices::FullPrecRealType> rng;
    obdmt.testGenerateSamplesForSpinor(test_case, obDenMat, pset_target, rng);
  };

  //Spin sampling only added for density sampling
  samplingCaseRunner(Input::valid::VANILLA);
}
#endif

TEST_CASE("OneBodyDensityMatrices::accumulate", "[estimators]")
{
  using Input     = testing::ValidOneBodyDensityMatricesInput;
  using MCPWalker = OperatorEstBase::MCPWalker;

  ProjectData test_project;
  Communicate& comm(*OHMMS::Controller);

  Libxml2Document doc;
  REQUIRE(doc.parseFromString(Input::getXml(Input::valid::VANILLA)));
  xmlNodePtr node = doc.getRoot();
  OneBodyDensityMatricesInput obdmi(node);
  auto particle_pool = MinimalParticlePool::make_diamondC_1x1x1(comm);
  auto wavefunction_pool =
      MinimalWaveFunctionPool::make_diamondC_1x1x1(test_project.getRuntimeOptions(), comm, particle_pool);
  TrialWaveFunction& psi(wavefunction_pool.getWaveFunction().value());
  auto& spo_map     = psi.getSPOMap();
  auto& pset_target = *(particle_pool.getParticleSet("e"));
  auto& pset_source = *(particle_pool.getParticleSet("ion"));
  auto& species_set = pset_target.getSpeciesSet();
  OneBodyDensityMatrices obdm(std::move(obdmi), pset_target.getLattice(), species_set, spo_map, pset_target);

  std::vector<MCPWalker> walkers;
  int nwalkers = 3;
  for (int iw = 0; iw < nwalkers; ++iw)
    walkers.emplace_back(8);

  std::vector<ParticleSet::ParticlePos> deterministic_rs = {{
                                                                {-0.6759092808, 0.835668385, 1.985307097},
                                                                {0.09710352868, -0.76751858, -1.89306891},
                                                                {-0.5605484247, -0.9578875303, 1.476860642},
                                                                {2.585144997, 1.862680197, 3.282609463},
                                                                {-0.1961335093, 1.111888766, -0.578481257},
                                                                {1.794641614, 1.6000278, -0.9474347234},
                                                                {2.157717228, 0.9254754186, 2.263158321},
                                                                {1.883366346, 2.136350632, 3.188981533},
                                                            },
                                                            {
                                                                {-0.2079261839, -0.2796236873, 0.5512072444},
                                                                {-0.2823159397, 0.7537326217, 0.01526880637},
                                                                {3.533515453, 2.433290243, 0.9281452894},
                                                                {2.051767349, 2.312927485, 0.7089259624},
                                                                {-1.043096781, 0.8190526962, -0.1958218962},
                                                                {0.9210210443, 0.7726522088, 0.3962054551},
                                                                {2.043324947, 0.3482068777, 3.39059639},
                                                                {0.9103830457, 2.167978764, 2.341906071},
                                                            },
                                                            {
                                                                {-0.466550231, 0.09173964709, -0.3779250085},
                                                                {-0.4211375415, -2.017466068, -1.691870451},
                                                                {2.090800285, 1.88529861, 2.152359247},
                                                                {2.973145723, 1.718174577, 3.822324753},
                                                                {-0.8552014828, -0.3484517336, -0.2870049179},
                                                                {0.2349359095, -0.5025780797, 0.2305756211},
                                                                {-0.03547382355, 2.279159069, 3.057915211},
                                                                {2.535993099, 1.637133598, 3.689830303},
                                                            }};
  std::vector<ParticleSet> psets =
      testing::generateRandomParticleSets(pset_target, pset_source, deterministic_rs, nwalkers, generate_test_data);

  std::vector<UPtr<TrialWaveFunction>> twfcs(nwalkers);
  for (int iw = 0; iw < nwalkers; ++iw)
    twfcs[iw] = psi.makeClone(psets[iw]);

  StdRandom<OneBodyDensityMatrices::FullPrecRealType> rng;
  rng.init(101);

  auto updateWalker = [](auto& walker, auto& pset_target, auto& trial_wavefunction) {
    pset_target.update(true);
    pset_target.donePbyP();
    trial_wavefunction.evaluateLog(pset_target);
    pset_target.saveWalker(walker);
  };

  for (int iw = 0; iw < nwalkers; ++iw)
    updateWalker(walkers[iw], psets[iw], *(twfcs[iw]));

  auto ref_walkers(makeRefVector<MCPWalker>(walkers));
  auto ref_psets(makeRefVector<ParticleSet>(psets));
  auto ref_twfcs(convertUPtrToRefVector(twfcs));

  testing::OneBodyDensityMatricesTests<QMCTraits::FullPrecRealType> obdmt;
  obdmt.testAccumulate(obdm, ref_walkers, ref_psets, ref_twfcs, rng);

  if constexpr (dump_obdm)
    obdmt.dumpData(obdm);
}

TEST_CASE("OneBodyDensityMatrices::evaluateMatrix", "[estimators]")
{
  using Input     = testing::ValidOneBodyDensityMatricesInput;
  using MCPWalker = OperatorEstBase::MCPWalker;

  ProjectData test_project;
  Communicate& comm(*OHMMS::Controller);

  for (auto valid_integrator :
       std::vector<Input::valid>{Input::valid::VANILLA, Input::valid::SCALE, Input::valid::GRID})
  {
    Libxml2Document doc;
    REQUIRE(doc.parseFromString(Input::getXml(valid_integrator)));
    xmlNodePtr node = doc.getRoot();
    OneBodyDensityMatricesInput obdmi(node);

    std::string integrator_str =
        InputSection::reverseLookupInputEnumMap(obdmi.get_integrator(), testing::OBDMI::lookup_input_enum_value);
    app_log() << "Test evaluateMatrix for: " << integrator_str << '\n';

    auto particle_pool = MinimalParticlePool::make_diamondC_1x1x1(comm);
    auto wavefunction_pool =
        MinimalWaveFunctionPool::make_diamondC_1x1x1(test_project.getRuntimeOptions(), comm, particle_pool);
    auto& pset_target = *(particle_pool.getParticleSet("e"));
    auto& species_set = pset_target.getSpeciesSet();
    TrialWaveFunction& psi(wavefunction_pool.getWaveFunction().value());
    auto& spo_map = psi.getSPOMap();
    OneBodyDensityMatrices obdm(std::move(obdmi), pset_target.getLattice(), species_set, spo_map, pset_target);

    // Because we can't control or consistent know the global random state we must initialize particle positions to known values.
    pset_target.R = ParticleSet::ParticlePos{
        {4.120557308, 2.547962427, 2.11555481},   {2.545657158, 2.021627665, 3.17555666},
        {1.251996636, 1.867651463, 0.7268046737}, {4.749059677, 5.845647812, 3.871560574},
        {5.18129015, 4.168475151, 2.748870373},   {6.24560833, 4.087143421, 4.187825203},
        {3.173382998, 3.651777267, 2.970916748},  {1.576967478, 2.874752045, 3.687536716},
    };

    StdRandom<OneBodyDensityMatrices::FullPrecRealType> rng;
    rng.init(101);
    MCPWalker walker;
    // Now we have to bring the pset, trial_wavefunction and walker to valid state.
    //pset.loadWalker(walker, false);
    pset_target.update(true);
    pset_target.donePbyP();
    psi.evaluateLog(pset_target);
    pset_target.saveWalker(walker);
    testing::OneBodyDensityMatricesTests<QMCTraits::FullPrecRealType> obdmt;
    obdmt.testEvaluateMatrix(obdm, pset_target, psi, walker, rng);
    if constexpr (dump_obdm)
      obdmt.dumpData(obdm);
  }
}

namespace testing
{
// The test result data is defined down here for readability of the test code.

template<typename T>
typename OneBodyDensityMatricesTests<T>::Data OneBodyDensityMatricesTests<T>::getAccumulateData()
{
  Data data;
  if constexpr (IsComplex_t<OneBodyDensityMatrices::Value>::value)
  {
    data = {
        2.9291234638,  0.0000000000,  -0.2132989360, 0.0745674664,  0.6575312763,   -0.0241892145,  0.2532299248,
        -0.0000000109, -1.1240579737, 0.0000000028,  -0.1397854178, 0.1645671318,   0.1881583956,   0.1222590747,
        -0.0019595386, 0.0000000000,  -0.2132989360, -0.0745674664, 3.1431572436,   -0.0000000000,  0.4556655323,
        -0.0032110369, 0.0525287831,  0.0018092687,  -0.1435885589, 0.0345014350,   0.1530394508,   0.2388837829,
        -0.1875535298, 0.1030355338,  -0.1497527705, -0.0024706633, 0.6575312763,   0.0241892145,   0.4556655323,
        0.0032110369,  3.1711078068,  0.0000000000,  -0.0159540742, -0.0059570373,  -0.3042315457,  0.0162837209,
        -0.2911526549, 0.0615081334,  0.4400568181,  0.0798583623,  0.0217861975,   0.0169827532,   0.2532299248,
        0.0000000109,  0.0525287831,  -0.0018092687, -0.0159540742, 0.0059570373,   3.4070503585,   0.0000000000,
        0.8103626817,  0.0000000056,  -0.0952865678, -0.2711773981, 0.1282606987,   -0.2014612680,  0.4847746576,
        -0.0000000011, -6.0458119707, 0.0000000067,  5.8517166367,  -2.3147839762,  -20.4116215167, 0.6636152886,
        -7.3052152124, 0.0000005920,  -5.9833739861, 0.0000001586,  0.4080623680,   -5.2593437195,  -0.5492733308,
        -3.9072369333, 3.6961289593,  0.0000000740,  0.9493241103,  1.5333691280,   -1.1621879823,  -3.5401562485,
        2.3633267850,  2.7990104110,  3.6921767198,  -1.5637638719, 0.9327053281,   0.8055850013,   -1.3612795276,
        -0.3390817263, -0.6755117159, 0.5662076117,  0.3702207032,  -1.8456735112,  -1.2778398461,  1.1391606465,
        0.8788742485,  -3.0888907845, -2.2904629312, 2.2770067320,  -4.9698620698,  -1.1617407073,  -1.2554700698,
        0.5984800818,  -0.6755119158, -0.3616944760, -0.9538525628, 0.3390815677,   -0.4983361691,  -1.3711756489,
        -4.0798709203, -0.0000000000, 2.9144861374,  -1.2298470587, -10.8447153218, 0.3305180969,   -10.0697430530,
        0.0000001859,  -3.4632636632, 0.0000000419,  0.1108403565,  -1.6391623703,  -0.1491970188,  -1.2177557551,
        -0.5534367488, 0.0000000000,  2.9291234638,  -0.0000000000, -0.2132989360,  0.0745674664,   0.6575312763,
        -0.0241892145, 0.2532299248,  -0.0000000109, -1.1240579737, 0.0000000028,   -0.1397854178,  0.1645671318,
        0.1881583956,  0.1222590747,  -0.0019595386, 0.0000000000,  -0.2132989360,  -0.0745674664,  3.1431572436,
        0.0000000000,  0.4556655323,  -0.0032110369, 0.0525287831,  0.0018092687,   -0.1435885589,  0.0345014350,
        0.1530394508,  0.2388837829,  -0.1875535298, 0.1030355338,  -0.1497527705,  -0.0024706633,  0.6575312763,
        0.0241892145,  0.4556655323,  0.0032110369,  3.1711078068,  0.0000000000,   -0.0159540742,  -0.0059570373,
        -0.3042315457, 0.0162837209,  -0.2911526549, 0.0615081334,  0.4400568181,   0.0798583623,   0.0217861975,
        0.0169827532,  0.2532299248,  0.0000000109,  0.0525287831,  -0.0018092687,  -0.0159540742,  0.0059570373,
        3.4070503585,  -0.0000000000, 0.8103626817,  0.0000000056,  -0.0952865678,  -0.2711773981,  0.1282606987,
        -0.2014612680, 0.4847746576,  -0.0000000011, -0.0535485614, 0.0000000456,   -0.2634589697,  -0.4273305284,
        -3.7681731806, -0.0298776483, 6.3003941549,  -0.0000001048, 2.5146140015,   -0.0000000790,  0.2019179652,
        0.3783014377,  -0.2717920962, 0.2810452661,  -0.2195164577, -0.0000000335,  0.8248473372,   -0.0302759687,
        0.0564839927,  0.0627061848,  0.3233263517,  -2.6372267985, -0.7480447015,  4.8497448204,   -0.3290319572,
        1.3407680257,  1.0988018851,  -0.0721739419, 0.8942277438,  0.9612852986,   -0.2616888674,  0.6620697600,
        -1.1102874022, -0.0224924193, 0.5422928928,  -0.0307012816, -0.4413043984,  -1.9024908391,  1.0069071996,
        3.6029399491,  0.4428940955,  0.9960743917,  0.8942278339,  -0.9177543595,  0.5594585213,   0.0721740209,
        0.3522468123,  0.4918604753,  -2.1530368296, 0.0000000000,  -0.4899613886,  0.0492231475,   0.4340461159,
        -0.0555640559, -5.8227729586, -0.0000000037, -0.9649526524, -0.0000000466,  0.6122771455,   0.4591252615,
        -0.8241569084, 0.3410902494,  -0.4924760260, 0.0000000000,
    };
  }
  else if constexpr (std::is_floating_point<OneBodyDensityMatrices::Value>::value)
  {
    data = {
        2.9418870316,  -0.0730367697, 0.2825942788,   -0.0482128086, -0.4076353925,  0.0565848266,  1.1815582427,
        0.1397691924,  -0.0730367697, 3.4212182000,   0.8908985700,  0.2575937162,   -0.1332837838, 0.5354984573,
        0.0223089765,  -0.4943417103, 0.2825942788,   0.8908985700,  3.2846114781,   0.2100203992,  -0.2969335200,
        -0.0668884727, 0.7393865326,  0.0744676157,   -0.0482128086, 0.2575937162,   0.2100203992,  2.7804644672,
        0.1479959718,  -0.2108628317, -0.1058624903,  0.1094655214,  -10.4814218220, -2.7285795717, -29.9852578068,
        0.7835860171,  3.1523292003,  -6.8371790968,  -5.0309586919, 7.6730591933,   -0.5950386079, 2.9929684361,
        0.1106432525,  6.0237785519,  -0.6494115783,  0.8415771440,  0.5782321647,   0.4242339082,  -3.6209466698,
        1.7496134966,  -6.8014176733, -1.2619245515,  0.8164606643,  -0.6836185979,  -1.7382138253, 1.3061371959,
        -5.8646902639, -2.1311266822, -17.1140445213, -5.8610844090, 2.2307905583,   -4.2035012366, -3.0671418156,
        3.5223740553,  2.9418870316,  -0.0730367697,  0.2825942788,  -0.0482128086,  -0.4076353925, 0.0565848266,
        1.1815582427,  0.1397691924,  -0.0730367697,  3.4212182000,  0.8908985700,   0.2575937162,  -0.1332837838,
        0.5354984573,  0.0223089765,  -0.4943417103,  0.2825942788,  0.8908985700,   3.2846114781,  0.2100203992,
        -0.2969335200, -0.0668884727, 0.7393865326,   0.0744676157,  -0.0482128086,  0.2575937162,  0.2100203992,
        2.7804644672,  0.1479959718,  -0.2108628317,  -0.1058624903, 0.1094655214,   0.8730451012,  1.0231657997,
        -2.5208434318, 3.9689595744,  0.5349419029,   0.5691939230,  -0.9648631708,  -0.9783541221, 0.3220945960,
        -0.8712038765, 1.5289446738,  -4.6535453897,  1.2120349971,  0.7055562347,   2.1390028670,  -0.7203237486,
        -1.3012372435, -0.5715963470, 0.5311792927,   -1.7615315077, 0.5661913908,   0.2251863434,  0.8706914019,
        -0.1236678876, -2.9956864970, -1.7155487648,  -1.2654380257, -4.2335858349,  1.4018920220,  -0.0193915347,
        -0.1188045474, -0.0461947842,
    };
  }
  return data;
}

template<typename T>
typename OneBodyDensityMatricesTests<T>::Data OneBodyDensityMatricesTests<T>::getUniqueSpinData()
{
  Data data;
  if constexpr (IsComplex_t<OneBodyDensityMatrices::Value>::value)
  {
    data = {0.80788614, 0.03850586, 0.31091131, 0.38205625, 0.44777905, 0.21091672, 0.10743698, 0.96152914, 0.20791861,
            0.6312172,  0.45626258, 0.08119136, 0.90431926, 0.11375654, 0.8067544,  0.54595911, 0.84150056, 0.20621477,
            0.03414278, 0.29305023, 0.45018883, 0.20085125, 0.40840351, 0.66825399, 0.84792934, 0.16337382, 0.29096146,
            0.39040606, 0.83718991, 0.36255192, 0.75091973, 0.46448582, 0.52401399, 0.90176318, 0.38023557, 0.71028634,
            0.84000996, 0.23419118, 0.30553855, 0.72794856, 0.32839433, 0.09785895, 0.4900262,  0.03030494, 0.14355491,
            0.57876809, 0.75103524, 0.02254518, 0.66510853, 0.03025319, 0.14589509, 0.01467558, 0.48894704, 0.04131938,
            0.78907133, 0.99612016, 0.96833451, 0.67448307, 0.93273006, 0.20283358, 0.73427328, 0.51123229, 0.58574252,
            0.75568488, 0.9315693,  0.31038253, 0.34644132, 0.36777262, 0.63775962, 0.05487314, 0.83054504, 0.73965924,
            0.37751022, 0.93023354, 0.48824517, 0.03106788, 0.91065432, 0.65471251, 0.00795302, 0.31126833, 0.58215106,
            0.89782226, 0.33120933, 0.38434518, 0.94334496, 0.36956736, 0.30646061, 0.07810828, 0.97154079, 0.02514768,
            0.84117586, 0.23971438, 0.22623238, 0.35594978, 0.36437615, 0.77427557, 0.53121471, 0.53240224, 0.39277132,
            0.69702301, 0.00654816, 0.94311127, 0.99594941, 0.49187803, 0.10536416, 0.97302689, 0.44064925, 0.28800946,
            0.29735792, 0.09520762, 0.16488844, 0.53418347, 0.65144419, 0.03973145, 0.53885783, 0.7358722,  0.45309111,
            0.79190158, 0.22632916, 0.20165111, 0.42914622, 0.22774585, 0.85961036, 0.56634649, 0.10872035, 0.69251128,
            0.2021623,  0.67509793, 0.52598371, 0.46793523, 0.91830822, 0.77020753, 0.09795741, 0.76007691, 0.50678007,
            0.4795003,  0.66071835, 0.32442191, 0.23907092, 0.00210992, 0.75524376, 0.94234713, 0.5690928,  0.34679526,
            0.30868398, 0.77709926, 0.51133303, 0.20918474, 0.39361117, 0.7962174,  0.48195751, 0.99470092, 0.30140288,
            0.54417926, 0.83619258, 0.66607407, 0.63815312, 0.84754301, 0.46217861, 0.40382941, 0.8669163,  0.80892846,
            0.78275811, 0.08359574, 0.74127963, 0.83093771, 0.88526743, 0.83504267, 0.97853459, 0.21692576, 0.45164991,
            0.9074328,  0.87753109, 0.85276772, 0.53516365, 0.53168515, 0.40269904, 0.89566943, 0.37372088, 0.73002752,
            0.35593885, 0.73251118, 0.77375582, 0.12760254, 0.8455303,  0.91220549, 0.97342524, 0.6901983,  0.01956135,
            0.98966668, 0.89508114, 0.86107002, 0.85139379, 0.26868744, 0.49119517, 0.79074938, 0.91333433, 0.16790021,
            0.14352574, 0.97134471, 0.69411371, 0.28605858, 0.70411151, 0.36656519, 0.70878013, 0.21327726, 0.34290399,
            0.84309746, 0.90860334, 0.97362624, 0.05473755, 0.71643348, 0.14711903, 0.38781449, 0.784074,   0.40246134,
            0.40066814, 0.93058349, 0.43298608, 0.11167385, 0.27113968, 0.33209627, 0.40601194, 0.81328762, 0.68107437,
            0.46367926, 0.13120107, 0.38408714, 0.64249068, 0.68798637, 0.35231959, 0.98679773, 0.12638461, 0.75466016,
            0.97212161, 0.15569373, 0.55338423, 0.2814492,  0.88983892, 0.33155614, 0.25340461, 0.02949572, 0.08162776,
            0.49678983, 0.59962038, 0.20915831, 0.7750513,  0.6575729,  0.50223288, 0.37927361, 0.09678806, 0.22351711,
            0.127808,   0.16958427, 0.26687417, 0.37408405};
  }
  else if constexpr (std::is_floating_point<OneBodyDensityMatrices::Value>::value)
  {
    data = {0.19381403, 0.71283387, 0.74185289, 0.01593182, 0.4237967,  0.30713958, 0.04877154, 0.32839586, 0.55966269,
            0.86166257, 0.13164395, 0.18967966, 0.52716562, 0.75501117, 0.89099129, 0.91181301, 0.56299847, 0.84040689,
            0.42003362, 0.54417536, 0.91786624, 0.24179691, 0.80097938, 0.52312247, 0.49135109, 0.06204171, 0.32918368,
            0.19109569, 0.27910843, 0.13869181, 0.39276429, 0.84432737, 0.55296738, 0.58336158, 0.42912991, 0.73847165,
            0.70821508, 0.44336715, 0.34394486, 0.81857914, 0.17582283, 0.85206451, 0.00962322, 0.6018576,  0.77709871,
            0.9363809,  0.77303195, 0.79399817, 0.64872202, 0.90561921, 0.34909147, 0.5382709,  0.4735065,  0.97592345,
            0.64042891, 0.98233348, 0.61072865, 0.99648271, 0.93723708, 0.12341335, 0.87404106, 0.52492966, 0.50025206,
            0.32956586, 0.35388674, 0.41701219, 0.35787114, 0.78154075, 0.19389593, 0.56085759, 0.42076409, 0.45505835,
            0.13691315, 0.92741853, 0.65416634, 0.01324141, 0.70580805, 0.36063625, 0.20206282, 0.04019175, 0.3161708,
            0.8021294,  0.47419179, 0.58339627, 0.94680233, 0.14275504, 0.51723762, 0.88195736, 0.02861162, 0.54720941,
            0.47704361, 0.72112318, 0.71249342, 0.57327699, 0.82174918, 0.65460258, 0.58492448, 0.0654615,  0.23514782,
            0.56317195, 0.99078012, 0.16018222, 0.98232388, 0.48021303, 0.45997915, 0.22901306, 0.30486665, 0.47519321,
            0.11869839, 0.25773838, 0.30733499, 0.03014402, 0.41846284, 0.51370103, 0.14486378, 0.91023931, 0.45369315,
            0.18793261, 0.51507439, 0.46019929, 0.67773434, 0.20830221, 0.59268401, 0.48456955, 0.9678142,  0.50709602,
            0.85130517, 0.60737725};
  }
  return data;
}

} // namespace testing

TEST_CASE("Native diamond source norm records match stored spline mass", "[estimators][obdm_native_source_norm]")
{
  ProjectData project;
  auto& world         = *OHMMS::Controller;
  auto particles      = MinimalParticlePool::make_diamondC_1x1x1(world);
  auto wavefunctions  = MinimalWaveFunctionPool::make_diamondC_1x1x1(project.getRuntimeOptions(), world, particles);
  const auto& lattice = particles.getParticleSet("e")->getLattice();
  TrialWaveFunction& psi(wavefunctions.getWaveFunction().value());
  for (const auto& entry : psi.getSPOMap())
  {
    CAPTURE(entry.first, entry.second->getClassName());
    // The diamond fixture requests double storage, which mixed-precision builds override.
    using Storage = QMCTraits::RealType;
#ifdef QMC_COMPLEX
    const auto* spline       = dynamic_cast<const SplineC2C<Storage>*>(entry.second.get());
    constexpr int components = 2;
#else
    const auto* spline       = dynamic_cast<const SplineR2R<Storage>*>(entry.second.get());
    constexpr int components = 1;
#endif
    REQUIRE(spline);
    const auto recorded = orbital_source::deriveNativeNormalization(*spline, lattice);
    CAPTURE(entry.first);
    const auto& tables = spline->getCoefficientTable();
    REQUIRE(tables.getNumBlocks() == 1);
    const auto& table = tables.getBlock(0);
    const auto& half  = spline->getHalfG();
    const std::array<bool, 3> anti{components == 1 && half[0] != 0, components == 1 && half[1] != 0,
                                   components == 1 && half[2] != 0};
    const auto actual =
        orbital_source::cubicSplineSquaredNorms(table.coefs, {table.x_grid.num, table.y_grid.num, table.z_grid.num},
                                                {std::size_t(table.x_stride), std::size_t(table.y_stride),
                                                 std::size_t(table.z_stride)},
                                                spline->getOrbitalSetSize(), components, anti, lattice.Volume);
    REQUIRE(recorded.size() == actual.size());
    for (std::size_t orbital = 0; orbital < actual.size(); ++orbital)
    {
      CAPTURE(orbital);
      REQUIRE(recorded[orbital].squared_norm.has_value());
      CHECK(*recorded[orbital].squared_norm == Approx(actual[orbital]).epsilon(2e-9));
    }
  }
}

using testing::densityCell;
using testing::densityParticles;
using testing::DensityAnalyticSPO;
using Access = testing::OneBodyDensityMatricesAnalyticAccess;

TEST_CASE("1RDM separate bases preserve direct Fourier moments and output shapes", "[estimators][obdm_analytic]")
{
  for (const bool swapped : {false, true})
    for (const bool empty : {false, true})
    {
      const auto lattice = densityCell(2 * M_PI);
      SimulationCell cell(lattice);
      ParticleSet particles(cell);
      const std::vector<std::string> names =
          swapped ? std::vector<std::string>{"d", "u"} : std::vector<std::string>{"u", "d"};
      const std::vector<int> counts{empty ? 0 : 2, 1};
      densityParticles(particles, counts, names);
      SPOSet::SPOMap spos;
      for (int s = 0; s < 2; ++s)
        spos.emplace(names[s],
                     std::make_unique<DensityAnalyticSPO>(lattice, names[s], names[s] == "u" ? 2 : 3,
                                                          names[s] == "u" ? 0 : 1, s,
                                                          DensityAnalyticSPO::Kind::fourier));
      std::string xml = "<estimator type='OneBodyDensityMatrices' name='rdm'>";
      for (int s = 0; s < 2; ++s)
        if (counts[s])
          xml += "<species_basis species='" + names[s] + "' sposets='" + names[s] + "'/>";
      xml += "<parameter name='points'>8</parameter></estimator>";
      Libxml2Document doc;
      REQUIRE(doc.parseFromString(xml));
      OneBodyDensityMatrices estimator(OneBodyDensityMatricesInput(doc.getRoot()), lattice, particles.getSpeciesSet(),
                                       spos, particles);
      auto clone  = estimator.spawnCrowdClone();
      auto& crowd = dynamic_cast<OneBodyDensityMatrices&>(*clone);
      RuntimeOptions options;
      TrialWaveFunction psi(options); // Constant product state: all spatial ratios are one.
      OperatorEstBase::MCPWalker walker(particles.getTotalNum());
      FakeRandom<double> rng;
      hdf_archive file;
      const auto filename = "rdm_separate_bases_rank" + std::to_string(OHMMS::Controller->rank()) + ".h5";
      REQUIRE(file.create(filename));
      file.push("parent", true);
      estimator.registerOperatorEstimator(file);
      const double tolerance = std::is_same_v<QMCTraits::RealType, float> ? 2e-6 : 1e-12;
      for (int block = 0; block < 2; ++block)
      {
        estimator.zero();
        crowd.zero();
        for (double weight : {0.5, 2.5})
        {
          walker.Weight = weight;
          crowd.accumulate({walker}, {particles}, {psi}, {}, rng);
        }
        estimator.collect({crowd});
        REQUIRE(estimator.get_walkers_weight() == 3);
        estimator.normalize(1.0 / 3);
        size_t offset = 0;
        for (int s = 0; s < 2; ++s)
        {
          if (!counts[s])
            continue;
          const int size = names[s] == "u" ? 2 : 3, axis = names[s] == "u" ? 0 : 1;
          for (int b = 0; b < size; ++b)
            for (int c = 0; c < size; ++c)
            {
              std::complex<double> expected = 0;
              if (b == 0)
                for (int p = particles.first(s); p < particles.last(s); ++p)
#ifdef QMC_COMPLEX
                  expected += std::polar(1.0, c * double(particles.R[p][axis]));
#else
                  expected += c == 0 ? 1
                                     : (c == 1 ? std::sqrt(2.0) * std::cos(particles.R[p][axis])
                                               : std::sqrt(2.0) * std::sin(particles.R[p][axis]));
#endif
              CHECK(estimator.get_data()[offset++] == Approx(expected.real()).margin(tolerance));
#ifdef QMC_COMPLEX
              if (b == 0 && c == 1)
                CHECK(std::abs(expected.imag()) > 1e-3);
              CHECK(estimator.get_data()[offset++] == Approx(expected.imag()).margin(tolerance));
#endif
            }
        }
        CHECK(offset == estimator.get_data().size());
        estimator.write(file);
      }
      CHECK(file.group_path_as_string() == "parent");
      file.close();
      REQUIRE(file.open(filename));
      std::string convention;
      file.read(convention, "parent/rdm/output_metadata/matrix_convention");
      CHECK(convention == "direct");
      std::size_t data_offset = 0;
      for (int s = 0; s < 2; ++s)
        if (counts[s])
        {
          const size_t size = names[s] == "u" ? 2 : 3;
          std::vector<double> data;
#ifdef QMC_COMPLEX
          const std::array<size_t, 4> shape{{2, size, size, 2}};
#else
          const std::array<size_t, 3> shape{{2, size, size}};
#endif
          REQUIRE_NOTHROW(file.readSlabReshaped(data, shape, "parent/rdm/species/" + std::to_string(s) + "/value"));
          const std::size_t block_size = size * size * (IsComplex_t<QMCTraits::ValueType>::value ? 2 : 1);
          for (std::size_t element = 0; element < block_size; ++element)
            CHECK(data[block_size + element] == estimator.get_data()[data_offset + element]);
          data_offset += block_size;
        }
    }
}

TEST_CASE("1RDM stores only requested spin channels", "[estimators][spin_contract][obdm_analytic]")
{
  const auto lattice = densityCell(1);
  SimulationCell cell(lattice);
  ParticleSet particles(cell);
  densityParticles(particles, {1, 2}, {"u", "d"});
  SPOSet::SPOMap spos;
  spos.emplace("constant",
               std::make_unique<DensityAnalyticSPO>(lattice, "constant", 1, 0, -1, DensityAnalyticSPO::Kind::constant));
  RuntimeOptions options;
  TrialWaveFunction psi(options);
  OperatorEstBase::MCPWalker walker(3);
  FakeRandom<QMCTraits::FullPrecRealType> rng;
  for (const std::string selection : {"", " species_summed='yes'", " species_summed='no'"})
  {
    Libxml2Document doc;
    REQUIRE(doc.parseFromString(
        "<estimator type='OneBodyDensityMatrices' name='rdm'" + selection +
        ">"
        "<parameter name='basis'>constant</parameter><parameter name='integrator'>uniform</parameter>"
        "<parameter name='samples'>1</parameter></estimator>"));
    OneBodyDensityMatrices estimator(OneBodyDensityMatricesInput(doc.getRoot()), lattice, particles.getSpeciesSet(),
                                     spos, particles);
    estimator.accumulate({walker}, {particles}, {psi}, {}, rng);
    const bool summed        = selection == " species_summed='yes'";
    constexpr int components = IsComplex_t<QMCTraits::ValueType>::value ? 2 : 1;
    REQUIRE(estimator.get_data().size() == (summed ? 1 : 2) * components);
    CHECK(estimator.get_data()[0] == Approx(summed ? 3 : 1));
    if (!summed)
      CHECK(estimator.get_data()[components] == Approx(2));
    hdf_archive file;
    const std::string filename = "rdm_spin_selection_rank" + std::to_string(OHMMS::Controller->rank()) + ".h5";
    REQUIRE(file.create(filename));
    estimator.registerOperatorEstimator(file);
    estimator.write(file);
    file.close();
    REQUIRE(file.open(filename));
    std::vector<double> measured;
#ifdef QMC_COMPLEX
    const std::array<size_t, 4> shape{{1, 1, 1, 2}};
#else
    const std::array<size_t, 3> shape{{1, 1, 1}};
#endif
    CHECK(file.is_group("rdm/sum") == summed);
    CHECK(file.is_group("rdm/species/0") == !summed);
    CHECK(file.is_group("rdm/species/1") == !summed);
    const std::string channel = summed ? "sum" : "species/0";
    REQUIRE_NOTHROW(file.readSlabReshaped(measured, shape, "rdm/" + channel + "/value"));
    CHECK(measured[0] == Approx(summed ? 3 : 1));
    bool recorded = !summed, supplied = false;
    REQUIRE_NOTHROW(file.read(recorded, "rdm/input/species_summed"));
    REQUIRE_NOTHROW(file.read(supplied, "rdm/input/_provenance/species_summed"));
    CHECK(recorded == summed);
    CHECK(supplied == !selection.empty());
  }
  Libxml2Document doc;
  for (const std::string second : {"constant", "other"})
  {
    REQUIRE(doc.parseFromString("<estimator type='OneBodyDensityMatrices' species_summed='yes'>"
                                "<species_basis species='u' sposets='constant'/><species_basis species='d' sposets='" +
                                second + "'/></estimator>"));
    CHECK_THROWS_AS(OneBodyDensityMatricesInput(doc.getRoot()), UniformCommunicateError);
  }
}

TEST_CASE("1RDM contracts and appends actual noncontiguous ragged sectors", "[estimators][obdm_kpoint]")
{
  const auto lattice = densityCell(2 * M_PI);
  SimulationCell cell(lattice);
  ParticleSet particles(cell);
  densityParticles(particles, {1}, {"u"});
  SPOSet::SPOMap spos;
  auto orbitals = std::make_unique<DensityAnalyticSPO>(lattice, "fourier", 5, 0, -1, DensityAnalyticSPO::Kind::fourier);
  auto info     = *orbitals->getOrbitalProvenance();
  auto primitive = info.functions.front().normalization.cell;
  primitive[0]   = M_PI;
#ifdef QMC_COMPLEX
  const std::vector<std::vector<int>> indices{{0, 2, 4}, {1, 3}};
#else
  const std::vector<std::vector<int>> indices{{0, 3, 4}, {1, 2}};
#endif
  for (int block = 0; block < 2; ++block)
    for (int index : indices[block])
    {
      info.functions[index].sector         = {orbital_provenance::Position{{block * .5, 0, 0}}, primitive};
      info.functions[index].complex_valued = IsComplex_t<QMCTraits::ValueType>::value;
    }
  orbitals->setOrbitalProvenance(std::move(info));
  spos.emplace("fourier", std::move(orbitals));
  RuntimeOptions options;
  TrialWaveFunction psi(options); // Constant one-electron translation eigenstate.
  OperatorEstBase::MCPWalker walker(1);
  walker.Weight = 1.75;
  FakeRandom<double> rng;
  const std::size_t width = IsComplex_t<QMCTraits::ValueType>::value ? 2 : 1;
  const double tolerance  = std::is_same_v<QMCTraits::RealType, float> ? 3e-6 : 2e-12;
  for (const bool basis_first : {false, true})
  {
    Libxml2Document dense_xml, block_xml;
    const std::string common = "<parameter name='basis'>fourier</parameter><parameter name='points'>8</parameter>";
    REQUIRE(
        dense_xml.parseFromString("<estimator type='OneBodyDensityMatrices' name='dense'>" + common + "</estimator>"));
    REQUIRE(block_xml.parseFromString("<estimator type='OneBodyDensityMatrices' name='ragged'>" + common +
                                      "<parameter name='kpoint_resolved'>yes</parameter></estimator>"));
    OneBodyDensityMatrices dense(OneBodyDensityMatricesInput(dense_xml.getRoot()), lattice, particles.getSpeciesSet(),
                                 spos, particles);
    OneBodyDensityMatrices blocked(OneBodyDensityMatricesInput(block_xml.getRoot()), lattice, particles.getSpeciesSet(),
                                   spos, particles);
    Access::forceAssociation(dense, basis_first);
    Access::forceAssociation(blocked, basis_first);
    REQUIRE(dense.get_data().size() == 25 * width);
    REQUIRE(blocked.get_data().size() == 13 * width);
    CHECK(Access::matrixAndSampleBytes(blocked) < Access::matrixAndSampleBytes(dense));
    dense.accumulate({walker}, {particles}, {psi}, {}, rng);
    blocked.accumulate({walker}, {particles}, {psi}, {}, rng);
    dense.normalize(1 / walker.Weight);
    blocked.normalize(1 / walker.Weight);
    CHECK(dense.get_data()[0] == Approx(1).margin(tolerance));
    std::size_t offset = 0;
    for (const auto& sector : indices)
      for (int row : sector)
        for (int column : sector)
          for (std::size_t part = 0; part < width; ++part)
            CHECK(blocked.get_data()[offset++] ==
                  Approx(dense.get_data()[(row * 5 + column) * width + part]).margin(tolerance));
    auto clone = blocked.spawnCrowdClone();
    CHECK(clone->get_data().size() == 13 * width);
    if (basis_first)
      continue;

    hdf_archive file;
    const auto filename = "ragged_sectors_rank" + std::to_string(OHMMS::Controller->rank()) + ".h5";
    REQUIRE(file.create(filename));
    file.push("parent", true);
    blocked.registerOperatorEstimator(file);
    blocked.write(file);
    blocked.write(file);
    CHECK_FALSE(file.is_dataset("ragged/species/0/value"));
    Matrix<double> kpoints, kcell;
    REQUIRE(file.readEntry(kpoints, "ragged/output_metadata/species/0/kpoints"));
    REQUIRE(file.readEntry(kcell, "ragged/output_metadata/species/0/kpoint_cell"));
    REQUIRE(kpoints.rows() == 2);
    REQUIRE(kpoints.cols() == 3);
    CHECK(kpoints(0, 0) == 0);
    CHECK(kpoints(1, 0) == -.5);
    CHECK(kcell(0, 0) == Approx(M_PI));
    for (int block = 0; block < 2; ++block)
    {
      std::vector<int> recorded;
      REQUIRE(
          file.readEntry(recorded,
                         "ragged/output_metadata/species/0/block_" + std::to_string(block) + "/matrix_axis_indices"));
      CHECK(recorded == indices[block]);
    }
    std::string manifest;
    REQUIRE(file.readEntry(manifest, "ragged/output_metadata/species/0/basis_manifest"));
    CHECK(manifest == "/parent/ragged/output_metadata/orbital_manifest/basis_0");
    std::string convention;
    file.read(convention, "ragged/output_metadata/matrix_convention");
    CHECK(convention == "direct");
    testing::checkCustomOutputAppend(blocked, file,
                                     {"ragged/species/0/block_0/value", "ragged/species/0/block_1/value"});
    CHECK(file.group_path_as_string() == "parent");
    // A valid history in the opposite convention must survive a rejected restart.
    const auto history = testing::readAppendHistory(file, "ragged/species/0/block_0/value");
    const char* field  = "ragged/output_metadata/matrix_convention";
    REQUIRE(H5Ldelete(file.top(), field, H5P_DEFAULT) >= 0);
    file.write(std::string("adjoint"), field);
    CHECK_THROWS_WITH(blocked.registerOperatorEstimator(file),
                      Catch::Matchers::ContainsSubstring("changed output field matrix_convention"));
    CHECK(file.group_path_as_string() == "parent");
    file.read(convention, field);
    CHECK(convention == "adjoint");
    CHECK(testing::readAppendHistory(file, "ragged/species/0/block_0/value") == history);
    file.pop();
  }
}

TEST_CASE("1RDM kpoint output rejects unavailable and single-sector bases", "[estimators][obdm_kpoint]")
{
  const auto lattice = densityCell(2 * M_PI);
  SimulationCell cell(lattice);
  ParticleSet particles(cell);
  densityParticles(particles, {1}, {"u"});
  for (bool missing : {false, true})
  {
    SPOSet::SPOMap spos;
    auto orbitals =
        std::make_unique<DensityAnalyticSPO>(lattice, "fourier", 3, 0, -1, DensityAnalyticSPO::Kind::fourier);
    auto info = *orbitals->getOrbitalProvenance();
    if (!missing)
      for (auto& function : info.functions)
        function.sector = {orbital_provenance::Position{{0, 0, 0}}, function.normalization.cell};
    orbitals->setOrbitalProvenance(std::move(info));
    spos.emplace("fourier", std::move(orbitals));
    Libxml2Document xml;
    REQUIRE(xml.parseFromString("<estimator type='OneBodyDensityMatrices' kpoint_resolved='yes'>"
                                "<parameter name='basis'>fourier</parameter></estimator>"));
    CHECK_THROWS_AS(OneBodyDensityMatrices(OneBodyDensityMatricesInput(xml.getRoot()), lattice,
                                           particles.getSpeciesSet(), spos, particles),
                    UniformCommunicateError);
  }
}

} // namespace qmcplusplus
