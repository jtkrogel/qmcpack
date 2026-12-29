//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
// Copyright (c) 2026 QMCPACK developers.
//////////////////////////////////////////////////////////////////////////////////////
#include "OneBodyDensityMatrixSourceNormalization.h"
#include "QMCWaveFunctions/RotatedSPOs.h"
#ifdef QMC_COMPLEX
#include "QMCWaveFunctions/SpinorSet.h"
#endif
#include "spline2/MultiBspline.hpp"
#include "spline2/MultiBsplineOffloadMapper.hpp"
#ifdef HAVE_MPI
#include "spline2/MultiBsplineMPIShared.hpp"
#endif
#ifdef QMC_COMPLEX
#include "QMCWaveFunctions/BsplineFactory/SplineC2C.h"
#else
#include "QMCWaveFunctions/BsplineFactory/SplineR2R.h"
#endif
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include "EstimatorBenchmark.h"
#include "Concurrency/OpenMP.h"
#include "Utilities/TimerManager.h"
#include <exception>
#include "Utilities/for_testing/Catch2Approx.h"
#include "OneBodyDensityMatrices.h"
#include "EstimatorAppendTest.h"
#include "TrialWaveFunction.h"
#include "QMCWaveFunctions/WaveFunctionComponent.h"
#include "OhmmsData/Libxml2Doc.h"
#include "Utilities/RuntimeOptions.h"
#include "Utilities/StdRandom.h"
#include "FakeRandom.h"
#include <tuple>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <fstream>
#include <numeric>
#include <sstream>
#include "MomentumDistribution.h"
#include "Particle/ParticleSetPool.h"
#include "Particle/DistanceTable.h"
#include "Message/CommOperators.h"
#include "WaveFunctionFactory.h"
#include "Fermion/MultiSlaterDetBase.h"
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
namespace testing
{
class OneBodyDensityMatricesAnalyticAccess
{
public:
  static auto proposal(OneBodyDensityMatrices& estimator, ParticleSet& particles,
                       const OneBodyDensityMatrices::Position& r, double spin = 0)
  {
    double q, spin_drift;
    OneBodyDensityMatrices::Position drift;
    estimator.proposal(r, spin, q, drift, spin_drift, particles, true);
    return std::make_tuple(q, drift, spin_drift);
  }
  static void warmup(OneBodyDensityMatrices& estimator, ParticleSet& particles, RandomBase<double>& rng)
  { estimator.warmupSampling(particles,rng); }
  static auto norms(const OneBodyDensityMatrices& estimator, size_t basis = 0) { return estimator.bases_[basis].norms; }
  static size_t basisCount(const OneBodyDensityMatrices& estimator) { return estimator.bases_.size(); }
  static const auto& positions(const OneBodyDensityMatrices& estimator) { return estimator.rsamples_; }
  static const auto& weights(const OneBodyDensityMatrices& estimator) { return estimator.samples_weights_; }
  static void sample(OneBodyDensityMatrices& estimator,ParticleSet& particles,RandomBase<double>& rng)
  { estimator.generateSamples(estimator.metric_,particles,rng); }
  static auto proposalNorms(const OneBodyDensityMatrices& estimator,size_t basis=0)
  { return estimator.bases_[basis].proposal_norms; }
  static auto moves(const OneBodyDensityMatrices& estimator) { return estimator.nmoves_; }
  static auto accepted(const OneBodyDensityMatrices& estimator) { return estimator.naccepted_; }
  static auto chainDensity(const OneBodyDensityMatrices& estimator) { return estimator.rhocur_; }
  static const ParticleSet* reference(const OneBodyDensityMatrices& estimator) { return estimator.proposal_context_.get(); }
  static void tile(OneBodyDensityMatrices& estimator, size_t length)
  {
    estimator.tile_ = std::min(length, estimator.samples_);
    estimator.allocate();
  }
  // mode -1 selects automatic dimensions; 0 retains corrected original
  // particle-first association; 1 forces the independent basis-first path.
  static void association(OneBodyDensityMatrices& estimator, int mode)
  {
    estimator.basis_first_.resize(estimator.species_sizes_.size());
    for (size_t s = 0; s < estimator.species_sizes_.size(); ++s)
      estimator.basis_first_[s] = estimator.species_sizes_[s] > 0 &&
          (mode < 0 ? estimator.preferBasisFirst(estimator.species_sizes_[s]) : mode != 0);
    tile(estimator, estimator.tile_);
  }
  static const auto& associations(const OneBodyDensityMatrices& estimator) { return estimator.basis_first_; }
  static double productSeconds(const OneBodyDensityMatrices& estimator) { return estimator.timers_.products.get_total(); }
  static void productTiming(OneBodyDensityMatrices& estimator, bool enabled)
  { estimator.timers_.products.set_active_by_timer_threshold(enabled ? timer_level_fine : timer_level_none); }
  static size_t matrixAndSampleBytes(const OneBodyDensityMatrices& estimator)
  {
    const auto matrix_bytes = [](const auto& buffers) {
      std::size_t bytes = 0;
      for (const auto* matrices : {&buffers.samples, &buffers.particle_basis, &buffers.ratios,
                                   &buffers.integrated_basis, &buffers.projected_ratios, &buffers.number_matrix})
        for (const auto& matrix : *matrices)
          bytes += matrix.size() * sizeof(*matrix.data());
      return bytes;
    };
    return matrix_bytes(estimator.matrices_) + matrix_bytes(estimator.complex_matrices_) +
        estimator.rsamples_.size() * sizeof(OneBodyDensityMatrices::Position) +
        (estimator.ssamples_.size() + estimator.samples_weights_.size()) * sizeof(double) +
        estimator.psi_ratios_.size() * sizeof(OneBodyDensityMatrices::Value);
  }
  static double spinIntegral(const OneBodyDensityMatrices& estimator)
  {
    double sum = 0;
    for (double spin : estimator.ssamples_)
    {
      const double z = (1.16 + 0.8 * std::cos(2 * spin)) / 1.16;
      const double fraction = estimator.input_.get_density_fraction();
      sum += z / (1 - fraction + fraction * z) / estimator.samples_;
    }
    return sum;
  }
  static void samples(const OneBodyDensityMatrices& estimator, double expected_weight)
  {
    for (size_t m = 0; m < estimator.samples_; ++m)
    {
      CHECK(estimator.samples_weights_[m] == Approx(expected_weight));
      const auto u = estimator.lattice_.toUnit(estimator.rsamples_[m] - estimator.rcorner_);
      for (int d = 0; d < 3; ++d)
      {
        CHECK(u[d] >= 0);
        CHECK(u[d] < estimator.input_.get_scale());
      }
    }
  }
};
}
namespace
{
/** Analytic SPO definitions with independently known norms and integrals.
 * The explicit group check catches accidental evaluation through electron zero.
 */
class DensityAnalyticSPO : public SPOSet
{
public:
  enum class Kind { fourier, constant, polynomial, spinor, compact, environment, gaussian, gaussian_spinor };
  DensityAnalyticSPO(const Lattice& lattice, std::string name, int size, int axis, int group, Kind kind)
      : SPOSet(name, size), axis_(axis), group_(group), kind_(kind)
  {
    OrbitalProvenance info;
    orbital_provenance::Cell frame;
    for(int i=0;i<3;++i) for(int j=0;j<3;++j) frame[3*i+j]=lattice.R(i,j);
    const double length=lattice.R(axis,axis);
    if (kind==Kind::polynomial || kind==Kind::compact || kind==Kind::environment)
      REQUIRE(lattice.Volume==Approx(1.));
    for(int b=0;b<size;++b)
    {
      double norm=lattice.Volume;
      const bool all_space=kind==Kind::gaussian || kind==Kind::gaussian_spinor;
      if(all_space) norm=std::pow(M_PI/1.4,1.5);
      if(kind==Kind::spinor || kind==Kind::gaussian_spinor) norm*=1.16;
#ifndef QMC_COMPLEX
      if(kind==Kind::fourier && b>0)
      {
        const int frequency=(b+1)/2;
        norm*=1+(b%2 ? 1. : -1.)*std::sin(2*frequency*length)/(2*frequency*length);
      }
#endif
      orbital_provenance::Function f;
      f.sposet=name; f.local_index=b; f.spinor=kind==Kind::spinor || kind==Kind::gaussian_spinor;
      f.normalization={norm,all_space ? orbital_provenance::NormDomain::all_space : orbital_provenance::NormDomain::simulation_cell,frame,
                       "closed-form synthetic orbital integral over the fixture cell"};
      info.functions.push_back(f);
    }
    setOrbitalProvenance(std::move(info));
  }
  std::string getClassName() const override { return "DensityAnalyticSPO"; }
  bool isParticleContextIndependent() const override { return group_ == -1 && kind_ != Kind::environment; }
  std::unique_ptr<SPOSet> makeClone() const override { return std::make_unique<DensityAnalyticSPO>(*this); }
  void evaluateValue(const ParticleSet& p, int iat, ValueVector& values) override
  {
    GradVector grad(OrbitalSetSize);
    ValueVector lap(OrbitalSetSize), spin(OrbitalSetSize);
    evaluate(p, iat, values, grad, lap, spin);
  }
  void evaluateVGL(const ParticleSet& p, int iat, ValueVector& values, GradVector& gradients,
                   ValueVector& laplacians) override
  {
    ValueVector spin(OrbitalSetSize);
    evaluate(p, iat, values, gradients, laplacians, spin);
  }
  void evaluateVGL_spin(const ParticleSet& p, int iat, ValueVector& values, GradVector& gradients,
                        ValueVector& laplacians, ValueVector& spin) override
  { evaluate(p, iat, values, gradients, laplacians, spin); }
private:
  void evaluate(const ParticleSet& p, int iat, ValueVector& values, GradVector& gradients,
                ValueVector& laplacians, ValueVector& spin) const
  {
    if (group_ >= 0)
      REQUIRE(p.GroupID[iat] == group_);
    const double x = p.activeR(iat)[axis_];
    const int context_group = group_ == -2 ? p.GroupID[iat] : group_;
    for (int b = 0; b < OrbitalSetSize; ++b)
    {
      gradients[b] = 0;
      laplacians[b] = 0;
      spin[b] = 0;
      if(kind_==Kind::gaussian || kind_==Kind::gaussian_spinor)
      {
        const auto r=p.activeR(iat);
        const double r2=dot(r,r), spatial=std::exp(-.7*r2);
        values[b]=spatial;
#ifdef QMC_COMPLEX
        if(kind_==Kind::gaussian_spinor)
        {
          const auto up=std::polar(1.,double(p.activeSpin(iat)));
          const auto down=.4*std::polar(1.,-double(p.activeSpin(iat)));
          values[b]*=up+down;
          spin[b]=std::complex<double>(0,1)*(up-down)*spatial;
        }
#endif
        for(int d=0;d<3;++d) gradients[b][d]=SPOSet::RealType(-1.4*r[d])*values[b];
        laplacians[b]=SPOSet::RealType(1.96*r2-4.2)*values[b];
      }
      else if (kind_ == Kind::constant)
        values[b] = 1;
      else if (kind_ == Kind::environment)
      {
        const double theta = 2 * p.R[p.getTotalNum() - 1][1] +
            0.1 * p.getDistTableAB(0).get_origin().R[0][0];
        const double norm = std::sqrt(1 + theta + theta * theta / 3);
        values[b] = (1 + theta * x) / norm;
        gradients[b][axis_] = theta / norm;
      }
      else if (kind_ == Kind::compact)
      {
        const double local = x - (context_group == 0 ? 0 : 0.6);
        const bool inside = local > 0 && local < 0.4;
        values[b] = inside ? std::sqrt(5.0) * std::sin(M_PI * local / 0.4) : 0;
        gradients[b][axis_] = inside ? std::sqrt(5.0) * (M_PI / 0.4) * std::cos(M_PI * local / 0.4) : 0;
        laplacians[b] = inside ? ValueType(-std::pow(M_PI / 0.4, 2)) * values[b] : ValueType(0);
      }
      else if (kind_ == Kind::polynomial)
      {
        if (context_group == 0)
        {
          values[b] = b == 0 ? 1 : std::sqrt(3.0) * x;
          gradients[b][axis_] = b == 0 ? 0 : std::sqrt(3.0);
        }
        else
        {
          values[b] = std::sqrt(3.0) * (1 - x);
          gradients[b][axis_] = -std::sqrt(3.0);
        }
      }
#ifdef QMC_COMPLEX
      else if (kind_ == Kind::spinor)
      {
        const double s = p.activeSpin(iat);
        const auto up = std::polar(1.0, s), down = 0.4 * std::polar(1.0, -s);
        values[b] = up + down;
        spin[b] = std::complex<double>(0, 1) * (up - down);
      }
      else
      {
        values[b] = std::polar(1.0, b * x);
        gradients[b][axis_] = std::complex<double>(0, b) * std::complex<double>(values[b]);
        laplacians[b] = -double(b * b) * std::complex<double>(values[b]);
      }
#else
      else
      {
        const int frequency = (b + 1) / 2;
        const double phase = frequency * x;
        values[b] = b == 0 ? 1 : std::sqrt(2.0) * (b % 2 ? std::cos(phase) : std::sin(phase));
        gradients[b][axis_] = b == 0 ? 0 : std::sqrt(2.0) * frequency *
            (b % 2 ? -std::sin(phase) : std::cos(phase));
        laplacians[b] = -frequency * frequency * values[b];
      }
#endif
    }
  }
  int axis_, group_;
  Kind kind_;
};

// The conservative wrapper uses identical real AO/MO kernels while disabling
// sharing, providing an independent estimator path and exact call-count oracle.
class CountedLocalizedSPO : public SPOSet
{
public:
  CountedLocalizedSPO(std::unique_ptr<SPOSet> inner, bool sharing, std::shared_ptr<size_t> calls)
      : SPOSet("counted_lcao", inner->getOrbitalSetSize()), inner_(std::move(inner)),
        sharing_(sharing), calls_(std::move(calls))
  {
    if(auto info=inner_->getOrbitalProvenance()) setOrbitalProvenance(*info);
  }
  std::string getClassName() const override { return "CountedLocalizedSPO"; }
  bool isParticleContextIndependent() const override
  { return sharing_ && inner_->isParticleContextIndependent(); }
  std::unique_ptr<SPOSet> makeClone() const override
  {
    auto clone = std::make_unique<CountedLocalizedSPO>(inner_->makeClone(), sharing_, calls_);
    if (auto info = getOrbitalProvenance()) clone->setOrbitalProvenance(*info);
    return clone;
  }
  void evaluateValue(const ParticleSet& particles, int p, ValueVector& values) override
  { ++*calls_; inner_->evaluateValue(particles, p, values); }
  void evaluateVGL(const ParticleSet& particles, int p, ValueVector& values,
                   GradVector& gradients, ValueVector& laplacians) override
  { ++*calls_; inner_->evaluateVGL(particles, p, values, gradients, laplacians); }
private:
  std::unique_ptr<SPOSet> inner_;
  bool sharing_;
  std::shared_ptr<size_t> calls_;
};

Lattice densityCell(double length)
{
  Lattice lattice;
  lattice.BoxBConds = true;
  lattice.R.diagonal(length);
  lattice.explicitly_defined=true;
  lattice.reset();
  return lattice;
}
void densityParticles(ParticleSet& particles, const std::vector<int>& counts, const std::vector<std::string>& names)
{
  particles.create(counts);
  auto& species = particles.getSpeciesSet();
  const int mass = species.addAttribute("mass");
  for (size_t s = 0; s < names.size(); ++s)
  {
    species.addSpecies(names[s]);
    species(mass, s) = 1;
  }
  particles.resetGroups();
  for (int p = 0; p < particles.getTotalNum(); ++p)
    particles.R[p] = {QMCTraits::RealType(0.25 + p * 0.1), QMCTraits::RealType(0.4 + p * 0.1), QMCTraits::RealType(0.5)};
  particles.update();
}
using Access = testing::OneBodyDensityMatricesAnalyticAccess;
}

TEST_CASE("1RDM separate bases preserve direct Fourier moments and output shapes", "[estimators][obdm_analytic]")
{
  for (const bool swapped : {false, true})
  for (const bool empty : {false, true})
  {
    const auto lattice = densityCell(2 * M_PI);
    SimulationCell cell(lattice);
    ParticleSet particles(cell);
    const std::vector<std::string> names = swapped ? std::vector<std::string>{"d", "u"} : std::vector<std::string>{"u", "d"};
    const std::vector<int> counts{empty ? 0 : 2, 1};
    densityParticles(particles, counts, names);
    SPOSet::SPOMap spos;
    for (int s = 0; s < 2; ++s)
      spos.emplace(names[s], std::make_unique<DensityAnalyticSPO>(lattice,names[s], names[s] == "u" ? 2 : 3,
                                                               names[s] == "u" ? 0 : 1, s, DensityAnalyticSPO::Kind::fourier));
    std::string xml = "<estimator type='OneBodyDensityMatrices' name='rdm'>";
    for (int s = 0; s < 2; ++s)
      if (counts[s])
        xml += "<basis species='" + names[s] + "' sposets='" + names[s] + "'/>";
    xml += "<parameter name='points'>8</parameter></estimator>";
    Libxml2Document doc;
    REQUIRE(doc.parseFromString(xml));
    OneBodyDensityMatrices estimator(OneBodyDensityMatricesInput(doc.getRoot()), lattice, particles.getSpeciesSet(), spos, particles);
    auto clone = estimator.spawnCrowdClone();
    auto& crowd = dynamic_cast<OneBodyDensityMatrices&>(*clone);
    RuntimeOptions options;
    TrialWaveFunction psi(options); // Constant product state: all spatial ratios are one.
    OperatorEstBase::MCPWalker walker(particles.getTotalNum());
    FakeRandom<double> rng;
    hdf_archive file;
    REQUIRE(file.create(("rdm_separate_bases_rank" + std::to_string(OHMMS::Controller->rank()) + ".h5")));
    file.push("parent", true);
    estimator.registerOperatorEstimator(file);
    const double tolerance = std::is_same_v<QMCTraits::RealType, float> ? 2e-6 : 1e-12;
    for (int block = 0; block < 3; ++block)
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
                expected += c == 0 ? 1 : (c == 1 ? std::sqrt(2.0) * std::cos(particles.R[p][axis]) :
                                                                   std::sqrt(2.0) * std::sin(particles.R[p][axis]));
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
    REQUIRE(file.open(("rdm_separate_bases_rank" + std::to_string(OHMMS::Controller->rank()) + ".h5")));
    std::string convention;
    file.read(convention, "parent/rdm/matrix_convention");
    CHECK(convention == "direct");
    std::size_t data_offset = 0;
    for (int s = 0; s < 2; ++s)
      if (counts[s])
      {
        const size_t size = names[s] == "u" ? 2 : 3;
        std::vector<double> data;
#ifdef QMC_COMPLEX
        const std::array<size_t, 4> shape{{3, size, size, 2}};
#else
        const std::array<size_t, 3> shape{{3, size, size}};
#endif
        REQUIRE_NOTHROW(file.readSlabReshaped(data, shape, "parent/rdm/number_matrix/" + names[s] + "/value"));
        const std::size_t block_size = size * size * (IsComplex_t<QMCTraits::ValueType>::value ? 2 : 1);
        for (std::size_t element = 0; element < block_size; ++element)
          CHECK(data[2 * block_size + element] == estimator.get_data()[data_offset + element]);
        data_offset += block_size;
      }
    file.close();
    REQUIRE(file.create(("rdm_separate_bases_second_rank" + std::to_string(OHMMS::Controller->rank()) + ".h5")));
    estimator.registerOperatorEstimator(file);
    estimator.write(file);
    file.close();
    REQUIRE(file.open(("rdm_separate_bases_second_rank" + std::to_string(OHMMS::Controller->rank()) + ".h5")));
    const int active = counts[0] ? 0 : 1;
    const size_t size = names[active] == "u" ? 2 : 3;
    std::vector<double> data;
#ifdef QMC_COMPLEX
    const std::array<size_t, 4> shape{{1, size, size, 2}};
#else
    const std::array<size_t, 3> shape{{1, size, size}};
#endif
    REQUIRE_NOTHROW(file.readSlabReshaped(data, shape, "rdm/number_matrix/" + names[active] + "/value"));
    CHECK(data.size() == size * size * (IsComplex_t<QMCTraits::ValueType>::value ? 2 : 1));
  }
}

TEST_CASE("1RDM constant density samples use one warmup and a normalized measure", "[estimators][obdm_analytic]")
{
  for (const bool drift : {false, true})
  for (const int warmup : {0, 7})
  {
    const auto lattice = densityCell(2);
    SimulationCell cell(lattice);
    ParticleSet particles(cell);
    densityParticles(particles, {1, 1}, {"u", "d"});
    SPOSet::SPOMap spos;
    spos.emplace("constant", std::make_unique<DensityAnalyticSPO>(lattice,"constant", 1, 0, -1, DensityAnalyticSPO::Kind::constant));
    const auto xml = std::string("<estimator type='OneBodyDensityMatrices' name='rdm'>") +
        "<parameter name='basis'>constant</parameter><parameter name='integrator'>density</parameter>"
        "<parameter name='samples'>65</parameter><parameter name='warmup'>" + std::to_string(warmup) +
        "</parameter><parameter name='use_drift'>" + (drift ? "yes" : "no") + "</parameter></estimator>";
    Libxml2Document doc;
    REQUIRE(doc.parseFromString(xml));
    OneBodyDensityMatrices estimator(OneBodyDensityMatricesInput(doc.getRoot()), lattice, particles.getSpeciesSet(), spos, particles);
    RuntimeOptions options;
    TrialWaveFunction psi(options);
    OperatorEstBase::MCPWalker walker(2);
    walker.Weight = 1.25;
    StdRandom<double> rng;
    rng.init(319);
    for (int sample = 0; sample < 3; ++sample)
    {
      estimator.accumulate({walker}, {particles}, {psi}, {}, rng);
      CHECK(Access::moves(estimator) == warmup + (sample + 1) * 65);
      Access::samples(estimator, lattice.Volume / 65);
      const auto& values = estimator.get_data();
      for (size_t offset = 0; offset < values.size(); ++offset)
#ifdef QMC_COMPLEX
        CHECK(values[offset] == Approx(offset % 2 == 0 ? (sample + 1) * 1.25 : 0).margin(1e-12));
#else
        CHECK(values[offset] == Approx((sample + 1) * 1.25).margin(1e-12));
#endif
    }
    auto clone = estimator.spawnCrowdClone();
    CHECK(Access::moves(dynamic_cast<OneBodyDensityMatrices&>(*clone)) == 0);
    CHECK(clone->get_walkers_weight() == 0);
    CHECK(std::all_of(clone->get_data().begin(), clone->get_data().end(), [](double v) { return v == 0; }));
  }
}

TEST_CASE("1RDM unequal basis mixture has consistent density and drift", "[estimators][obdm_analytic]")
{
  const auto lattice = densityCell(1);
  SimulationCell cell(lattice);
  ParticleSet particles(cell);
  densityParticles(particles, {1, 1}, {"u", "d"});
  SPOSet::SPOMap spos;
  spos.emplace("up", std::make_unique<DensityAnalyticSPO>(lattice,"up", 2, 0, 0, DensityAnalyticSPO::Kind::polynomial));
  spos.emplace("down", std::make_unique<DensityAnalyticSPO>(lattice,"down", 1, 0, 1, DensityAnalyticSPO::Kind::polynomial));
  Libxml2Document doc;
  REQUIRE(doc.parseFromString("<estimator type='OneBodyDensityMatrices' name='rdm'>"
    "<basis species='u' sposets='up'/><basis species='d' sposets='down'/>"
    "<parameter name='integrator'>density</parameter><parameter name='timestep'>0.25</parameter></estimator>"));
  OneBodyDensityMatrices estimator(OneBodyDensityMatricesInput(doc.getRoot()), lattice, particles.getSpeciesSet(), spos, particles);
  const double tolerance = std::is_same_v<QMCTraits::RealType, float> ? 2e-6 : 1e-12;
  for (double x : {0.01, 0.2, 0.5, 0.9, 0.99})
  {
    const auto [q, drift, spin] = Access::proposal(estimator, particles, {x, 0.5, 0.5});
    const double expected = 0.05 + 0.95 * 0.5 * ((1 + 3 * x * x) / 2 + 3 * (1 - x) * (1 - x));
    const double gradient = 0.95 * 0.5 * (3 * x - 6 * (1 - x));
    CHECK(q == Approx(expected).margin(tolerance));
    CHECK(drift[0] == Approx(0.25 * gradient / (2 * expected)).margin(tolerance));
    CHECK(drift[1] == 0);
    CHECK(drift[2] == 0);
    CHECK(spin == 0);
  }
  const auto [outside, drift, spin] = Access::proposal(estimator, particles, {-0.1, 0.5, 0.5});
  CHECK(outside == 0);
  CHECK(dot(drift, drift) == 0);
}

#ifdef QMC_COMPLEX
TEST_CASE("1RDM numerical spinor normalization integrates the spin circle", "[estimators][obdm_analytic]")
{
  const auto lattice = densityCell(2);
  SimulationCell cell(lattice);
  ParticleSet particles(cell);
  densityParticles(particles, {1}, {"spinor"});
  particles.setSpinor(true);
  particles.spins[0] = 0.3;
  SPOSet::SPOMap spos;
  spos.emplace("spinor", std::make_unique<DensityAnalyticSPO>(lattice,"spinor", 1, 0, 0, DensityAnalyticSPO::Kind::spinor));
  Libxml2Document doc;
  REQUIRE(doc.parseFromString("<estimator type='OneBodyDensityMatrices' name='rdm'>"
    "<parameter name='basis'>spinor</parameter><parameter name='normalized'>no</parameter>"
    "<parameter name='normalization_points'>1</parameter><parameter name='integrator'>density</parameter>"
    "<parameter name='timestep'>0.25</parameter></estimator>"));
  OneBodyDensityMatrices estimator(OneBodyDensityMatricesInput(doc.getRoot()), lattice, particles.getSpeciesSet(), spos, particles);
  const double tolerance = std::is_same_v<QMCTraits::RealType, float> ? 2e-6 : 1e-12;
  CHECK(Access::norms(estimator)[0] == Approx(1 / std::sqrt(lattice.Volume * 1.16)).margin(tolerance));
  double integral = 0;
  for (int point = 0; point < 128; ++point)
  {
    const double s = 2 * M_PI * (point + 0.5) / 128;
    const auto [q, drift, spin_drift] = Access::proposal(estimator, particles, {0.5, 0.5, 0.5}, s);
    const double expected = (0.05 + 0.95 * (1.16 + 0.8 * std::cos(2 * s)) / 1.16) / lattice.Volume;
    const double gradient = -0.95 * 1.6 * std::sin(2 * s) / (1.16 * lattice.Volume);
    CHECK(q == Approx(expected).margin(tolerance));
    CHECK(spin_drift == Approx(0.25 * gradient / (2 * expected)).margin(tolerance));
    integral += q * lattice.Volume / 128;
  }
  CHECK(integral == Approx(1).margin(tolerance));
  CHECK(particles.spins[0] == Approx(0.3));
}
#endif

TEST_CASE("1RDM shared context-dependent SPOs keep species representatives", "[estimators][obdm_analytic]")
{
  const auto lattice = densityCell(1);
  SimulationCell cell(lattice);
  ParticleSet particles(cell);
  densityParticles(particles, {1, 1}, {"u", "d"});
  SPOSet::SPOMap spos;
  spos.emplace("context", std::make_unique<DensityAnalyticSPO>(lattice,"context", 2, 0, -2, DensityAnalyticSPO::Kind::polynomial));
  REQUIRE_FALSE(spos.at("context")->isParticleContextIndependent());
  Libxml2Document doc;
  REQUIRE(doc.parseFromString("<estimator type='OneBodyDensityMatrices' name='rdm'>"
    "<parameter name='basis'>context</parameter><parameter name='integrator'>density</parameter>"
    "<parameter name='timestep'>0.25</parameter></estimator>"));
  OneBodyDensityMatrices estimator(OneBodyDensityMatricesInput(doc.getRoot()), lattice, particles.getSpeciesSet(), spos, particles);
  const double x = 0.2;
  const auto [q, drift, spin] = Access::proposal(estimator, particles, {x, 0.5, 0.5});
  const double expected = 0.05 + 0.95 * 0.5 * ((1 + 3 * x * x) / 2 + 3 * (1 - x) * (1 - x));
  const double tolerance = std::is_same_v<QMCTraits::RealType, float> ? 2e-6 : 1e-12;
  CHECK(q == Approx(expected).margin(tolerance));
}

#ifdef QMC_COMPLEX
namespace
{
class DensitySpinProduct : public WaveFunctionComponent
{
public:
  std::string getClassName() const override { return "DensitySpinProduct"; }
  PsiValue ratio(ParticleSet& p, int i) override
  {
    const auto orbital = [](double s) { return std::polar(1.0, s) + 0.4 * std::polar(1.0, -s); };
    return orbital(p.activeSpin(i)) / orbital(p.spins[i]);
  }
  LogValue evaluateLog(const ParticleSet&, ParticleSet::ParticleGradient&, ParticleSet::ParticleLaplacian&) override
  { return 0; }
  void acceptMove(ParticleSet&, int, bool) override {}
  void restore(int) override {}
  void registerData(ParticleSet&, WFBufferType&) override {}
  LogValue updateBuffer(ParticleSet&, WFBufferType&, bool) override { return 0; }
  void copyFromBuffer(ParticleSet&, WFBufferType&) override {}
  void evaluateDerivatives(ParticleSet&, const OptVariables&, Vector<ValueType>&, Vector<ValueType>&) override {}
  std::unique_ptr<WaveFunctionComponent> makeClone(ParticleSet&) const override
  { return std::make_unique<DensitySpinProduct>(); }
};
}
TEST_CASE("1RDM spinor contraction matches the analytic spin integral", "[estimators][obdm_analytic]")
{
  for (const bool drift : {false, true})
  {
    const auto lattice = densityCell(2);
    SimulationCell cell(lattice);
    ParticleSet particles(cell);
    densityParticles(particles, {2}, {"spinor"});
    particles.setSpinor(true);
    particles.spins[0] = 0.3;
    particles.spins[1] = 1.7;
    SPOSet::SPOMap spos;
    spos.emplace("spinor", std::make_unique<DensityAnalyticSPO>(lattice,"spinor", 1, 0, 0, DensityAnalyticSPO::Kind::spinor));
    Libxml2Document doc;
    const auto xml = std::string("<estimator type='OneBodyDensityMatrices' name='rdm'>") +
        "<parameter name='basis'>spinor</parameter><parameter name='normalized'>no</parameter>"
        "<parameter name='normalization_points'>1</parameter><parameter name='integrator'>density</parameter>"
        "<parameter name='samples'>65</parameter><parameter name='use_drift'>" + (drift ? "yes" : "no") +
        "</parameter></estimator>";
    REQUIRE(doc.parseFromString(xml));
    OneBodyDensityMatrices estimator(OneBodyDensityMatricesInput(doc.getRoot()), lattice, particles.getSpeciesSet(), spos, particles);
    RuntimeOptions options;
    TrialWaveFunction psi(options);
    psi.addComponent(std::make_unique<DensitySpinProduct>());
    OperatorEstBase::MCPWalker walker(2);
    walker.Weight = 1.5;
    StdRandom<double> rng;
    rng.init(719);
    const double tolerance = std::is_same_v<QMCTraits::RealType, float> ? 3e-6 : 1e-12;
    for (int block = 0; block < 3; ++block)
    {
      estimator.zero();
      estimator.accumulate({walker}, {particles}, {psi}, {}, rng);
      CHECK(estimator.get_data()[0] == Approx(3 * Access::spinIntegral(estimator)).margin(tolerance));
      CHECK(estimator.get_data()[1] == Approx(0).margin(tolerance));
      CHECK(particles.spins[0] == Approx(0.3));
      CHECK(particles.spins[1] == Approx(1.7));
    }
  }
}
#endif


TEST_CASE("1RDM numerical normalization initializes cloned distance tables", "[estimators][obdm_analytic]")
{
  const auto lattice = densityCell(2);
  SimulationCell cell(lattice);
  ParticleSet particles(cell), ions(cell);
  particles.setName("e");
  densityParticles(particles, {1, 1}, {"u", "d"});
  ions.setName("ion0");
  ions.create({1});
  ions.R[0] = {0, 0, 0};
  ions.update();
  // Match driver construction: a new table can be added after the golden update.
  particles.addTable(ions);
  const auto original = particles.R;
  SPOSet::SPOMap bases;
  bases.emplace("constant", std::make_unique<DensityAnalyticSPO>(lattice,"constant", 1, 0, -1,
                                                                DensityAnalyticSPO::Kind::constant));
  Libxml2Document doc;
  REQUIRE(doc.parseFromString("<estimator type='OneBodyDensityMatrices' name='norm_tables'>"
      "<parameter name='basis'>constant</parameter><parameter name='normalized'>no</parameter>"
      "<parameter name='normalization_points'>2</parameter><parameter name='points'>2</parameter></estimator>"));
  OneBodyDensityMatrices estimator(OneBodyDensityMatricesInput(doc.getRoot()), lattice,
                                  particles.getSpeciesSet(), bases, particles);
  CHECK(Access::norms(estimator)[0] == Approx(1 / std::sqrt(lattice.Volume)));
  for (int p = 0; p < particles.getTotalNum(); ++p)
    for (int d = 0; d < 3; ++d)
      CHECK(particles.R[p][d] == original[p][d]);
  particles.update();
  RuntimeOptions options;
  TrialWaveFunction psi(options);
  OperatorEstBase::MCPWalker walker(2);
  walker.Weight = 1;
  FakeRandom<double> rng;
  CHECK_NOTHROW(estimator.accumulate({walker}, {particles}, {psi}, {}, rng));
  CHECK(estimator.get_data()[0] == Approx(1));
}


TEST_CASE("1RDM density chains keep a fixed proposal across physical walker contexts", "[estimators][obdm_reference_context]")
{
  const auto lattice = densityCell(1);
  SimulationCell cell(lattice), ion_cell(lattice);
  ParticleSet first(cell), ions(ion_cell);
  first.setName("e");
  densityParticles(first, {1, 1}, {"u", "d"});
  first.R[0][0] = 0.2;
  first.R[1][0] = 0.8;
  first.R[1][1] = 0.1;
  ions.setName("ion0");
  ions.create({1});
  ions.getSpeciesSet().addSpecies("X");
  ions.R[0] = {0, 0, 0};
  ions.update();
  first.addTable(ions);
  first.update();
  ParticleSet second(first);
  second.R[1][1] = 0.9;
  second.update();
  SPOSet::SPOMap bases;
  bases.emplace("context", std::make_unique<DensityAnalyticSPO>(lattice,"context", 1, 0, -1,
                                                               DensityAnalyticSPO::Kind::environment));
  Libxml2Document doc;
  REQUIRE(doc.parseFromString("<estimator type='OneBodyDensityMatrices' name='reference_rdm'>"
      "<parameter name='basis'>context</parameter><parameter name='integrator'>density</parameter>"
      "<parameter name='samples'>65</parameter><parameter name='warmup'>7</parameter>"
      "<parameter name='timestep'>0.08</parameter></estimator>"));
  OneBodyDensityMatrices estimator(OneBodyDensityMatricesInput(doc.getRoot()), lattice,
                                  first.getSpeciesSet(), bases, first);
  const double reference_theta = 2 * double(first.R[1][1]);
  const auto orbital = [](double theta, double x) {
    return (1 + theta * x) / std::sqrt(1 + theta + theta * theta / 3);
  };
  const auto q_reference = [&](double x) { return 0.05 + 0.95 * std::pow(orbital(reference_theta, x), 2); };
  const double tolerance = std::is_same_v<QMCTraits::RealType, float> ? 4e-6 : 1e-11;
  for (ParticleSet& current : RefVector<ParticleSet>{first, second})
  {
    const auto [q, drift, spin] = Access::proposal(estimator, current, {0.3, 0.4, 0.5});
    CHECK(q == Approx(q_reference(0.3)).margin(tolerance));
  }
  RuntimeOptions options;
  TrialWaveFunction psi(options);
  OperatorEstBase::MCPWalker walker(2);
  walker.Weight = 1.25;
  StdRandom<double> rng;
  rng.init(8081);
  int calls = 0;
  const auto measure = [&](ParticleSet& current, RandomBase<double>& random) {
    estimator.zero();
    estimator.accumulate({walker}, {current}, {psi}, {}, random);
    CHECK(Access::moves(estimator) == 7 + (++calls) * 65);
    const double theta = 2 * double(current.R[1][1]);
    double integral = 0;
    const auto& positions = Access::positions(estimator);
    const auto& weights = Access::weights(estimator);
    for (size_t sample = 0; sample < positions.size(); ++sample)
    {
      const double weight = 1 / (positions.size() * q_reference(positions[sample][0]));
      CHECK(weights[sample] == Approx(weight).epsilon(tolerance));
      integral += weight * orbital(theta, positions[sample][0]);
    }
    for (int species = 0; species < 2; ++species)
    {
      const double expected = walker.Weight * orbital(theta, current.R[species][0]) * integral;
#ifdef QMC_COMPLEX
      CHECK(estimator.get_data()[2 * species] == Approx(expected).epsilon(tolerance).margin(tolerance));
      CHECK(estimator.get_data()[2 * species + 1] == Approx(0).margin(tolerance));
#else
      CHECK(estimator.get_data()[species] == Approx(expected).epsilon(tolerance).margin(tolerance));
#endif
    }
  };
  measure(first, rng);
  measure(second, rng);
  // Box-Muller near one proposes a point far outside the finite cell.
  const auto accepted = Access::accepted(estimator);
  const auto retained = Access::positions(estimator).back();
  FakeRandom<double> reject_rng;
  reject_rng.set_value(1 - 1e-12);
  measure(second, reject_rng);
  CHECK(Access::accepted(estimator) == accepted);
  CHECK(Access::chainDensity(estimator) == Approx(q_reference(retained[0])).epsilon(tolerance));
  for (const auto& r : Access::positions(estimator))
    for (int d = 0; d < 3; ++d)
      CHECK(r[d] == retained[d]);
  auto clone_base = estimator.spawnCrowdClone();
  auto& clone = dynamic_cast<OneBodyDensityMatrices&>(*clone_base);
  REQUIRE(Access::reference(clone) != Access::reference(estimator));
  CHECK(Access::moves(clone) == 0);
  const auto original_moves = Access::moves(estimator);
  clone.accumulate({walker}, {second}, {psi}, {}, rng);
  CHECK(Access::moves(clone) == 72);
  CHECK(Access::moves(estimator) == original_moves);
  const auto original_boundary = ion_cell.getLattice().BoxBConds;
  ion_cell.getLattice().BoxBConds[1] = false;
  // Deliberately leave SuperCellEnum unchanged: the explicit axis mask matters.
  CHECK_THROWS_AS(estimator.accumulate({walker}, {second}, {psi}, {}, rng), std::runtime_error);
  ion_cell.getLattice().BoxBConds = original_boundary;
  ions.getSpeciesSet().addAttribute("charge");
  CHECK_THROWS_AS(estimator.accumulate({walker}, {second}, {psi}, {}, rng), std::runtime_error);
  ions.getSpeciesSet().attribName.pop_back();
  ions.getSpeciesSet().d_attrib.pop_back();
  const auto original_twist = ions.getTwist();
  ions.setTwist({0.1, 0, 0});
  CHECK_THROWS_AS(estimator.accumulate({walker}, {second}, {psi}, {}, rng), std::runtime_error);
  ions.setTwist(original_twist);
  ions.R[0][0] = 0.1;
  ions.update();
  CHECK_THROWS_AS(estimator.accumulate({walker}, {second}, {psi}, {}, rng), std::runtime_error);
  CHECK(estimator.get_walkers_weight() == walker.Weight);
  ions.R[0][0] = 0;
  ions.update();
  hdf_archive file;
  REQUIRE(file.create("rdm_fixed_proposal_reference.h5"));
  estimator.registerOperatorEstimator(file);
  Matrix<double> stored_positions;
  REQUIRE_NOTHROW(file.readEntry(stored_positions, "reference_rdm/proposal_reference/target/positions"));
  REQUIRE(stored_positions.rows() == 2);
  CHECK(stored_positions(1, 1) == first.R[1][1]);
  CHECK(stored_positions(1, 1) != second.R[1][1]);
}


TEST_CASE("1RDM density reference and numerical norms agree across MPI ranks", "[estimators][obdm_reference_mpi]")
{
  auto& comm = *OHMMS::Controller;
  const auto lattice = densityCell(1);
  SimulationCell cell(lattice);
  ParticleSet particles(cell), ions(cell);
  particles.setName("e");
  densityParticles(particles, {1, 1}, {"u", "d"});
  particles.R[1][1] = 0.125 + 0.25 * comm.rank();
  particles.spins[0] = 0.123456789012345 + comm.rank();
  const auto original = particles.R;
  ions.setName("ion0");
  ions.create({1});
  ions.getSpeciesSet().addSpecies("X");
  ions.R[0] = {0, 0, 0};
  ions.update();
  particles.addTable(ions);
  particles.update();
  SPOSet::SPOMap bases;
  bases.emplace("context", std::make_unique<DensityAnalyticSPO>(lattice,"context", 1, 0, -1,
                                                               DensityAnalyticSPO::Kind::environment));
  Libxml2Document doc;
  REQUIRE(doc.parseFromString("<estimator type='OneBodyDensityMatrices' name='reference_rdm_mpi'>"
      "<parameter name='basis'>context</parameter><parameter name='integrator'>density</parameter>"
      "<parameter name='normalized'>no</parameter><parameter name='normalization_points'>3</parameter>"
      "<parameter name='samples'>2</parameter><parameter name='warmup'>0</parameter></estimator>"));
  OneBodyDensityMatrices estimator(OneBodyDensityMatricesInput(doc.getRoot()), lattice,
                                  particles.getSpeciesSet(), bases, particles, &comm);
  REQUIRE(Access::reference(estimator));
  CHECK(Access::reference(estimator)->R[1][1] == 0.125);
  CHECK(Access::reference(estimator)->spins[0] == 0.123456789012345);
  CHECK(particles.R[1][1] == original[1][1]);
  const auto [q, drift, spin] = Access::proposal(estimator, particles, {0.3, 0.4, 0.5});
  const double norm = Access::norms(estimator)[0];
  double root_q = q, root_norm = norm;
  comm.bcast(root_q);
  comm.bcast(root_norm);
  CHECK(q == root_q);
  CHECK(norm == root_norm);
  if (comm.size() > 1)
  {
    if (comm.rank() == comm.size() - 1)
      ions.R[0][0] = 0.1;
    ions.update();
    CHECK_THROWS_AS(OneBodyDensityMatrices(OneBodyDensityMatricesInput(doc.getRoot()), lattice,
        particles.getSpeciesSet(), bases, particles, &comm), UniformCommunicateError);
    ions.R[0][0] = 0;
    ions.update();
    ParticleSet different(cell);
    different.setName("e");
    densityParticles(different, {1, comm.rank() == comm.size() - 1 ? 2 : 1}, {"u", "d"});
    different.addTable(ions);
    different.update();
    CHECK_THROWS_AS(OneBodyDensityMatrices(OneBodyDensityMatricesInput(doc.getRoot()), lattice,
        different.getSpeciesSet(), bases, different, &comm), UniformCommunicateError);
  }
}

TEST_CASE("1RDM normalized mixtures cover disjoint orbital supports and the gap", "[estimators][obdm_analytic]")
{
  for (const bool normalized : {false, true})
  for (const bool drift_enabled : {false, true})
  {
    const auto lattice = densityCell(1);
    SimulationCell cell(lattice);
    ParticleSet particles(cell);
    densityParticles(particles, {1, 1}, {"u", "d"});
    particles.R[0][0] = 0.2;
    particles.R[1][0] = 0.8;
    particles.update();
    SPOSet::SPOMap bases;
    bases.emplace("up", std::make_unique<DensityAnalyticSPO>(lattice,"up", 1, 0, 0, DensityAnalyticSPO::Kind::compact));
    bases.emplace("down", std::make_unique<DensityAnalyticSPO>(lattice,"down", 1, 0, 1, DensityAnalyticSPO::Kind::compact));
    Libxml2Document doc;
    const std::string xml = std::string("<estimator type='OneBodyDensityMatrices' name='disjoint'>") +
      "<basis species='u' sposets='up'/><basis species='d' sposets='down'/>"
      "<parameter name='integrator'>density</parameter><parameter name='samples'>4096</parameter>"
      "<parameter name='warmup'>128</parameter><parameter name='normalization_points'>20</parameter>"
      "<parameter name='timestep'>0.08</parameter><parameter name='normalized'>" + (normalized ? "yes" : "no") +
      "</parameter><parameter name='use_drift'>" + (drift_enabled ? "yes" : "no") + "</parameter></estimator>";
    REQUIRE(doc.parseFromString(xml));
    OneBodyDensityMatricesInput input(doc.getRoot());
    const double requested_accuracy=input.get_normalization_tolerance();
    OneBodyDensityMatrices estimator(std::move(input), lattice,
                                    particles.getSpeciesSet(), bases, particles);
    const double arithmetic_tolerance=std::is_same_v<QMCTraits::RealType,float> ? 4e-6 : 1e-11;
    // Preserve the strict closed-form source oracle. Explicit numerical mode
    // promises its requested accuracy, including inversion of q for weights.
    const double tolerance=normalized ? arithmetic_tolerance :
        arithmetic_tolerance+requested_accuracy/(1-requested_accuracy);
    CHECK(Access::norms(estimator, 0)[0] == Approx(1).margin(tolerance));
    CHECK(Access::norms(estimator, 1)[0] == Approx(1).margin(tolerance));
    const auto oracle = [](double x) {
      const double local = x < 0.4 ? x : x > 0.6 ? x - 0.6 : 0;
      return 0.05 + 0.95 * 2.5 * std::pow(std::sin(M_PI * local / 0.4), 2);
    };
    double integral = 0;
    for (int point = 0; point < 200; ++point)
    {
      const double x = (point + 0.5) / 200;
      const auto [q, drift, spin] = Access::proposal(estimator, particles, {x, 0.5, 0.5});
      CHECK(q == Approx(oracle(x)).epsilon(tolerance).margin(arithmetic_tolerance));
      integral += q / 200;
    }
    CHECK(integral == Approx(1).margin(tolerance));
    const auto [gap_q, gap_drift, gap_spin] = Access::proposal(estimator, particles, {0.5, 0.5, 0.5});
    CHECK(gap_q == Approx(0.05));
    CHECK(dot(gap_drift, gap_drift) == 0);
    RuntimeOptions options;
    TrialWaveFunction psi(options);
    OperatorEstBase::MCPWalker walker(2);
    walker.Weight = 1;
    StdRandom<double> rng;
    rng.init(1197);
    estimator.accumulate({walker}, {particles}, {psi}, {}, rng);
    std::array<int, 3> visits{};
    const auto& positions = Access::positions(estimator);
    const auto& weights = Access::weights(estimator);
    for (size_t sample = 0; sample < positions.size(); ++sample)
    {
      const double x = positions[sample][0];
      CHECK(weights[sample] == Approx(1 / (positions.size() * oracle(x))).epsilon(tolerance));
      ++visits[x < 0.4 ? 0 : x > 0.6 ? 1 : 2];
    }
    // Check exploration and the known masses with a block estimate of sampling
    // error: successive Metropolis samples are correlated across the low-density gap.
    INFO("normalized=" << normalized << ", drift=" << drift_enabled);
    constexpr size_t batch_size = 256, batches = 16;
    for (int region = 0; region < 3; ++region)
    {
      CHECK(visits[region] > 0);
      const double mean = double(visits[region]) / positions.size();
      double variance = 0;
      for (size_t batch = 0; batch < batches; ++batch)
      {
        double count = 0;
        for (size_t sample = batch * batch_size; sample < (batch + 1) * batch_size; ++sample)
        {
          const double x = positions[sample][0];
          count += (x < 0.4 ? 0 : x > 0.6 ? 1 : 2) == region;
        }
        variance += std::pow(count / batch_size - mean, 2);
      }
      const double error = std::sqrt(variance / (batches * (batches - 1)));
      CHECK(error < 0.2);
      CHECK(std::abs(mean - (region == 2 ? 0.01 : 0.495)) < 6 * error + 1.0 / positions.size());
    }
  }
}


TEST_CASE("Ordinary localized orbital bases safely share species sampling", "[estimators][obdm_analytic][obdm_lcao_reuse]")
{
  const auto lattice = densityCell(6);
  SimulationCell cell(lattice);
  ParticleSet particles(cell), ions(cell);
  particles.setName("e");
  densityParticles(particles, {2, 2}, {"u", "d"});
  particles.R = {{0.5, 0.125, 0.25}, {-0.75, 0.5, 0.625}, {1, -0.25, 0.375}, {-0.25, -0.375, 1.25}};
  const auto original = particles.R;
  ions.setName("ion0");
  ions.create({1});
  ions.getSpeciesSet().addSpecies("C");
  ions.R[0] = {0, 0, 0};
  ions.update();
  Libxml2Document basis_xml;
  REQUIRE(basis_xml.parseFromString(R"(<tmp PBCimages='0 0 0' twist='0 0 0'>
    <basisset keyword='GTO' name='LCAOBSet' transform='no'>
      <atomicBasisSet angular='cartesian' elementType='C' normalized='no' type='Gaussian'>
        <basisGroup rid='s0' l='0' n='0' type='Gaussian'><radfunc contraction='1' exponent='0.5'/></basisGroup>
        <basisGroup rid='s1' l='0' n='1' type='Gaussian'><radfunc contraction='1' exponent='1.5'/></basisGroup>
      </atomicBasisSet>
    </basisset></tmp>)"));
#ifdef QMC_COMPLEX
  xmlSetProp(basis_xml.getRoot(), BAD_CAST "twist", BAD_CAST "0.125 0.25 0");
#endif
  LCAOrbitalBuilder builder(particles, ions, *OHMMS::Controller, basis_xml.getRoot());
  const auto& ao = builder.getBasissetMap().at("LCAOBSet");
  REQUIRE(ao->getBasisSetSize() == 2);
  CHECK(ao->isParticleContextIndependent());
  particles.update();
  const double tolerance = std::is_same_v<QMCTraits::RealType, float> ? 6e-5 : 2e-10;
  for (const bool identity : {true, false})
  {
    INFO("identity coefficients=" << identity);
    auto prototype = std::make_unique<LCAOrbitalSet>("lcao", std::unique_ptr<LCAOrbitalSet::basis_type>(ao->makeClone()),
                                                     2, identity, false);
    if (!identity)
    {
      (*prototype->C)(0, 0) = 1;
      (*prototype->C)(0, 1) = -0.25;
      (*prototype->C)(1, 0) = 0.3;
      (*prototype->C)(1, 1) = 0.8;
#ifdef QMC_COMPLEX
      (*prototype->C)(0, 1) += QMCTraits::ValueType(0, 0.15);
      (*prototype->C)(1, 0) += QMCTraits::ValueType(0, 0.2);
#endif
      prototype->finalizeConstruction();
    }
    REQUIRE(prototype->isParticleContextIndependent());
    // Full value/VGL equivalence for both groups, with stored and active
    // positions on different periodic images and a nonzero complex twist.
    for (const double image : {-6., 0., 6.})
    for (const bool move : {false, true})
    {
      const ParticleSet::PosType point{image + 0.25, 0.5, 0.75};
      const ParticleSet::PosType delta = move ? ParticleSet::PosType(0.125, 0.25, -0.125) : ParticleSet::PosType(0);
      particles.R[0] = particles.R[2] = point - delta;
      particles.update();
      std::array<SPOSet::ValueVector, 2> values{SPOSet::ValueVector(2), SPOSet::ValueVector(2)};
      std::array<SPOSet::ValueVector, 2> laps{SPOSet::ValueVector(2), SPOSet::ValueVector(2)};
      std::array<SPOSet::GradVector, 2> grads{SPOSet::GradVector(2), SPOSet::GradVector(2)};
      for (int group = 0; group < 2; ++group)
      {
        if (move)
          particles.makeMove(2 * group, delta);
        prototype->evaluateVGL(particles, 2 * group, values[group], grads[group], laps[group]);
        if (move)
          particles.rejectMove(2 * group);
      }
      for (int b = 0; b < 2; ++b)
      {
        CHECK(std::complex<double>(values[0][b]) == ComplexApprox(std::complex<double>(values[1][b])).epsilon(tolerance));
        CHECK(std::complex<double>(laps[0][b]) == ComplexApprox(std::complex<double>(laps[1][b])).epsilon(tolerance));
        for (int d = 0; d < 3; ++d)
          CHECK(std::complex<double>(grads[0][b][d]) == ComplexApprox(std::complex<double>(grads[1][b][d])).epsilon(tolerance));
      }
    }
    particles.R = original;
    particles.update();
    for (const bool species_input : {false, true})
    {
      INFO("explicit identical species bases=" << species_input);
      auto shared_calls = std::make_shared<size_t>(0), separate_calls = std::make_shared<size_t>(0);
      SPOSet::SPOMap shared, separate;
      shared.emplace("lcao", std::make_unique<CountedLocalizedSPO>(prototype->makeClone(), true, shared_calls));
      separate.emplace("lcao", std::make_unique<CountedLocalizedSPO>(prototype->makeClone(), false, separate_calls));
      Libxml2Document input;
      const std::string names = species_input ? "<basis species='u' sposets='lcao'/><basis species='d' sposets='lcao'/>" :
                                               "<parameter name='basis'>lcao</parameter>";
      REQUIRE(input.parseFromString("<estimator type='OneBodyDensityMatrices' name='lcao_reuse'>" + names +
          "<parameter name='integrator'>uniform</parameter><parameter name='samples'>65</parameter>"
          "<parameter name='normalized'>no</parameter><parameter name='normalization_points'>4</parameter>"
          "<parameter name='corner'>-3 -3 -3</parameter></estimator>"));
      OneBodyDensityMatrices fast(OneBodyDensityMatricesInput(input.getRoot()), lattice, particles.getSpeciesSet(), shared, particles);
      OneBodyDensityMatrices control(OneBodyDensityMatricesInput(input.getRoot()), lattice, particles.getSpeciesSet(), separate, particles);
      CHECK(Access::basisCount(fast) == 1);
      CHECK(Access::basisCount(control) == 2);
      *shared_calls = *separate_calls = 0;
      RuntimeOptions options;
      TrialWaveFunction psi(options);
      OperatorEstBase::MCPWalker walker(4);
      walker.Weight = 1.25;
      FakeRandom<double> rng;
      rng.set_value(0.137);
      fast.accumulate({walker}, {particles}, {psi}, {}, rng);
      control.accumulate({walker}, {particles}, {psi}, {}, rng);
      CHECK(*shared_calls == 4 + 65);
      CHECK(*separate_calls == 4 + 2 * 65);
      if (std::getenv("QMC_ESTIMATOR_BENCH_LCAO"))
      {
        namespace bench = testing::benchmark;
        constexpr int calls = 128;
        for (const bool first : {true, false})
        {
          const bool sharing = first != bench::reverse();
          auto& measured = sharing ? fast : control;
          auto& counter = sharing ? *shared_calls : *separate_calls;
          const auto times = bench::measure([&]() { measured.zero(); counter = 0; },
              [&]() { measured.accumulate({walker}, {particles}, {psi}, {}, rng); }, calls);
          CHECK(counter == calls * (sharing ? 69 : 134));
          bench::print("LCAO_REUSE_BENCH", 2 * int(identity) + int(species_input), sharing ? "shared" : "separate", times);
        }
        for (size_t element = 0; element < fast.get_data().size(); ++element)
          CHECK(fast.get_data()[element] == Approx(control.get_data()[element]).epsilon(tolerance).margin(tolerance));
        fast.zero(); control.zero();
        fast.accumulate({walker}, {particles}, {psi}, {}, rng);
        control.accumulate({walker}, {particles}, {psi}, {}, rng);
      }
      REQUIRE(fast.get_data().size() == control.get_data().size());
      for (size_t element = 0; element < fast.get_data().size(); ++element)
        CHECK(fast.get_data()[element] == Approx(control.get_data()[element]).epsilon(tolerance).margin(tolerance));
      // Independent scalar contraction at the exact generated sample point.
      SPOSet::ValueVector sample(2), row(2);
      const auto norms = Access::norms(fast);
      const auto point = Access::positions(fast)[0];
      particles.makeMove(0, ParticleSet::PosType(point) - particles.R[0]);
      prototype->evaluateValue(particles, 0, sample);
      particles.rejectMove(0);
      for (int species = 0; species < 2; ++species)
      {
        std::array<std::complex<double>, 2> sum{};
        for (int p = 2 * species; p < 2 * species + 2; ++p)
        {
          particles.makeMove(p, ParticleSet::PosType(0));
          prototype->evaluateValue(particles, p, row);
          particles.rejectMove(p);
          for (int b = 0; b < 2; ++b)
            sum[b] += std::complex<double>(row[b]) * norms[b];
        }
        for (int a = 0; a < 2; ++a)
        for (int b = 0; b < 2; ++b)
        {
          const auto expected = walker.Weight * lattice.Volume * std::conj(std::complex<double>(sample[a])) *
              norms[a] * sum[b];
          const int index = species * 4 + 2 * a + b;
#ifdef QMC_COMPLEX
          const std::complex<double> measured(fast.get_data()[2 * index], fast.get_data()[2 * index + 1]);
#else
          const std::complex<double> measured(fast.get_data()[index]);
#endif
          CHECK(measured == ComplexApprox(expected).epsilon(tolerance));
        }
      }
    }
  }
}

TEST_CASE("Density and momentum ratios prepare real multideterminant spin groups", "[estimators][ci_estimator_ratios]")
{
  using Complex = std::complex<double>;
  for (const std::string algorithm : {"table_method", "precomputed_table_method", "adjoint"})
  {
    INFO("multideterminant algorithm: " << algorithm);
    ParticleSetPool pool(*OHMMS::Controller);
    pool.createSimulationCellByLattice(densityCell(6));
    auto ions = std::make_unique<ParticleSet>(pool.getSimulationCell());
    ions->setName("ion0");
    ions->create({1});
    ions->getSpeciesSet().addSpecies("Be");
    ions->getSpeciesSet()(ions->getSpeciesSet().addAttribute("charge"), 0) = 4;
    ions->R[0] = {0, 0, 0};
    ions->update();
    pool.addParticleSet(std::move(ions));
    auto owner = std::make_unique<ParticleSet>(pool.getSimulationCell());
    auto& particles = *owner;
    particles.setName("e");
    densityParticles(particles, {2, 2}, {"u", "d"});
    particles.R = {{0.5, 0.1, 0.2}, {-0.7, 0.4, 0.6}, {0.9, -0.2, 0.3}, {-0.2, -0.3, 1.2}};
    particles.update();
    pool.addParticleSet(std::move(owner));
    std::ifstream input("rot_multi_2det_Be_STO.wfnoj.xml");
    REQUIRE(input.good());
    std::ostringstream text;
    text << input.rdbuf();
    Libxml2Document document;
    REQUIRE(document.parseFromString(text.str()));
    xmlNodePtr wavefunction = document.getRoot()->children;
    while (wavefunction && !xmlStrEqual(wavefunction->name, BAD_CAST "wavefunction"))
      wavefunction = wavefunction->next;
    REQUIRE(wavefunction);
    for (xmlNodePtr set = wavefunction->children; set; set = set->next)
      if (xmlStrEqual(set->name, BAD_CAST "determinantset"))
        for (xmlNodePtr msd = set->children; msd; msd = msd->next)
          if (xmlStrEqual(msd->name, BAD_CAST "multideterminant"))
          {
            xmlSetProp(msd, BAD_CAST "algorithm", BAD_CAST algorithm.c_str());
            xmlSetProp(msd, BAD_CAST "optimize", BAD_CAST "no");
#ifdef QMC_COMPLEX
            for (xmlNodePtr list = msd->children; list; list = list->next)
              if (xmlStrEqual(list->name, BAD_CAST "detlist"))
                for (xmlNodePtr ci = list->children; ci; ci = ci->next)
                  if (xmlStrEqual(ci->name, BAD_CAST "ci"))
                  {
                    xmlChar* id = xmlGetProp(ci, BAD_CAST "id");
                    if (id && xmlStrEqual(id, BAD_CAST "CI1"))
                      xmlSetProp(ci, BAD_CAST "coeff_imag", BAD_CAST "0.2");
                    xmlFree(id);
                  }
#endif
          }
    WaveFunctionFactory factory(particles, pool.getPool(), *OHMMS::Controller);
    RuntimeOptions runtime;
    auto psi = factory.buildTWF(wavefunction, runtime);
    auto& spo = const_cast<SPOSet&>(psi->getSPOSet("rot-spo-up"));
    particles.update();
    psi->evaluateLog(particles);
    const auto coefficients = psi->findMSD()[0].get().getLinearExpansionCoefs();
    REQUIRE(coefficients.size() == 2);
    const auto expansion = [&](const Matrix<Complex>& values) {
      Complex total = 0;
      for (int determinant = 0; determinant < 2; ++determinant)
      {
        const int b = determinant + 1;
        total += Complex(coefficients[determinant]) *
            (values(0, 0) * values(1, b) - values(0, b) * values(1, 0)) *
            (values(2, 0) * values(3, b) - values(2, b) * values(3, 0));
      }
      return total;
    };
    SPOSet::SPOMap bases;
    bases.emplace("constant", std::make_unique<DensityAnalyticSPO>(particles.getLattice(),"constant", 1, 0, -1,
                                                                  DensityAnalyticSPO::Kind::constant));
    Libxml2Document rdm_input, momentum_input;
    REQUIRE(rdm_input.parseFromString("<estimator type='OneBodyDensityMatrices' name='ci_rdm'>"
      "<parameter name='basis'>constant</parameter><parameter name='integrator'>uniform</parameter>"
      "<parameter name='samples'>65</parameter></estimator>"));
    REQUIRE(momentum_input.parseFromString("<estimator type='MomentumDistribution' name='ci_momentum' "
      "spin_resolved='yes' samples='3' kmax='2'/>"));
    OneBodyDensityMatrices rdm(OneBodyDensityMatricesInput(rdm_input.getRoot()), particles.getLattice(),
                              particles.getSpeciesSet(), bases, particles);
    MomentumDistribution momentum(MomentumDistributionInput(momentum_input.getRoot()), particles);
    FakeRandom<double> rng;
    rng.set_value(0.137);
    const ParticleSet::PosType sampled = particles.getLattice().toCart(ParticleSet::PosType(0.137));
    const double tolerance = std::is_same_v<QMCTraits::RealType, float> ? 3e-4 : 2e-9;
    for (int block = 0; block < 6; ++block)
    {
      // An accepted down move makes up-group precomputed/adjoint caches stale.
      psi->prepareGroup(particles, 1);
      particles.makeMove(3, {0.11, -0.03, 0.02});
      psi->calcRatio(particles, 3);
      psi->acceptMove(particles, 3);
      particles.acceptMove(3);
      const auto saved_positions = particles.R;
      const double saved_log = psi->getLogPsi(), saved_phase = psi->getPhase();
      Matrix<Complex> values(4, spo.getOrbitalSetSize());
      SPOSet::ValueVector row(spo.getOrbitalSetSize());
      for (int particle = 0; particle < 4; ++particle)
      {
        particles.makeMove(particle, ParticleSet::PosType(0));
        spo.evaluateValue(particles, particle, row);
        particles.rejectMove(particle);
        for (int b = 0; b < row.size(); ++b)
          values(particle, b) = row[b];
      }
      const auto denominator = expansion(values);
      REQUIRE(std::abs(denominator) > 1e-12);
      std::array<Complex, 4> expected_ratios;
      for (int particle = 0; particle < 4; ++particle)
      {
        auto replaced = values;
        particles.makeMove(particle, sampled - particles.R[particle]);
        spo.evaluateValue(particles, particle, row);
        particles.rejectMove(particle);
        for (int b = 0; b < row.size(); ++b)
          replaced(particle, b) = row[b];
        expected_ratios[particle] = expansion(replaced) / denominator;
      }
      OperatorEstBase::MCPWalker walker(4);
      walker.Weight = 1.25;
      if (block % 2 == 0)
      {
        rdm.zero();
        rdm.accumulate({walker}, {particles}, {*psi}, {}, rng);
        rdm.normalize(1 / walker.Weight);
        for (int species = 0; species < 2; ++species)
        {
          const auto expected = expected_ratios[2 * species] + expected_ratios[2 * species + 1];
  #ifdef QMC_COMPLEX
          CHECK(Complex(rdm.get_data()[2 * species], rdm.get_data()[2 * species + 1]) ==
                ComplexApprox(expected).epsilon(tolerance));
  #else
          CHECK(rdm.get_data()[species] == Approx(expected.real()).epsilon(tolerance));
  #endif
        }
      }
      else
      {
        momentum.zero();
        momentum.accumulate({walker}, {particles}, {*psi}, {}, rng);
        momentum.normalize(1 / walker.Weight);
        const size_t nk = momentum.kPoints.size();
        for (size_t k = 0; k < nk; ++k)
        {
          double total = 0;
          for (int species = 0; species < 2; ++species)
          {
            double expected = 0;
            for (int particle = 2 * species; particle < 2 * species + 2; ++particle)
              expected += std::real(std::polar(1.0, dot(momentum.kPoints[k],
                  EstimatorKSpaceGrid::Position(particles.R[particle] - sampled))) * expected_ratios[particle]);
            CHECK(momentum.get_data()[(species + 1) * nk + k] == Approx(expected).margin(tolerance));
            total += expected;
          }
          CHECK(momentum.get_data()[k] == Approx(total).margin(tolerance));
        }
      }
      for (int particle = 0; particle < 4; ++particle)
        for (int d = 0; d < 3; ++d)
          CHECK(particles.R[particle][d] == saved_positions[particle][d]);
      CHECK(psi->getLogPsi() == Approx(saved_log).margin(tolerance));
      CHECK(psi->getPhase() == Approx(saved_phase).margin(tolerance));
      // The next driver group can still evaluate ordinary rejected moves correctly.
      for (int group = 0; group < 2; ++group)
      {
        psi->prepareGroup(particles, group);
        const int particle = 2 * group;
        particles.makeMove(particle, sampled - particles.R[particle]);
        CHECK(Complex(psi->calcRatio(particles, particle)) == ComplexApprox(expected_ratios[particle]).epsilon(tolerance));
        psi->rejectMove(particle);
        particles.rejectMove(particle);
      }
    }
  }
}


TEST_CASE("1RDM bounded matrix tiles versus corrected full-sample storage", "[.][obdm_benchmark]")
{
  // e9f78365 stored a particles-by-all-samples ratio matrix. The untiled
  // reference below retains that layout with the corrected current physics,
  // full precision, identical uniform samples and identical orbital calls.
  const std::array<std::array<int, 3>, 9> shapes{{
      {{8, 40, 8}}, {{64, 128, 32}}, {{256, 256, 64}}, {{1024, 1024, 128}}, {{4096, 4096, 128}},
      {{256, 40, 128}}, {{1024, 40, 512}}, {{4096, 64, 512}}, {{256, 127, 128}}}};
  const char* selected_mode = std::getenv("QMC_ESTIMATOR_BENCH_MODE");
  const std::string mode = selected_mode ? selected_mode : "both";
  REQUIRE((mode == "both" || mode == "full" || mode == "tiled"));
  const char* selected_case = std::getenv("QMC_ESTIMATOR_BENCH_CASE");
  const int shape_index = selected_case ? std::stoi(selected_case) : -1;
  const bool verify_only = std::getenv("QMC_ESTIMATOR_BENCH_VERIFY_ONLY") != nullptr;
  const char* requested_tile = std::getenv("QMC_ESTIMATOR_BENCH_TILE");
  const size_t tile_size = requested_tile ? std::stoul(requested_tile) : 64;
  REQUIRE(tile_size > 0);
  const char* reference_tile_input = std::getenv("QMC_ESTIMATOR_BENCH_REFERENCE_TILE");
  const size_t reference_tile = reference_tile_input ? std::stoul(reference_tile_input) : 0;
  for (int index = 0; index < shapes.size(); ++index)
  {
    if (shape_index >= 0 && index != shape_index)
      continue;
    const auto [np, samples, basis_size] = shapes[index];
    const auto lattice = densityCell(2 * M_PI);
    SimulationCell cell(lattice);
    ParticleSet particles(cell);
    densityParticles(particles, {np / 2, np - np / 2}, {"u", "d"});
    SPOSet::SPOMap bases;
    bases.emplace("fourier", std::make_unique<DensityAnalyticSPO>(lattice,"fourier", basis_size, 0, -1,
                                                                 DensityAnalyticSPO::Kind::fourier));
    Libxml2Document doc;
    REQUIRE(doc.parseFromString("<estimator type='OneBodyDensityMatrices' name='rdm_benchmark'>"
        "<parameter name='basis'>fourier</parameter><parameter name='integrator'>uniform</parameter>"
        "<parameter name='samples'>" + std::to_string(samples) + "</parameter></estimator>"));
    auto make_estimator = [&](size_t tile) {
      auto result = std::make_unique<OneBodyDensityMatrices>(OneBodyDensityMatricesInput(doc.getRoot()), lattice,
                                                             particles.getSpeciesSet(), bases, particles);
      Access::tile(*result, tile);
      Access::association(*result, -1);
      return result;
    };
    std::unique_ptr<OneBodyDensityMatrices> full, tiled;
    if (mode != "tiled")
      full = make_estimator(reference_tile ? reference_tile : samples);
    if (mode != "full")
      tiled = make_estimator(tile_size);
    if (full) Access::association(*full, 0); // Corrected untuned reference retains original R*D organization.
    RuntimeOptions options;
    TrialWaveFunction psi(options); // Unit ratios isolate estimator work from determinant algorithms.
    OperatorEstBase::MCPWalker walker(np);
    walker.Weight = 1.25;
    StdRandom<double> rng;
    const auto evaluate = [&](OneBodyDensityMatrices& estimator) {
      estimator.zero();
      rng.init(4179);
      estimator.accumulate({walker}, {particles}, {psi}, {}, rng);
    };
    if (full)
      evaluate(*full);
    if (tiled)
      evaluate(*tiled);
    if (full && tiled)
    {
      REQUIRE(full->get_data().size() == tiled->get_data().size());
      for (size_t element = 0; element < full->get_data().size(); ++element)
        CHECK(tiled->get_data()[element] == Approx(full->get_data()[element]).epsilon(2e-10).margin(2e-9));
    }
    for (auto* estimator : {full.get(), tiled.get()})
      if (estimator)
        CHECK(estimator->get_data()[0] == Approx(walker.Weight * (np / 2)).epsilon(2e-12));
    if (verify_only)
      continue;
    const bool reverse = std::getenv("QMC_ESTIMATOR_BENCH_REVERSE") != nullptr;
    for (const bool full_first : {true, false})
    {
      const bool untiled = full_first != reverse;
      auto* estimator = untiled ? full.get() : tiled.get();
      if (!estimator)
        continue;
      const bool prior_product_timing = getGlobalTimerManager().get_timer_threshold_string() == "fine";
      Access::productTiming(*estimator, true);
      std::vector<double> times, product_times;
      for (int repeat = 0; repeat < 7; ++repeat)
      {
        const double product_start = Access::productSeconds(*estimator);
        const auto start = std::chrono::steady_clock::now();
        evaluate(*estimator);
        times.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
        product_times.push_back(Access::productSeconds(*estimator) - product_start);
      }
      Access::productTiming(*estimator, prior_product_timing);
      std::sort(times.begin(), times.end());
      std::sort(product_times.begin(), product_times.end());
      std::cout << "OBDM_BENCH," << np << ',' << samples << ',' << basis_size << ','
                << (untiled ? (reference_tile ? "corrected_particle_tile" + std::to_string(reference_tile) : "corrected_full_sample") :
                             "tiled" + std::to_string(tile_size)) << ',' << std::setprecision(9)
                << times.front() << ',' << times[3] << ',' << times.back() << ','
                << Access::matrixAndSampleBytes(*estimator) << '\n';
      std::cout << "OBDM_PRODUCT_BENCH," << np << ',' << samples << ',' << basis_size << ','
                << (untiled ? "corrected_particle_first" : "adaptive_association") << ',' << std::setprecision(9)
                << product_times.front() << ',' << product_times[3] << ',' << product_times.back() << ','
                << Access::matrixAndSampleBytes(*estimator) << '\n';
    }
  }
}


TEST_CASE("1RDM fixed proposal context memory with target distance tables", "[.][obdm_reference_memory]")
{
  namespace bench = testing::benchmark;
  const std::array<std::array<int, 2>, 3> shapes{{{{64, 16}}, {{512, 64}}, {{2048, 128}}}};
  const char* requested = std::getenv("QMC_ESTIMATOR_BENCH_CROWDS");
  const int ncrowds = requested ? std::stoi(requested) : 1;
  REQUIRE(ncrowds >= 1);
  for (int shape = 0; shape < shapes.size(); ++shape)
  {
    if (bench::selectedCase() >= 0 && shape != bench::selectedCase()) continue;
    const auto [np, ni] = shapes[shape];
    const auto lattice = densityCell(1);
    const SimulationCell cell(lattice);
    ParticleSet particles(cell), ions(cell);
    particles.setName("e"); ions.setName("ion");
    densityParticles(particles, {np / 2, np - np / 2}, {"u", "d"});
    ions.create({ni}); ions.getSpeciesSet().addSpecies("ion");
    for (int i = 0; i < ni; ++i) ions.R[i] = {0.01 + 0.9 * (i % 13) / 13, 0.02, 0.03};
    ions.update();
    particles.addTable(particles); particles.addTable(ions); particles.update();
    SPOSet::SPOMap bases;
    bases.emplace("constant", std::make_unique<DensityAnalyticSPO>(lattice,"constant", 1, 0, -1, DensityAnalyticSPO::Kind::constant));
    for (const std::string integrator : {"uniform", "density"})
    {
      if (bench::mode() != "both" && bench::mode() != integrator) continue;
      Libxml2Document doc;
      REQUIRE(doc.parseFromString("<estimator type='OneBodyDensityMatrices' name='memory'>"
          "<parameter name='basis'>constant</parameter><parameter name='integrator'>" + integrator +
          "</parameter><parameter name='samples'>8</parameter><parameter name='warmup'>4</parameter></estimator>"));
      std::unique_ptr<OneBodyDensityMatrices> rank;
      const auto construct = bench::measure([&]() { rank.reset(); }, [&]() {
        rank = std::make_unique<OneBodyDensityMatrices>(OneBodyDensityMatricesInput(doc.getRoot()), lattice,
                                                      particles.getSpeciesSet(), bases, particles);
      });
      UPtrVector<OperatorEstBase> crowds;
      const auto clone = bench::measure([&]() { crowds.clear(); }, [&]() {
        for (int c = 0; c < ncrowds; ++c) crowds.push_back(rank->spawnCrowdClone());
      });
      CHECK(bool(Access::reference(*rank)) == (integrator == "density"));
      for (const auto& erased : crowds)
      {
        const auto& crowd = dynamic_cast<const OneBodyDensityMatrices&>(*erased);
        CHECK(bool(Access::reference(crowd)) == (integrator == "density"));
        if (integrator == "density")
        {
          CHECK(Access::reference(crowd) != Access::reference(*rank));
          CHECK(Access::reference(crowd)->getNumDistTables() == 2);
          for (int p = 0; p < np; ++p)
            for (int axis = 0; axis < 3; ++axis)
              CHECK(Access::reference(crowd)->R[p][axis] == particles.R[p][axis]);
        }
      }
      bench::print("OBDM_REFERENCE_MEMORY", shape, integrator + "_construct", construct);
      bench::print("OBDM_REFERENCE_MEMORY", shape, integrator + "_spawn_crowds", clone);
      if (!bench::verifyOnly()) std::cout << "OBDM_REFERENCE_SHAPE," << shape << ',' << np << ',' << ni << ',' << ncrowds
          << ',' << (integrator == "density" ? ncrowds + 1 : 0) << ",AA+AB_tables\n";
    }
  }
}


TEST_CASE("1RDM contraction orders preserve weighted species entries and partial tiles", "[estimators][obdm_analytic][obdm_association]")
{
  for (const bool density : {false, true})
  for (const bool swapped : {false, true})
  for (const bool empty : {false, true})
  for (const int samples : {5, 8})
  for (const int order : {-1, 0, 1})
  {
    const double length = density ? 1 : 2 * M_PI;
    const auto lattice = densityCell(length); const SimulationCell cell(lattice);
    ParticleSet particles(cell);
    const std::vector<std::string> names = swapped ? std::vector<std::string>{"d", "u"} :
                                                    std::vector<std::string>{"u", "d"};
    const std::vector<int> counts{9, empty ? 0 : 2};
    densityParticles(particles, counts, names);
    for (int p = 0; p < particles.getTotalNum(); ++p)
      particles.R[p] = {QMCTraits::RealType(length * (.1 + .7 * p / (particles.getTotalNum() + 1))),
                        QMCTraits::RealType(length * (.12 + .6 * (p % 3) / 4)), QMCTraits::RealType(.4 * length)};
    ParticleSet moved(particles);
    for (auto& position : moved.R) position += QMCTraits::PosType(.017 * length, .023 * length, 0);
    particles.update(); moved.update();
    SPOSet::SPOMap bases;
    std::string xml = "<estimator type='OneBodyDensityMatrices' name='association'>";
    for (int s = 0; s < 2; ++s)
      if (counts[s])
      {
        const int size = names[s] == "u" ? 3 : 2, axis = names[s] == "u" ? 0 : 1;
        bases.emplace(names[s], std::make_unique<DensityAnalyticSPO>(lattice,names[s], size, axis, s,
            density ? DensityAnalyticSPO::Kind::polynomial : DensityAnalyticSPO::Kind::fourier));
        xml += "<basis species='" + names[s] + "' sposets='" + names[s] + "'/>";
      }
    xml += "<parameter name='integrator'>" + std::string(density ? "density" : "uniform") +
        "</parameter><parameter name='samples'>" + std::to_string(samples) +
        "</parameter><parameter name='warmup'>4</parameter>"
        "<parameter name='timestep'>.02</parameter><parameter name='use_drift'>no</parameter></estimator>";
    Libxml2Document doc; REQUIRE(doc.parseFromString(xml));
    OneBodyDensityMatrices estimator(OneBodyDensityMatricesInput(doc.getRoot()), lattice,
                                     particles.getSpeciesSet(), bases, particles);
    Access::tile(estimator, 3); Access::association(estimator, order);
    CHECK(Access::associations(estimator)[0] == (order > 0 || (order < 0 && samples == 5)));
    if (!empty) CHECK(Access::associations(estimator)[1] == (order > 0));
    RuntimeOptions options; TrialWaveFunction psi(options);
    OperatorEstBase::MCPWalker walker(particles.getTotalNum());
    StdRandom<double> rng; rng.init(1367);
    const auto orbital = [&](int species, int basis, const auto& position) -> std::complex<double> {
      const double x = position[names[species] == "u" ? 0 : 1];
      if (density) return species == 0 ? (basis == 0 ? 1 : std::sqrt(3.) * x) : std::sqrt(3.) * (1 - x);
#ifdef QMC_COMPLEX
      return std::polar(1., basis * x);
#else
      if (basis == 0) return 1;
      const int frequency = (basis + 1) / 2;
      return std::sqrt(2.) * (basis % 2 ? std::cos(frequency * x) : std::sin(frequency * x));
#endif
    };
    bool variable_weights = false;
    const double tolerance = std::is_same_v<QMCTraits::RealType, float> ? 5e-5 : 5e-10;
    for (int block = 0; block < 2; ++block)
    {
      estimator.zero(); std::vector<double> expected(estimator.get_data().size(), 0);
      for (int sample = 0; sample < 2; ++sample)
      {
        walker.Weight = sample == 0 ? .5 : 2.5;
        auto& state = sample == 0 ? particles : moved;
        estimator.accumulate({walker}, {state}, {psi}, {}, rng);
        const auto& positions = Access::positions(estimator); const auto& weights = Access::weights(estimator);
        variable_weights |= *std::max_element(weights.begin(), weights.end()) -
                            *std::min_element(weights.begin(), weights.end()) > 1e-8;
        std::size_t offset = 0, active = 0;
        for (int s = 0; s < 2; ++s)
          if (counts[s])
          {
            const int size = names[s] == "u" ? 3 : 2;
            const auto norms = Access::norms(estimator, active++);
            for (int row = 0; row < size; ++row)
              for (int col = 0; col < size; ++col)
              {
                std::complex<double> value = 0;
                // Independent explicit particle/sample contraction; unit
                // wavefunction ratios leave the two orbital phases observable.
                for (int particle = state.first(s); particle < state.last(s); ++particle)
                  for (std::size_t m = 0; m < positions.size(); ++m)
                    value += walker.Weight * weights[m] * norms[row] * norms[col] *
                        std::conj(orbital(s, row, positions[m])) * orbital(s, col, state.R[particle]);
                expected[offset++] += value.real();
#ifdef QMC_COMPLEX
                expected[offset++] += value.imag();
#endif
              }
          }
        REQUIRE(offset == expected.size());
        for (std::size_t element = 0; element < expected.size(); ++element)
          CHECK(estimator.get_data()[element] == Approx(expected[element]).epsilon(tolerance).margin(tolerance));
      }
      CHECK(estimator.get_walkers_weight() == 3);
    }
    if (density) CHECK(variable_weights);
    auto clone = estimator.spawnCrowdClone();
    CHECK(Access::associations(dynamic_cast<const OneBodyDensityMatrices&>(*clone)) == Access::associations(estimator));
  }
}

TEST_CASE("1RDM basis-first workspaces remain independent in active OpenMP crowds", "[estimators][obdm_association]")
{
  const auto lattice = densityCell(2 * M_PI); const SimulationCell cell(lattice);
  ParticleSet prototype(cell); densityParticles(prototype, {9, 2}, {"u", "d"}); prototype.update();
  SPOSet::SPOMap bases;
  bases.emplace("fourier", std::make_unique<DensityAnalyticSPO>(lattice,"fourier", 3, 0, -1, DensityAnalyticSPO::Kind::fourier));
  Libxml2Document doc;
  REQUIRE(doc.parseFromString("<estimator type='OneBodyDensityMatrices' name='parallel_association'><parameter name='basis'>fourier</parameter>"
      "<parameter name='integrator'>uniform</parameter><parameter name='samples'>5</parameter></estimator>"));
  const int threads = std::min(4, omp_get_max_threads());
  std::vector<std::unique_ptr<OneBodyDensityMatrices>> estimators;
  std::vector<std::unique_ptr<ParticleSet>> states;
  std::vector<std::unique_ptr<TrialWaveFunction>> wavefunctions;
  std::vector<int> observed(threads, -1);
  std::vector<std::exception_ptr> failures(threads);
  RuntimeOptions options;
  OneBodyDensityMatrices rank(OneBodyDensityMatricesInput(doc.getRoot()), lattice,
                              prototype.getSpeciesSet(), bases, prototype);
  Access::tile(rank, 3);
  estimators.reserve(threads);
  for (int thread = 0; thread < threads; ++thread)
  {
    states.push_back(std::make_unique<ParticleSet>(prototype)); states.back()->update();
    wavefunctions.push_back(std::make_unique<TrialWaveFunction>(options));
    auto clone = rank.spawnCrowdClone();
    estimators.emplace_back(static_cast<OneBodyDensityMatrices*>(clone.release()));
  }
#pragma omp parallel num_threads(threads)
  {
    const int thread = omp_get_thread_num();
#pragma omp barrier
    try
    {
      observed[thread] = thread;
      StdRandom<double> rng; rng.init(945);
      OperatorEstBase::MCPWalker walker(prototype.getTotalNum()); walker.Weight = 1.25;
      estimators[thread]->accumulate({walker}, {*states[thread]}, {*wavefunctions[thread]}, {}, rng);
    }
    catch (...) { failures[thread] = std::current_exception(); }
#pragma omp barrier
  }
  for (int thread = 0; thread < threads; ++thread)
  {
    CHECK(observed[thread] == thread);
    if (failures[thread]) std::rethrow_exception(failures[thread]);
    CHECK(Access::associations(*estimators[thread])[0]);
    CHECK_FALSE(Access::associations(*estimators[thread])[1]);
    CHECK(estimators[thread]->get_data() == estimators[0]->get_data());
  }
}


#ifdef QMC_COMPLEX
TEST_CASE("1RDM basis-first contraction preserves complex spin ratios", "[estimators][obdm_analytic][obdm_association]")
{
  for (const int order : {-1, 0, 1})
  {
    const auto lattice=densityCell(2); const SimulationCell cell(lattice);
    ParticleSet particles(cell); densityParticles(particles, {9}, {"spinor"}); particles.setSpinor(true);
    for (int p=0; p<9; ++p) particles.spins[p]=.13+.31*p;
    const auto initial_spins=particles.spins;
    SPOSet::SPOMap bases;
    bases.emplace("spinor", std::make_unique<DensityAnalyticSPO>(lattice,"spinor", 3, 0, 0, DensityAnalyticSPO::Kind::spinor));
    Libxml2Document doc;
    REQUIRE(doc.parseFromString("<estimator type='OneBodyDensityMatrices' name='spin_association'>"
        "<parameter name='basis'>spinor</parameter><parameter name='integrator'>density</parameter>"
        "<parameter name='normalized'>no</parameter><parameter name='normalization_points'>1</parameter>"
        "<parameter name='samples'>5</parameter><parameter name='warmup'>4</parameter></estimator>"));
    OneBodyDensityMatrices estimator(OneBodyDensityMatricesInput(doc.getRoot()), lattice,
                                     particles.getSpeciesSet(), bases, particles);
    Access::tile(estimator, 3); Access::association(estimator, order);
    RuntimeOptions options; TrialWaveFunction psi(options); psi.addComponent(std::make_unique<DensitySpinProduct>());
    OperatorEstBase::MCPWalker walker(9); walker.Weight=1.25;
    StdRandom<double> rng; rng.init(6571);
    estimator.accumulate({walker}, {particles}, {psi}, {}, rng);
    const auto norms=Access::norms(estimator);
    const double expected=walker.Weight*9*1.16*lattice.Volume*norms[0]*norms[0]*Access::spinIntegral(estimator);
    const double tolerance=std::is_same_v<QMCTraits::RealType,float> ? 5e-5 : 2e-10;
    for (std::size_t element=0; element<estimator.get_data().size(); element+=2)
    {
      CHECK(estimator.get_data()[element] == Approx(expected).epsilon(tolerance).margin(tolerance));
      CHECK(estimator.get_data()[element+1] == Approx(0).margin(tolerance));
    }
    for (int particle = 0; particle < particles.getTotalNum(); ++particle)
      CHECK(particles.spins[particle] == initial_spins[particle]);
  }
}
#endif

} // namespace qmcplusplus

namespace qmcplusplus
{
TEST_CASE("1RDM stores only requested spin channels", "[estimators][spin_contract][obdm_analytic]")
{
  const auto lattice=densityCell(1);
  SimulationCell cell(lattice); ParticleSet particles(cell);
  densityParticles(particles,{1,2},{"u","d"});
  SPOSet::SPOMap spos;
  spos.emplace("constant",std::make_unique<DensityAnalyticSPO>(lattice,"constant",1,0,-1,DensityAnalyticSPO::Kind::constant));
  RuntimeOptions options; TrialWaveFunction psi(options);
  OperatorEstBase::MCPWalker walker(3); FakeRandom<QMCTraits::FullPrecRealType> rng;
  for (const std::string selection : {"", " spin_summed='yes'", " spin_summed='no'"})
  {
    Libxml2Document doc;
    REQUIRE(doc.parseFromString("<estimator type='OneBodyDensityMatrices' name='rdm'"+selection+">"
      "<parameter name='basis'>constant</parameter><parameter name='integrator'>uniform</parameter>"
      "<parameter name='samples'>1</parameter></estimator>"));
    OneBodyDensityMatrices estimator(OneBodyDensityMatricesInput(doc.getRoot()),lattice,particles.getSpeciesSet(),spos,particles);
    estimator.accumulate({walker},{particles},{psi},{},rng);
    const bool summed=selection==" spin_summed='yes'";
    constexpr int components=IsComplex_t<QMCTraits::ValueType>::value ? 2 : 1;
    REQUIRE(estimator.get_data().size()==(summed ? 1 : 2)*components);
    CHECK(estimator.get_data()[0]==Approx(summed ? 3 : 1));
    if (!summed) CHECK(estimator.get_data()[components]==Approx(2));
    hdf_archive file;
    const std::string filename="rdm_spin_selection_rank"+std::to_string(OHMMS::Controller->rank())+".h5";
    REQUIRE(file.create(filename)); estimator.registerOperatorEstimator(file); estimator.write(file); file.close();
    REQUIRE(file.open(filename)); std::vector<double> measured;
#ifdef QMC_COMPLEX
    const std::array<size_t,4> shape{{1,1,1,2}};
#else
    const std::array<size_t,3> shape{{1,1,1}};
#endif
    CHECK(file.is_group("rdm/number_matrix/total")==summed);
    CHECK(file.is_group("rdm/number_matrix/u")==!summed);
    CHECK(file.is_group("rdm/number_matrix/d")==!summed);
    const std::string channel=summed ? "total" : "u";
    REQUIRE_NOTHROW(file.readSlabReshaped(measured,shape,"rdm/number_matrix/"+channel+"/value"));
    CHECK(measured[0]==Approx(summed ? 3 : 1));
    bool recorded=!summed, supplied=false;
    REQUIRE_NOTHROW(file.read(recorded,"rdm/input/spin_summed"));
    REQUIRE_NOTHROW(file.read(supplied,"rdm/input/_provenance/spin_summed"));
    CHECK(recorded==summed);
    CHECK(supplied==!selection.empty());
  }
  Libxml2Document doc;
  for (const std::string second : {"constant", "other"})
  {
    REQUIRE(doc.parseFromString("<estimator type='OneBodyDensityMatrices' spin_summed='yes'>"
      "<basis species='u' sposets='constant'/><basis species='d' sposets='"+second+"'/></estimator>"));
    CHECK_THROWS_AS(OneBodyDensityMatricesInput(doc.getRoot()),UniformCommunicateError);
  }
}

}

namespace qmcplusplus
{
TEST_CASE("1RDM mixture has the requested normalized density and drift", "[estimators][obdm_density_fraction]")
{
  const auto lattice=densityCell(1.);
  SimulationCell cell(lattice);ParticleSet particles(cell);
  densityParticles(particles,{1},{"u"});
  for(double fraction:{0.,.35,.95,1.})
  {
    CAPTURE(fraction);
    auto calls=std::make_shared<size_t>(0);
    SPOSet::SPOMap spos;
    spos.emplace("compact",std::make_unique<CountedLocalizedSPO>(
        std::make_unique<DensityAnalyticSPO>(lattice,"compact",1,0,0,DensityAnalyticSPO::Kind::compact),true,calls));
    std::ostringstream xml;
    xml<<"<estimator type='OneBodyDensityMatrices' name='mixture'><parameter name='basis'>compact</parameter>"
        "<parameter name='integrator'>density</parameter><parameter name='density_fraction'>"<<fraction<<
        "</parameter><parameter name='timestep'>.1</parameter><parameter name='warmup'>0</parameter></estimator>";
    Libxml2Document document;REQUIRE(document.parseFromString(xml.str()));
    OneBodyDensityMatrices estimator(OneBodyDensityMatricesInput(document.getRoot()),lattice,particles.getSpeciesSet(),spos,particles);
    *calls=0;
    auto [density,drift,spin_drift]=Access::proposal(estimator,particles,{.1,.3,.4});
    CHECK(density==Approx(1+1.5*fraction));
    CHECK(drift[0]==Approx(.1*fraction*(2.5*M_PI/.4)/(1+1.5*fraction)).margin(2e-13));
    CHECK(drift[1]==0);CHECK(drift[2]==0);CHECK(spin_drift==0);
    if(fraction==0)CHECK(*calls==0); // Pure uniform target needs no orbital evaluation.
    auto [outside,outside_drift,outside_spin_drift]=Access::proposal(estimator,particles,{.8,.3,.4});
    CHECK(outside==Approx(1-fraction));
    for(int d=0;d<3;++d)CHECK(outside_drift[d]==0);
    CHECK(outside_spin_drift==0);
    double integral=0;
    for(int point=0;point<200;++point)
      integral+=std::get<0>(Access::proposal(estimator,particles,{(point+.5)/200.,.3,.4}))/200;
    CHECK(integral==Approx(1).margin(2e-12));
    auto clone=estimator.spawnCrowdClone();
    auto& crowd=dynamic_cast<OneBodyDensityMatrices&>(*clone);
    CHECK(std::get<0>(Access::proposal(crowd,particles,{.1,.3,.4}))==Approx(density));
  }
}

TEST_CASE("1RDM pure density initialization is bounded and requires positive support", "[estimators][obdm_density_fraction]")
{
  const auto lattice=densityCell(1.);SimulationCell cell(lattice);ParticleSet particles(cell);
  densityParticles(particles,{1},{"u"});
  auto calls=std::make_shared<size_t>(0);
  SPOSet::SPOMap spos;
  spos.emplace("compact",std::make_unique<CountedLocalizedSPO>(
      std::make_unique<DensityAnalyticSPO>(lattice,"compact",1,0,0,DensityAnalyticSPO::Kind::compact),true,calls));
  Libxml2Document document;
  REQUIRE(document.parseFromString("<estimator type='OneBodyDensityMatrices'><parameter name='basis'>compact</parameter>"
      "<parameter name='integrator'>density</parameter><parameter name='density_fraction'>1</parameter>"
      "<parameter name='warmup'>0</parameter></estimator>"));
  OneBodyDensityMatrices estimator(OneBodyDensityMatricesInput(document.getRoot()),lattice,particles.getSpeciesSet(),spos,particles);
  FakeRandom<double> outside;outside.set_value(.7);
  CHECK_THROWS_AS(Access::warmup(estimator,particles,outside),std::runtime_error);
  CHECK(*calls==128);
  FakeRandom<double> inside;inside.set_value(.2);
  CHECK_NOTHROW(Access::warmup(estimator,particles,inside));
  CHECK(Access::chainDensity(estimator)==Approx(5));
  CHECK(*calls==129);
  CHECK_NOTHROW(Access::warmup(estimator,particles,outside));
  CHECK(*calls==129);
}
}

namespace qmcplusplus
{
TEST_CASE("1RDM source norm consumer respects the established domain and never evaluates a fallback", "[estimators][obdm_source_normalization]")
{
  const auto lattice = densityCell(2.);
  auto count = std::make_shared<size_t>(0);
  auto native = std::make_unique<CountedLocalizedSPO>(
      std::make_unique<DensityAnalyticSPO>(lattice,"known",1,0,-1,DensityAnalyticSPO::Kind::constant),true,count);
  auto info = std::make_shared<OrbitalProvenance>();
  orbital_provenance::Function function;
  function.sposet="known"; function.local_index=0;
  orbital_provenance::Cell frame;
  for (int i=0;i<3;++i) for(int j=0;j<3;++j) frame[3*i+j]=lattice.R(i,j);
  function.normalization={32.,orbital_provenance::NormDomain::simulation_cell,frame,"independent fixture source amplitude"};
  info->functions.push_back(function);
  native->setOrbitalProvenance(*info);
  const auto norms=obdm_source::deriveNativeNormalization(*native,lattice);
  REQUIRE(norms.size()==1);
  CHECK(*norms[0].squared_norm==Approx(32.));
  CHECK(norms[0].factor()==Approx(1/std::sqrt(32.)));
  CHECK_THROWS_AS(obdm_source::deriveNativeNormalization(*native,densityCell(3.)),std::runtime_error);
  CHECK(*count==0);
  native->invalidateOrbitalProvenance();
  CHECK_THROWS_AS(obdm_source::deriveNativeNormalization(*native,lattice),std::runtime_error);
  CHECK(*count==0);
}
}

namespace qmcplusplus
{
TEST_CASE("1RDM derives norms from current native spline coefficients", "[estimators][obdm_source_normalization]")
{
  const auto lattice=densityCell(2.);
  Ugrid grid[3]{}; BCtype_d boundary[3]{};
  for (int d=0;d<3;++d)
  {
    grid[d].start=0; grid[d].end=1; grid[d].num=4;
    boundary[d].lCode=boundary[d].rCode=PERIODIC;
  }
  auto storage=std::make_unique<MultiBspline<double>>(grid,boundary,2);
  auto& table=storage->getBlock(0);
  std::fill_n(table.coefs,table.coefs_size,0.);
  for (std::size_t i=0;i<table.coefs_size;i+=table.z_stride)
  {
    table.coefs[i]=2.; table.coefs[i+1]=-3.;
  }
#ifdef QMC_COMPLEX
  SplineC2C<double> spline("current",1,lattice,std::move(storage));
#else
  SplineR2R<double> spline("current",2,lattice,std::move(storage));
#endif
  const auto norms=obdm_source::deriveNativeNormalization(spline,lattice);
#ifdef QMC_COMPLEX
  REQUIRE(norms.size()==1);
  CHECK(*norms[0].squared_norm==Approx(104.));
#else
  REQUIRE(norms.size()==2);
  CHECK(*norms[0].squared_norm==Approx(32.));
  CHECK(*norms[1].squared_norm==Approx(72.));
#endif
  for (std::size_t i=0;i<table.coefs_size;i+=table.z_stride) table.coefs[i]=4.;
  const auto changed=obdm_source::deriveNativeNormalization(spline,lattice);
#ifdef QMC_COMPLEX
  CHECK(*changed[0].squared_norm==Approx(200.));
#else
  CHECK(*changed[0].squared_norm==Approx(128.));
#endif
}
}

namespace qmcplusplus
{
TEST_CASE("1RDM Gaussian source metric follows current rotations composites and spinors", "[estimators][obdm_source_normalization]")
{
  for (bool interpolate : {false,true})
  {
    CAPTURE(interpolate);
    Lattice lattice; lattice.R.diagonal(20.); lattice.BoxBConds=0; lattice.reset();
    SimulationCell cell(lattice); ParticleSet ions(cell),electrons(cell);
    ions.setName("ion0"); electrons.setName("e");
    ions.getSpeciesSet().addSpecies("He"); ions.create({1}); electrons.create({1});
    ions.R[0]={.23,.17,-.31}; ions.update();
    const std::string xml="<tmp><basisset name='LCAOBSet' keyword='GTO' transform='"+
      std::string(interpolate ? "yes" : "no")+"'><atomicBasisSet angular='spherical' elementType='He' "
      "normalized='no' type='Gaussian'><grid type='log' ri='1e-6' rf='100' npts='1001'/>"
      "<basisGroup rid='s1' n='1' l='0' type='Gaussian'><radfunc exponent='.7' contraction='1'/></basisGroup>"
      "<basisGroup rid='s2' n='2' l='0' type='Gaussian'><radfunc exponent='.18' contraction='1'/></basisGroup>"
      "</atomicBasisSet></basisset></tmp>";
    Libxml2Document document; REQUIRE(document.parseFromString(xml));
    LCAOrbitalBuilder builder(electrons,ions,*OHMMS::Controller,document.getRoot());
    Libxml2Document selection; REQUIRE(selection.parseFromString("<sposet name='raw' size='2'/>"));
    auto raw=builder.createSPOSetFromXML(selection.getRoot());
    const auto identity=obdm_source::deriveNativeNormalization(*raw,lattice);
    REQUIRE(identity.size()==2);
    CHECK(*identity[0].squared_norm==Approx(1.)); CHECK(*identity[1].squared_norm==Approx(1.));
    auto& source=dynamic_cast<LCAOrbitalSet&>(*raw);
    auto measured=std::make_unique<LCAOrbitalSet>("measured",
      std::unique_ptr<LCAOrbitalSet::basis_type>(source.myBasisSet->makeClone()),2,false,false);
    // Independent normalized-s Gaussian overlap: (2 sqrt(a b)/(a+b))^(3/2).
    const double overlap=std::pow(2*std::sqrt(.7*.18)/(.7+.18),1.5);
    const double scale=3/std::sqrt(1-overlap*overlap);
    using Value=QMCTraits::ValueType;
#ifdef QMC_COMPLEX
    const Value phase(std::polar(1., .41));
#else
    const Value phase=-1.;
#endif
    (*measured->C)(0,0)=2.; (*measured->C)(0,1)=0.;
    (*measured->C)(1,0)=QMCTraits::RealType(-scale*overlap)*phase;
    (*measured->C)(1,1)=QMCTraits::RealType(scale)*phase;
    const auto before=obdm_source::deriveNativeNormalization(*measured,lattice);
    const double tolerance=std::is_same_v<QMCTraits::RealType,float> ? 1e-5 : 2e-11;
    REQUIRE(before.size()==2);
    CHECK(*before[0].squared_norm==Approx(4.).epsilon(tolerance));
    CHECK(*before[1].squared_norm==Approx(9.).epsilon(tolerance));
    measured->storeParamsBeforeRotation();
    SPOSet::ValueMatrix rotation(2,2);
    rotation(0,0)=.6; rotation(0,1)=.8; rotation(1,0)=-.8; rotation(1,1)=.6;
    measured->applyRotation(rotation,true);
    auto rotated=std::make_unique<RotatedSPOs>("explicit_rotation",std::move(measured));
    const auto current=obdm_source::deriveNativeNormalization(*rotated,lattice);
    CHECK(*current[0].squared_norm==Approx(7.2).epsilon(tolerance));
    CHECK(*current[1].squared_norm==Approx(5.8).epsilon(tolerance));
    std::vector<std::unique_ptr<SPOSet>> pieces;
    pieces.push_back(rotated->makeClone()); pieces.push_back(raw->makeClone());
    CompositeSPOSet<Value> composite("ordered",std::move(pieces));
    const auto concatenated=obdm_source::deriveNativeNormalization(composite,lattice);
    REQUIRE(concatenated.size()==4);
    for(int i=0;i<2;++i)
    {
      CHECK(*concatenated[i].squared_norm==Approx(*current[i].squared_norm).epsilon(tolerance));
      CHECK(*concatenated[i+2].squared_norm==Approx(1.).epsilon(tolerance));
    }
#ifdef QMC_COMPLEX
    auto down=rotated->Phi_->makeClone(); auto& down_lcao=dynamic_cast<LCAOrbitalSet&>(*down);
    down_lcao.C=std::make_shared<LCAOrbitalSet::OffloadValueMatrix>(*down_lcao.C);
    for (std::size_t i=0;i<down_lcao.C->size();++i) down_lcao.C->data()[i]*=.5;
    SpinorSet spinor("whole",std::move(rotated),std::move(down));
    const auto joint=obdm_source::deriveNativeNormalization(spinor,lattice);
    REQUIRE(joint.size()==2);
    CHECK(*joint[0].squared_norm==Approx(9.).epsilon(tolerance));
    CHECK(*joint[1].squared_norm==Approx(7.25).epsilon(tolerance));
#endif
    auto periodic_cell=lattice; periodic_cell.BoxBConds=1; periodic_cell.reset();
    CHECK_THROWS_AS(obdm_source::deriveNativeNormalization(*raw,periodic_cell),std::runtime_error);
  }
}
}

#ifdef HAVE_MPI
namespace qmcplusplus
{
TEST_CASE("1RDM source metric covers all MPI shared spline blocks", "[estimators][obdm_source_normalization]")
{
  auto& world=*OHMMS::Controller;
  if (world.size()!=2) SKIP("Requires exactly two shared-memory MPI ranks");
  const auto lattice=densityCell(2.);
  Ugrid grid[3]{}; BCtype_d boundary[3]{};
  for (int d=0;d<3;++d)
  {
    grid[d].start=0; grid[d].end=1; grid[d].num=4;
    boundary[d].lCode=boundary[d].rCode=PERIODIC;
  }
#ifdef QMC_COMPLEX
  constexpr int components=2;
#else
  constexpr int components=1;
#endif
  constexpr int orbitals=9;
  auto storage=std::make_unique<MultiBsplineMPIShared<double>>(grid,boundary,components*orbitals,
      std::make_unique<Communicate>(world.split(1)),2);
  const auto& offsets=storage->getBlockOffsets();
  REQUIRE(storage->getNumBlocks()==2);
  if (world.rank()==0)
    for (std::size_t b=0;b<storage->getNumBlocks();++b)
    {
      auto& table=storage->getBlock(b);
      std::fill_n(table.coefs,table.coefs_size,0.);
      for (std::size_t point=0;point<table.coefs_size;point+=table.z_stride)
        for (std::size_t slot=0;slot<offsets[b+1]-offsets[b];++slot)
          table.coefs[point+slot]=offsets[b]+slot+1.;
    }
  world.barrier();
#ifdef QMC_COMPLEX
  SplineC2C<double> spline("blocked",orbitals,lattice,std::move(storage));
#else
  SplineR2R<double> spline("blocked",orbitals,lattice,std::move(storage));
#endif
  const auto norms=obdm_source::deriveNativeNormalization(spline,lattice);
  REQUIRE(norms.size()==orbitals);
  for (int orbital=0;orbital<orbitals;++orbital)
  {
    double expected=0;
    for (int c=0;c<components;++c) expected+=std::pow(components*orbital+c+1.,2)*lattice.Volume;
    CHECK(*norms[orbital].squared_norm==Approx(expected).epsilon(2e-12));
  }
}
}
#endif

namespace qmcplusplus
{
TEST_CASE("1RDM applies automatic source norms and explicit numerical checks", "[estimators][obdm_normalization_integration]")
{
  auto lattice=densityCell(2.); lattice.explicitly_defined=true;
  SimulationCell cell(lattice); ParticleSet particles(cell);
  densityParticles(particles,{1},{"u"});
  const auto count=std::make_shared<size_t>(0);
  SPOSet::SPOMap spos;
  auto counted=std::make_unique<CountedLocalizedSPO>(
      std::make_unique<DensityAnalyticSPO>(lattice,"constant",1,0,-1,DensityAnalyticSPO::Kind::constant),true,count);
  OrbitalProvenance info; orbital_provenance::Function function;
  orbital_provenance::Cell frame;
  for (int i=0;i<3;++i) for (int j=0;j<3;++j) frame[3*i+j]=lattice.R(i,j);
  function.normalization={8.,orbital_provenance::NormDomain::simulation_cell,frame,"analytic fixture integral"};
  info.functions.push_back(function); counted->setOrbitalProvenance(info);
  spos.emplace("constant",std::move(counted));
  for (const std::string mode : {"", "source", "numerical"})
    for (bool check : {false,true})
    {
      *count=0;
      const auto selected=mode.empty() ? "" : "<parameter name='normalization'>"+mode+"</parameter>";
      const auto checking=std::string("<parameter name='check_normalization'>")+(check ? "yes" : "no")+"</parameter>";
      Libxml2Document doc;
      REQUIRE(doc.parseFromString("<estimator type='OneBodyDensityMatrices'><parameter name='basis'>constant</parameter>"
        "<parameter name='volume_normed'>no</parameter><parameter name='normalization_points'>4</parameter>"+selected+checking+"</estimator>"));
      OneBodyDensityMatrices estimator(OneBodyDensityMatricesInput(doc.getRoot()),lattice,particles.getSpeciesSet(),spos,particles,OHMMS::Controller.get());
      const auto factors=testing::OneBodyDensityMatricesAnalyticAccess::norms(estimator);
      REQUIRE(factors.size()==1); CHECK(factors[0]==Approx(1/std::sqrt(8.)));
      CHECK((*count==0)==(mode!="numerical" && !check));
      hdf_archive file;
      const auto filename="normalization_mode_rank"+std::to_string(OHMMS::Controller->rank())+".h5";
      REQUIRE(file.create(filename)); estimator.registerOperatorEstimator(file); file.close();
      REQUIRE(file.open(filename));
      std::string recorded;
      REQUIRE_NOTHROW(file.read(recorded,"OneBodyDensityMatrices/input/normalization"));
      CHECK(recorded==(mode=="numerical" ? "numerical" : "source"));

      auto absent=lattice; absent.explicitly_defined=false;
      if (check || mode=="numerical")
        CHECK_THROWS_AS(OneBodyDensityMatrices(OneBodyDensityMatricesInput(doc.getRoot()),absent,particles.getSpeciesSet(),spos,particles,OHMMS::Controller.get()),UniformCommunicateError);
    }
}
}

namespace qmcplusplus
{
TEST_CASE("1RDM requested check rejects a wrong source factor", "[estimators][obdm_normalization_integration]")
{
  auto lattice=densityCell(1.); lattice.explicitly_defined=true;
  SimulationCell cell(lattice); ParticleSet particles(cell); densityParticles(particles,{1},{"u"});
  SPOSet::SPOMap spos;
  auto spo=std::make_unique<DensityAnalyticSPO>(lattice,"bad_record",1,0,-1,DensityAnalyticSPO::Kind::constant);
  OrbitalProvenance info; orbital_provenance::Function f;
  orbital_provenance::Cell frame{}; frame[0]=frame[4]=frame[8]=1.;
  f.normalization={2.,orbital_provenance::NormDomain::simulation_cell,frame,"deliberately incorrect test record"};
  info.functions.push_back(f); spo->setOrbitalProvenance(info); spos.emplace("bad_record",std::move(spo));
  for (bool numerical : {false,true})
  {
    Libxml2Document doc;
    REQUIRE(doc.parseFromString(std::string("<estimator type='OneBodyDensityMatrices'><parameter name='basis'>bad_record</parameter>")+
      "<parameter name='check_normalization'>yes</parameter><parameter name='normalization_points'>4</parameter>"
      "<parameter name='normalization'>"+(numerical ? "numerical" : "source")+"</parameter></estimator>"));
    if (!numerical)
      CHECK_THROWS_AS(OneBodyDensityMatrices(OneBodyDensityMatricesInput(doc.getRoot()),lattice,particles.getSpeciesSet(),spos,particles,OHMMS::Controller.get()),UniformCommunicateError);
    else
      CHECK_NOTHROW(OneBodyDensityMatrices(OneBodyDensityMatricesInput(doc.getRoot()),lattice,particles.getSpeciesSet(),spos,particles,OHMMS::Controller.get()));
  }
  if (OHMMS::Controller->size()>1)
  {
    auto inconsistent=lattice; inconsistent.explicitly_defined=OHMMS::Controller->rank()==0;
    Libxml2Document doc;
    REQUIRE(doc.parseFromString("<estimator type='OneBodyDensityMatrices'><parameter name='basis'>bad_record</parameter></estimator>"));
    CHECK_THROWS_AS(OneBodyDensityMatrices(OneBodyDensityMatricesInput(doc.getRoot()),inconsistent,particles.getSpeciesSet(),spos,particles,OHMMS::Controller.get()),UniformCommunicateError);
  }
}
}

namespace qmcplusplus
{
namespace
{
class GaussianDensityProduct : public WaveFunctionComponent
{
  bool spinor_;
  static ValueType spinValue(double s)
  {
#ifdef QMC_COMPLEX
    return QMCTraits::ValueType(std::polar(1., s) + .4 * std::polar(1., -s));
#else
    return 1;
#endif
  }
public:
  explicit GaussianDensityProduct(bool spinor=false):spinor_(spinor){}
  std::string getClassName() const override { return "GaussianDensityProduct"; }
  PsiValue ratio(ParticleSet& p,int i) override
  {
    const auto r=p.activeR(i);
    PsiValue result=std::exp(-.7*(dot(r,r)-dot(p.R[i],p.R[i])));
    if(spinor_) result*=spinValue(p.activeSpin(i))/spinValue(p.spins[i]);
    return result;
  }
  void evaluateRatiosAlltoOne(ParticleSet& p,std::vector<ValueType>& ratios) override
  {
    const auto r=p.getActivePos();
    for(std::size_t i=0;i<ratios.size();++i)
      ratios[i]=std::exp(-.7*(dot(r,r)-dot(p.R[i],p.R[i])));
  }
  LogValue evaluateLog(const ParticleSet& p,ParticleSet::ParticleGradient&,ParticleSet::ParticleLaplacian&) override
  {
    LogValue result=0;
    for(int i=0;i<p.getTotalNum();++i)
    {
      result-=.7*dot(p.R[i],p.R[i]);
#ifdef QMC_COMPLEX
      if(spinor_) result+=std::log(spinValue(p.spins[i]));
#endif
    }
    return result;
  }
  void acceptMove(ParticleSet&,int,bool) override {}
  void restore(int) override {}
  void registerData(ParticleSet&,WFBufferType&) override {}
  LogValue updateBuffer(ParticleSet&,WFBufferType&,bool) override { return 0; }
  void copyFromBuffer(ParticleSet&,WFBufferType&) override {}
  void evaluateDerivatives(ParticleSet&,const OptVariables&,Vector<ValueType>&,Vector<ValueType>&) override {}
  std::unique_ptr<WaveFunctionComponent> makeClone(ParticleSet&) const override
  { return std::make_unique<GaussianDensityProduct>(spinor_); }
};
}
TEST_CASE("OBC 1RDM samples all space independently of bookkeeping cell", "[estimators][obdm_obc]")
{
  using A=testing::OneBodyDensityMatricesAnalyticAccess;
  std::vector<OneBodyDensityMatrices::Position> first_path;
  for (double length : {.25,20.})
  {
    auto lattice=densityCell(length); lattice.BoxBConds=0; lattice.explicitly_defined=false; lattice.reset();
    SimulationCell cell(lattice); ParticleSet particles(cell); densityParticles(particles,{1},{"u"});
    SPOSet::SPOMap bases;
    bases.emplace("g",std::make_unique<DensityAnalyticSPO>(lattice,"g",1,0,-1,DensityAnalyticSPO::Kind::gaussian));
    Libxml2Document doc;
    REQUIRE(doc.parseFromString("<estimator type='OneBodyDensityMatrices' name='obc'><parameter name='basis'>g</parameter>"
      "<parameter name='samples'>4096</parameter><parameter name='warmup'>128</parameter>"
      "<parameter name='timestep'>.08</parameter><parameter name='use_drift'>yes</parameter></estimator>"));
    OneBodyDensityMatrices estimator(OneBodyDensityMatricesInput(doc.getRoot()),lattice,particles.getSpeciesSet(),bases,particles,OHMMS::Controller.get());
    const double tolerance=std::is_same_v<QMCTraits::RealType,float> ? 5e-5 : 2e-11;
    const OneBodyDensityMatrices::Position outside{-1.2,.3,1.1};
    const auto [q,drift,spin_drift]=A::proposal(estimator,particles,outside);
    CHECK(q==Approx(std::pow(1.4/M_PI,1.5)*std::exp(-1.4*dot(outside,outside))).epsilon(tolerance));
    for(int d=0;d<3;++d) CHECK(drift[d]==Approx(-1.4*.08*outside[d]).epsilon(tolerance));
    StdRandom<double> rng; rng.init(7719);
    A::sample(estimator,particles,rng);
    const auto& points=A::positions(estimator);
    if(first_path.empty()) first_path.assign(points.begin(),points.end());
    else for(std::size_t i=0;i<points.size();++i) for(int d=0;d<3;++d)
      CHECK(points[i][d]==Approx(first_path[i][d]).margin(tolerance));
    std::array<double,16> batches{};
    int outside_count=0;
    for(std::size_t i=0;i<points.size();++i)
    {
      batches[i/256]+=dot(points[i],points[i])/256.;
      outside_count+=points[i][0]<0 || points[i][0]>.25;
    }
    double mean=0,variance=0;
    for(double value:batches) mean+=value/batches.size();
    for(double value:batches) variance+=(value-mean)*(value-mean)/(batches.size()*(batches.size()-1));
    CHECK(std::abs(mean-3/2.8)<=6*std::sqrt(variance)+.02);
    CHECK(outside_count>100);
    auto clone=estimator.spawnCrowdClone(); auto& copied=dynamic_cast<OneBodyDensityMatrices&>(*clone);
    CHECK(std::get<0>(A::proposal(copied,particles,outside))==Approx(q).epsilon(tolerance));
    RuntimeOptions options; TrialWaveFunction psi(options); psi.addComponent(std::make_unique<GaussianDensityProduct>());
    OperatorEstBase::MCPWalker walker(1); walker.Weight=1.3;
    estimator.zero(); estimator.accumulate({walker},{particles},{psi},{},rng);
    CHECK(estimator.get_data()[0]==Approx(1.3).epsilon(tolerance));
    hdf_archive file;
    const auto filename="obc_domain_rank"+std::to_string(OHMMS::Controller->rank())+".h5";
    REQUIRE(file.create(filename)); estimator.registerOperatorEstimator(file); file.close(); REQUIRE(file.open(filename));
    std::string domain,integrator; double fraction=0; bool supplied=true;
    file.read(domain,"obc/integration_domain"); file.read(integrator,"obc/input/integrator");
    file.read(fraction,"obc/input/density_fraction"); file.read(supplied,"obc/input/_provenance/density_fraction");
    CHECK(domain=="all_space"); CHECK(integrator=="density"); CHECK(fraction==1); CHECK_FALSE(supplied);
    file.read(supplied,"obc/input/_provenance/integrator"); CHECK_FALSE(supplied);
    CHECK_FALSE(file.is_dataset("obc/measurement_cell"));
  }
}
#ifdef QMC_COMPLEX
TEST_CASE("OBC whole-spinor Gaussian occupation is exact", "[estimators][obdm_obc]")
{
  using A=testing::OneBodyDensityMatricesAnalyticAccess;
  auto lattice=densityCell(.25); lattice.BoxBConds=0; lattice.explicitly_defined=false; lattice.reset();
  SimulationCell cell(lattice); ParticleSet particles(cell); densityParticles(particles,{1},{"spinor"});
  particles.setSpinor(true); particles.spins[0]=.3;
  SPOSet::SPOMap bases;
  bases.emplace("g",std::make_unique<DensityAnalyticSPO>(lattice,"g",1,0,-1,DensityAnalyticSPO::Kind::gaussian_spinor));
  Libxml2Document doc;
  REQUIRE(doc.parseFromString("<estimator type='OneBodyDensityMatrices'><parameter name='basis'>g</parameter>"
    "<parameter name='samples'>1024</parameter><parameter name='timestep'>.08</parameter>"
    "<parameter name='use_drift'>yes</parameter></estimator>"));
  OneBodyDensityMatrices estimator(OneBodyDensityMatricesInput(doc.getRoot()),lattice,particles.getSpeciesSet(),bases,particles,OHMMS::Controller.get());
  const double tolerance=std::is_same_v<QMCTraits::RealType,float> ? 5e-5 : 2e-11;
  const OneBodyDensityMatrices::Position outside{-1.2,.3,1.1};
  const double spin=.7,factor=1.16+.8*std::cos(2*spin);
  const auto [q,drift,spin_drift]=A::proposal(estimator,particles,outside,spin);
  CHECK(q==Approx(std::pow(1.4/M_PI,1.5)*std::exp(-1.4*dot(outside,outside))*factor/1.16).epsilon(tolerance));
  CHECK(spin_drift==Approx(-.8*.08*std::sin(2*spin)/factor).epsilon(tolerance));
  RuntimeOptions options; TrialWaveFunction psi(options); psi.addComponent(std::make_unique<GaussianDensityProduct>(true));
  OperatorEstBase::MCPWalker walker(1); walker.Weight=1.7;
  StdRandom<double> rng; rng.init(9127); estimator.accumulate({walker},{particles},{psi},{},rng);
  CHECK(estimator.get_data()[0]==Approx(1.7).epsilon(tolerance));
  CHECK(estimator.get_data()[1]==Approx(0).margin(tolerance));
}
#endif
}

namespace qmcplusplus
{
TEST_CASE("OBC domain guards and bounded unsupported initialization", "[estimators][obdm_obc]")
{
  auto lattice=densityCell(1.); lattice.BoxBConds=0; lattice.explicitly_defined=false; lattice.reset();
  SimulationCell cell(lattice); ParticleSet particles(cell); densityParticles(particles,{1},{"u"});
  const auto calls=std::make_shared<size_t>(0);
  SPOSet::SPOMap bases;
  bases.emplace("g",std::make_unique<CountedLocalizedSPO>(
      std::make_unique<DensityAnalyticSPO>(lattice,"g",1,0,-1,DensityAnalyticSPO::Kind::gaussian),true,calls));
  for(const std::string options : {
      "<parameter name='density_fraction'>.95</parameter>",
      "<parameter name='density_fraction'>0</parameter>",
      "<parameter name='integrator'>uniform</parameter>",
      "<parameter name='integrator'>uniform_grid</parameter>",
      "<parameter name='normalization'>numerical</parameter>",
      "<parameter name='check_normalization'>yes</parameter>"})
  {
    Libxml2Document doc;
    REQUIRE(doc.parseFromString("<estimator type='OneBodyDensityMatrices'><parameter name='basis'>g</parameter>"+options+"</estimator>"));
    CHECK_THROWS_AS(OneBodyDensityMatrices(OneBodyDensityMatricesInput(doc.getRoot()),lattice,particles.getSpeciesSet(),bases,particles,OHMMS::Controller.get()),UniformCommunicateError);
  }
  Libxml2Document doc;
  REQUIRE(doc.parseFromString("<estimator type='OneBodyDensityMatrices'><parameter name='basis'>g</parameter></estimator>"));
  auto mixed=lattice; mixed.BoxBConds[0]=1; mixed.reset();
  CHECK_THROWS_AS(OneBodyDensityMatrices(OneBodyDensityMatricesInput(doc.getRoot()),mixed,particles.getSpeciesSet(),bases,particles,OHMMS::Controller.get()),UniformCommunicateError);
  bases.emplace("plane",std::make_unique<DensityAnalyticSPO>(lattice,"plane",1,0,-1,DensityAnalyticSPO::Kind::fourier));
  REQUIRE(doc.parseFromString("<estimator type='OneBodyDensityMatrices'><parameter name='basis'>plane</parameter></estimator>"));
  CHECK_THROWS_AS(OneBodyDensityMatrices(OneBodyDensityMatricesInput(doc.getRoot()),lattice,particles.getSpeciesSet(),bases,particles,OHMMS::Controller.get()),UniformCommunicateError);
  particles.R[0]={1000,0,0}; particles.update();
  REQUIRE(doc.parseFromString("<estimator type='OneBodyDensityMatrices'><parameter name='basis'>g</parameter>"
    "<parameter name='warmup'>0</parameter></estimator>"));
  OneBodyDensityMatrices empty(OneBodyDensityMatricesInput(doc.getRoot()),lattice,particles.getSpeciesSet(),bases,particles,OHMMS::Controller.get());
  *calls=0;
  FakeRandom<double> rng; rng.set_value(.7);
  CHECK_THROWS_AS(testing::OneBodyDensityMatricesAnalyticAccess::warmup(empty,particles,rng),std::runtime_error);
  CHECK(*calls==128);
}
TEST_CASE("OBC numerical factors preserve the normalized all-space proposal", "[estimators][obdm_obc]")
{
  using A=testing::OneBodyDensityMatricesAnalyticAccess;
  auto lattice=densityCell(2.); lattice.BoxBConds=0; lattice.reset();
  SimulationCell cell(lattice); ParticleSet particles(cell); densityParticles(particles,{1},{"u"});
  SPOSet::SPOMap bases;
  bases.emplace("g",std::make_unique<DensityAnalyticSPO>(lattice,"g",1,0,-1,DensityAnalyticSPO::Kind::gaussian));
  Libxml2Document doc;
  REQUIRE(doc.parseFromString("<estimator type='OneBodyDensityMatrices'><parameter name='basis'>g</parameter>"
    "<parameter name='normalization'>numerical</parameter><parameter name='center'>0 0 0</parameter>"
    "<parameter name='normalization_points'>40</parameter><parameter name='normalization_tolerance'>0.0008</parameter>"
    "<parameter name='samples'>1024</parameter></estimator>"));
  OneBodyDensityMatrices estimator(OneBodyDensityMatricesInput(doc.getRoot()),lattice,particles.getSpeciesSet(),bases,particles,OHMMS::Controller.get());
  const double mass=std::pow(std::erf(std::sqrt(1.4)),3);
  const double source_norm=std::pow(M_PI/1.4,1.5);
  const double tolerance=std::is_same_v<QMCTraits::RealType,float> ? 5e-5 : 2e-11;
  CHECK(A::proposalNorms(estimator)[0]==Approx(1/std::sqrt(source_norm)).epsilon(tolerance));
  CHECK(A::norms(estimator)[0]==Approx(1/std::sqrt(source_norm*mass)).epsilon(1e-4));
  const OneBodyDensityMatrices::Position outside{2.,0,0};
  CHECK(std::get<0>(A::proposal(estimator,particles,outside))==Approx(std::exp(-1.4*4)/source_norm).epsilon(tolerance));
  RuntimeOptions options; TrialWaveFunction psi(options); psi.addComponent(std::make_unique<GaussianDensityProduct>());
  OperatorEstBase::MCPWalker walker(1); walker.Weight=1;
  StdRandom<double> rng; rng.init(8271); estimator.accumulate({walker},{particles},{psi},{},rng);
  // Explicit finite-cell replacement estimates a different factor; all-space
  // inverse-q weighting must still be correct for that effective basis.
  CHECK(estimator.get_data()[0]==Approx(1/mass).epsilon(1e-4));
  {
    hdf_archive file;
    const auto filename="obc_numerical_rank"+std::to_string(OHMMS::Controller->rank())+".h5";
    REQUIRE(file.create(filename)); estimator.registerOperatorEstimator(file); file.close(); REQUIRE(file.open(filename));
    Vector<double> full_norms;
    file.read(full_norms,"OneBodyDensityMatrices/number_matrix/u/effective_all_space_squared_norms");
    REQUIRE(full_norms.size()==1); CHECK(full_norms[0]==Approx(1/mass).epsilon(1e-4));
    CHECK(file.is_dataset("OneBodyDensityMatrices/normalization_cell"));
    CHECK_FALSE(file.is_dataset("OneBodyDensityMatrices/measurement_cell"));
  }

  Libxml2Document checked;
  REQUIRE(checked.parseFromString("<estimator type='OneBodyDensityMatrices'><parameter name='basis'>g</parameter>"
    "<parameter name='normalization'>numerical</parameter><parameter name='check_normalization'>yes</parameter>"
    "<parameter name='normalization_points'>40</parameter><parameter name='normalization_tolerance'>0.0008</parameter>"
    "<parameter name='center'>0 0 0</parameter></estimator>"));
  CHECK_THROWS_AS(OneBodyDensityMatrices(OneBodyDensityMatricesInput(checked.getRoot()),lattice,particles.getSpeciesSet(),bases,particles,OHMMS::Controller.get()),UniformCommunicateError);

  REQUIRE(doc.parseFromString("<estimator type='OneBodyDensityMatrices'><parameter name='basis'>g</parameter>"
    "<parameter name='integrator'>uniform_grid</parameter><parameter name='points'>48</parameter>"
    "<parameter name='center'>0 0 0</parameter></estimator>"));
  OneBodyDensityMatrices window(OneBodyDensityMatricesInput(doc.getRoot()),lattice,particles.getSpeciesSet(),bases,particles,OHMMS::Controller.get());
  window.accumulate({walker},{particles},{psi},{},rng);
  CHECK(window.get_data()[0]==Approx(mass).epsilon(3e-4));
}
}

namespace qmcplusplus
{
TEST_CASE("1RDM periodic Gaussian source normalization matches native functions", "[estimators][obdm_periodic_gaussian_native]")
{
  using Real = QMCTraits::RealType;
  using Value = QMCTraits::ValueType;
  using Atomic = SoaAtomicBasisSet<MultiFunctorAdapter<GaussianCombo<Real>>,SoaSphericalTensor<Real>>;
  using Basis = SoaLocalizedBasisSet<Atomic,Value>;
  using InterpolatedBasis = SoaLocalizedBasisSet<SoaAtomicBasisSet<MultiQuinticSpline1D<Real>,SoaSphericalTensor<Real>>,Value>;
  for (bool interpolate : {false,true})
  for (bool twisted : {false,true})
  {
    CAPTURE(interpolate,twisted);
    Lattice lattice; lattice.R = 0.; lattice.R(0,0)=3.1; lattice.R(1,1)=3.7; lattice.R(2,2)=4.2;
    lattice.BoxBConds=1; lattice.explicitly_defined=true; lattice.reset();
    SimulationCell cell(lattice); ParticleSet ions(cell),electrons(cell);
    ions.setName("ion0"); electrons.setName("e");
    ions.getSpeciesSet().addSpecies("He"); ions.create({1}); densityParticles(electrons,{1},{"u"});
    ions.R[0]={.23,.17,-.31}; ions.update();
    const std::string xml="<tmp><basisset name='LCAOBSet' keyword='GTO' transform='"+
      std::string(interpolate ? "yes" : "no")+"'>"
      "<atomicBasisSet angular='spherical' elementType='He' normalized='no' type='Gaussian'>"
      "<grid type='log' ri='1e-6' rf='100' npts='2001'/>"
      "<basisGroup rid='s1' n='1' l='0' type='Gaussian'><radfunc exponent='.7' contraction='1'/></basisGroup>"
      "<basisGroup rid='s2' n='2' l='0' type='Gaussian'><radfunc exponent='.18' contraction='1'/></basisGroup>"
      "</atomicBasisSet></basisset></tmp>";
    Libxml2Document document; REQUIRE(document.parseFromString(xml));
    LCAOrbitalBuilder builder(electrons,ions,*OHMMS::Controller,document.getRoot());
    Libxml2Document selection; REQUIRE(selection.parseFromString("<sposet name='raw' size='2'/>"));
    auto raw=builder.createSPOSetFromXML(selection.getRoot());
    auto& source=dynamic_cast<LCAOrbitalSet&>(*raw);
    auto* analytic_basis=dynamic_cast<Basis*>(source.myBasisSet.get());
    auto* interpolated_basis=dynamic_cast<InterpolatedBasis*>(source.myBasisSet.get());
    REQUIRE((interpolate ? interpolated_basis!=nullptr : analytic_basis!=nullptr));
    auto check_numerical_guard=[&](const std::string& expected)
    {
      SPOSet::SPOMap spos; spos.emplace("raw",raw->makeClone());
      Libxml2Document input_xml;
      REQUIRE(input_xml.parseFromString("<estimator type='OneBodyDensityMatrices' name='guard'>"
        "<parameter name='basis'>raw</parameter><parameter name='normalization'>numerical</parameter>"
        "<parameter name='integrator'>uniform_grid</parameter></estimator>"));
      bool rejected=false;
      try
      {
        OneBodyDensityMatricesInput input(input_xml.getRoot());
        OneBodyDensityMatrices estimator(std::move(input),lattice,electrons.getSpeciesSet(),spos,electrons,OHMMS::Controller.get());
      }
      catch(const std::exception& error)
      {
        rejected=true;
        CHECK(std::string(error.what()).find(expected)!=std::string::npos);
      }
      CHECK(rejected);
    };
    TinyVector<int,3> counts(8,8,8);
    TinyVector<double,3> k(0.);
    if(twisted) k={2*std::acos(-1.)*.125/3.1,2*std::acos(-1.)*.2/3.7,-2*std::acos(-1.)*.15/4.2};
    Vector<Value,OffloadPinnedAllocator<Value>> phases(729);
    Array<Real,2,OffloadPinnedAllocator<Real>> displacements(729,3);
    std::size_t index=0;
    for(int i=0;i<=8;++i)for(int j=0;j<=8;++j)for(int l=0;l<=8;++l,++index)
    {
      const std::array<int,3> n{((i%2)*2-1)*((i+1)/2),((j%2)*2-1)*((j+1)/2),((l%2)*2-1)*((l+1)/2)};
      double angle=0;
      for(int d=0;d<3;++d){displacements(index,d)=n[d]*lattice.R(d,d);angle+=k[d]*displacements(index,d);}
#ifdef QMC_COMPLEX
      phases[index]=std::polar(1.,angle);
#else
      phases[index]=1.; // Actual native real-builder convention; non-Gamma is rejected below.
#endif
    }
    if(interpolate) interpolated_basis->setPBCParams(counts,k,phases,displacements);
    else analytic_basis->setPBCParams(counts,k,phases,displacements);
#ifndef QMC_COMPLEX
    if(twisted)
    {
      CHECK_THROWS_WITH(obdm_source::deriveNativeNormalization(*raw,lattice),
        "1RDM source normalization: native real non-Gamma Gaussian Bloch phases are unsupported");
      check_numerical_guard("native real non-Gamma Gaussian Bloch phases are unsupported");
      continue;
    }
#endif
    auto measured=std::make_unique<LCAOrbitalSet>("periodic_measured",
      std::unique_ptr<LCAOrbitalSet::basis_type>(source.myBasisSet->makeClone()),2,false,false);
    (*measured->C)(0,0)=1.2; (*measured->C)(0,1)=-.4;
    (*measured->C)(1,0)=.3; (*measured->C)(1,1)=.7;
#ifdef QMC_COMPLEX
    (*measured->C)(0,0)+=Value(0.,.3); (*measured->C)(0,1)+=Value(0.,.7);
#endif
    const auto norms=obdm_source::deriveNativeNormalization(*measured,lattice);
    REQUIRE(norms.size()==2);
    {
      SPOSet::SPOMap spos; spos.emplace("raw",raw->makeClone());
      Libxml2Document estimator_xml;
      REQUIRE(estimator_xml.parseFromString("<estimator type='OneBodyDensityMatrices' name='valid'>"
        "<parameter name='basis'>raw</parameter></estimator>"));
      OneBodyDensityMatricesInput input(estimator_xml.getRoot());
      CHECK_NOTHROW(OneBodyDensityMatrices(std::move(input),lattice,electrons.getSpeciesSet(),spos,electrons,OHMMS::Controller.get()));
    }

    std::array<double,2> reference{},native{};
    // Independent reciprocal-space coefficients of normalized source s AOs.
    for(int gx=-8;gx<=8;++gx)for(int gy=-8;gy<=8;++gy)for(int gz=-8;gz<=8;++gz)
    {
      const std::array<int,3> g{gx,gy,gz}; double p2=0;
      for(int d=0;d<3;++d){const double p=2*std::acos(-1.)*g[d]/lattice.R(d,d)+k[d];p2+=p*p;}
      std::array<double,2> f;
      for(int a=0;a<2;++a)
      {
        const double alpha=a==0 ? .7 : .18;
        f[a]=std::pow(2*alpha/std::acos(-1.),.75)*std::pow(std::acos(-1.)/alpha,1.5)*std::exp(-p2/(4*alpha));
      }
      for (int o = 0; o < 2; ++o)
        reference[o] += std::norm(std::complex<double>((*measured->C)(o, 0)) * f[0] +
                                  std::complex<double>((*measured->C)(o, 1)) * f[1]) / lattice.Volume;
    }
    // A separate spatial check of the actual native finite-image evaluator.
    const int grid=std::getenv("QMC_ESTIMATOR_GAUSSIAN_GRID") ? std::stoi(std::getenv("QMC_ESTIMATOR_GAUSSIAN_GRID")) : 16;
    REQUIRE(grid>=4);
    REQUIRE(grid<=112);
    SPOSet::ValueVector values(2);
    for(int x=0;x<grid;++x)for(int y=0;y<grid;++y)for(int z=0;z<grid;++z)
    {
      electrons.R[0]={lattice.R(0,0)*(x+.37)/grid,lattice.R(1,1)*(y+.29)/grid,lattice.R(2,2)*(z+.43)/grid};
      electrons.update(); measured->evaluateValue(electrons,0,values);
      for(int o=0;o<2;++o)native[o]+=std::norm(values[o])*lattice.Volume/(grid*grid*grid);
    }
    const double tolerance=std::is_same_v<Real,float> ? 3e-5 : 3e-10;
    for(int o=0;o<2;++o)
    {
      CHECK(*norms[o].squared_norm==Approx(reference[o]).epsilon(tolerance));
      // The native radial builder uses a hard-coded 1001-point logarithmic
      // interpolant, ignoring the XML grid. Its source-approximation error is
      // distinct from the accuracy of the analytic source norm above.
      const double native_tolerance=interpolate ? 1e-4 : tolerance;
      CHECK(native[o]==Approx(reference[o]).epsilon(native_tolerance));
      std::cout << "GAUSSIAN_SOURCE_NORM_CHECK interpolate=" << interpolate << " twisted=" << twisted
                << " grid=" << grid << " orbital=" << o << " source=" << std::setprecision(17) << reference[o]
                << " native=" << native[o] << " relative_error=" << (native[o]/reference[o]-1) << std::endl;
      CHECK(norms[o].domain==orbital_provenance::NormDomain::simulation_cell);
    }
    electrons.R[0]={.81,.63,.44}; electrons.update(); measured->evaluateValue(electrons,0,values);
    const auto first=values;
    electrons.R[0][0]+=lattice.R(0,0); electrons.update(); measured->evaluateValue(electrons,0,values);
    const std::complex<double> boundary_phase=std::polar(1.,k[0]*lattice.R(0,0));
    for(int o=0;o<2;++o)
      CHECK(std::abs(std::complex<double>(values[o])-boundary_phase*std::complex<double>(first[o]))<tolerance);
    phases[1]*=-1;
    if(interpolate) interpolated_basis->setPBCParams(counts,k,phases,displacements);
    else analytic_basis->setPBCParams(counts,k,phases,displacements);
    CHECK_THROWS_WITH(obdm_source::deriveNativeNormalization(*raw,lattice),
      "1RDM source normalization: Gaussian image phases differ from positive Bloch convention");
    check_numerical_guard("Gaussian image phases differ from positive Bloch convention");
    phases[1]*=-1; displacements(1,0)+=.5;
    if(interpolate) interpolated_basis->setPBCParams(counts,k,phases,displacements);
    else analytic_basis->setPBCParams(counts,k,phases,displacements);
    CHECK_THROWS_WITH(obdm_source::deriveNativeNormalization(*raw,lattice),
      "1RDM source normalization: Gaussian image frame differs from simulation cell");
    check_numerical_guard("Gaussian image frame differs from simulation cell");
  }
}
}

namespace qmcplusplus
{
TEST_CASE("1RDM contracts and appends actual noncontiguous ragged sectors", "[estimators][obdm_kpoint]")
{
  const auto lattice = densityCell(2 * M_PI);
  SimulationCell cell(lattice);
  ParticleSet particles(cell);
  densityParticles(particles, {1}, {"u"});
  SPOSet::SPOMap spos;
  auto orbitals = std::make_unique<DensityAnalyticSPO>(
      lattice, "fourier", 5, 0, -1, DensityAnalyticSPO::Kind::fourier);
  auto info = *orbitals->getOrbitalProvenance();
  auto primitive = info.functions.front().normalization.cell;
  primitive[0] = M_PI;
#ifdef QMC_COMPLEX
  const std::vector<std::vector<int>> indices{{0, 2, 4}, {1, 3}};
#else
  const std::vector<std::vector<int>> indices{{0, 3, 4}, {1, 2}};
#endif
  for (int block = 0; block < 2; ++block)
    for (int index : indices[block])
    {
      info.functions[index].sector = {orbital_provenance::Position{{block * .5, 0, 0}}, primitive};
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
  const double tolerance = std::is_same_v<QMCTraits::RealType, float> ? 3e-6 : 2e-12;
  for (int association : {0, 1})
  {
    Libxml2Document dense_xml, block_xml;
    const std::string common = "<parameter name='basis'>fourier</parameter><parameter name='points'>8</parameter>";
    REQUIRE(dense_xml.parseFromString("<estimator type='OneBodyDensityMatrices' name='dense'>" +
                                      common + "</estimator>"));
    REQUIRE(block_xml.parseFromString("<estimator type='OneBodyDensityMatrices' name='ragged'>" +
        common + "<parameter name='kpoint_resolved'>yes</parameter></estimator>"));
    OneBodyDensityMatrices dense(OneBodyDensityMatricesInput(dense_xml.getRoot()), lattice,
                                  particles.getSpeciesSet(), spos, particles);
    OneBodyDensityMatrices blocked(OneBodyDensityMatricesInput(block_xml.getRoot()), lattice,
                                    particles.getSpeciesSet(), spos, particles);
    Access::association(dense, association);
    Access::association(blocked, association);
    REQUIRE(dense.get_data().size() == 25 * width);
    REQUIRE(blocked.get_data().size() == 13 * width);
    CHECK(Access::matrixAndSampleBytes(blocked) + 12 * sizeof(OneBodyDensityMatrices::FullPrecValue) ==
          Access::matrixAndSampleBytes(dense));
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
    hdf_archive file;
    const auto filename = "ragged_sectors_rank" + std::to_string(OHMMS::Controller->rank()) +
        "_association" + std::to_string(association) + ".h5";
    REQUIRE(file.create(filename));
    file.push("parent", true);
    blocked.registerOperatorEstimator(file);
    blocked.write(file);
    blocked.write(file);
    CHECK_FALSE(file.is_dataset("ragged/number_matrix/u/value"));
    Matrix<double> kpoints, kcell;
    REQUIRE(file.readEntry(kpoints, "ragged/number_matrix/u/kpoints"));
    REQUIRE(file.readEntry(kcell, "ragged/number_matrix/u/kpoint_cell"));
    REQUIRE(kpoints.rows() == 2);
    REQUIRE(kpoints.cols() == 3);
    CHECK(kpoints(0, 0) == 0);
    CHECK(kpoints(1, 0) == -.5);
    CHECK(kcell(0, 0) == Approx(M_PI));
    for (int block = 0; block < 2; ++block)
    {
      std::vector<int> recorded;
      REQUIRE(file.readEntry(recorded, "ragged/number_matrix/u/block_" +
                            std::to_string(block) + "/orbital_indices"));
      CHECK(recorded == indices[block]);
    }
    std::string manifest;
    REQUIRE(file.readEntry(manifest, "ragged/number_matrix/u/basis_manifest"));
    CHECK(manifest == "/parent/ragged/orbital_manifest/basis_0");
    std::string convention;
    file.read(convention, "ragged/matrix_convention");
    CHECK(convention == "direct");
    testing::checkCustomOutputAppend(blocked, file,
        {"ragged/number_matrix/u/block_0/value", "ragged/number_matrix/u/block_1/value"});
    CHECK(file.group_path_as_string() == "parent");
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
    auto orbitals = std::make_unique<DensityAnalyticSPO>(
        lattice, "fourier", 3, 0, -1, DensityAnalyticSPO::Kind::fourier);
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
        particles.getSpeciesSet(), spos, particles), UniformCommunicateError);
  }
}

TEST_CASE("1RDM rejects appending to earlier adjoint output before changing its metadata",
          "[estimators][obdm_analytic][obdm_kpoint]")
{
  const auto lattice = densityCell(2 * M_PI);
  SimulationCell cell(lattice);
  ParticleSet particles(cell);
  densityParticles(particles, {1}, {"u"});
  SPOSet::SPOMap spos;
  auto orbitals = std::make_unique<DensityAnalyticSPO>(lattice, "fourier", 3, 0, -1, DensityAnalyticSPO::Kind::fourier);
  auto info = *orbitals->getOrbitalProvenance();
  auto primitive = info.functions.front().normalization.cell;
  primitive[0] = M_PI;
  constexpr std::size_t width = IsComplex_t<QMCTraits::ValueType>::value ? 2 : 1;
  for (int b = 0; b < 3; ++b)
  {
    const int frequency = width == 2 ? b : (b + 1) / 2;
    info.functions[b].sector = {orbital_provenance::Position{{0.5 * (frequency % 2), 0, 0}}, primitive};
    info.functions[b].complex_valued = width == 2;
  }
  orbitals->setOrbitalProvenance(std::move(info));
  spos.emplace("fourier", std::move(orbitals));

  const std::string legacy = "adjoint: conj(phi(r_i))^T conj(Psi_i(x)/Psi) weight(x) phi(x)";
  const std::string filename = "rdm_previous_convention_rank" + std::to_string(OHMMS::Controller->rank()) + ".h5";
  for (bool split : {false, true})
    for (bool labelled : {false, true})
    {
      CAPTURE(split, labelled);
      Libxml2Document xml;
      REQUIRE(xml.parseFromString(std::string("<estimator type='OneBodyDensityMatrices' name='rdm'>"
            "<parameter name='basis'>fourier</parameter>") +
          (split ? "<parameter name='kpoint_resolved'>yes</parameter>" : "") + "</estimator>"));
      OneBodyDensityMatrices estimator(OneBodyDensityMatricesInput(xml.getRoot()), lattice, particles.getSpeciesSet(),
                                       spos, particles);
      hdf_archive file;
      REQUIRE(file.create(filename));
      file.push("parent", true);
      file.push("rdm", true);
      if (labelled)
        file.write(legacy, "matrix_convention");
      auto history_path = hdf_path("number_matrix") / "u";
      if (split)
        history_path /= "block_0";
      file.push(history_path, true);
      const std::size_t size = split ? (width == 2 ? 2 : 1) : 3;
      std::vector<double> previous_values(size * size * width);
      std::iota(previous_values.begin(), previous_values.end(), 1.0);
      if constexpr (width == 2)
        file.writeSlabReshaped(previous_values, std::array<std::size_t, 4>{1, size, size, 2}, "value");
      else
        file.writeSlabReshaped(previous_values, std::array<std::size_t, 3>{1, size, size}, "value");
      file.pop();
      file.pop();
      file.close();
      REQUIRE(file.open(filename));
      file.push("parent", false);
      CHECK_THROWS_WITH(estimator.registerOperatorEstimator(file),
                        Catch::Matchers::ContainsSubstring("cannot append direct 1RDM data"));
      CHECK(file.group_path_as_string() == "parent");
      CHECK(file.is_dataset("rdm/matrix_convention") == labelled);
      if (labelled)
      {
        std::string recorded;
        file.read(recorded, "rdm/matrix_convention");
        CHECK(recorded == legacy);
      }
      const auto history = testing::readAppendHistory(file, (hdf_path("rdm") / history_path / "value").string());
      CHECK(history.first.front() == 1);
      CHECK(history.second == previous_values);
    }
}
} // namespace qmcplusplus
