//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
// Copyright (c) 2026 QMCPACK developers.
//////////////////////////////////////////////////////////////////////////////////////
#ifndef QMCPLUSPLUS_ONE_BODY_DENSITY_MATRICES_TEST_H
#define QMCPLUSPLUS_ONE_BODY_DENSITY_MATRICES_TEST_H

#include <catch2/catch_test_macros.hpp>
#include "Utilities/for_testing/Catch2Approx.h"
#include "OneBodyDensityMatrices.h"
#include "Particle/ParticleSet.h"
#include "Particle/DistanceTable.h"
#include <tuple>

namespace qmcplusplus::testing
{
class OneBodyDensityMatricesAnalyticAccess
{
public:
  static auto proposal(OneBodyDensityMatrices& estimator,
                       ParticleSet& particles,
                       const OneBodyDensityMatrices::Position& r,
                       double spin = 0)
  {
    double q, spin_drift;
    OneBodyDensityMatrices::Position drift;
    estimator.proposal(r, spin, q, drift, spin_drift, particles, true);
    return std::make_tuple(q, drift, spin_drift);
  }
  static void warmup(OneBodyDensityMatrices& estimator, ParticleSet& particles, RandomBase<double>& rng)
  {
    estimator.warmupSampling(particles, rng);
  }
  static auto norms(const OneBodyDensityMatrices& estimator, size_t basis = 0) { return estimator.bases_[basis].norms; }
  static size_t basisCount(const OneBodyDensityMatrices& estimator) { return estimator.bases_.size(); }
  static const auto& positions(const OneBodyDensityMatrices& estimator) { return estimator.rsamples_; }
  static const auto& weights(const OneBodyDensityMatrices& estimator) { return estimator.samples_weights_; }
  static void sample(OneBodyDensityMatrices& estimator, ParticleSet& particles, RandomBase<double>& rng)
  {
    estimator.generateSamples(estimator.metric_, particles, rng);
  }
  static auto proposalNorms(const OneBodyDensityMatrices& estimator, size_t basis = 0)
  {
    return estimator.bases_[basis].proposal_norms;
  }
  static auto moves(const OneBodyDensityMatrices& estimator) { return estimator.nmoves_; }
  static auto accepted(const OneBodyDensityMatrices& estimator) { return estimator.naccepted_; }
  static auto chainDensity(const OneBodyDensityMatrices& estimator) { return estimator.rhocur_; }
  static const ParticleSet* reference(const OneBodyDensityMatrices& estimator)
  {
    return estimator.proposal_context_.get();
  }
  static void tile(OneBodyDensityMatrices& estimator, size_t length)
  {
    estimator.tile_ = std::min(length, estimator.samples_);
    estimator.allocate();
  }
  static void forceAssociation(OneBodyDensityMatrices& estimator, bool basis_first)
  {
    estimator.basis_first_.resize(estimator.species_sizes_.size());
    for (size_t s = 0; s < estimator.species_sizes_.size(); ++s)
      estimator.basis_first_[s] = basis_first && estimator.species_sizes_[s] > 0;
    tile(estimator, estimator.tile_);
  }
  static const auto& associations(const OneBodyDensityMatrices& estimator) { return estimator.basis_first_; }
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
      const double z        = (1.16 + 0.8 * std::cos(2 * spin)) / 1.16;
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

/** Analytic SPO definitions with independently known norms and integrals.
 * The explicit group check catches accidental evaluation through electron zero.
 */
class DensityAnalyticSPO : public SPOSet
{
public:
  enum class Kind
  {
    fourier,
    constant,
    polynomial,
    spinor,
    compact,
    environment,
    gaussian,
    gaussian_spinor
  };
  DensityAnalyticSPO(const Lattice& lattice, std::string name, int size, int axis, int group, Kind kind)
      : SPOSet(name, size), axis_(axis), group_(group), kind_(kind)
  {
    OrbitalProvenance info;
    orbital_provenance::Cell frame;
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j)
        frame[3 * i + j] = lattice.R(i, j);
    const double length = lattice.R(axis, axis);
    if (kind == Kind::polynomial || kind == Kind::compact || kind == Kind::environment)
      REQUIRE(lattice.Volume == Approx(1.));
    for (int b = 0; b < size; ++b)
    {
      double norm          = lattice.Volume;
      const bool all_space = kind == Kind::gaussian || kind == Kind::gaussian_spinor;
      if (all_space)
        norm = std::pow(M_PI / 1.4, 1.5);
      if (kind == Kind::spinor || kind == Kind::gaussian_spinor)
        norm *= 1.16;
#ifndef QMC_COMPLEX
      if (kind == Kind::fourier && b > 0)
      {
        const int frequency = (b + 1) / 2;
        norm *= 1 + (b % 2 ? 1. : -1.) * std::sin(2 * frequency * length) / (2 * frequency * length);
      }
#endif
      orbital_provenance::Function f;
      f.sposet        = name;
      f.local_index   = b;
      f.spinor        = kind == Kind::spinor || kind == Kind::gaussian_spinor;
      f.normalization = {norm,
                         all_space ? orbital_provenance::NormDomain::all_space
                                   : orbital_provenance::NormDomain::simulation_cell,
                         frame, "closed-form synthetic orbital integral over the fixture cell"};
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
  void evaluateVGL(const ParticleSet& p,
                   int iat,
                   ValueVector& values,
                   GradVector& gradients,
                   ValueVector& laplacians) override
  {
    ValueVector spin(OrbitalSetSize);
    evaluate(p, iat, values, gradients, laplacians, spin);
  }
  void evaluateVGL_spin(const ParticleSet& p,
                        int iat,
                        ValueVector& values,
                        GradVector& gradients,
                        ValueVector& laplacians,
                        ValueVector& spin) override
  {
    evaluate(p, iat, values, gradients, laplacians, spin);
  }

private:
  void evaluate(const ParticleSet& p,
                int iat,
                ValueVector& values,
                GradVector& gradients,
                ValueVector& laplacians,
                ValueVector& spin) const
  {
    if (group_ >= 0)
      REQUIRE(p.GroupID[iat] == group_);
    const double x          = p.activeR(iat)[axis_];
    const int context_group = group_ == -2 ? p.GroupID[iat] : group_;
    for (int b = 0; b < OrbitalSetSize; ++b)
    {
      gradients[b]  = 0;
      laplacians[b] = 0;
      spin[b]       = 0;
      if (kind_ == Kind::gaussian || kind_ == Kind::gaussian_spinor)
      {
        const auto r    = p.activeR(iat);
        const double r2 = dot(r, r), spatial = std::exp(-.7 * r2);
        values[b] = spatial;
#ifdef QMC_COMPLEX
        if (kind_ == Kind::gaussian_spinor)
        {
          const auto up   = std::polar(1., double(p.activeSpin(iat)));
          const auto down = .4 * std::polar(1., -double(p.activeSpin(iat)));
          values[b] *= up + down;
          spin[b] = std::complex<double>(0, 1) * (up - down) * spatial;
        }
#endif
        for (int d = 0; d < 3; ++d)
          gradients[b][d] = SPOSet::RealType(-1.4 * r[d]) * values[b];
        laplacians[b] = SPOSet::RealType(1.96 * r2 - 4.2) * values[b];
      }
      else if (kind_ == Kind::constant)
        values[b] = 1;
      else if (kind_ == Kind::environment)
      {
        const double theta  = 2 * p.R[p.getTotalNum() - 1][1] + 0.1 * p.getDistTableAB(0).get_origin().R[0][0];
        const double norm   = std::sqrt(1 + theta + theta * theta / 3);
        values[b]           = (1 + theta * x) / norm;
        gradients[b][axis_] = theta / norm;
      }
      else if (kind_ == Kind::compact)
      {
        const double local  = x - (context_group == 0 ? 0 : 0.6);
        const bool inside   = local > 0 && local < 0.4;
        values[b]           = inside ? std::sqrt(5.0) * std::sin(M_PI * local / 0.4) : 0;
        gradients[b][axis_] = inside ? std::sqrt(5.0) * (M_PI / 0.4) * std::cos(M_PI * local / 0.4) : 0;
        laplacians[b]       = inside ? ValueType(-std::pow(M_PI / 0.4, 2)) * values[b] : ValueType(0);
      }
      else if (kind_ == Kind::polynomial)
      {
        if (context_group == 0)
        {
          values[b]           = b == 0 ? 1 : std::sqrt(3.0) * x;
          gradients[b][axis_] = b == 0 ? 0 : std::sqrt(3.0);
        }
        else
        {
          values[b]           = std::sqrt(3.0) * (1 - x);
          gradients[b][axis_] = -std::sqrt(3.0);
        }
      }
#ifdef QMC_COMPLEX
      else if (kind_ == Kind::spinor)
      {
        const double s = p.activeSpin(iat);
        const auto up = std::polar(1.0, s), down = 0.4 * std::polar(1.0, -s);
        values[b] = up + down;
        spin[b]   = std::complex<double>(0, 1) * (up - down);
      }
      else
      {
        values[b]           = std::polar(1.0, b * x);
        gradients[b][axis_] = std::complex<double>(0, b) * std::complex<double>(values[b]);
        laplacians[b]       = -double(b * b) * std::complex<double>(values[b]);
      }
#else
      else
      {
        const int frequency = (b + 1) / 2;
        const double phase  = frequency * x;
        values[b]           = b == 0 ? 1 : std::sqrt(2.0) * (b % 2 ? std::cos(phase) : std::sin(phase));
        gradients[b][axis_] = b == 0 ? 0 : std::sqrt(2.0) * frequency * (b % 2 ? -std::sin(phase) : std::cos(phase));
        laplacians[b]       = -frequency * frequency * values[b];
      }
#endif
    }
  }
  int axis_, group_;
  Kind kind_;
};

inline Lattice densityCell(double length)
{
  Lattice lattice;
  lattice.BoxBConds = true;
  lattice.R.diagonal(length);
  lattice.explicitly_defined = true;
  lattice.reset();
  return lattice;
}

inline void densityParticles(ParticleSet& particles, const std::vector<int>& counts, const std::vector<std::string>& names)
{
  particles.create(counts);
  auto& species  = particles.getSpeciesSet();
  const int mass = species.addAttribute("mass");
  for (size_t s = 0; s < names.size(); ++s)
  {
    species.addSpecies(names[s]);
    species(mass, s) = 1;
  }
  particles.resetGroups();
  for (int p = 0; p < particles.getTotalNum(); ++p)
    particles.R[p] = {QMCTraits::RealType(0.25 + p * 0.1), QMCTraits::RealType(0.4 + p * 0.1),
                      QMCTraits::RealType(0.5)};
  particles.update();
}
} // namespace qmcplusplus::testing
#endif
