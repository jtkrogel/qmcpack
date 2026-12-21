//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
// Copyright (c) 2026 QMCPACK developers.
//////////////////////////////////////////////////////////////////////////////////////
#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>
#include "QMCWaveFunctions/LCAO/GaussianOrbitalMetric.h"

namespace qmcplusplus
{
using namespace gaussian_metric;
namespace
{
AtomicFunction normalizedCartesian(double exponent, std::array<int,3> powers, Position center={0,0,0})
{
  double norm=std::pow(2*exponent/std::acos(-1.),.75);
  for(int power:powers)
  {
    double odd_factorial=1;
    for(int n=1;n<=power;++n)odd_factorial*=2*n-1;
    norm*=std::pow(4*exponent,.5*power)/std::sqrt(odd_factorial);
  }
  return {center,{{exponent,norm}},{{powers,1}}};
}
}
TEST_CASE("Molecular Gaussian metric matches fresh PySCF source orbitals", "[wavefunction][gaussian_metric]")
{
  // Fresh PySCF 2.10.0 RHF/converter fixture, He with 1s(.7), 2s(.18), 2p(.4).
  // The two s AOs are not orthogonal. Rows below are the exported MO coefficients.
  const MolecularMetric metric({normalizedCartesian(.7,{0,0,0}),normalizedCartesian(.18,{0,0,0}),
      normalizedCartesian(.4,{1,0,0}),normalizedCartesian(.4,{0,1,0}),normalizedCartesian(.4,{0,0,1})});
  CHECK(metric(0,1)==Catch::Approx(.7246009416928816).epsilon(2e-14));
  const std::array<std::array<double,5>,5> rows{{
      {.7823743599812404,.2752762920327027,0,0,0},
      {-1.2220309908525007,1.4246727149786809,0,0,0},
      {0,0,1,0,0},{0,0,0,1,0},{0,0,0,0,1}}};
  for(const auto& row:rows)CHECK(metric.squaredNorm(row)==Catch::Approx(1).epsilon(2e-14));
  CHECK(std::abs(rows[1][0]*rows[1][0]+rows[1][1]*rows[1][1]-1)>.1);
  std::vector<std::complex<double>> mixed(5);
  for(int i=0;i<5;++i)mixed[i]=(rows[0][i]+std::complex<double>(0,1)*rows[1][i])/std::sqrt(2.);
  CHECK(metric.squaredNorm(mixed)==Catch::Approx(1).epsilon(2e-14));
  for(auto& c:mixed)c*=std::complex<double>(0,3);
  CHECK(metric.squaredNorm(mixed)==Catch::Approx(9).epsilon(2e-14));
}
TEST_CASE("Gaussian overlap retains displaced-center signs and polynomial powers", "[wavefunction][gaussian_metric]")
{
  constexpr double a=.7, distance=.83;
  const auto s=normalizedCartesian(a,{0,0,0});
  const auto s_displaced=normalizedCartesian(a,{0,0,0},{distance,0,0});
  const auto p=normalizedCartesian(a,{1,0,0});
  const auto p_displaced=normalizedCartesian(a,{1,0,0},{distance,0,0});
  const double overlap=std::exp(-a*distance*distance/2);
  CHECK(allSpaceOverlap(s,s_displaced)==Catch::Approx(overlap).epsilon(2e-14));
  CHECK(allSpaceOverlap(s,p_displaced)==Catch::Approx(-std::sqrt(a)*distance*overlap).epsilon(2e-14));
  CHECK(allSpaceOverlap(p,s_displaced)==Catch::Approx(std::sqrt(a)*distance*overlap).epsilon(2e-14));
  CHECK(allSpaceOverlap(p,p_displaced)==Catch::Approx((1-a*distance*distance)*overlap).epsilon(2e-14));
  for(int l=0;l<=6;++l)
    for(int x=0;x<=l;++x)for(int y=0;y<=l-x;++y)
    {
      auto function=normalizedCartesian(a,{x,y,l-x-y});
      CHECK(allSpaceOverlap(function,function)==Catch::Approx(1).epsilon(2e-14));
    }
}
TEST_CASE("Gaussian metric rejects incomplete or invalid construction", "[wavefunction][gaussian_metric]")
{
  const auto s=normalizedCartesian(.7,{0,0,0});
  const MolecularMetric metric({s});
  CHECK_THROWS_AS(metric(0,1),std::out_of_range);
  CHECK_THROWS_AS(metric(1,0),std::out_of_range);
  CHECK_THROWS_AS(metric.squaredNorm(std::vector<double>{}),std::invalid_argument);
  CHECK_THROWS_AS(metric.squaredNorm(std::vector<double>{std::numeric_limits<double>::quiet_NaN()}),std::invalid_argument);
  auto bad=s;bad.radial[0].exponent=0;
  CHECK_THROWS_AS(allSpaceOverlap(s,bad),std::invalid_argument);
  bad=s;bad.angular[0].powers[0]=-1;
  CHECK_THROWS_AS(allSpaceOverlap(s,bad),std::invalid_argument);
  CHECK_THROWS_AS(MolecularMetric(std::vector<AtomicFunction>{}),std::invalid_argument);
}
} // namespace qmcplusplus
