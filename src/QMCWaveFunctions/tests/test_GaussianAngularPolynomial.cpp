//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
// Copyright (c) 2026 QMCPACK developers.
//////////////////////////////////////////////////////////////////////////////////////
#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>
#include "Configuration.h"
#include "QMCWaveFunctions/LCAO/GaussianAngularPolynomial.h"
#include "Numerics/GaussianBasisSet.h"

namespace qmcplusplus
{
using namespace gaussian_metric;
TEST_CASE("Native spherical Gaussian polynomials have the source overlap metric", "[wavefunction][gaussian_metric]")
{
  for (bool sign : {false,true})
  {
    SoaSphericalTensor<double> angular(6,sign);
    std::vector<AtomicFunction> functions;
    std::vector<double> native(angular.size());
    angular.evaluateV(.83,-.42,.26,native.data());
    for (int index=0; index<angular.size(); ++index)
    {
      const int l=static_cast<int>(std::sqrt(index));
      GaussianCombo<double> radial(l,false);radial.addGaussian(1,.7);
      auto polynomial=angularPolynomial(angular,index);
      CHECK(angular_detail::evaluate(polynomial,{.83,-.42,.26})==Catch::Approx(native[index]).margin(2e-13));
      const auto& p=radial.gset[0];
      functions.push_back({{0,0,0},{{p.Sigma,p.Coeff}},polynomial});
    }
    const MolecularMetric metric(functions);
    for (int i=0; i<metric.size(); ++i)
      for(int j=0; j<=i; ++j)
        CHECK(metric(i,j)==Catch::Approx(i==j ? 1. : 0.).margin(2e-12));
  }
}
TEST_CASE("Native cartesian Gaussian angular normalization is retained through degree six", "[wavefunction][gaussian_metric]")
{
  SoaCartesianTensor<double> angular(6);
  std::vector<AtomicFunction> functions;
  std::vector<double> native(angular.size());angular.evaluateV(.83,-.42,.26,native.data());
  for(int index=0; index<angular.size(); ++index)
  {
    int x,y,z;angular.getABC(index,x,y,z);
    GaussianCombo<double> radial(x+y+z,false);radial.addGaussian(1,.7);
    const auto& p=radial.gset[0];
    const auto polynomial=angularPolynomial(angular,index);
    CHECK(angular_detail::evaluate(polynomial,{.83,-.42,.26})==Catch::Approx(native[index]).margin(2e-13));
    functions.push_back({{0,0,0},{{p.Sigma,p.Coeff}},polynomial});
    CHECK(allSpaceOverlap(functions.back(),functions.back())==Catch::Approx(1).epsilon(2e-13));
  }
  // Cartesian xx/yy are normalized but not orthogonal. Do not repair their Gram matrix.
  CHECK(allSpaceOverlap(functions[4],functions[5])==Catch::Approx(1./3).epsilon(2e-13));
}
}
