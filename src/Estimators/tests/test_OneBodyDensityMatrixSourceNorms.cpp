//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
// Copyright (c) 2026 QMCPACK developers.
//////////////////////////////////////////////////////////////////////////////////////
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_approx.hpp>
#include "Configuration.h"
#include "OneBodyDensityMatrixSourceNorms.h"
#include "einspline/bspline_create.h"
#include "spline2/MultiBspline.hpp"
#include "spline2/MultiBsplineSetter.hpp"

namespace qmcplusplus
{
TEMPLATE_TEST_CASE("1RDM coefficient norms match independently evaluated cubic splines", "[estimators][obdm_source_norm]",float,double)
{
  for(const std::array<int,3> mesh: {std::array<int,3>{3,4,5},std::array<int,3>{4,3,2}})
    for(const std::array<bool,3> anti: {std::array<bool,3>{false,false,false},std::array<bool,3>{true,false,true}})
    {
      Ugrid grids[3]{}; BCtype_d boundary[3]{};
      for(int d=0;d<3;++d)
      {
        grids[d].start=0;grids[d].end=1;grids[d].num=mesh[d];
        boundary[d].lCode=boundary[d].rCode=anti[d] ? ANTIPERIODIC : PERIODIC;
      }
      MultiBspline<TestType> native(grids, boundary, 4);
      const auto* table = native.getSplinePtr();
      REQUIRE(table);
      const int points=mesh[0]*mesh[1]*mesh[2];
      std::vector<double> data(points);
      for(int slot=0;slot<4;++slot)
      {
        for(int point=0;point<points;++point)
          data[point]=.3*(slot+1)+std::sin((.17+.03*slot)*(point+1));
        auto* single = create_UBspline_3d_d(grids[0], grids[1], grids[2], boundary[0], boundary[1], boundary[2], data.data());
        REQUIRE(single);
        {
          MultiBsplineSetter<TestType> setter(native, 4);
          setter.setOneSpline(*single, slot);
        }
        destroy_Bspline(single);
      }
      const std::array<std::size_t,3> strides{std::size_t(table->x_stride),std::size_t(table->y_stride),std::size_t(table->z_stride)};
      constexpr double volume=33.7;
      const auto real=obdm_source::cubicSplineSquaredNorms(table->coefs,mesh,strides,4,1,anti,volume);
      const auto complex=obdm_source::cubicSplineSquaredNorms(table->coefs,mesh,strides,2,2,anti,volume);
      constexpr double nodes[]{-.9602898564975363,-.7966664774136267,-.5255324099163290,-.1834346424956498,
                              .1834346424956498,.5255324099163290,.7966664774136267,.9602898564975363};
      constexpr double weights[]{.1012285362903763,.2223810344533745,.3137066458778873,.3626837833783620,
                                .3626837833783620,.3137066458778873,.2223810344533745,.1012285362903763};
      std::array<long double,4> reference{};
      Vector<double, aligned_allocator<double>> values(getAlignedSize<double>(4));
      for(int x=0;x<mesh[0];++x)for(int y=0;y<mesh[1];++y)for(int z=0;z<mesh[2];++z)
        for(int a=0;a<8;++a)for(int b=0;b<8;++b)for(int c=0;c<8;++c)
        {
          native.evaluate_v(TinyVector<double, 3>{(x+.5*(1+nodes[a]))/mesh[0],
                                                (y+.5*(1+nodes[b]))/mesh[1],
                                                (z+.5*(1+nodes[c]))/mesh[2]}, values);
          const double weight=volume*weights[a]*weights[b]*weights[c]/(8*points);
          for(int slot=0;slot<4;++slot)reference[slot]+=double(values[slot])*values[slot]*weight;
        }
      const double tolerance=std::is_same_v<TestType,float> ? 2e-6 : 3e-12;
      for(int slot=0;slot<4;++slot)CHECK(real[slot]==Catch::Approx(double(reference[slot])).epsilon(tolerance));
      CHECK(complex[0]==Catch::Approx(double(reference[0]+reference[1])).epsilon(tolerance));
      CHECK(complex[1]==Catch::Approx(double(reference[2]+reference[3])).epsilon(tolerance));
    }
}
TEST_CASE("1RDM coefficient mass weights preserve a constant and reject invalid views", "[estimators][obdm_source_norm]")
{
  constexpr auto weights=obdm_source::detail::cubicMassWeights();
  CHECK(weights[0]+2*(weights[1]+weights[2]+weights[3])==Catch::Approx(1));
  std::vector<double> coefficients(4*4*4,2.5);
  const std::array<int,3> mesh{1,1,1};const std::array<std::size_t,3> strides{16,4,1};
  auto norms=obdm_source::cubicSplineSquaredNorms(coefficients.data(),mesh,strides,1,1,{false,false,false},8);
  CHECK(norms[0]==Catch::Approx(50));
  CHECK_THROWS_AS(obdm_source::cubicSplineSquaredNorms(coefficients.data(),mesh,strides,2,1,{false,false,false},8),std::invalid_argument);
  coefficients[0]=std::numeric_limits<double>::quiet_NaN();
  CHECK_THROWS_AS(obdm_source::cubicSplineSquaredNorms(coefficients.data(),mesh,strides,1,1,{false,false,false},8),std::invalid_argument);
}
}
