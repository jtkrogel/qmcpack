#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>
#include "QMCWaveFunctions/BsplineFactory/einspline_helper.hpp"
#include "QMCWaveFunctions/OrbitalProvenance.h"

namespace qmcplusplus
{
TEST_CASE("Balanced orthogonal spline components retain a finite unit construction phase", "[wavefunction][spline_phase_normalization]")
{
  using Complex = std::complex<double>;
  Array<Complex,3> values(4,1,1);
  const Complex source[]{Complex(1,0),Complex(0,1),Complex(-1,0),Complex(0,-1)};
  for (int i=0; i<4; ++i) values(i,0,0)=source[i];
  Array<double,3> real(4,1,1),imag(4,1,1);
  double pr=0,pi=0;
  fix_phase_rotate_c2c(values,real,imag,TinyVector<double,3>{0,0,0},pr,pi);
  REQUIRE(orbital_provenance::finite(pr));
  REQUIRE(orbital_provenance::finite(pi));
  CHECK(pr*pr+pi*pi==Catch::Approx(1));
  for (int i=0;i<4;++i)
    CHECK(std::abs(Complex(real(i,0,0),imag(i,0,0))-Complex(pr,pi)*source[i])<1e-14);
  fix_phase_rotate_c2r(values,real,TinyVector<double,3>{0,0,0},pr,pi);
  REQUIRE(orbital_provenance::finite(pr));
  REQUIRE(orbital_provenance::finite(pi));
  double norm=0;
  for (int i=0;i<4;++i) norm+=real(i,0,0)*real(i,0,0)/4;
  CHECK(norm==Catch::Approx(.5));
}
TEST_CASE("Real spline source retains the existing balanced construction factor", "[wavefunction][spline_phase_normalization]")
{
  Array<std::complex<double>,3> values(4,1,1);
  values=std::complex<double>(1,0);
  Array<double,3> real(4,1,1);
  double pr=0,pi=0;
  fix_phase_rotate_c2r(values,real,TinyVector<double,3>{0,0,0},pr,pi);
  CHECK(pr==Catch::Approx(std::sqrt(.5)));
  CHECK(pi==Catch::Approx(-std::sqrt(.5)));
  for(int i=0;i<4;++i) CHECK(real(i,0,0)==Catch::Approx(std::sqrt(.5)));
}
}
