//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
// Copyright (c) 2026 QMCPACK developers.
//////////////////////////////////////////////////////////////////////////////////////
#include <catch2/catch_template_test_macros.hpp>
#include "OneBodyDensityMatrixContraction.h"
#include <complex>
#include <limits>
#include <type_traits>

namespace qmcplusplus
{
namespace
{
template<class T> T measurementValue(double real, double imaginary)
{
  if constexpr (std::is_arithmetic_v<T>)
    return T(real);
  else
    return T(real, imaginary);
}
template<class T> T measurementConjugate(T value)
{
  if constexpr (std::is_arithmetic_v<T>)
    return value;
  else
    return std::conj(value);
}
template<class T> std::complex<long double> referenceValue(T value)
{
  return {std::real(value), std::imag(value)};
}
}

TEMPLATE_TEST_CASE("1RDM measurement contractions preserve complex bra ket and ratio conventions",
                   "[estimators][obdm_contraction]", float, double, (std::complex<float>), (std::complex<double>))
{
  using T = TestType;
  using Real = decltype(std::real(T{}));
  for (int particles : {0,1,3,8})
    for (int orbitals : {1,2,5})
      for (int samples : {1,7,13})
        for (int tile : {1,4,16})
          for (bool basis_first : {false,true})
            for (bool complex_trial : {false,true})
            {
              if constexpr (std::is_arithmetic_v<T>)
                if (complex_trial) continue;
              CAPTURE(particles,orbitals,samples,tile,basis_first,complex_trial);
              Matrix<T> raw_particles(particles,orbitals), raw_samples(samples,orbitals), raw_ratios(particles,samples);
              Matrix<T> particle_basis(particles,orbitals), weighted_ratios(particles,tile), sampled_basis(tile,orbitals);
              Matrix<T> integrated, projected, number(orbitals,orbitals);
              if (basis_first) projected.resize(orbitals,tile);
              else integrated.resize(particles,orbitals);
              for (int walker=0;walker<2;++walker)
              {
                // Reuse every buffer across independent walkers. First-tile reset,
                // padded stride and incomplete final tiles must all be correct.
                number = measurementValue<T>(71,23);
                integrated = measurementValue<T>(31,-17);
                for (int n=0;n<particles;++n)
                  for (int a=0;a<orbitals;++a)
                  {
                    raw_particles(n,a)=measurementValue<T>(.2+.1*n+.03*a+.07*walker,std::sin(.17*(n+1)*(a+1)));
                    particle_basis(n,a)=measurementConjugate(raw_particles(n,a));
                  }
                for (int m=0;m<samples;++m)
                {
                  for (int b=0;b<orbitals;++b)
                    raw_samples(m,b)=measurementValue<T>(std::cos(.13*(m+1)*(b+1)),.2*std::sin(.11*(m+2)*(b+1+walker)));
                  for (int n=0;n<particles;++n)
                    raw_ratios(n,m)=measurementValue<T>((n%2 ? -1 : 1)*(.2+.03*(n+1)*(m+2))+.1*walker,
                        complex_trial ? .11*std::sin((n+1)*(m+1)) : 0.);
                }
                std::vector<std::complex<long double>> expected(orbitals*orbitals);
                for (int a=0;a<orbitals;++a)
                  for (int b=0;b<orbitals;++b)
                    for (int n=0;n<particles;++n)
                      for (int m=0;m<samples;++m)
                        expected[a*orbitals+b]+=std::conj(referenceValue(raw_particles(n,a)))*
                            std::conj(referenceValue(raw_ratios(n,m)))*referenceValue(raw_samples(m,b))/
                            static_cast<long double>(m+1);
                for (int begin=0;begin<samples;begin+=tile)
                {
                  const int count=std::min(tile,samples-begin);
                  const double nan=std::numeric_limits<double>::quiet_NaN();
                  weighted_ratios=measurementValue<T>(nan,nan);
                  sampled_basis=measurementValue<T>(nan,nan);
                  for (int m=0;m<count;++m)
                  {
                    for (int b=0;b<orbitals;++b) sampled_basis(m,b)=raw_samples(begin+m,b);
                    for (int n=0;n<particles;++n)
                      weighted_ratios(n,m)=measurementConjugate(raw_ratios(n,begin+m))/Real(begin+m+1);
                  }
                  obdm::accumulateTile(basis_first,begin==0,count,particle_basis,weighted_ratios,sampled_basis,
                                       integrated,projected,number);
                }
                obdm::finishMatrix(basis_first,particle_basis,integrated,number);
                long double scale=1;
                for (const auto& value:expected) scale=std::max(scale,std::abs(value));
                for (int a=0;a<orbitals;++a)
                  for (int b=0;b<orbitals;++b)
                    CHECK(std::abs(referenceValue(number(a,b))-expected[a*orbitals+b])<
                          100*std::numeric_limits<Real>::epsilon()*scale);
                if constexpr (!std::is_arithmetic_v<T>)
                  if (particles>0 && orbitals>1)
                    CHECK(std::abs(number(0,1).imag())>1e-5);
              }
            }
}
} // namespace qmcplusplus
