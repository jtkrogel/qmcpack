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
#include <catch2/catch_test_macros.hpp>
#include "OneBodyDensityMatrixBlocks.h"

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
              if (basis_first) projected.resize(tile,orbitals);
              else integrated.resize(orbitals,particles);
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
                    particle_basis(n,a)=raw_particles(n,a);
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
                        expected[a*orbitals+b]+=std::conj(referenceValue(raw_samples(m,a)))*
                            referenceValue(raw_ratios(n,m))*referenceValue(raw_particles(n,b))/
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
                      weighted_ratios(n,m)=raw_ratios(n,begin+m)/Real(begin+m+1);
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

namespace
{
using Position = orbital_provenance::Position;
const orbital_provenance::Cell block_cell{2,0,0,.3,3,0,.1,-.2,4};
std::vector<orbital_provenance::Function> blockFunctions(const std::vector<Position>& sectors)
{
  std::vector<orbital_provenance::Function> functions;
  for (const auto& sector:sectors)
  {
    orbital_provenance::Function function;
    function.sposet="explicit_basis";
    function.local_index=functions.size();
    function.sector={sector,block_cell};
    functions.push_back(function);
  }
  return functions;
}
}

TEST_CASE("1RDM k block indices preserve ragged source order and reciprocal equivalence", "[estimators][obdm_k_blocks]")
{
  const auto functions=blockFunctions({{0,0,0},{.25,.1,0},{1,-2,3},{.5,0,0},{1.25,-.9,0},{0,0,0}});
  obdm::KpointBlockLayout layout(functions);
  REQUIRE(layout.blocks().size()==3);
  CHECK(layout.hasDistinctSectors());
  CHECK(layout.blocks()[0].orbital_indices==std::vector<int>{0,2,5});
  CHECK(layout.blocks()[1].orbital_indices==std::vector<int>{1,4});
  CHECK(layout.blocks()[2].orbital_indices==std::vector<int>{3});
  CHECK(layout.blocks()[0].matrix_offset==0);
  CHECK(layout.blocks()[1].matrix_offset==9);
  CHECK(layout.blocks()[2].matrix_offset==13);
  CHECK(layout.matrixElements()==14);
  CHECK(layout.definingCell()==block_cell);
  CHECK(layout.blocks()[0].kpoint==Position{0,0,0});
  CHECK(layout.blocks()[1].kpoint==Position{.25,.1,0});
  CHECK(layout.blocks()[2].kpoint==Position{-.5,0,0});
  // Independent translation characters, rather than matching rounded labels.
  for (const auto& block:layout.blocks())
    for (int orbital:block.orbital_indices)
      for (const Position translation: {Position{1,2,-3},Position{-4,1,2},Position{3,-2,1}})
      {
        double selected_phase=0,block_phase=0;
        for (int d=0;d<3;++d)
        {
          selected_phase+=(*functions[orbital].sector.reduced_k)[d]*translation[d];
          block_phase+=block.kpoint[d]*translation[d];
        }
        CHECK(std::abs(std::polar(1.,2*std::acos(-1.)*selected_phase)-std::polar(1.,2*std::acos(-1.)*block_phase))<2e-14);
      }
  const obdm::KpointBlockLayout first(blockFunctions({{0,0,0}}));
  const obdm::KpointBlockLayout second(blockFunctions({{.25,0,0}}));
  CHECK_FALSE(first.hasDistinctSectors());
  CHECK_FALSE(second.hasDistinctSectors()); // Differences between channels alone do not qualify.
  CHECK_THROWS_AS(obdm::KpointBlockLayout(functions,13),std::overflow_error);
  CHECK_NOTHROW(obdm::KpointBlockLayout(functions,14));
  CHECK_THROWS_AS(obdm::KpointBlockLayout(blockFunctions({{0,0,0}}),0),std::overflow_error);
  CHECK_THROWS_AS(obdm::KpointBlockLayout(std::vector<orbital_provenance::Function>{}),std::invalid_argument);
  auto unknown=functions; unknown[1].sector.reduced_k.reset();
  CHECK_THROWS_AS(obdm::KpointBlockLayout(unknown),std::runtime_error);
  auto other_frame=functions; other_frame[1].sector.cell[0]=4;
  CHECK_THROWS_AS(obdm::KpointBlockLayout(other_frame),std::runtime_error);
  auto invalid=functions; invalid[0].sector.reduced_k->at(1)=std::numeric_limits<double>::quiet_NaN();
  CHECK_THROWS_AS(obdm::KpointBlockLayout(invalid),std::invalid_argument);
  auto singular=functions; singular[0].sector.cell={};
  CHECK_THROWS_AS(obdm::KpointBlockLayout(singular),std::invalid_argument);
}

TEST_CASE("1RDM ragged contractions compute only the specified matrix blocks", "[estimators][obdm_k_blocks]")
{
  using T=std::complex<double>;
  const obdm::KpointBlockLayout layout(blockFunctions({{0,0,0},{.25,0,0},{0,0,0},{.5,0,0},{.25,0,0},{0,0,0}}));
  constexpr int particles=3,samples=7,tile=4;
  auto phi_particle=[](int n,int a){return T(.3+.07*n+.03*a,std::sin(.2*(n+1)*(a+1)));};
  auto phi_sample=[](int m,int b){return T(std::cos(.17*(m+1)*(b+1)),.1+.04*m-.03*b);};
  auto ratio=[](int n,int m){return .2+.03*(n+1)*(m+1);}; // Real trial wavefunction.
  for (bool basis_first:{false,true})
  {
    std::size_t allocated_matrix_elements=0;
    for (const auto& block:layout.blocks())
    {
      const int size=block.orbital_indices.size();
      Matrix<T> f(particles,size),r(particles,tile),b(tile,size),number(size,size),integrated,projected;
      allocated_matrix_elements+=number.size();
      if(basis_first)projected.resize(tile,size);else integrated.resize(size,particles);
      for(int n=0;n<particles;++n)for(int a=0;a<size;++a)f(n,a)=phi_particle(n,block.orbital_indices[a]);
      for(int begin=0;begin<samples;begin+=tile)
      {
        const int count=std::min(tile,samples-begin);
        for(int m=0;m<count;++m)
        {
          for(int n=0;n<particles;++n)r(n,m)=ratio(n,begin+m)/(begin+m+1);
          for(int a=0;a<size;++a)b(m,a)=phi_sample(begin+m,block.orbital_indices[a]);
        }
        obdm::accumulateTile(basis_first,begin==0,count,f,r,b,integrated,projected,number);
      }
      obdm::finishMatrix(basis_first,f,integrated,number);
      for(int a=0;a<size;++a)for(int b=0;b<size;++b)
      {
        T expected{};
        for(int n=0;n<particles;++n)for(int m=0;m<samples;++m)
          expected+=std::conj(phi_sample(m,block.orbital_indices[a]))*ratio(n,m)*phi_particle(n,block.orbital_indices[b])/double(m+1);
        CHECK(std::abs(number(a,b)-expected)<2e-13);
      }
    }
    CHECK(allocated_matrix_elements==14);
    CHECK(allocated_matrix_elements==layout.matrixElements());
    CHECK(allocated_matrix_elements<6*6);
  }
  // This tests block arithmetic, not the many-body symmetry assertion. Generic
  // data above can have nonzero omitted entries; no physical zero is inferred.
}
} // namespace qmcplusplus
