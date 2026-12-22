//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
// Copyright (c) 2026 QMCPACK developers.
//////////////////////////////////////////////////////////////////////////////////////
#include <catch2/catch_test_macros.hpp>
#include "OneBodyDensityMatrixBlocks.h"
#include "OneBodyDensityMatrixContraction.h"

namespace qmcplusplus
{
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
      if(basis_first)projected.resize(size,tile);else integrated.resize(particles,size);
      for(int n=0;n<particles;++n)for(int a=0;a<size;++a)f(n,a)=std::conj(phi_particle(n,block.orbital_indices[a]));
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
          expected+=std::conj(phi_particle(n,block.orbital_indices[a]))*ratio(n,m)*phi_sample(m,block.orbital_indices[b])/double(m+1);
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
