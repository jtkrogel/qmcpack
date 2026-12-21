//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
// Copyright (c) 2026 QMCPACK developers.
//////////////////////////////////////////////////////////////////////////////////////
#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>
#include "QMCWaveFunctions/LCAO/LCAOrbitalBuilder.h"
#include "QMCWaveFunctions/LCAO/LCAOrbitalSet.h"
#include "QMCWaveFunctions/LCAO/GaussianOrbitalMetric.h"
#include "OhmmsData/Libxml2Doc.h"
#include "Message/Communicate.h"

namespace qmcplusplus
{
namespace
{
double sourceValue(const gaussian_metric::AtomicFunction& function, const ParticleSet::PosType& position)
{
  orbital_provenance::Position displacement;
  double r2=0;
  for(int d=0;d<3;++d){displacement[d]=position[d]-function.center[d];r2+=displacement[d]*displacement[d];}
  double radial=0,angular=0;
  for(const auto& primitive:function.radial)radial+=primitive.coefficient*std::exp(-primitive.exponent*r2);
  for(const auto& term:function.angular)
  {
    double value=term.coefficient;
    for(int d=0;d<3;++d)value*=std::pow(displacement[d],term.powers[d]);
    angular+=value;
  }
  return radial*angular;
}
}
TEST_CASE("Gaussian builders retain actual radial factors angular conventions and ion positions", "[wavefunction][gaussian_source]")
{
  for(bool numerical:{false,true})for(bool normalized:{false,true})for(bool cartesian:{false,true})
  {
    CAPTURE(numerical,normalized,cartesian);
    Lattice lattice;lattice.R.diagonal(20.);lattice.BoxBConds=0;lattice.reset();
    SimulationCell cell(lattice);
    ParticleSet ions(cell),electrons(cell);
    ions.setName("ion0");electrons.setName("e");
    ions.getSpeciesSet().addSpecies("He");ions.create({1});electrons.create({1});
    ions.R[0]={.23,.17,-.31};ions.update();
    const std::string xml="<tmp><basisset name='LCAOBSet' keyword='GTO' transform='"+
        std::string(numerical ? "yes" : "no")+"'><atomicBasisSet angular='"+
        std::string(cartesian ? "cartesian" : "spherical")+"' elementType='He' normalized='"+
        std::string(normalized ? "yes" : "no")+"' type='Gaussian' expandYlm='pyscf'>"
        "<grid type='log' ri='1e-6' rf='100' npts='1001'/>"
        "<basisGroup rid='s1' n='1' l='0' type='Gaussian'><radfunc exponent='.7' contraction='1'/></basisGroup>"
        "<basisGroup rid='s2' n='2' l='0' type='Gaussian'><radfunc exponent='.18' contraction='1'/></basisGroup>"
        "<basisGroup rid='p1' n='2' l='1' type='Gaussian'><radfunc exponent='.4' contraction='1'/></basisGroup>"
        "</atomicBasisSet></basisset></tmp>";
    // PySCF ordering applies only to spherical functions; cartesian has its native order.
    std::string input=xml;
    if(cartesian){const auto start=input.find(" expandYlm='pyscf'");input.erase(start,std::string(" expandYlm='pyscf'").size());}
    Libxml2Document document;REQUIRE(document.parseFromString(input));
    LCAOrbitalBuilder builder(electrons,ions,*OHMMS::Controller,document.getRoot());
    Libxml2Document selection;REQUIRE(selection.parseFromString("<sposet name='selected' size='5'/>"));
    auto spo=builder.createSPOSetFromXML(selection.getRoot());
    auto& lcao=dynamic_cast<LCAOrbitalSet&>(*spo);
    auto functions=lcao.myBasisSet->getSourceGaussianFunctions();
    REQUIRE(functions);REQUIRE(functions->size()==5);
    for(const auto& function:*functions)
    {
      CHECK(function.radial_interpolated==numerical);
      REQUIRE(function.radial_cutoff);CHECK(*function.radial_cutoff>0);
      for(int d=0;d<3;++d)CHECK(function.center[d]==ions.R[0][d]);
    }
    const gaussian_metric::MolecularMetric metric(*functions);
    if(!normalized)
    {
      for(int i=0;i<5;++i)CHECK(metric(i,i)==Catch::Approx(1).epsilon(2e-12));
      CHECK(metric(0,1)==Catch::Approx(.7246009416928816).epsilon(2e-12));
    }
    else CHECK(std::abs(metric(0,0)-1)>.1);
    const double tolerance=numerical ? 5e-8 : 2e-12;
    SPOSet::ValueVector values(5);
    for(const auto& point:std::vector<ParticleSet::PosType>{{.53,.81,.23},{-.77,.31,.64},{.94,-.42,.73},{.37,.63,-.82}})
    {
      electrons.R[0]=point;electrons.update();spo->evaluateValue(electrons,0,values);
      for(int i=0;i<5;++i)
        CHECK(std::abs(std::complex<double>(values[i])-sourceValue((*functions)[i],point))<tolerance);
    }
    auto clone=spo->makeClone();auto& cloned=dynamic_cast<LCAOrbitalSet&>(*clone);
    CHECK(cloned.myBasisSet->getSourceGaussianFunctions()->size()==5);
    ions.R[0][0]+=.4;ions.update();
    const auto moved=cloned.myBasisSet->getSourceGaussianFunctions();
    REQUIRE(moved);CHECK((*moved)[0].center[0]==ions.R[0][0]);
    CHECK((*functions)[0].center[0]==Catch::Approx(.23));
  }
}
}
