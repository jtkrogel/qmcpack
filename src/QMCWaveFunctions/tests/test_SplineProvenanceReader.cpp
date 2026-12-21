//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
// Copyright (c) 2026 QMCPACK developers.
//////////////////////////////////////////////////////////////////////////////////////
#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>
#include <filesystem>
#include <cstdlib>
#include "Message/CommOperators.h"
#include "Message/Communicate.h"
#include "QMCWaveFunctions/BsplineFactory/SplineSetReader.h"
#include "io/hdf/hdf_archive.h"

namespace qmcplusplus
{
namespace
{
class SourceFixture
{
  std::filesystem::path directory_;
public:
  SourceFixture()
  {
    auto name=(std::filesystem::temp_directory_path()/"qmcpack-spline-source-XXXXXX").string();
    if (!::mkdtemp(name.data())) throw std::runtime_error("Cannot create spline source fixture");
    directory_=name;
  }
  ~SourceFixture() { std::error_code ec; std::filesystem::remove_all(directory_,ec); }
  const auto& directory() const { return directory_; }
  std::string input(bool cosine) const { return (directory_/(cosine ? "cos.h5" : "constant.h5")).string(); }
  void write(bool cosine)
  {
    hdf_archive archive;
    if (!archive.create(input(cosine))) throw std::runtime_error("Cannot create source HDF fixture");
    archive.push("electrons");archive.push("kpoint_0");archive.push("spin_0");archive.push("state_0");
    Vector<std::complex<double>> coefficients(cosine ? 2 : 1);
    if (cosine) coefficients[0]=coefficients[1]=std::sqrt(.5);
    else coefficients[0]=1;
    archive.write(coefficients,"psi_g");
  }
};

// Independent integration of the *evaluated* SPO, rather than its source coefficients.
// Eight-point Gauss integrates each squared cubic exactly; the fixture has no y/z dependence.
double evaluatedSquaredNorm(SPOSet& spo, ParticleSet& electrons)
{
  constexpr double nodes[]{-.9602898564975363,-.7966664774136267,-.5255324099163290,-.1834346424956498,
                          .1834346424956498,.5255324099163290,.7966664774136267,.9602898564975363};
  constexpr double weights[]{.1012285362903763,.2223810344533745,.3137066458778873,.3626837833783620,
                            .3626837833783620,.3137066458778873,.2223810344533745,.1012285362903763};
  SPOSet::ValueVector values(1);
  double integral=0;
  for(int cell=0;cell<4;++cell) for(int node=0;node<8;++node)
  {
    electrons.R[0]={cell+.5*(1+nodes[node]),.73,1.17};
    spo.evaluateValue(electrons,0,values);
    integral+=weights[node]*std::norm(std::complex<double>(values[0]))/8;
  }
  return 64*integral;
}
}

TEST_CASE("Spline reader derives native norms and uniformly validates cached construction", "[wavefunction][spline_source]")
{
  auto& world=*OHMMS::Controller;
  std::unique_ptr<SourceFixture> fixture;
  int failures=0;
  try { fixture=std::make_unique<SourceFixture>();fixture->write(false);fixture->write(true); }
  catch(const std::exception& error) { failures=1;WARN(error.what()); }
  world.allreduce(failures);REQUIRE(failures==0);

  Lattice lattice;
  lattice.R.diagonal(4.0);lattice.BoxBConds=1;lattice.reset();
  SimulationCell cell(lattice);
  ParticleSet electrons(cell);electrons.create({1});
  EinsplineSetBuilder::PSetMap psets;
  EinsplineSetBuilder builder(electrons,psets,world,nullptr);
  builder.PrimCell=lattice;builder.TileMatrix.diagonal(1);
  builder.MeshSize={4,4,4};builder.primcell_kpoints={{0,0,0}};
  builder.Gvecs={{{0,0,0}}};builder.H5FileName=fixture->input(false);
  builder.states.resize(1);builder.FullBands.resize(1);
  builder.FullBands[0]=std::make_unique<std::vector<BandInfo>>(1);
  (*builder.FullBands[0])[0].BandIndex=0;
  (*builder.FullBands[0])[0].Energy=0;
#ifdef QMC_MIXED_PRECISION
  using Storage=float;
  constexpr double tolerance=2e-6;
#else
  using Storage=double;
  constexpr double tolerance=2e-12;
#endif
#ifdef QMC_COMPLEX
  constexpr bool duplex=true;
  constexpr double constant_norm=64;
  constexpr double cosine_norm=64*34.0/35;
#else
  constexpr bool duplex=false;
  constexpr double constant_norm=32;
  constexpr double cosine_norm=64*17.0/35;
#endif
  SplineSetReader<Storage> reader(&builder,duplex);
  const std::string xml="<sposet gpu='no' save_coefs='yes'/>";
  xmlDocPtr document=xmlReadMemory(xml.c_str(),xml.size(),"sposet.xml",nullptr,0);
  REQUIRE(document);
  reader.setCommon(xmlDocGetRootElement(document));xmlFreeDoc(document);
  reader.setRotate(false);
  BsplineReader& base=reader;
  const std::string name=(fixture->directory()/"selected").string();
  const SplineMemDistribution distribution{1,1,1};
  auto check=[&](bool cached,std::optional<double> expected_norm)
  {
    auto spo=base.create_spline_set(name,0,distribution,std::size_t(1));
    CHECK(reader.wasCacheRestored()==cached);
    const auto info=spo->getOrbitalProvenance();REQUIRE(info);REQUIRE(info->functions.size()==1);
    REQUIRE(info->functions[0].normalization.squared_norm);
    const auto& normalization=info->functions[0].normalization;
    if(expected_norm) CHECK(*normalization.squared_norm==Catch::Approx(*expected_norm).epsilon(tolerance));
    const double evaluated=evaluatedSquaredNorm(*spo,electrons);
    CHECK(evaluated==Catch::Approx(*normalization.squared_norm).epsilon(tolerance));
    if(expected_norm) CHECK(evaluated==Catch::Approx(*expected_norm).epsilon(tolerance));
    CHECK(evaluated*std::pow(normalization.factor(),2)==Catch::Approx(1).epsilon(tolerance));
    CHECK(info->sources[0].file==std::filesystem::absolute(builder.H5FileName).string());
    CHECK(info->sources[0].dataset=="/electrons/kpoint_0/spin_0/state_0/psi_g");
    auto clone=spo->makeClone();
    CHECK(clone->getOrbitalProvenance()==info);
    spo->storeParamsBeforeRotation();
    SPOSet::ValueMatrix rotation(1,1);rotation(0,0)=1;
    spo->applyRotation(rotation,true);
    CHECK_FALSE(spo->getOrbitalProvenance());
    CHECK_FALSE(clone->getOrbitalProvenance());
    CHECK(info->functions[0].normalization.squared_norm.has_value());
  };
  check(false,constant_norm);
  check(true,constant_norm);
  // A cache that passes the filename/class lookup but fails metadata validation must
  // take the fresh branch on every MPI rank, and be replaced with the current schema.
  failures=0;
  if (world.rank()==0) try
  {
    int modified=0;
    for(const auto& entry:std::filesystem::directory_iterator(fixture->directory()))
      if(entry.path().string().find(".g4x4x4.h5")!=std::string::npos)
      {
        hdf_archive archive;if(!archive.open(entry.path(),H5F_ACC_RDWR)) throw std::runtime_error("Cannot edit spline cache");
        int old_schema=0;archive.write(old_schema,"orbital_metric_schema");++modified;
      }
    if(modified!=1) throw std::runtime_error("Expected exactly one fixture cache");
  }
  catch(const std::exception& error) { failures=1;WARN(error.what()); }
  world.allreduce(failures);REQUIRE(failures==0);
  world.barrier();
  check(false,constant_norm);
  check(true,constant_norm);
  // Same cache name and band index, different source. Do not attach the new source
  // manifest/norm to coefficients restored from the earlier source.
  builder.H5FileName=fixture->input(true);builder.Gvecs={{{1,0,0},{-1,0,0}}};
  check(false,cosine_norm);
  check(true,cosine_norm);
  // A real half-twist is interpolated with anti-periodic boundary conditions,
  // whereas the complex build interpolates the periodic part and applies Bloch phase.
  builder.primcell_kpoints={{.5,0,0}};builder.Gvecs={{{0,0,0},{-1,0,0}}};
  check(false,std::nullopt);
  check(true,std::nullopt);
}
} // namespace qmcplusplus
