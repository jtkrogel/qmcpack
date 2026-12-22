//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
//
// Copyright (c) 2023 QMCPACK developers.
//
// File developed by: Jeremy McMinnis, jmcminis@gmail.com, University of Illinois at Urbana-Champaign
//                    Jeongnim Kim, jeongnim.kim@gmail.com, University of Illinois at Urbana-Champaign
//                    Ye Luo, yeluo@anl.gov, Argonne National Laboratory
//                    Mark A. Berrill, berrillma@ornl.gov, Oak Ridge National Laboratory
//                    Jeongnim Kim, jeongnim.kim@inte.com, Intel Corp.
//
// File created by: Jeongnim Kim, jeongnim.kim@gmail.com, University of Illinois at Urbana-Champaign
//////////////////////////////////////////////////////////////////////////////////////


#include "SplineSetReader.h"
#include <filesystem>
#include <map>
#include "OneSplineOrbData.hpp"
#include "Utilities/FairDivide.h"
#include <Timer.h>
#if defined(QMC_COMPLEX)
#include "SplineC2C.h"
#else
#include "SplineR2R.h"
#include "SplineC2R.h"
#endif
#include "Message/CommOperators.h"
#include "Message/UniformCommunicateError.h"
#include "spline2/SplineUtils.h"
#include "spline2/MultiBspline.hpp"
#include "spline2/MultiBsplineSetter.hpp"
#include "spline2/MultiBsplineOffloadMapper.hpp"
#if defined(HAVE_MPI)
#include "spline2/MultiBsplineMPIShared.hpp"
#endif
#if defined(QMC_CCL)
#include "spline2/MultiBsplineOffloadMapperCCLShared.hpp"
#endif


namespace qmcplusplus
{
template<typename ST>
SplineSetReader<ST>::SplineSetReader(EinsplineSetBuilder* e, bool use_duplex_splines)
    : BsplineReader(e, use_duplex_splines)
{}

template<typename ST>
std::unique_ptr<SPOSet> SplineSetReader<ST>::create_spline_set(const std::string& my_name,
                                                               int spin,
                                                               const SplineMemDistribution& mem_dist,
                                                               const BandInfoGroup& bandgroup)
{
  if (use_offload)
    app_summary() << "    Running OpenMP offload code path." << std::endl;
  else
    app_summary() << "    Running on CPU." << std::endl;

  auto [distributed_ranks, host_shared_ranks, device_shared_ranks] = mem_dist;

#if !defined(QMC_CCL)
  if (use_offload)
  {
#if defined(QMC_OFFLOAD_USM)
    if (distributed_ranks > 1 || host_shared_ranks > 1)
      app_log() << "  OpenMP USM is enabled; GPU offload directly accesses host spline memory without replication."
                << std::endl;
    if (device_shared_ranks > 1)
      app_warning() << "OpenMP USM is enabled; GPU offload directly uses the host sharing layout. "
                       "Overriding device_shared_ranks to 1."
                    << std::endl;
#else
    if (distributed_ranks > 1)
      app_warning() << "CCL is not enabled; GPU memory will replicate all " << distributed_ranks
                    << " host-distributed spline blocks on each rank." << std::endl;
    if (device_shared_ranks > 1)
      app_warning() << "CCL is not enabled; sharing device memory of spline coefficients across ranks "
                       "is not supported. Overriding device_shared_ranks to 1."
                    << std::endl;
#endif
    device_shared_ranks = 1;
  }
#endif

  auto host_dist_comm_ptr =
      std::make_unique<Communicate>(myComm.split(myComm.size() / (distributed_ranks * host_shared_ranks)));

  app_log() << "  Using " << (use_duplex_splines_ ? "complex" : "real") << " einspline table." << std::endl;
  if (distributed_ranks > 1)
    app_log() << "  Distributed across " << distributed_ranks << " MPI ranks." << std::endl;
  if (host_shared_ranks > 1)
    app_log() << "  Host memory shared across " << host_shared_ranks << " MPI ranks." << std::endl;
  if (use_offload && device_shared_ranks > 1)
    app_log() << "  Device memory shared across " << device_shared_ranks << " MPI ranks." << std::endl;

  const TinyVector<int, 3> half_g = use_duplex_splines_
      ? TinyVector<int, 3>(0, 0, 0)
      : computeHalfG(mybuilder->TargetPtcl.getLattice().BoxBConds, mybuilder->primcell_kpoints,
                     bandgroup.myBands[0].TwistIndex);

  Ugrid xyz_grid[3];
  typename bspline_traits<ST, 3>::BCType xyz_bc[3];
  set_grid(mybuilder->MeshSize, half_g, xyz_grid, xyz_bc);

  const int N              = bandgroup.getNumDistinctOrbitals();
  const size_t num_splines = getAlignedSize<ST>(use_duplex_splines_ ? N * 2 : N);
  std::unique_ptr<MultiBsplineBase<ST>> multi_splines_ptr;
  std::unique_ptr<MultiBsplineOffloadMapperBase<ST>> offload_mapper;
#if defined(HAVE_MPI)
  if (distributed_ranks * host_shared_ranks > 1)
    multi_splines_ptr = std::make_unique<MultiBsplineMPIShared<ST>>(xyz_grid, xyz_bc, num_splines,
                                                                    std::move(host_dist_comm_ptr), distributed_ranks);
  else
#endif
    multi_splines_ptr = std::make_unique<MultiBspline<ST>>(xyz_grid, xyz_bc, num_splines);

  auto& multi_splines(*multi_splines_ptr);
  app_log() << "MEMORY " << multi_splines.sizeInByte() / (1 << 20) << " MB allocated "
            << "for the coefficients in 3D spline orbital representation" << std::endl;

#if defined(HAVE_MPI) && defined(QMC_CCL)
  if (use_offload && distributed_ranks * device_shared_ranks > 1)
  {
    auto device_dist_comm_ptr =
        std::make_unique<Communicate>(myComm.split(myComm.size() / (distributed_ranks * device_shared_ranks)));
    offload_mapper =
        std::make_unique<MultiBsplineOffloadMapperCCLShared<ST>>(*multi_splines_ptr, std::move(device_dist_comm_ptr));
  }
#endif
  if (use_offload && !offload_mapper)
    offload_mapper = std::make_unique<MultiBsplineOffloadMapper<ST>>(*multi_splines_ptr);

  std::unique_ptr<BsplineSet> bspline;
#if defined(QMC_COMPLEX)
  bspline = std::make_unique<SplineC2C<ST>>(my_name, bandgroup.getNumSPOs(), mybuilder->PrimCell,
                                            std::move(multi_splines_ptr), std::move(offload_mapper));
#else
  if (use_duplex_splines_)
    bspline = std::make_unique<SplineC2R<ST>>(my_name, bandgroup.getNumSPOs(), mybuilder->PrimCell,
                                              std::move(multi_splines_ptr), std::move(offload_mapper));
  else
    bspline = std::make_unique<SplineR2R<ST>>(my_name, bandgroup.getNumSPOs(), mybuilder->PrimCell,
                                              std::move(multi_splines_ptr), std::move(offload_mapper));
#endif

  app_log() << "  ClassName = " << bspline->getClassName() << std::endl;

  bspline->resizeStorage(N);

  bspline->HalfG = half_g;

  if (use_duplex_splines_)
  {
    //baseclass handles twists
    check_twists(*bspline, bandgroup);
  }

  // Cache construction inputs, independently of estimator restart/output policy.
  // No orbital-content fingerprint or stat.h5 basis comparison is performed.
  const std::string input_source_file = std::filesystem::absolute(mybuilder->H5FileName).lexically_normal().string();
  std::string input_source_stamp;
  if (myComm.rank() == 0)
    try
    {
      input_source_stamp = std::to_string(std::filesystem::file_size(mybuilder->H5FileName)) + ":" +
          std::to_string(std::filesystem::last_write_time(mybuilder->H5FileName).time_since_epoch().count());
    }
    catch (const std::filesystem::filesystem_error&) {}
  std::vector<int> input_bands{bandgroup.getNumSPOs(),int(use_duplex_splines_),int(rotate),int(checkNorm)};
  std::vector<double> input_frame;
  for (int d=0; d<3; ++d)
  {
    input_frame.push_back(mybuilder->TargetPtcl.getLattice().BoxBConds[d]);
    for (int j=0; j<3; ++j)
    {
      input_frame.push_back(mybuilder->PrimCell.R(d,j));
      input_frame.push_back(mybuilder->TargetPtcl.getLattice().R(d,j));
    }
  }
  for (int i=0; i<N; ++i)
  {
    const int original=bspline->BandIndexMap[i];
    const auto& band=bandgroup.myBands[original];
    input_bands.insert(input_bands.end(),{spin,band.TwistIndex,band.BandIndex,
        int(use_duplex_splines_ && bspline->MakeTwoCopies[original])});
    for (int d=0; d<3; ++d) input_frame.push_back(mybuilder->primcell_kpoints[band.TwistIndex][d]);
  }
  SplineConstructionData construction(N);
  bool foundspline = lookforSplineDataDumpFile(bandgroup, bspline->getKeyword(), sizeof(ST));
  if (foundspline && myComm.rank() == 0)
  {
    Timer now;
    hdf_archive h5f;
    const auto splinefile = getSplineDumpFileName(bandgroup);
    h5f.open(splinefile, H5F_ACC_RDONLY);
    std::string cached_source_file, cached_source_stamp;
    std::vector<int> cached_bands;
    std::vector<double> cached_frame;
    const bool same_inputs = !input_source_stamp.empty() &&
        h5f.readEntry(cached_source_file,"orbital_source_file") && cached_source_file == input_source_file &&
        h5f.readEntry(cached_source_stamp,"orbital_source_stamp") && cached_source_stamp == input_source_stamp &&
        h5f.readEntry(cached_bands,"orbital_source_bands") && cached_bands == input_bands &&
        h5f.readEntry(cached_frame,"orbital_source_frame") && cached_frame == input_frame;
    int metric_schema = 0;
    foundspline = same_inputs && h5f.readEntry(metric_schema, "orbital_metric_schema") && metric_schema == SplineConstructionData::schema_version &&
        h5f.readEntry(construction.values, "orbital_metric_values") && construction.valid(N) &&
        SplineUtils<ST>::read(multi_splines, h5f);
    if (foundspline)
      app_log() << "  Successfully restored 3D B-spline coefficients from " << splinefile << ". The reading time is "
                << now.elapsed() << " sec." << std::endl;
  }

  // Reading or validating a cache may change rank zero's initial lookup result.
  // Every rank must choose the same construction/restore branch.
  myComm.bcast(foundspline);
  last_cache_restored_ = foundspline;
  if (foundspline)
    myComm.bcast(construction.values);
  else
    construction.values.assign(SplineConstructionData::checkedSize(N), 0.0);

  /* Group contiguous ranks that share each spline block; group leaders form the active communicator.
   *  myComm.size() == 12 ; host_shared_ranks = 2; distributed_ranks = 3;
   *  shared_comm groups:   {0, 1}, {2, 3}, {4, 5}, {6, 7}, {8, 9}, {10, 11}
   *  active_comm (leaders): {0, 2, 4, 6, 8, 10}
   *  dist_comm groups:      {0, 2, 4}, {6, 8, 10}
   */
  Communicate shared_comm(myComm.split(myComm.size() / host_shared_ranks));
  auto& active_comm = shared_comm.getInterGroupComm();
  Communicate dist_comm(active_comm.split(active_comm.size() / distributed_ranks));

  if (!foundspline)
  {
    if (shared_comm.isGroupLeader())
    {
      multi_splines.flush_zero(dist_comm.rank());
      Timer now;
      initialize_spline_pio_gather(spin, bandgroup, half_g, bspline->BandIndexMap, multi_splines, dist_comm,
                                   &construction);
      app_log() << "  SplineSetReader initialize_spline_pio " << now.elapsed() << " sec" << std::endl;
    }

    myComm.allreduce(construction.values);
    myComm.allreduce(construction.owners);
    myComm.allreduce(construction.errors);
    bool valid = construction.valid(N);
    for (int i = 0; i < N; ++i)
      valid = valid && construction.owners[i] == 1 && construction.errors[i] == 0;
    if (!valid)
      throw UniformCommunicateError("Spline construction: source metric/phase failed or band ownership is inconsistent");

    if (saveSplineCoefs && myComm.rank() == 0)
    {
      Timer now;
      const std::string splinefile(getSplineDumpFileName(bandgroup));
      hdf_archive h5f;
      h5f.create(splinefile);
      std::string classname = bspline->getClassName();
      h5f.write(classname, "class_name");
      int sizeD = sizeof(ST);
      h5f.write(sizeD, "sizeof");
      SplineUtils<ST>::write(multi_splines, h5f);
      int metric_schema = SplineConstructionData::schema_version;
      h5f.write(metric_schema, "orbital_metric_schema");
      h5f.write(construction.values, "orbital_metric_values");
      h5f.write(input_source_file,"orbital_source_file");
      h5f.write(input_source_stamp,"orbital_source_stamp");
      h5f.write(input_bands,"orbital_source_bands");
      h5f.write(input_frame,"orbital_source_frame");
      h5f.close();
      app_log() << "  Stored spline coefficients in " << splinefile << " for potential reuse. The writing time is "
                << now.elapsed() << " sec." << std::endl;
    }
  }

  {
    myComm.barrier();
    Timer now;
    if (shared_comm.isGroupLeader())
      SplineUtils<ST>::bcast(multi_splines, dist_comm.rank(), dist_comm.getInterGroupComm());
    myComm.barrier();
    app_log() << "  Time to bcast the table = " << now.elapsed() << std::endl;
  }

  orbital_provenance::Cell simulation_cell, primitive_cell;
  bool fully_periodic = true;
  for (int d = 0; d < 3; ++d)
  {
    fully_periodic = fully_periodic && mybuilder->TargetPtcl.getLattice().BoxBConds[d];
    for (int j = 0; j < 3; ++j)
    {
      simulation_cell[3*d+j] = mybuilder->TargetPtcl.getLattice().R(d,j);
      primitive_cell[3*d+j] = mybuilder->PrimCell.R(d,j);
    }
  }
  std::vector<SplineBandConstruction> source_bands;
  source_bands.reserve(N);
  for (int i = 0; i < N; ++i)
  {
    const int original = bspline->BandIndexMap[i];
    const auto& band = bandgroup.myBands[original];
    const auto& k = mybuilder->primcell_kpoints[band.TwistIndex];
    const auto cartesian = mybuilder->PrimCell.k_cart(k);
    orbital_provenance::SourceOrbital source;
    source.format = "eshdf_plane_wave";
    source.file = input_source_file;
    source.dataset = psi_g_path(band.TwistIndex, spin, band.BandIndex);
    source.spin = spin; source.kpoint = band.TwistIndex; source.band = band.BandIndex;
    source.phase_convention = "sum_G c_G exp(+i (G+k).r)";
    source.representation = use_duplex_splines_ ? "cubic_periodic_part_then_bloch" : "cubic_bloch_function";
    source.storage_type = sizeof(ST) == sizeof(float) ? "float32" : "float64";
    source.defining_cell = primitive_cell;
    source.reduced_k = orbital_provenance::Position{k[0],k[1],k[2]};
    source.cartesian_k = orbital_provenance::Position{cartesian[0],cartesian[1],cartesian[2]};
    source.fourier_mesh = std::array<int,3>{mybuilder->MeshSize[0],mybuilder->MeshSize[1],mybuilder->MeshSize[2]};
    const auto* row = construction.values.data() + i * SplineConstructionData::columns;
#ifdef QMC_COMPLEX
    const FourierOrbitalNorms moments{row[0],std::nullopt};
#else
    const FourierOrbitalNorms moments{row[0],std::complex<double>(row[1],row[2])};
#endif
    source_bands.push_back({std::move(source),moments,{row[3],row[4]},
                           use_duplex_splines_ && bspline->MakeTwoCopies[original]});
  }
#ifdef QMC_COMPLEX
  constexpr bool complex_build = true;
#else
  constexpr bool complex_build = false;
#endif
  bspline->setOrbitalProvenance(makeSplineOrbitalProvenance(my_name,source_bands,simulation_cell,
      fully_periodic,complex_build,bandgroup.getNumSPOs()));
  return bspline;
}

template<typename ST>
void SplineSetReader<ST>::initialize_spline_pio_gather(const int spin,
                                                       const BandInfoGroup& bandgroup,
                                                       const TinyVector<int, 3>& half_g,
                                                       const aligned_vector<int>& band_index_map,
                                                       MultiBsplineBase<ST>& multi_splines,
                                                       Communicate& dist_comm,
                                                       SplineConstructionData* construction) const
{
  const auto& block_offsets = multi_splines.getBlockOffsets();
  const size_t iblock       = dist_comm.rank();
  auto& comm                = dist_comm.getInterGroupComm();
  //distribute bands over processor groups
  const int orb_block_start = use_duplex_splines_ ? block_offsets[iblock] / 2 : block_offsets[iblock];
  const int orb_block_end   = use_duplex_splines_ ? block_offsets[iblock + 1] / 2 : block_offsets[iblock + 1];
  const int Nbands          = std::max(0, std::min(orb_block_end, bandgroup.getNumDistinctOrbitals()) - orb_block_start);
  const int Nprocs          = comm.size();
  const int Nbandgroups     = Nbands > 0 ? std::min(Nbands, Nprocs) : 1;

  Communicate band_group_comm(comm.split(Nbandgroups));
  std::vector<int> band_groups(Nbandgroups + 1, 0);
  FairDivideLow(Nbands, Nbandgroups, band_groups);
  const int iorb_first = orb_block_start + band_groups[band_group_comm.getGroupID()];
  const int iorb_last  = orb_block_start + band_groups[band_group_comm.getGroupID() + 1];

  app_log() << "Start transforming plane waves to 3D B-Splines." << std::endl;
  OneSplineOrbData oneband(mybuilder->MeshSize, half_g, use_duplex_splines_);
  Vector<std::complex<double>> cG(mybuilder->Gvecs[0].size());
  const std::vector<BandInfo>& cur_bands = bandgroup.myBands;
  if (band_group_comm.isGroupLeader())
  {
    std::vector<std::size_t> retained_indices;
    std::vector<std::array<int,3>> retained_vectors;
    std::map<int,std::unique_ptr<FourierOrbitalMetric>> metrics;
    if (construction)
    {
      const FourierMeshBounds bounds({mybuilder->MeshSize[0],mybuilder->MeshSize[1],mybuilder->MeshSize[2]});
      for (std::size_t i = 0; i < mybuilder->Gvecs[0].size(); ++i)
      {
        const auto& g = mybuilder->Gvecs[0][i];
        if (bounds.contains(g))
        {
          retained_indices.push_back(i);
          retained_vectors.push_back({g[0],g[1],g[2]});
        }
      }
    }
    struct RetainedCoefficients
    {
      const Vector<std::complex<double>>& coefficients;
      const std::vector<std::size_t>& indices;
      std::size_t size() const { return indices.size(); }
      std::complex<double> operator[](std::size_t i) const { return coefficients[indices[i]]; }
    };
    auto& group_leader_comm = band_group_comm.getInterGroupComm();
    hdf_archive h5f;
    h5f.open(mybuilder->H5FileName, H5F_ACC_RDONLY);
    {
      const size_t splines_per_orbital = use_duplex_splines_ ? 2 : 1;
      MultiBsplineSetter<ST> spline_setter(multi_splines, (iorb_last - iorb_first) * splines_per_orbital);
      for (int iorb = iorb_first; iorb < iorb_last; iorb++)
      {
        const auto& cur_band = cur_bands[band_index_map[iorb]];
        const int ti         = cur_band.TwistIndex;
        try
        {
          readOneOrbitalCoefs(psi_g_path(ti, spin, cur_band.BandIndex), h5f, cG);
          FourierOrbitalNorms moments{0,std::nullopt};
          if (construction)
          {
            // Periodic-part norms are independent of twist. Non-TRIM real
            // bands also share the same zero square moment; retain one metric
            // instead of allocating full G-vector maps for every folded k.
            int metric_key = ti;
#ifdef QMC_COMPLEX
            metric_key = 0;
#else
            if (use_duplex_splines_)
            {
              bool self_conjugate = true;
              for (int d = 0; d < 3; ++d)
              {
                const double k = mybuilder->primcell_kpoints[ti][d];
                self_conjugate = self_conjugate && std::abs(2*k-std::round(2*k)) <= 1e-10;
              }
              if (!self_conjugate) metric_key = -1;
            }
#endif
            auto found = metrics.find(metric_key);
            if (found == metrics.end())
            {
              const auto& k = mybuilder->primcell_kpoints[ti];
#ifdef QMC_COMPLEX
              constexpr bool square_periodic = false;
#else
              constexpr bool square_periodic = true;
#endif
              found = metrics.emplace(metric_key,std::make_unique<FourierOrbitalMetric>(retained_vectors,
                  orbital_provenance::Position{k[0],k[1],k[2]},square_periodic,
                  CubicSplineSpectrum{{mybuilder->MeshSize[0],mybuilder->MeshSize[1],mybuilder->MeshSize[2]},
                                      !use_duplex_splines_})).first;
            }
            if (cG.size() != mybuilder->Gvecs[0].size())
              throw std::runtime_error("Spline construction: coefficient and G-vector counts differ");
            moments = found->second->evaluate(RetainedCoefficients{cG,retained_indices},mybuilder->TargetPtcl.isSpinor());
          }
          oneband.fft_spline(cG, mybuilder->Gvecs[0], mybuilder->primcell_kpoints[ti], rotate);
          if (construction) construction->record(iorb,moments,oneband.getRotatePhase());
          if (use_duplex_splines_)
          {
            spline_setter.setOneSpline(oneband.get_spline_r(), iorb * 2);
            spline_setter.setOneSpline(oneband.get_spline_i(), iorb * 2 + 1);
          }
          else
            spline_setter.setOneSpline(oneband.get_spline_r(), iorb);
        }
        catch (const std::exception& error)
        {
          if (!construction) throw;
          construction->owners[iorb] = 1;
          construction->errors[iorb] = 1;
          app_error() << "Spline construction: source band " << cur_band.BandIndex << " at k-point "
                      << ti << ": " << error.what() << std::endl;
        }
      }
    }

    {
      group_leader_comm.barrier();
      Timer now;
      if (use_duplex_splines_)
      {
        std::vector<int> offset(band_groups.size());
        for (int i = 0; i < offset.size(); i++)
          offset[i] = band_groups[i] * 2;
        SplineUtils<ST>::gatherv(multi_splines, iblock, offset, group_leader_comm);
      }
      else
        SplineUtils<ST>::gatherv(multi_splines, iblock, band_groups, group_leader_comm);
      app_log() << "  Time to gather the table = " << now.elapsed() << std::endl;
    }
  }
}

template class SplineSetReader<float>;
#if !defined(QMC_MIXED_PRECISION)
template class SplineSetReader<double>;
#endif
} // namespace qmcplusplus
