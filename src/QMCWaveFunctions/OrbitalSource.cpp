//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
// Copyright (c) 2026 QMCPACK developers.
//////////////////////////////////////////////////////////////////////////////////////
#include "QMCWaveFunctions/OrbitalSource.h"
#include "QMCWaveFunctions/BsplineFactory/SplineSourceMetrics.h"
#include "QMCWaveFunctions/LCAO/PeriodicGaussianMetric.h"
#include "QMCWaveFunctions/CompositeSPOSet.h"
#include "QMCWaveFunctions/RotatedSPOs.h"
#ifdef QMC_COMPLEX
#include "QMCWaveFunctions/SpinorSet.h"
#endif
#include "QMCWaveFunctions/LCAO/LCAOrbitalSet.h"
#include "QMCWaveFunctions/LCAO/GaussianOrbitalMetric.h"
#include "hdf/hdf_archive.h"
#include <cassert>
#include <map>
#ifdef QMC_COMPLEX
#include "QMCWaveFunctions/BsplineFactory/SplineC2C.h"
#else
#include "QMCWaveFunctions/BsplineFactory/SplineR2R.h"
#include "QMCWaveFunctions/BsplineFactory/SplineC2R.h"
#include "QMCWaveFunctions/FourierOrbitalNorms.h"
#include "QMCWaveFunctions/BsplineFactory/einspline_helper.hpp"
#include "spline2/MultiBspline.hpp"
#include "spline2/MultiBsplineSetter.hpp"
#include "spline2/MultiBsplineOffloadMapperBase.hpp"
#include "einspline/bspline_create.h"
#include <fftw3.h>
#endif

namespace qmcplusplus::orbital_source
{
std::optional<Lattice::Tensor_t> findPrimitiveCell(const SPOSet::SPOMap& sposets)
{
  // Only report a common primitive cell when all ES-HDF sources with cell data agree.
  std::optional<Lattice::Tensor_t> cell;
  for (const auto& [name, spo] : sposets)
    if (const auto provenance = spo->getOrbitalProvenance())
      for (const auto& source : provenance->sources)
        if (source.format == "eshdf_plane_wave" && source.defining_cell)
        {
          Lattice::Tensor_t candidate;
          std::copy(source.defining_cell->begin(), source.defining_cell->end(), candidate.begin());
          if (cell && *cell != candidate)
            return std::nullopt;
          cell = candidate;
        }
  return cell;
}

namespace
{
// Hybrid and other derived SPOs can have different interpolation and storage.
// Only the exact native class guarantees the coefficient layout used below.
template<class T>
const T* nativeSPO(const SPOSet& spo)
{
  return typeid(spo) == typeid(T) ? static_cast<const T*>(&spo) : nullptr;
}

using Norm   = orbital_provenance::Normalization;
using Domain = orbital_provenance::NormDomain;
using Cell   = orbital_provenance::Cell;

Cell cellOf(const Lattice& lattice)
{
  Cell result;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      result[3 * i + j] = lattice.R(i, j);
  return result;
}

bool closeCell(const Cell& a, const Cell& b)
{
  for (int d = 0; d < 9; ++d)
    if (std::abs(a[d] - b[d]) > 1e-10 * std::max({1., std::abs(a[d]), std::abs(b[d])}))
      return false;
  return true;
}

bool periodic(const Lattice& lattice)
{
  int count = 0;
  for (int d = 0; d < 3; ++d)
    count += lattice.BoxBConds[d] != 0;
  if (count != 0 && count != 3)
    throw std::runtime_error("1RDM source normalization: mixed periodic/open boundaries are unsupported");
  return count == 3;
}

void validateDomain(const Norm& norm, const Lattice& lattice)
{
  norm.validate();
  if (!norm.squared_norm)
    throw std::runtime_error("1RDM source normalization: missing established orbital norm");

  const bool pbc = periodic(lattice);
  if ((pbc && (norm.domain != Domain::simulation_cell || !closeCell(norm.cell, cellOf(lattice)))) ||
      (!pbc && norm.domain != Domain::all_space))
    throw std::runtime_error("1RDM source normalization: orbital norm domain differs from the measurement domain");
}

void validateTiling(const Lattice& primitive, const Lattice& simulation)
{
  for (int i = 0; i < 3; ++i)
  {
    QMCTraits::PosType vector;
    for (int d = 0; d < 3; ++d)
      vector[d] = simulation.R(i, d);
    const auto reduced = primitive.toUnit(vector);
    for (int d = 0; d < 3; ++d)
      if (!orbital_provenance::finite(reduced[d]) || std::abs(reduced[d] - std::round(reduced[d])) > 1e-8)
        throw std::runtime_error("1RDM source normalization: spline cell is not commensurate with simulation cell");
  }
}

orbital_provenance::Position gaussianTwist(const LCAOrbitalSet::basis_type& basis, const Lattice& lattice)
{
  const auto data = basis.getSourceGaussianPeriodicImages();
  if (!data || data->empty() || basis.sourceGaussianIsUnperiodized())
    throw std::runtime_error("1RDM source normalization: periodic Gaussian image construction is unavailable");

  const auto k                    = data->front().cartesian_k;
  const double geometry_tolerance = std::max(1e-10, 32. * std::numeric_limits<QMCTraits::RealType>::epsilon());
  if (!orbital_provenance::finite(k))
    throw std::runtime_error("1RDM source normalization: nonfinite Gaussian Cartesian twist");

#ifndef QMC_COMPLEX
  // Native real Gaussian evaluation does not apply the non-Gamma nearest-image
  // correction. Do not claim that it represents the intended Bloch functions.
  for (int i = 0; i < 3; ++i)
  {
    double angle = 0;
    for (int d = 0; d < 3; ++d)
      angle += k[d] * lattice.R(i, d);
    if (!orbital_provenance::finite(angle) || std::abs(std::remainder(angle, 2 * std::acos(-1.))) > 1e-10)
      throw std::runtime_error(
          "1RDM source normalization: native real non-Gamma Gaussian Bloch phases are unsupported");
  }
#endif

  for (const auto& images : *data)
  {
    std::size_t expected = 1;
    for (int d = 0; d < 3; ++d)
    {
      if (!orbital_provenance::finite(images.cartesian_k[d]) || std::abs(images.cartesian_k[d] - k[d]) > 1e-12 ||
          images.counts[d] < 0 || std::size_t(images.counts[d]) + 1 > images.phases.size() / expected)
        throw std::runtime_error("1RDM source normalization: inconsistent Gaussian image counts or species twists");
      expected *= std::size_t(images.counts[d]) + 1;
    }
    if (expected != images.phases.size() || expected != images.displacements.size())
      throw std::runtime_error("1RDM source normalization: Gaussian periodic table extent differs from image counts");

    // The Gaussian builder enumerates images in the order 0, +1, -1, +2, -2, ... along each axis.
    std::size_t index = 0;
    for (int i = 0; i <= images.counts[0]; ++i)
      for (int j = 0; j <= images.counts[1]; ++j)
        for (int l = 0; l <= images.counts[2]; ++l, ++index)
        {
          const std::array<int, 3> n{((i % 2) * 2 - 1) * ((i + 1) / 2), ((j % 2) * 2 - 1) * ((j + 1) / 2),
                                     ((l % 2) * 2 - 1) * ((l + 1) / 2)};
          double angle = 0;
          for (int d = 0; d < 3; ++d)
          {
            const double translation = n[0] * lattice.R(0, d) + n[1] * lattice.R(1, d) + n[2] * lattice.R(2, d);
            if (!orbital_provenance::finite(translation) ||
                !orbital_provenance::finite(images.displacements[index][d]) ||
                std::abs(images.displacements[index][d] - translation) >
                    geometry_tolerance * std::max(1., std::abs(translation)))
              throw std::runtime_error("1RDM source normalization: Gaussian image frame differs from simulation cell");
            angle += k[d] * translation;
          }

          const auto phase = images.phases[index];
          if (!orbital_provenance::finite(angle) || !orbital_provenance::finite(phase.real()) ||
              !orbital_provenance::finite(phase.imag()) || std::abs(phase - std::polar(1., angle)) > geometry_tolerance)
            throw std::runtime_error(
                "1RDM source normalization: Gaussian image phases differ from positive Bloch convention");
        }
  }
  return k;
}

std::vector<Norm> gaussianNorms(const LCAOrbitalSet& localized, const Lattice& lattice)
{
  const bool pbc = periodic(lattice);
  if (!localized.myBasisSet || (!pbc && !localized.myBasisSet->sourceGaussianIsUnperiodized()))
    throw std::runtime_error("1RDM source normalization: Gaussian construction does not match the boundary domain");
  const auto atomic = localized.myBasisSet->getSourceGaussianFunctions();
  if (!atomic)
    throw std::runtime_error("1RDM source normalization: Gaussian AO construction is unavailable");

  // Use the same coefficient contraction for the molecular and periodic overlap matrices.
  auto contract = [&](const auto& metric) {
    if (metric.size() != localized.getBasisSetSize())
      throw std::runtime_error("1RDM source normalization: Gaussian AO metric extent differs from coefficient basis");

    std::vector<Norm> result;
    std::vector<QMCTraits::ValueType> coefficients(metric.size());
    for (int orbital = 0; orbital < localized.getOrbitalSetSize(); ++orbital)
    {
      double norm;
      if (localized.isIdentity())
        norm = std::real(metric(orbital, orbital));
      else
      {
        if (!localized.C || localized.C->rows() <= orbital || localized.C->cols() != metric.size())
          throw std::runtime_error("1RDM source normalization: incomplete Gaussian MO coefficients");
        for (std::size_t a = 0; a < metric.size(); ++a)
          coefficients[a] = (*localized.C)(orbital, a);
        norm = metric.squaredNorm(coefficients);
      }

      result.push_back(
          {norm, pbc ? Domain::simulation_cell : Domain::all_space, pbc ? cellOf(lattice) : Cell{},
           pbc ? "analytic source Bloch Gaussian C^dagger S_AO(k) C before native image truncation/radial "
                 "interpolation/cutoff"
               : "analytic Gaussian source AO metric C^dagger S_AO C before native radial interpolation/cutoff"});
    }
    return result;
  };

  if (pbc)
    return contract(PeriodicGaussianMetric(*atomic, cellOf(lattice), gaussianTwist(*localized.myBasisSet, lattice)));
  return contract(gaussian_metric::MolecularMetric(*atomic));
}

template<class Spline>
std::vector<Norm> splineNorms(const Spline& spline, const Lattice& lattice, int components)
{
  if (!periodic(lattice))
    throw std::runtime_error("1RDM source normalization: periodic splines do not define an all-space OBC norm");
  validateTiling(spline.getPrimitiveLattice(), lattice);

  const auto& tables  = spline.getCoefficientTable();
  const auto& offsets = tables.getBlockOffsets();
  if (offsets.size() != tables.getNumBlocks() + 1 || offsets.front() != 0 ||
      offsets.back() / components < spline.getOrbitalSetSize())
    throw std::runtime_error("1RDM source normalization: inconsistent spline block coverage");

  std::vector<Norm> result(spline.getOrbitalSetSize());
  for (std::size_t block = 0; block < tables.getNumBlocks(); ++block)
  {
    if (offsets[block] % components || offsets[block + 1] % components || offsets[block + 1] < offsets[block])
      throw std::runtime_error("1RDM source normalization: spline block splits a complex coefficient pair");

    // Block offsets count scalar slots. A complex spline occupies two, and the last block may have padding.
    const auto first = offsets[block] / components;
    const auto last  = std::min<std::size_t>(offsets[block + 1] / components, result.size());
    if (first >= last)
      continue;

    const auto& table = tables.getBlock(block);
    const auto& half  = spline.getHalfG();
    const std::array<bool, 3> anti{components == 1 && half[0] != 0, components == 1 && half[1] != 0,
                                   components == 1 && half[2] != 0};
    const auto values =
        cubicSplineSquaredNorms(table.coefs, {table.x_grid.num, table.y_grid.num, table.z_grid.num},
                                {std::size_t(table.x_stride), std::size_t(table.y_stride), std::size_t(table.z_stride)},
                                last - first, components, anti, lattice.Volume);
    for (std::size_t i = first; i < last; ++i)
      result[i] = {values[i - first], Domain::simulation_cell, cellOf(lattice),
                   "analytic mass contraction of current stored cubic-spline coefficients"};
  }
  return result;
}

#ifndef QMC_COMPLEX
void validateCompletedPairCell(const orbital_provenance::Function& function,
                               const OrbitalProvenance& info,
                               const Lattice& lattice)
{
  if (function.expansion.empty())
    throw std::runtime_error("1RDM basis: omitted contributor has no source");
  const auto& source = info.sources[function.expansion.front().source];
  if (!source.defining_cell || !source.reduced_k)
    throw std::runtime_error("1RDM basis: omitted contributor has no primitive cell/k-point");

  orbital_provenance::volume(*source.defining_cell);
  Lattice primitive;
  for (int i = 0; i < OHMMS_DIM; ++i)
    for (int j = 0; j < OHMMS_DIM; ++j)
      primitive.R(i, j) = (*source.defining_cell)[3 * i + j];
  primitive.BoxBConds = 1;
  primitive.reset();

  // A primitive translation acts on psi^2 with phase exp(4*pi*i*k).
  // Its cell integral vanishes in a commensurate simulation torus when this
  // phase is nontrivial and psi^2 is periodic on every simulation translation.
  // Therefore Re and Im have equal norms, without spatial quadrature.
  for (int i = 0; i < OHMMS_DIM; ++i)
  {
    if (!lattice.BoxBConds[i])
      throw std::runtime_error("1RDM basis: C2R partner completion requires periodic boundaries");
    const auto translation = primitive.toUnit(
        TinyVector<QMCTraits::FullPrecRealType, OHMMS_DIM>(lattice.R(i, 0), lattice.R(i, 1), lattice.R(i, 2)));
    double twice_phase = 0;
    for (int j = 0; j < OHMMS_DIM; ++j)
    {
      if (std::abs(translation[j] - std::round(translation[j])) > 1e-8)
        throw std::runtime_error("1RDM basis: primitive and simulation cells are not commensurate");
      twice_phase += 2 * translation[j] * (*source.reduced_k)[j];
    }
    if (std::abs(twice_phase - std::round(twice_phase)) > 1e-8)
      throw std::runtime_error("1RDM basis: omitted real partner does not define a periodic squared function");
  }
}


template<class ST>
class PackedC2RMeasurement final : public SPOSet
{
  std::unique_ptr<SPOSet> native_;
  std::vector<std::size_t> selection_;
  ValueVector packed_values_, packed_laplacians_;
  GradVector packed_gradients_;

public:
  PackedC2RMeasurement(const SplineC2R<ST>& original,
                       const OrbitalProvenance& info,
                       const std::vector<std::size_t>& missing,
                       std::size_t native_count)
      : SPOSet(original.getName() + "::measurement_components", original.getOrbitalSetSize()),
        native_(original.makeClone())
  {
    // The private clone exposes interleaved real and imaginary values. Select only missing partners.
    const auto count = static_cast<SplineC2R<ST>&>(*native_).enableAllPairsForMeasurement(native_count, selection_);
    for (std::size_t index : missing)
    {
      const auto storage = info.functions.at(index).storage_index;
      if (storage < 0 || std::size_t(storage) >= count / 2)
        throw std::runtime_error("1RDM basis: recovered C2R storage index is invalid");
      selection_.push_back(2 * std::size_t(storage) + 1);
    }

    packed_values_.resize(count);
    packed_laplacians_.resize(count);
    packed_gradients_.resize(count);
  }

  PackedC2RMeasurement(const PackedC2RMeasurement& other)
      : SPOSet(other),
        native_(other.native_->makeClone()),
        selection_(other.selection_),
        packed_values_(other.packed_values_.size()),
        packed_laplacians_(other.packed_laplacians_.size()),
        packed_gradients_(other.packed_gradients_.size())
  {}

  std::string getClassName() const override { return "C2RMeasurementComponents"; }
  bool isParticleContextIndependent() const override { return native_->isParticleContextIndependent(); }
  std::shared_ptr<const OrbitalProvenance> getOrbitalProvenance() const override
  {
    return native_->getOrbitalProvenance();
  }
  std::unique_ptr<SPOSet> makeClone() const override { return std::make_unique<PackedC2RMeasurement>(*this); }

  void evaluateValue(const ParticleSet& particles, int particle, ValueVector& values) override
  {
    assert(values.size() <= selection_.size());
    native_->evaluateValue(particles, particle, packed_values_);
    for (std::size_t i = 0; i < values.size(); ++i)
      values[i] = packed_values_[selection_[i]];
  }

  void evaluateVGL(const ParticleSet& particles,
                   int particle,
                   ValueVector& values,
                   GradVector& gradients,
                   ValueVector& laplacians) override
  {
    assert(values.size() <= selection_.size());
    assert(gradients.size() >= values.size() && laplacians.size() >= values.size());
    native_->evaluateVGL(particles, particle, packed_values_, packed_gradients_, packed_laplacians_);
    for (std::size_t i = 0; i < values.size(); ++i)
    {
      values[i]     = packed_values_[selection_[i]];
      gradients[i]  = packed_gradients_[selection_[i]];
      laplacians[i] = packed_laplacians_[selection_[i]];
    }
  }
};

template<class ST>
class ImaginaryMeasurementSpline final : public SplineR2R<ST>
{
public:
  ImaginaryMeasurementSpline(const SplineR2R<ST>& original,
                             std::size_t count,
                             std::unique_ptr<MultiBsplineBase<ST>> table)
      : SplineR2R<ST>(original.getName() + "::measurement_imaginary",
                      count,
                      original.getPrimitiveLattice(),
                      std::move(table))
  {
    this->HalfG = original.getHalfG();
    this->resizeStorage(count);
  }

  std::unique_ptr<SPOSet> makeClone() const override { return std::make_unique<ImaginaryMeasurementSpline>(*this); }
};

template<class ST>
std::unique_ptr<SPOSet> recoverImaginaryComponents(const SplineR2R<ST>& original,
                                                   const OrbitalProvenance& info,
                                                   const std::vector<std::size_t>& indices)
{
  if (original.isOMPoffload() || indices.empty())
    throw std::runtime_error("1RDM basis: imaginary-component recovery requires a native CPU R2R set");

  const auto& first     = info.functions.at(indices.front());
  const auto first_term = std::find_if(first.expansion.begin(), first.expansion.end(),
                                       [&](const auto& term) { return !info.sources[term.source].conjugated; });
  if (first_term == first.expansion.end())
    throw std::runtime_error("1RDM basis: missing complex source for imaginary recovery");
  const auto& source = info.sources[first_term->source];
  if (!source.fourier_mesh)
    throw std::runtime_error("1RDM basis: source FFT mesh is missing");

  TinyVector<int, 3> mesh;
  std::size_t points = 1;
  for (int d = 0; d < 3; ++d)
  {
    mesh[d] = source.fourier_mesh->at(d);
    if (std::size_t(mesh[d]) > std::numeric_limits<int>::max() / points)
      throw std::runtime_error("1RDM basis: source FFT extent exceeds the supported range");
    points *= mesh[d];
  }

  // Reuse one inverse FFT plan and spline mesh for all missing components in this SPO set.
  Array<std::complex<double>, 3> spectrum(mesh[0], mesh[1], mesh[2]);
  auto plan =
      std::unique_ptr<std::remove_pointer_t<fftw_plan>,
                      decltype(&fftw_destroy_plan)>(fftw_plan_dft_3d(mesh[0], mesh[1], mesh[2],
                                                                     reinterpret_cast<fftw_complex*>(spectrum.data()),
                                                                     reinterpret_cast<fftw_complex*>(spectrum.data()),
                                                                     +1, FFTW_ESTIMATE),
                                                    &fftw_destroy_plan);
  if (!plan)
    throw std::runtime_error("1RDM basis: cannot create the source FFT plan");

  Ugrid grids[3]{};
  BCtype_d boundaries[3]{};
  for (int d = 0; d < 3; ++d)
  {
    grids[d].start      = 0;
    grids[d].end        = 1;
    grids[d].num        = mesh[d];
    boundaries[d].lCode = boundaries[d].rCode = original.getHalfG()[d] ? ANTIPERIODIC : PERIODIC;
  }
  auto table = std::make_unique<MultiBspline<ST>>(grids, boundaries, indices.size());
  std::vector<double> imaginary(points);
  hdf_archive input;
  std::string opened;
  const double two_pi = 2 * std::acos(-1.);

  for (std::size_t slot = 0; slot < indices.size(); ++slot)
  {
    const auto& function = info.functions.at(indices[slot]);
    auto term            = std::find_if(function.expansion.begin(), function.expansion.end(),
                                        [&](const auto& entry) { return !info.sources[entry.source].conjugated; });
    if (term == function.expansion.end())
      throw std::runtime_error("1RDM basis: missing complex source for imaginary recovery");
    const auto& band = info.sources[term->source];
    if (band.fourier_mesh != source.fourier_mesh || !band.reduced_k || band.file.empty())
      throw std::runtime_error("1RDM basis: incompatible or unavailable imaginary-component source");

    if (opened != band.file)
    {
      input.close();
      if (!input.open(band.file, H5F_ACC_RDONLY))
        throw std::runtime_error("1RDM basis: cannot reopen source orbital file " + band.file);
      opened = band.file;
    }

    const auto source_root = band.dataset.substr(0, band.dataset.find("/spin_"));
    std::vector<TinyVector<int, 3>> vectors;
    if (!input.readEntry(vectors, source_root + "/gvectors") &&
        !input.readEntry(vectors, "/electrons/kpoint_0/gvectors"))
      throw std::runtime_error("1RDM basis: cannot read source reciprocal vectors");
    Vector<std::complex<double>> coefficients(vectors.size());
    if (!input.readEntry(coefficients, band.dataset) || coefficients.size() != vectors.size())
      throw std::runtime_error("1RDM basis: cannot read the selected source Fourier coefficients");

    unpack4fftw(coefficients, vectors, mesh, spectrum);
    fftw_execute(plan.get());

    // The real projection stores half the construction phase on the unconjugated source. Restore the full phase
    // before taking the imaginary part.
    const auto phase = 2.0 * term->coefficient;
    for (int ix = 0; ix < mesh[0]; ++ix)
      for (int iy = 0; iy < mesh[1]; ++iy)
        for (int iz = 0; iz < mesh[2]; ++iz)
        {
          const double angle = two_pi *
              (band.reduced_k->at(0) * ix / mesh[0] + band.reduced_k->at(1) * iy / mesh[1] +
               band.reduced_k->at(2) * iz / mesh[2]);
          const std::size_t point = (std::size_t(ix) * mesh[1] + iy) * mesh[2] + iz;
          imaginary[point]        = std::imag(phase * std::polar(1., angle) * spectrum(ix, iy, iz));
        }

    auto single =
        std::unique_ptr<UBspline_3d_d, decltype(&destroy_Bspline)>(create_UBspline_3d_d(grids[0], grids[1], grids[2],
                                                                                        boundaries[0], boundaries[1],
                                                                                        boundaries[2],
                                                                                        imaginary.data()),
                                                                   &destroy_Bspline);
    if (!single)
      throw std::runtime_error("1RDM basis: cannot construct the private imaginary spline");
    MultiBsplineSetter<ST> setter(*table, indices.size());
    setter.setOneSpline(*single, slot);
  }

  return std::make_unique<ImaginaryMeasurementSpline<ST>>(original, indices.size(), std::move(table));
}
#endif

} // namespace


void enableOmittedPartner(SPOSet& component,
                          const orbital_provenance::Function& partner,
                          const OrbitalProvenance& info,
                          const Lattice& lattice)
{
#ifndef QMC_COMPLEX
  if (!component.isOMPoffload())
  {
    if (typeid(component) == typeid(SplineC2R<float>))
    {
      validateCompletedPairCell(partner, info, lattice);
      return static_cast<SplineC2R<float>&>(component).enableLastPairForMeasurement();
    }
    if (typeid(component) == typeid(SplineC2R<double>))
    {
      validateCompletedPairCell(partner, info, lattice);
      return static_cast<SplineC2R<double>&>(component).enableLastPairForMeasurement();
    }
  }
#endif
  throw std::runtime_error("1RDM basis: omitted partner requires a native CPU C2R evaluation object");
}

GaussianImaginaryComponents recoverGaussianImaginaryComponents(const SPOSet& original,
                                                               const OrbitalProvenance& provenance,
                                                               std::size_t offset)
{
  GaussianImaginaryComponents result;
  const auto* localized = nativeSPO<LCAOrbitalSet>(original);
  if (!localized)
    return result;

  using Real = SPOSet::RealType;
  std::map<std::pair<std::string, std::string>, Matrix<Real>> matrices;
  std::vector<const Real*> selected_rows;
  const int columns = localized->getBasisSetSize();
  for (std::size_t i = 0; i < original.getOrbitalSetSize(); ++i)
  {
    const auto& function = provenance.functions[offset + i];
    if (function.storage_index < 0 || function.expansion.size() != 1)
      continue;
    const auto& source = provenance.sources[function.expansion.front().source];
    if (source.format != "gaussian_hdf5" || !source.real_projection)
      continue;

    // Read each imaginary coefficient matrix once, keeping the selected rows in SPO order.
    auto [entry, inserted] = matrices.try_emplace({source.file, source.imaginary_dataset});
    auto& coefficients     = entry->second;
    if (inserted)
    {
      hdf_archive archive;
      if (!archive.open(source.file, H5F_ACC_RDONLY) || !archive.readEntry(coefficients, source.imaginary_dataset))
        throw std::runtime_error("1RDM Gaussian source: unable to read " + source.file + ":" +
                                 source.imaginary_dataset);
    }

    if (source.row < 0 || source.row >= coefficients.rows() || columns != coefficients.cols())
      throw std::runtime_error("1RDM Gaussian source: imaginary coefficient matrix does not match the selected AO row");
    const Real* row = coefficients[source.row];
    if (std::any_of(row, row + columns, [](Real value) { return value != 0; }))
    {
      result.indices.push_back(i);
      selected_rows.push_back(row);
    }
  }

  // Only nonzero imaginary rows need auxiliary SPOs.
  if (!selected_rows.empty())
  {
    auto auxiliary =
        std::make_unique<LCAOrbitalSet>(original.getName() + "_imaginary_measurement",
                                        std::unique_ptr<LCAOrbitalSet::basis_type>(localized->myBasisSet->makeClone()),
                                        selected_rows.size(), false, false);
    for (std::size_t i = 0; i < selected_rows.size(); ++i)
      std::copy_n(selected_rows[i], columns, (*auxiliary->C)[i]);
    auxiliary->finalizeConstruction();
    result.functions = std::move(auxiliary);
  }
  return result;
}

std::unique_ptr<SPOSet> recoverImaginaryMeasurementComponents(const SPOSet& original,
                                                              const OrbitalProvenance& info,
                                                              const std::vector<std::size_t>& indices)
{
#ifndef QMC_COMPLEX
  if (const auto* spline = nativeSPO<SplineR2R<float>>(original))
    return recoverImaginaryComponents(*spline, info, indices);
  if (const auto* spline = nativeSPO<SplineR2R<double>>(original))
    return recoverImaginaryComponents(*spline, info, indices);
#endif
  throw std::runtime_error("1RDM basis: unavailable independent component requires native CPU R2R source recovery");
}


bool needsIndependentImaginaryComponent(const SPOSet& original, const OrbitalProvenance& info, std::size_t index)
{
#ifndef QMC_COMPLEX
  const bool r2r       = nativeSPO<SplineR2R<float>>(original) || nativeSPO<SplineR2R<double>>(original);
  const bool c2r       = nativeSPO<SplineC2R<float>>(original) || nativeSPO<SplineC2R<double>>(original);
  const auto& function = info.functions.at(index);
  if ((!r2r && !c2r) || function.complex_valued || function.spinor || function.storage_index < 0 ||
      function.expansion.size() != 2)
    return false;

  const auto first = std::find_if(function.expansion.begin(), function.expansion.end(),
                                  [&](const auto& term) { return !info.sources[term.source].conjugated; });
  if (first == function.expansion.end())
    return false;
  const auto& source = info.sources[first->source];
  if (source.format != "eshdf_plane_wave" || !source.reduced_k || !source.norm_per_volume ||
      !source.square_per_volume || *source.norm_per_volume <= 0)
    return false;

  for (int d = 0; d < 3; ++d)
  {
    const double value = 2 * source.reduced_k->at(d);
    if (!orbital_provenance::finite(value) || std::abs(value) > std::numeric_limits<int>::max())
      throw std::runtime_error("1RDM basis: unsupported source translation sector");
    if (std::abs(value - std::round(value)) > 1e-8)
      return false;
  }

  // Strict inequality in |<phi^2>| <= <|phi|^2> establishes a second independent component.
  if (std::abs(std::abs(*source.square_per_volume) - *source.norm_per_volume) > 1e-10 * *source.norm_per_volume)
    return true;

  // A periodic-part spline times a nonzero Bloch phase need not preserve a
  // real-up-to-phase Fourier construction between mesh nodes. Its stored
  // second component is available without coefficient duplication.
  if (c2r && std::any_of(source.reduced_k->begin(), source.reduced_k->end(), [](double value) { return value != 0; }))
    return true;

  // Near equality can hide a small independent component. Check the Fourier pairs directly.
  if (!source.fourier_mesh || source.file.empty())
    throw std::runtime_error("1RDM basis: source coefficients are required to establish a single real component");
  hdf_archive input;
  if (!input.open(source.file, H5F_ACC_RDONLY))
    throw std::runtime_error("1RDM basis: cannot reopen source for real-component classification");

  const auto root = source.dataset.substr(0, source.dataset.find("/spin_"));
  std::vector<TinyVector<int, 3>> vectors;
  if (!input.readEntry(vectors, root + "/gvectors") && !input.readEntry(vectors, "/electrons/kpoint_0/gvectors"))
    throw std::runtime_error("1RDM basis: missing reciprocal vectors for real-component classification");
  Vector<std::complex<double>> coefficients(vectors.size());
  if (!input.readEntry(coefficients, source.dataset) || coefficients.size() != vectors.size())
    throw std::runtime_error("1RDM basis: missing Fourier coefficients for real-component classification");
  return !sourceIsRealUpToPhase(vectors, coefficients, *source.fourier_mesh, *source.reduced_k);
#endif
  return false;
}


std::unique_ptr<SPOSet> makePackedC2RMeasurementComponents(const SPOSet& original,
                                                           const OrbitalProvenance& info,
                                                           const std::vector<std::size_t>& indices,
                                                           std::size_t native_count)
{
#ifndef QMC_COMPLEX
  if (const auto* spline = nativeSPO<SplineC2R<float>>(original))
    return std::make_unique<PackedC2RMeasurement<float>>(*spline, info, indices, native_count);
  if (const auto* spline = nativeSPO<SplineC2R<double>>(original))
    return std::make_unique<PackedC2RMeasurement<double>>(*spline, info, indices, native_count);
#endif
  return nullptr;
}

void validateNativeConstruction(const SPOSet& functions, const Lattice& lattice)
{
  if (const auto* composite = dynamic_cast<const CompositeSPOSet<QMCTraits::ValueType>*>(&functions))
  {
    for (const auto& component : composite->components)
      validateNativeConstruction(*component, lattice);
    return;
  }

  if (const auto* rotated = dynamic_cast<const RotatedSPOs*>(&functions))
    return validateNativeConstruction(*rotated->Phi_, lattice);
#ifdef QMC_COMPLEX
  if (const auto* spinor = dynamic_cast<const SpinorSet*>(&functions))
  {
    validateNativeConstruction(spinor->getUpComponent(), lattice);
    validateNativeConstruction(spinor->getDownComponent(), lattice);
    return;
  }
#endif

  if (const auto* localized = nativeSPO<LCAOrbitalSet>(functions); localized && periodic(lattice) &&
      localized->myBasisSet && !localized->myBasisSet->sourceGaussianIsUnperiodized() &&
      localized->myBasisSet->getSourceGaussianFunctions())
    gaussianTwist(*localized->myBasisSet, lattice);
}

std::vector<Norm> deriveNativeNormalization(const SPOSet& functions, const Lattice& lattice)
{
  if (functions.getOrbitalSetSize() <= 0)
    throw std::runtime_error("1RDM source normalization: empty orbital set");
  if (periodic(lattice))
    orbital_provenance::volume(cellOf(lattice));

  // Use recorded norms when they cover the entire set and match the integration domain.
  if (auto info = functions.getOrbitalProvenance())
  {
    info->validate(functions.getOrbitalSetSize());
    if (std::all_of(info->functions.begin(), info->functions.end(),
                    [](const auto& function) { return bool(function.normalization.squared_norm); }))
    {
      std::vector<Norm> result;
      for (const auto& function : info->functions)
      {
        validateDomain(function.normalization, lattice);
        result.push_back(function.normalization);
      }
      return result;
    }
  }

  // Otherwise recover norms in native SPO order, descending through wrappers before inspecting coefficients.
  if (const auto* composite = dynamic_cast<const CompositeSPOSet<QMCTraits::ValueType>*>(&functions))
  {
    std::vector<Norm> result;
    for (const auto& component : composite->components)
    {
      auto norms = deriveNativeNormalization(*component, lattice);
      result.insert(result.end(), norms.begin(), norms.end());
    }
    return result;
  }

  if (const auto* rotated = dynamic_cast<const RotatedSPOs*>(&functions))
    return deriveNativeNormalization(*rotated->Phi_, lattice); // Current functions, never the saved pre-rotation copy.
#ifdef QMC_COMPLEX
  if (const auto* spinor = dynamic_cast<const SpinorSet*>(&functions))
  {
    auto result     = deriveNativeNormalization(spinor->getUpComponent(), lattice);
    const auto down = deriveNativeNormalization(spinor->getDownComponent(), lattice);
    if (result.size() != down.size())
      throw std::runtime_error("1RDM source normalization: spinor component sizes differ");
    for (std::size_t i = 0; i < result.size(); ++i)
    {
      *result[i].squared_norm += *down[i].squared_norm;
      result[i].derivation = "sum of component source norms under normalized spin-circle measure";
      validateDomain(result[i], lattice);
    }
    return result;
  }
#endif

#ifdef QMC_COMPLEX
  if (const auto* spline = nativeSPO<SplineC2C<float>>(functions))
    return splineNorms(*spline, lattice, 2);
  if (const auto* spline = nativeSPO<SplineC2C<double>>(functions))
    return splineNorms(*spline, lattice, 2);
#else
  if (const auto* spline = nativeSPO<SplineR2R<float>>(functions))
    return splineNorms(*spline, lattice, 1);
  if (const auto* spline = nativeSPO<SplineR2R<double>>(functions))
    return splineNorms(*spline, lattice, 1);
#endif

  if (const auto* localized = nativeSPO<LCAOrbitalSet>(functions))
    return gaussianNorms(*localized, lattice);

  throw std::runtime_error("1RDM source normalization unavailable for " + functions.getClassName());
}
} // namespace qmcplusplus::orbital_source
