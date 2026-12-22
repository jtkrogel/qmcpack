//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
// Copyright (c) 2026 QMCPACK developers.
//////////////////////////////////////////////////////////////////////////////////////
#include "OneBodyDensityMatrixSourceNormalization.h"
#include "OneBodyDensityMatrixSourceNorms.h"
#include "PeriodicGaussianMetric.h"
#include "QMCWaveFunctions/CompositeSPOSet.h"
#include "QMCWaveFunctions/RotatedSPOs.h"
#ifdef QMC_COMPLEX
#include "QMCWaveFunctions/SpinorSet.h"
#endif
#include "QMCWaveFunctions/LCAO/LCAOrbitalSet.h"
#include "QMCWaveFunctions/LCAO/GaussianOrbitalMetric.h"
#ifdef QMC_COMPLEX
#include "QMCWaveFunctions/BsplineFactory/SplineC2C.h"
#else
#include "QMCWaveFunctions/BsplineFactory/SplineR2R.h"
#endif

namespace qmcplusplus::obdm_source
{
namespace
{
using Norm = orbital_provenance::Normalization;
using Domain = orbital_provenance::NormDomain;
using Cell = orbital_provenance::Cell;
Cell cellOf(const Lattice& lattice)
{
  Cell result;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) result[3*i+j] = lattice.R(i,j);
  return result;
}
bool closeCell(const Cell& a, const Cell& b)
{
  for (int d = 0; d < 9; ++d)
    if (std::abs(a[d]-b[d]) > 1e-10*std::max({1.,std::abs(a[d]),std::abs(b[d])})) return false;
  return true;
}
bool periodic(const Lattice& lattice)
{
  int count = 0;
  for (int d = 0; d < 3; ++d) count += lattice.BoxBConds[d] != 0;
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
  if ((pbc && (norm.domain != Domain::simulation_cell || !closeCell(norm.cell,cellOf(lattice)))) ||
      (!pbc && norm.domain != Domain::all_space))
    throw std::runtime_error("1RDM source normalization: orbital norm domain differs from the measurement domain");
}
void validateTiling(const Lattice& primitive, const Lattice& simulation)
{
  for (int i = 0; i < 3; ++i)
  {
    QMCTraits::PosType vector;
    for (int d = 0; d < 3; ++d) vector[d] = simulation.R(i,d);
    const auto reduced = primitive.toUnit(vector);
    for (int d = 0; d < 3; ++d)
      if (!orbital_provenance::finite(reduced[d]) || std::abs(reduced[d]-std::round(reduced[d])) > 1e-8)
        throw std::runtime_error("1RDM source normalization: spline cell is not commensurate with simulation cell");
  }
}
orbital_provenance::Position gaussianTwist(const LCAOrbitalSet::basis_type& basis, const Lattice& lattice)
{
  const auto data = basis.getSourceGaussianPeriodicImages();
  if (!data || data->empty() || basis.sourceGaussianIsUnperiodized())
    throw std::runtime_error("1RDM source normalization: periodic Gaussian image construction is unavailable");
  const auto k = data->front().cartesian_k;
  const double geometry_tolerance = std::max(1e-10,32.*std::numeric_limits<QMCTraits::RealType>::epsilon());
  if (!orbital_provenance::finite(k))
    throw std::runtime_error("1RDM source normalization: nonfinite Gaussian Cartesian twist");
#ifndef QMC_COMPLEX
  // Native real Gaussian evaluation does not apply the non-Gamma nearest-image
  // correction. Do not claim that it represents the intended Bloch functions.
  for (int i = 0; i < 3; ++i)
  {
    double angle = 0;
    for (int d = 0; d < 3; ++d) angle += k[d]*lattice.R(i,d);
    if (!orbital_provenance::finite(angle) || std::abs(std::remainder(angle,2*std::acos(-1.))) > 1e-10)
      throw std::runtime_error("1RDM source normalization: native real non-Gamma Gaussian Bloch phases are unsupported");
  }
#endif
  for (const auto& images : *data)
  {
    std::size_t expected = 1;
    for (int d = 0; d < 3; ++d)
    {
      if (!orbital_provenance::finite(images.cartesian_k[d]) ||
          std::abs(images.cartesian_k[d]-k[d]) > 1e-12 || images.counts[d] < 0 ||
          std::size_t(images.counts[d])+1 > images.phases.size()/expected)
        throw std::runtime_error("1RDM source normalization: inconsistent Gaussian image counts or species twists");
      expected *= std::size_t(images.counts[d])+1;
    }
    if (expected != images.phases.size() || expected != images.displacements.size())
      throw std::runtime_error("1RDM source normalization: Gaussian periodic table extent differs from image counts");
    std::size_t index = 0;
    for (int i = 0; i <= images.counts[0]; ++i)
      for (int j = 0; j <= images.counts[1]; ++j)
        for (int l = 0; l <= images.counts[2]; ++l, ++index)
        {
          const std::array<int,3> n{((i%2)*2-1)*((i+1)/2),
                                    ((j%2)*2-1)*((j+1)/2),
                                    ((l%2)*2-1)*((l+1)/2)};
          double angle = 0;
          for (int d = 0; d < 3; ++d)
          {
            const double translation = n[0]*lattice.R(0,d)+n[1]*lattice.R(1,d)+n[2]*lattice.R(2,d);
            if (!orbital_provenance::finite(translation) || !orbital_provenance::finite(images.displacements[index][d]) ||
                std::abs(images.displacements[index][d]-translation) > geometry_tolerance*std::max(1.,std::abs(translation)))
              throw std::runtime_error("1RDM source normalization: Gaussian image frame differs from simulation cell");
            angle += k[d]*translation;
          }
          const auto phase = images.phases[index];
          if (!orbital_provenance::finite(angle) || !orbital_provenance::finite(phase.real()) || !orbital_provenance::finite(phase.imag()) ||
              std::abs(phase-std::polar(1.,angle)) > geometry_tolerance)
            throw std::runtime_error("1RDM source normalization: Gaussian image phases differ from positive Bloch convention");
        }
  }
  return k;
}
template<class Spline>
std::vector<Norm> splineNorms(const Spline& spline, const Lattice& lattice, int components)
{
  if (!periodic(lattice))
    throw std::runtime_error("1RDM source normalization: periodic splines do not define an all-space OBC norm");
  validateTiling(spline.getPrimitiveLattice(),lattice);
  const auto& tables = spline.getCoefficientTable();
  const auto& offsets = tables.getBlockOffsets();
  if (offsets.size() != tables.getNumBlocks()+1 || offsets.front() != 0 ||
      offsets.back()/components < spline.getOrbitalSetSize())
    throw std::runtime_error("1RDM source normalization: inconsistent spline block coverage");
  std::vector<Norm> result(spline.getOrbitalSetSize());
  for (std::size_t block = 0; block < tables.getNumBlocks(); ++block)
  {
    if (offsets[block]%components || offsets[block+1]%components || offsets[block+1] < offsets[block])
      throw std::runtime_error("1RDM source normalization: spline block splits a complex coefficient pair");
    const auto first = offsets[block]/components;
    const auto last = std::min<std::size_t>(offsets[block+1]/components,result.size());
    if (first >= last) continue;
    const auto& table = tables.getBlock(block);
    const auto& half = spline.getHalfG();
    const std::array<bool,3> anti{components==1 && half[0]!=0,components==1 && half[1]!=0,components==1 && half[2]!=0};
    const auto values = cubicSplineSquaredNorms(table.coefs,
        {table.x_grid.num,table.y_grid.num,table.z_grid.num},
        {std::size_t(table.x_stride),std::size_t(table.y_stride),std::size_t(table.z_stride)},
        last-first,components,anti,lattice.Volume);
    for (std::size_t i = first; i < last; ++i)
      result[i] = {values[i-first],Domain::simulation_cell,cellOf(lattice),
                   "analytic mass contraction of current stored cubic-spline coefficients"};
  }
  return result;
}
} // namespace

void validateNativeConstruction(const SPOSet& functions, const Lattice& lattice)
{
  if (const auto* composite = dynamic_cast<const CompositeSPOSet<QMCTraits::ValueType>*>(&functions))
  {
    for (const auto& component : composite->components) validateNativeConstruction(*component,lattice);
    return;
  }
  if (const auto* rotated = dynamic_cast<const RotatedSPOs*>(&functions))
    return validateNativeConstruction(*rotated->Phi_,lattice);
#ifdef QMC_COMPLEX
  if (const auto* spinor = dynamic_cast<const SpinorSet*>(&functions))
  {
    validateNativeConstruction(spinor->getUpComponent(),lattice);
    validateNativeConstruction(spinor->getDownComponent(),lattice);
    return;
  }
#endif
  if (const auto* localized = dynamic_cast<const LCAOrbitalSet*>(&functions);
      localized && typeid(functions)==typeid(LCAOrbitalSet) && periodic(lattice) && localized->myBasisSet &&
      !localized->myBasisSet->sourceGaussianIsUnperiodized() && localized->myBasisSet->getSourceGaussianFunctions())
    gaussianTwist(*localized->myBasisSet,lattice);
}

std::vector<Norm> deriveNativeNormalization(const SPOSet& functions, const Lattice& lattice)
{
  if (functions.getOrbitalSetSize() <= 0)
    throw std::runtime_error("1RDM source normalization: empty orbital set");
  if (periodic(lattice)) orbital_provenance::volume(cellOf(lattice));
  if (auto info = functions.getOrbitalProvenance())
  {
    info->validate(functions.getOrbitalSetSize());
    if (std::all_of(info->functions.begin(),info->functions.end(),
                    [](const auto& function){return bool(function.normalization.squared_norm);}))
    {
      std::vector<Norm> result;
      for (const auto& function : info->functions)
      {
        validateDomain(function.normalization,lattice);
        result.push_back(function.normalization);
      }
      return result;
    }
  }
  if (const auto* composite = dynamic_cast<const CompositeSPOSet<QMCTraits::ValueType>*>(&functions))
  {
    std::vector<Norm> result;
    for (const auto& component : composite->components)
    {
      auto norms = deriveNativeNormalization(*component,lattice);
      result.insert(result.end(),norms.begin(),norms.end());
    }
    return result;
  }
  if (const auto* rotated = dynamic_cast<const RotatedSPOs*>(&functions))
    return deriveNativeNormalization(*rotated->Phi_,lattice); // Current functions, never the saved pre-rotation copy.
#ifdef QMC_COMPLEX
  if (const auto* spinor = dynamic_cast<const SpinorSet*>(&functions))
  {
    auto result = deriveNativeNormalization(spinor->getUpComponent(),lattice);
    const auto down = deriveNativeNormalization(spinor->getDownComponent(),lattice);
    if (result.size() != down.size()) throw std::runtime_error("1RDM source normalization: spinor component sizes differ");
    for (std::size_t i = 0; i < result.size(); ++i)
    {
      *result[i].squared_norm += *down[i].squared_norm;
      result[i].derivation = "sum of component source norms under normalized spin-circle measure";
      validateDomain(result[i],lattice);
    }
    return result;
  }
#endif
#ifdef QMC_COMPLEX
  if (const auto* spline = dynamic_cast<const SplineC2C<float>*>(&functions); spline && typeid(functions)==typeid(SplineC2C<float>)) return splineNorms(*spline,lattice,2);
  if (const auto* spline = dynamic_cast<const SplineC2C<double>*>(&functions); spline && typeid(functions)==typeid(SplineC2C<double>)) return splineNorms(*spline,lattice,2);
#else
  if (const auto* spline = dynamic_cast<const SplineR2R<float>*>(&functions); spline && typeid(functions)==typeid(SplineR2R<float>)) return splineNorms(*spline,lattice,1);
  if (const auto* spline = dynamic_cast<const SplineR2R<double>*>(&functions); spline && typeid(functions)==typeid(SplineR2R<double>)) return splineNorms(*spline,lattice,1);
#endif
  if (const auto* localized = dynamic_cast<const LCAOrbitalSet*>(&functions); localized && typeid(functions)==typeid(LCAOrbitalSet))
  {
    const bool pbc = periodic(lattice);
    if (!localized->myBasisSet || (!pbc && !localized->myBasisSet->sourceGaussianIsUnperiodized()))
      throw std::runtime_error("1RDM source normalization: Gaussian construction does not match the boundary domain");
    const auto atomic = localized->myBasisSet->getSourceGaussianFunctions();
    if (!atomic) throw std::runtime_error("1RDM source normalization: Gaussian AO construction is unavailable");
    auto contract = [&](const auto& metric)
    {
      if (metric.size() != localized->getBasisSetSize())
        throw std::runtime_error("1RDM source normalization: Gaussian AO metric extent differs from coefficient basis");
      std::vector<Norm> result;
      std::vector<QMCTraits::ValueType> coefficients(metric.size());
      for (int orbital = 0; orbital < localized->getOrbitalSetSize(); ++orbital)
      {
        double norm;
        if (localized->isIdentity()) norm = std::real(metric(orbital,orbital));
        else
        {
          if (!localized->C || localized->C->rows() <= orbital || localized->C->cols() != metric.size())
            throw std::runtime_error("1RDM source normalization: incomplete Gaussian MO coefficients");
          for (std::size_t a = 0; a < metric.size(); ++a) coefficients[a] = (*localized->C)(orbital,a);
          norm = metric.squaredNorm(coefficients);
        }
        result.push_back({norm,pbc ? Domain::simulation_cell : Domain::all_space,pbc ? cellOf(lattice) : Cell{},
          pbc ? "analytic source Bloch Gaussian C^dagger S_AO(k) C before native image truncation/radial interpolation/cutoff"
              : "analytic Gaussian source AO metric C^dagger S_AO C before native radial interpolation/cutoff"});
      }
      return result;
    };
    if (pbc)
      return contract(PeriodicGaussianMetric(*atomic,cellOf(lattice),gaussianTwist(*localized->myBasisSet,lattice)));
    auto result = contract(gaussian_metric::MolecularMetric(*atomic));
    return result;
  }
  throw std::runtime_error("1RDM source normalization unavailable for " + functions.getClassName());
}
} // namespace qmcplusplus::obdm_source
