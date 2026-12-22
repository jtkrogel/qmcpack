//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
// Copyright (c) 2026 QMCPACK developers.
//////////////////////////////////////////////////////////////////////////////////////
#include "OneBodyDensityMatrixSourceNormalization.h"
#include "OneBodyDensityMatrixSourceNorms.h"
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
    if (periodic(lattice) || !localized->myBasisSet || !localized->myBasisSet->sourceGaussianIsUnperiodized())
      throw std::runtime_error("1RDM source normalization: a periodic Gaussian sum requires a periodic AO metric");
    const auto atomic = localized->myBasisSet->getSourceGaussianFunctions();
    if (!atomic) throw std::runtime_error("1RDM source normalization: Gaussian AO construction is unavailable");
    gaussian_metric::MolecularMetric metric(*atomic);
    if (metric.size() != localized->getBasisSetSize())
      throw std::runtime_error("1RDM source normalization: Gaussian AO metric extent differs from coefficient basis");
    std::vector<Norm> result;
    std::vector<QMCTraits::ValueType> coefficients(metric.size());
    for (int orbital = 0; orbital < localized->getOrbitalSetSize(); ++orbital)
    {
      double norm;
      if (localized->isIdentity()) norm = metric(orbital,orbital);
      else
      {
        if (!localized->C || localized->C->rows() <= orbital || localized->C->cols() != metric.size())
          throw std::runtime_error("1RDM source normalization: incomplete Gaussian MO coefficients");
        for (std::size_t a = 0; a < metric.size(); ++a) coefficients[a] = (*localized->C)(orbital,a);
        norm = metric.squaredNorm(coefficients);
      }
      result.push_back({norm,Domain::all_space,{},
          "analytic Gaussian source AO metric C^dagger S_AO C before native radial interpolation/cutoff"});
    }
    return result;
  }
  throw std::runtime_error("1RDM source normalization unavailable for " + functions.getClassName());
}
} // namespace qmcplusplus::obdm_source
