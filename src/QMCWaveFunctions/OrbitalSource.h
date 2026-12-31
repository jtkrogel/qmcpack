//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
// Copyright (c) 2026 QMCPACK developers.
//////////////////////////////////////////////////////////////////////////////////////
#ifndef QMCPLUSPLUS_ORBITAL_SOURCE_H
#define QMCPLUSPLUS_ORBITAL_SOURCE_H
#include "QMCWaveFunctions/SPOSet.h"
#include <optional>

namespace qmcplusplus::orbital_source
{
/// Return the common ES-HDF primitive cell if the available source records agree.
std::optional<Lattice::Tensor_t> findPrimitiveCell(const SPOSet::SPOMap& sposets);

// Validate known phase/frame construction errors independently of normalization
// mode. Numerical norm replacement cannot repair the selected orbital identity.
void validateNativeConstruction(const SPOSet& functions, const Lattice& lattice);

/// Enable an already stored imaginary contributor on a private CPU spline clone.
/// Equal real and imaginary norms require a commensurate translation sector.
void enableOmittedPartner(SPOSet& component,
                          const orbital_provenance::Function& partner,
                          const OrbitalProvenance& info,
                          const Lattice& lattice);

// Resolve single-component eligibility from source coefficient conjugation, not
// just nearly equal norm and square moments.
bool needsIndependentImaginaryComponent(const SPOSet& original, const OrbitalProvenance& info, std::size_t index);

// For C2R, emit the original channels and appended imaginary helpers in one
// native evaluation, sharing the existing complex coefficient table.
std::unique_ptr<SPOSet> makePackedC2RMeasurementComponents(const SPOSet& original,
                                                           const OrbitalProvenance& info,
                                                           const std::vector<std::size_t>& indices,
                                                           std::size_t native_count);

// Rebuild only missing imaginary measurement channels from accessible source
// coefficients at the original mesh/phase. Trial evaluation is unchanged.
struct GaussianImaginaryComponents
{
  std::vector<std::size_t> indices;
  std::unique_ptr<SPOSet> functions;
};

GaussianImaginaryComponents recoverGaussianImaginaryComponents(const SPOSet& original,
                                                               const OrbitalProvenance& provenance,
                                                               std::size_t offset);

std::unique_ptr<SPOSet> recoverImaginaryMeasurementComponents(const SPOSet& original,
                                                              const OrbitalProvenance& info,
                                                              const std::vector<std::size_t>& indices);

// Construction-derived norms associated with the supplied computational functions.
// Gaussian records describe the analytic source before image truncation/radial interpolation/cutoff.
// A logical source-basis adapter must request norms after its reconstruction;
// these records do not prescribe undoing a selected rotation or repairing a Gram matrix.
std::vector<orbital_provenance::Normalization> deriveNativeNormalization(const SPOSet& functions,
                                                                         const Lattice& lattice);
} // namespace qmcplusplus::orbital_source
#endif
