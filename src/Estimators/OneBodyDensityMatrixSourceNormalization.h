//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
// Copyright (c) 2026 QMCPACK developers.
//////////////////////////////////////////////////////////////////////////////////////
#ifndef QMCPLUSPLUS_ONE_BODY_DENSITY_MATRIX_SOURCE_NORMALIZATION_H
#define QMCPLUSPLUS_ONE_BODY_DENSITY_MATRIX_SOURCE_NORMALIZATION_H
#include "QMCWaveFunctions/SPOSet.h"
namespace qmcplusplus::obdm_source
{
// Validate known phase/frame construction errors independently of normalization
// mode. Numerical norm replacement cannot repair the selected orbital identity.
void validateNativeConstruction(const SPOSet& functions, const Lattice& lattice);

// Rebuild only missing imaginary measurement channels from accessible source
// coefficients at the original mesh/phase. Trial evaluation is unchanged.
std::unique_ptr<SPOSet> recoverImaginaryMeasurementComponents(const SPOSet& original,
    const OrbitalProvenance& info, const std::vector<std::size_t>& indices);

// Construction-derived norms associated with the supplied computational functions.
// Gaussian records describe the analytic source before image truncation/radial interpolation/cutoff.
// A logical source-basis adapter must request norms after its reconstruction;
// these records do not prescribe undoing a selected rotation or repairing a Gram matrix.
std::vector<orbital_provenance::Normalization> deriveNativeNormalization(const SPOSet& functions,
                                                                        const Lattice& lattice);
}
#endif
