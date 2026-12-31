//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
// Copyright (c) 2026 QMCPACK developers.
//////////////////////////////////////////////////////////////////////////////////////
#include "OneBodyDensityMatrixBasis.h"
#include <iterator>
#include <set>

namespace qmcplusplus::obdm
{
BasisConstruction::BasisConstruction(OrbitalProvenance native,
                                     const std::vector<Normalization>& norms,
                                     const std::vector<std::size_t>& selected_axes)
    : native_(std::move(native)),
      logical_(native_),
      rows_(norms.size()),
      roles_(norms.size(), "selected_native_function")
{
  native_.validate(norms.size());
  for (std::size_t i = 0; i < norms.size(); ++i)
  {
    norms[i].validate();
    native_.functions[i].normalization  = norms[i];
    logical_.functions[i].normalization = norms[i];
    rows_[i]                            = {{i, {1, 0}}};
  }

  const auto paired = reconstructPairs(norms, selected_axes);
  for (std::size_t i = 0; i < norms.size(); ++i)
    if (!paired[i])
      reconstructSingle(i, norms[i]);

  // Select matrix axes after reconstruction. An auxiliary contributor can enter a row without becoming an axis.
  if (!selected_axes.empty())
  {
    std::set<std::size_t> distinct;
    auto all_functions = std::move(logical_.functions);
    auto all_rows      = std::move(rows_);
    auto all_roles     = std::move(roles_);
    logical_.functions.clear();
    rows_.clear();
    roles_.clear();

    for (std::size_t index : selected_axes)
    {
      if (!distinct.insert(index).second)
        throw std::invalid_argument("1RDM basis: duplicate selected matrix axis");
      logical_.functions.push_back(all_functions.at(index));
      rows_.push_back(all_rows.at(index));
      roles_.push_back(all_roles.at(index));
    }
  }

  logical_.validate(selected_axes.empty() ? norms.size() : selected_axes.size());
}

std::vector<bool> BasisConstruction::reconstructPairs(const std::vector<Normalization>& norms,
                                                      const std::vector<std::size_t>& selected_axes)
{
  std::vector<bool> used(norms.size(), false);
  for (std::size_t i = 0; i < norms.size(); ++i)
  {
    const auto first = realSource(native_, native_.functions[i]);
    if (used[i] || !first)
      continue;

    for (std::size_t j = i + 1; j < norms.size(); ++j)
    {
      if (used[j])
        continue;
      const auto second = realSource(native_, native_.functions[j]);
      if (!second || first->source != second->source || first->conjugate != second->conjugate ||
          native_.functions[i].sposet != native_.functions[j].sposet ||
          native_.functions[i].storage_index != native_.functions[j].storage_index)
        continue;

      // Reader-produced Re/Im helpers have the same scale, with their source
      // coefficients differing by +/-i. Keep the actual construction phase.
      const Complex minus_i(0, -1);
      const bool imag_second = close(second->coefficient, minus_i * first->coefficient);
      const bool imag_first  = close(second->coefficient, -minus_i * first->coefficient);
      if (!imag_second && !imag_first)
        continue;

      const Complex phase = 2.0 * first->coefficient;
      if (!close(std::norm(phase), 1.0))
        continue;
      if (!norms[i].squared_norm || !norms[j].squared_norm)
        throw std::runtime_error("1RDM basis: real-pair source norms are unavailable");

      const auto selected = [&](std::size_t index) {
        return selected_axes.empty() ||
            std::find(selected_axes.begin(), selected_axes.end(), index) != selected_axes.end();
      };
      if ((*norms[i].squared_norm <= 0 || *norms[j].squared_norm <= 0) && selected(i) && selected(j))
        throw std::runtime_error("1RDM basis: a zero real contributor cannot define two independent orbitals");
      if (norms[i].domain != norms[j].domain || norms[i].cell != norms[j].cell)
        throw std::runtime_error("1RDM basis: real-pair normalization domains differ");

      auto norm = norms[i];
      // |Re(phase*phi)|^2+|Im(phase*phi)|^2=|phi|^2 pointwise.
      // This identity does not assume equal individual helper norms.
      norm.squared_norm = *norms[i].squared_norm + *norms[j].squared_norm;
      norm.derivation   = "source complex function: sum of squared norms of the native real/imaginary contributors";
      norm.validate();

      // Undo the reader phase for the source row and conjugate the same combination for its partner.
      const Complex imaginary(0, imag_second ? 1 : -1);
      rows_[i] = {{i, std::conj(phase)}, {j, imaginary * std::conj(phase)}};
      rows_[j] = {{i, phase}, {j, -imaginary * phase}};
      setLogical(i, first->source, norm, false);
      setLogical(j, first->conjugate, norm, true);
      roles_[i] = "source_orbital";
      roles_[j] = "derived_conjugate";
      used[i] = used[j] = true;
      reconstructed_    = true;
      break;
    }
  }
  return used;
}

void BasisConstruction::reconstructSingle(std::size_t i, const Normalization& native_norm)
{
  const auto& function = native_.functions[i];

  // A direct complex spline can also contain a reader construction phase.
  // Remove that implementation phase, retaining the referenced file band.
  if (function.complex_valued && !function.spinor && function.storage_index >= 0 && function.expansion.size() == 1 &&
      native_.sources[function.expansion.front().source].format == "eshdf_plane_wave")
  {
    const auto& term = function.expansion.front();
    if (std::abs(term.coefficient) == 0)
      throw std::runtime_error("1RDM basis: zero complex spline construction coefficient");

    const Complex inverse = 1.0 / term.coefficient;
    rows_[i]              = {{i, inverse}};
    auto norm             = native_norm;
    if (norm.squared_norm)
      *norm.squared_norm *= std::norm(inverse);
    setLogical(i, term.source, norm, false);
    roles_[i]      = "source_orbital";
    reconstructed_ = reconstructed_ || !close(inverse, {1, 0});
    return;
  }

  const auto source = realSource(native_, function);
  if (!source)
    return;
  const auto& record = native_.sources[source->source];
  const auto& k      = record.reduced_k;
  if (k && std::any_of(k->begin(), k->end(), [](double value) {
        return std::abs(2 * value - std::round(2 * value)) > 1e-8;
      }))
    throw std::runtime_error("1RDM basis: selected complex ES-HDF band is missing its real/imaginary partner; "
                             "additional measurement-component support is required");

  // For a self-conjugate sector a single real component is sufficient only
  // if the source is real up to a global phase. Cauchy-Schwarz equality,
  // |integral(phi^2)|=integral(|phi|^2), determines that phase analytically.
  if (!record.norm_per_volume || !record.square_per_volume || *record.norm_per_volume <= 0)
    throw std::runtime_error("1RDM basis: self-conjugate source phase requires analytic norm and square moments");
  const double magnitude = *record.norm_per_volume;
  if (std::abs(std::abs(*record.square_per_volume) - magnitude) > 1e-10 * magnitude)
    throw std::runtime_error("1RDM basis: the selected self-conjugate complex band has independent real/imaginary "
                             "components but only one native contributor is available");

  const Complex conjugation = std::conj(*record.square_per_volume) / magnitude;
  const Complex denominator = source->coefficient + std::conj(source->coefficient) * conjugation;
  if (std::abs(denominator) < 1e-10)
    throw std::runtime_error("1RDM basis: the stored real contributor vanishes for the requested source orbital");

  const Complex inverse = 1.0 / denominator;
  rows_[i]              = {{i, inverse}};
  auto norm             = native_norm;
  if (norm.squared_norm)
  {
    *norm.squared_norm *= std::norm(inverse);
    norm.derivation =
        "source complex function reconstructed from analytic norm/square moments and one real contributor";
  }
  setLogical(i, source->source, norm, false);
  logical_.functions[i].complex_valued = std::abs(inverse.imag()) > 1e-10;
  roles_[i]                            = "source_orbital";
  reconstructed_                       = reconstructed_ || !close(inverse, {1, 0});
}

std::optional<orbital_provenance::Function> BasisConstruction::independentImaginaryPartner(
    const OrbitalProvenance& native,
    const orbital_provenance::Function& function,
    bool force)
{
  const auto source = realSource(native, function);
  if (!source)
    return {};
  const auto& record = native.sources[source->source];
  if (!record.reduced_k || !record.norm_per_volume || !record.square_per_volume || *record.norm_per_volume <= 0 ||
      std::any_of(record.reduced_k->begin(), record.reduced_k->end(),
                  [](double value) { return std::abs(2 * value - std::round(2 * value)) > 1e-8; }) ||
      (!force &&
       std::abs(std::abs(*record.square_per_volume) - *record.norm_per_volume) <= 1e-10 * *record.norm_per_volume))
    return {};

  // To recover Im(phi), multiply the phi term by -i and the conjugate term by +i.
  auto imaginary                  = function;
  imaginary.local_index           = -1; // a recovered channel, not another selected SPO
  imaginary.measurement_auxiliary = true;
  for (auto& term : imaginary.expansion)
    term.coefficient *= Complex(0, term.source == source->source ? -1 : 1);
  return imaginary;
}

std::optional<orbital_provenance::Function> BasisConstruction::omittedImaginaryPartner(
    const OrbitalProvenance& native,
    const orbital_provenance::Function& last)
{
  const auto source = realSource(native, last);
  if (!source || last.local_index < 0 || last.local_index % 2 != 0)
    return {};
  const auto& k = native.sources[source->source].reduced_k;
  if (!k || std::all_of(k->begin(), k->end(), [](double value) {
        return std::abs(2 * value - std::round(2 * value)) <= 1e-8;
      }))
    return {};

  auto imaginary = last;
  ++imaginary.local_index;
  imaginary.measurement_auxiliary = true;
  for (auto& term : imaginary.expansion)
    term.coefficient *= std::complex<double>(0, term.source == source->source ? -1 : 1);
  imaginary.normalization.derivation =
      "commensurate non-self-conjugate translation sector: imaginary and real helper norms are equal";
  return imaginary;
}

std::vector<BasisConstruction::Term> BasisConstruction::normalizedRow(std::size_t orbital, double output_factor) const
{
  if (!orbital_provenance::finite(output_factor) || output_factor <= 0)
    throw std::invalid_argument("1RDM basis: invalid effective normalization factor");

  // Convert the row from native SPO values to individually normalized contributors.
  auto result = rows_.at(orbital);
  for (auto& term : result)
    term.coefficient *= output_factor / native_.functions[term.contributor].normalization.factor();
  return result;
}

std::optional<BasisConstruction::RealSource> BasisConstruction::realSource(const OrbitalProvenance& native,
                                                                           const orbital_provenance::Function& function)
{
  if (function.complex_valued || function.spinor || function.storage_index < 0 || function.expansion.size() != 2)
    return {};

  const auto* a = &function.expansion[0];
  const auto* b = &function.expansion[1];
  if (native.sources[a->source].conjugated)
    std::swap(a, b);

  const auto& source    = native.sources[a->source];
  const auto& conjugate = native.sources[b->source];
  if ((source.format != "eshdf_plane_wave" && source.format != "gaussian_hdf5") || source.conjugated ||
      !conjugate.conjugated || source.file != conjugate.file || source.dataset != conjugate.dataset ||
      source.spin != conjugate.spin || source.kpoint != conjugate.kpoint || source.band != conjugate.band ||
      source.row != conjugate.row || !close(b->coefficient, std::conj(a->coefficient)))
    return {};
  return RealSource{a->source, b->source, a->coefficient};
}

void BasisConstruction::setLogical(std::size_t i, std::size_t source_index, const Normalization& norm, bool derived)
{
  auto& function          = logical_.functions[i];
  const auto& source      = logical_.sources[source_index];
  function.normalization  = norm;
  function.complex_valued = true;
  function.expansion      = {{source_index, {1, 0}}};

  function.sector         = {};
  if (source.reduced_k && source.defining_cell)
  {
    auto k = *source.reduced_k;
    if (derived)
      for (double& value : k)
        value = -value;
    function.sector = {k, *source.defining_cell};
  }
}

KpointBlockLayout::KpointBlockLayout(const std::vector<orbital_provenance::Function>& functions,
                                     std::size_t element_limit)
{
  if (functions.empty() || functions.size() > std::numeric_limits<int>::max())
    throw std::invalid_argument("1RDM k blocks: empty or unsupported basis size");
  if (!functions.front().sector.reduced_k)
    throw std::runtime_error("1RDM k blocks: a selected function has no definite translation sector");

  cell_ = functions.front().sector.cell;
  orbital_provenance::volume(cell_);

  for (std::size_t index = 0; index < functions.size(); ++index)
  {
    const auto& sector = functions[index].sector;
    sector.validate();
    if (!sector.reduced_k)
      throw std::runtime_error("1RDM k blocks: a selected function has no definite translation sector");
    for (int d = 0; d < 9; ++d)
      if (std::abs(sector.cell[d] - cell_[d]) > 1e-10 * std::max({1., std::abs(cell_[d]), std::abs(sector.cell[d])}))
        throw std::runtime_error("1RDM k blocks: selected functions have different defining cell frames");

    // Report k in [-1/2, 1/2) and compare modulo reciprocal lattice vectors at the zone faces.
    auto k = *sector.reduced_k;
    for (double& value : k)
    {
      value -= std::floor(value + .5);
      if (value == 0)
        value = 0; // Normalize signed zero in written labels.
    }

    auto found = std::find_if(blocks_.begin(), blocks_.end(), [&](const auto& block) {
      for (int d = 0; d < 3; ++d)
      {
        const double difference = k[d] - block.kpoint[d];
        if (std::abs(difference - std::round(difference)) > 1e-8)
          return false;
      }
      return true;
    });
    if (found == blocks_.end())
    {
      blocks_.push_back({k, {}});
      found = std::prev(blocks_.end());
    }
    found->orbital_indices.push_back(static_cast<int>(index));
  }

  // Pack one square per sector. Blocks of different sizes need no padding.
  for (auto& block : blocks_)
  {
    const auto size = block.orbital_indices.size();
    if (size > (element_limit - matrix_elements_) / size)
      throw std::overflow_error("1RDM k blocks: matrix extent exceeds supported element range");
    block.matrix_offset = matrix_elements_;
    matrix_elements_ += size * size;
  }
}
} // namespace qmcplusplus::obdm
