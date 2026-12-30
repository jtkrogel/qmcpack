//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
// Copyright (c) 2026 QMCPACK developers.
//////////////////////////////////////////////////////////////////////////////////////
#ifndef QMCPLUSPLUS_ONE_BODY_DENSITY_MATRIX_BLOCKS_H
#define QMCPLUSPLUS_ONE_BODY_DENSITY_MATRIX_BLOCKS_H

#include "QMCWaveFunctions/OrbitalProvenance.h"
#include <iterator>

namespace qmcplusplus::obdm
{
// These are matrix sectors, not Monte Carlo blocks. Input order is retained
// within each sector; sectors appear in order of their first selected orbital.
// This layout accepts established logical-function sectors. It neither undoes
// rotations nor asserts that the many-body state has translation symmetry.
class KpointBlockLayout
{
public:
  using Position = orbital_provenance::Position;
  using Cell     = orbital_provenance::Cell;
  struct Block
  {
    Position kpoint;
    std::vector<int> orbital_indices;
    std::size_t matrix_offset = 0;
  };

  explicit KpointBlockLayout(const std::vector<orbital_provenance::Function>& functions,
                             std::size_t element_limit = std::numeric_limits<int>::max())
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
    for (auto& block : blocks_)
    {
      const auto size = block.orbital_indices.size();
      if (size > (element_limit - matrix_elements_) / size)
        throw std::overflow_error("1RDM k blocks: matrix extent exceeds supported element range");
      block.matrix_offset = matrix_elements_;
      matrix_elements_ += size * size;
    }
  }
  const Cell& definingCell() const { return cell_; }
  const std::vector<Block>& blocks() const { return blocks_; }
  std::size_t matrixElements() const { return matrix_elements_; }
  bool hasDistinctSectors() const { return blocks_.size() > 1; }

private:
  Cell cell_;
  std::vector<Block> blocks_;
  std::size_t matrix_elements_ = 0;
};
} // namespace qmcplusplus::obdm
#endif
