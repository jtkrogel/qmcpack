//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
//
// Copyright (c) 2025 QMCPACK developers.
//
// File developed by: Peter Doak, doakpw@ornl.gov, Oak Ridge National Laboratory
//
// File refactored from: OperatorBase.cpp
//////////////////////////////////////////////////////////////////////////////////////

/**@file
 */
#include "Message/Communicate.h"
#include "OperatorEstBase.h"
#include "CPU/math.hpp"
#include "QMCHamiltonians/QMCHamiltonian.h"

namespace qmcplusplus
{
using Real = OperatorEstBase::Real;

OperatorEstBase::OperatorEstBase(DataLocality data_locality, const std::string& name, const std::string& type)
    : data_locality_(data_locality), my_name_(name), my_type_(type), walkers_weight_(0)
{}

OperatorEstBase::OperatorEstBase(const OperatorEstBase& oth)
    : data_locality_(oth.data_locality_), my_name_(oth.my_name_), my_type_(oth.my_type_),
      particle_context_known_(oth.particle_context_known_), particle_is_spinor_(oth.particle_is_spinor_), walkers_weight_(0)
{}

void OperatorEstBase::validateWeights(const RefVector<MCPWalker>& walkers) const
{
  for (const auto& walker : walkers)
    if (!qmcplusplus::isfinite(walker.get().Weight) || walker.get().Weight < 0)
      throw std::runtime_error(my_type_ + ": walker weight must be finite and nonnegative");
}

void OperatorEstBase::collect(const RefVector<OperatorEstBase>& type_erased_operator_estimators)
{
  for (const OperatorEstBase& crowd : type_erased_operator_estimators)
    if (crowd.get_data().size() != data_.size())
      throw std::runtime_error("OperatorEstBase: crowd payload shape differs from rank payload");
  for (OperatorEstBase& crowd_oeb : type_erased_operator_estimators)
  {
    std::transform(data_.begin(), data_.end(), crowd_oeb.get_data().begin(), data_.begin(), std::plus<>{});
    walkers_weight_ += crowd_oeb.walkers_weight_;
  }
}

void OperatorEstBase::zero(RefVector<OperatorEstBase>& type_erased_operator_estimators)
{
  for (OperatorEstBase& crowd_oeb : type_erased_operator_estimators)
    crowd_oeb.zero();
}

void OperatorEstBase::normalize(Real invTotWgt)
{
  for (Real& elem : data_)
    elem *= invTotWgt;
}

void OperatorEstBase::write(hdf_archive& file)
{
  if (h5desc_.empty())
    return;
  for (auto& descriptor : h5desc_)
    descriptor.write(data_.data(), file);
}

void OperatorEstBase::resumeOutput(hdf_archive& file)
{
  for (auto& descriptor : h5desc_)
    descriptor.resume(file);
}

void OperatorEstBase::packData(PooledData<Real>& buffer) const { buffer.add(data_.begin(), data_.end()); }

void OperatorEstBase::unpackData(PooledData<Real>& buffer) { buffer.get(data_.begin(), data_.end()); }

void OperatorEstBase::zero(RefVector<OperatorEstBase>& type_erased_operator_estimators) const
{
  for (OperatorEstBase& crowd_oeb : type_erased_operator_estimators)
    crowd_oeb.zero();
}

void OperatorEstBase::zero()
{
  if (data_locality_ == DataLocality::rank || data_locality_ == DataLocality::crowd)
    std::fill(data_.begin(), data_.end(), 0.0);
  else
    data_.clear();
  walkers_weight_ = 0;
}

} // namespace qmcplusplus
