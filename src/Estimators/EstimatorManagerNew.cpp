//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
//
// Copyright (c) 2025 QMCPACK developers.
//
// File developed by: Peter W. Doak, doakpw@ornl.gov, Oak Ridge National Laboratory
//
// File refactored from: EstimatorManagerBase.cpp
//////////////////////////////////////////////////////////////////////////////////////

#include <cassert>
#include <sstream>
#include <fstream>
#include <array>
#include <type_traits>
#include <functional>
#include <numeric>
#include <algorithm>
#include <variant>
#include <cstdint>
#include <limits>
#include <set>
#include "CPU/math.hpp"

#include "EstimatorManagerNew.h"
#include "EstimatorInputDelegates.h"
#include "PairCorrelationInput.h"
#include "SpinDensityNew.h"
#include "MomentumDistribution.h"
#include "OneBodyDensityMatrices.h"
#include "SelfHealingOverlap.h"
#include "MagnetizationDensity.h"
#include "PerParticleHamiltonianLogger.h"
#include "EnergyDensityEstimator.h"
#include "QMCHamiltonians/QMCHamiltonian.h"
#include "Message/Communicate.h"
#include "Message/CommOperators.h"
#include <Pools/PooledData.h>
#include "Estimators/StructureFactorEstimator.h"
#include "PairCorrelationEstimator.h"
#include "Estimators/LocalEnergyEstimator.h"
#include "Estimators/LocalEnergyOnlyEstimator.h"
#include "Estimators/RMCLocalEnergyEstimator.h"
#include "QMCDrivers/SimpleFixedNodeBranch.h"
#include "QMCDrivers/WalkerProperties.h"
#include "Utilities/IteratorUtility.h"
#include "Utilities/TimerManager.h"
#include "Utilities/ModernStringUtils.hpp"
#include "hdf/hdf_archive.h"
#include "OhmmsData/AttributeSet.h"
#include "Estimators/CSEnergyEstimator.h"
#include "type_traits/variant_help.hpp"

//leave it for serialization debug
//#define DEBUG_ESTIMATOR_ARCHIVE

namespace qmcplusplus
{

namespace
{
int scalarHistoryRecords(const std::filesystem::path& path)
{
  std::ifstream input(path, std::ios::binary);
  if (!input)
    return 0;
  input.seekg(0, std::ios::end);
  std::streamoff remaining = input.tellg();
  if (remaining < 0)
    throw std::runtime_error("cannot read scalar output extent");
  std::string tail;
  // Read only the final record, including records wider than one chunk.
  while (remaining > 0)
  {
    const auto count = std::min<std::streamoff>(remaining, 4096);
    remaining -= count;
    std::string block(static_cast<std::size_t>(count), '\0');
    input.seekg(remaining, std::ios::beg);
    input.read(block.data(), static_cast<std::streamsize>(count));
    if (!input)
      throw std::runtime_error("cannot read scalar output history");
    tail.insert(0, block);
    const auto last = tail.find_last_not_of("\r\n \t");
    if (last == std::string::npos)
      continue;
    const auto newline = tail.rfind('\n', last);
    if (newline == std::string::npos && remaining > 0)
      continue;
    const auto first = newline == std::string::npos ? 0 : newline + 1;
    std::istringstream fields(tail.substr(first, last - first + 1));
    fields >> std::ws;
    if (fields.peek() == '#')
      return 0;
    long long index = -1;
    if (!(fields >> index) || index < 0 || index >= std::numeric_limits<int>::max())
      throw std::runtime_error("scalar output record index exceeds supported range");
    return static_cast<int>(index + 1);
  }
  return 0;
}

bool ordinaryGroupName(const std::string& name)
{
  return !name.empty() && name != "." && name != ".." && name.find('/') == std::string::npos &&
      name.find('\0') == std::string::npos;
}
// MPI rank counts fit in signed int. Summing 32-bit limbs in uint64_t cannot
// overflow, even if summing the original uint64_t counters would wrap.
static_assert(std::numeric_limits<int>::max() <= std::numeric_limits<std::uint32_t>::max());
void validateScalarStorage(const ScalarEstimatorBase& estimator, std::size_t available)
{
  if (estimator.FirstIndex < 0 || estimator.size() < 0 || static_cast<std::size_t>(estimator.FirstIndex) > available ||
      static_cast<std::size_t>(estimator.size()) > available - estimator.FirstIndex)
    throw std::runtime_error("EstimatorManagerNew: crowd scalar payload lies outside the rank record");
}

void encodeCounters(const std::uint64_t* values, std::size_t count, std::uint64_t* limbs)
{
  constexpr std::uint64_t mask = std::numeric_limits<std::uint32_t>::max();
  for (std::size_t i = 0; i < count; ++i)
  {
    limbs[2 * i]     = values[i] & mask;
    limbs[2 * i + 1] = values[i] >> 32;
  }
}

bool decodeCounterSums(const std::uint64_t* limbs, std::size_t count, std::uint64_t* values)
{
  constexpr std::uint64_t mask = std::numeric_limits<std::uint32_t>::max();
  bool valid                   = true;
  for (std::size_t i = 0; i < count; ++i)
  {
    const auto high = limbs[2 * i + 1] + (limbs[2 * i] >> 32);
    valid           = valid && high <= mask;
    values[i]       = (high << 32) | (limbs[2 * i] & mask);
  }
  return valid;
}
} // namespace

using SPOMap = SPOSet::SPOMap;

EstimatorManagerNew::EstimatorManagerNew(const QMCHamiltonian& ham, Communicate& c)
    : RecordCount(0), my_comm_(c), max4ascii(8), FieldWidth(20)
{
  app_log() << " Legacy constructor adding a default LocalEnergyEstimator for the MainEstimator " << std::endl;
  max4ascii = ham.sizeOfObservables() + 3;
  addMainEstimator(std::make_unique<LocalEnergyEstimator>(ham, true));
}

int EstimatorManagerNew::addEstOperator(std::unique_ptr<OperatorEstBase> estimator)
{
  if (!estimator || !ordinaryGroupName(estimator->getMyName()))
    throw UniformCommunicateError("EstimatorManagerNew: an operator requires a nonempty ordinary HDF name");
  for (const auto& existing : operator_ests_)
    if (existing->getMyName() == estimator->getMyName())
      throw UniformCommunicateError("EstimatorManagerNew: duplicate operator name " + estimator->getMyName());
  operator_ests_.push_back(std::move(estimator));
  return operator_ests_.size() - 1;
}

void EstimatorManagerNew::validateOperatorNames() const
{
  std::set<std::string> names;
  for (const auto& name : BlockAverages.Names)
    names.insert(name.substr(0, name.find('/')));
  names.insert(BlockProperties.Names.begin(), BlockProperties.Names.end());
  for (const auto& estimator : operator_ests_)
    if (!ordinaryGroupName(estimator->getMyName()) || !names.insert(estimator->getMyName()).second)
      throw UniformCommunicateError("EstimatorManagerNew: invalid, duplicate or scalar-colliding operator name " +
                                    estimator->getMyName());
}

bool EstimatorManagerNew::areThereListeners() const
{
  return std::any_of(operator_ests_.begin(), operator_ests_.end(),
                     [](auto& oper_est) { return oper_est->isListenerRequired(); });
}

template<class EstInputType, typename... Args>
bool EstimatorManagerNew::createEstimator(EstimatorInput& input, Args&&... args)
{
  if (has<EstInputType>(input))
  {
    addEstOperator(std::make_unique<typename EstInputType::Consumer>(std::move(std::get<EstInputType>(input)),
                                                                     std::forward<Args>(args)...));
    return true;
  }
  else
    return false;
}

template<class EstInputType, typename... Args>
bool EstimatorManagerNew::createScalarEstimator(ScalarEstimatorInput& input, Args&&... args)
{
  if (has<EstInputType>(input))
  {
    auto estimator = std::make_unique<typename EstInputType::Consumer>(std::move(std::get<EstInputType>(input)),
                                                                       std::forward<Args>(args)...);
    if (estimator->isMainEstimator())
      addMainEstimator(std::move(estimator));
    else
      scalar_ests_.push_back(std::move(estimator));
    return true;
  }
  else
    return false;
}

namespace
{
std::optional<Tensor<OperatorEstBase::Real, 3>> findPrimitiveCell(const TrialWaveFunction& wavefunction)
{
  std::optional<Tensor<OperatorEstBase::Real, 3>> cell;
  for (const auto& [name, spo] : wavefunction.getSPOMap())
    if (const auto provenance = spo->getOrbitalProvenance())
      for (const auto& source : provenance->sources)
        if (source.format == "eshdf_plane_wave" && source.defining_cell)
        {
          Tensor<OperatorEstBase::Real, 3> candidate;
          std::copy(source.defining_cell->begin(), source.defining_cell->end(), candidate.begin());
          if (cell && *cell != candidate)
            return std::nullopt;
          cell = candidate;
        }
  return cell;
}

std::optional<Tensor<int, 3>> getTiling(const Tensor<OperatorEstBase::Real, 3>& primitive, const Lattice& simulation)
{
  if (simulation.SuperCellEnum != SUPERCELL_BULK || !qmcplusplus::isfinite(det(primitive)) || det(primitive) == 0)
    return std::nullopt;
  const auto transform = dot(simulation.R, inverse(primitive));
  Tensor<int, 3> tiling;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
    {
      const auto value   = transform(i, j);
      const auto rounded = std::round(value);
      if (!qmcplusplus::isfinite(value) || std::abs(value - rounded) > 1e-6 ||
          std::abs(rounded) > std::numeric_limits<int>::max())
        return std::nullopt;
      tiling(i, j) = static_cast<int>(rounded);
    }
  return tiling;
}

void validateTarget(const std::string& name,
                    const std::string& target,
                    const ParticleSet& pset,
                    const ParticleSetPool::PoolType& pset_pool)
{
  if (target != pset.getName())
    throw UniformCommunicateError(name + ": target must be the measured ParticleSet " + pset.getName());
  const auto pooled = pset_pool.find(target);
  if (pooled == pset_pool.end() || pooled->second->isSpinor() != pset.isSpinor() ||
      pooled->second->groups() != pset.groups() || pooled->second->getTotalNum() != pset.getTotalNum() ||
      pooled->second->getSpeciesSet().speciesName != pset.getSpeciesSet().speciesName)
    throw UniformCommunicateError(name + ": pool metadata differs from the measured ParticleSet");
  for (int species = 0; species < pset.groups(); ++species)
    if (pooled->second->groupsize(species) != pset.groupsize(species))
      throw UniformCommunicateError(name + ": pool species populations differ from the measured ParticleSet");
}
} // namespace

void EstimatorManagerNew::constructEstimators(EstimatorManagerInput&& emi,
                                              const ParticleSet& pset,
                                              const TrialWaveFunction& twf,
                                              const QMCHamiltonian& H,
                                              const PSPool& pset_pool)
{
  // Validate names before expensive basis/grid construction and before opening output.
  std::set<std::string> names;
  for (const auto& estimator : operator_ests_)
    names.insert(estimator->getMyName());
  for (const auto& input : emi.get_estimator_inputs())
  {
    const auto name = std::visit(
        [](const auto& value) -> std::string {
          if constexpr (std::is_same_v<std::decay_t<decltype(value)>, std::monostate>)
            throw UniformCommunicateError("EstimatorManagerNew: uninitialized operator input");
          else
            return value.get_name();
        },
        input);

    if (const auto* energy = std::get_if<EnergyDensityInput>(&input))
      validateTarget(name, energy->get_dynamic(), pset, pset_pool);
    else if (const auto* structure = std::get_if<StructureFactorInput>(&input))
      validateTarget(name, structure->get_target(), pset, pset_pool);

    if (!ordinaryGroupName(name) || !names.insert(name).second)
      throw UniformCommunicateError("EstimatorManagerNew: invalid or duplicate operator name " + name);
  }
  for (auto& est_input : emi.get_estimator_inputs())
    if (!(createEstimator<SpinDensityInput>(est_input, pset) ||
          createEstimator<MomentumDistributionInput>(est_input, pset) ||
          createEstimator<SelfHealingOverlapInput>(est_input, twf) ||
          createEstimator<OneBodyDensityMatricesInput>(est_input, pset.getLattice(), pset.getSpeciesSet(),
                                                       twf.getSPOMap(), pset, &my_comm_) ||
          createEstimator<MagnetizationDensityInput>(est_input, pset) ||
          createEstimator<PerParticleHamiltonianLoggerInput>(est_input, my_comm_.rank()) ||
          createEstimator<EnergyDensityInput>(est_input, pset_pool, H) ||
          createEstimator<StructureFactorInput>(est_input, pset_pool) ||
          // Estimators are preferred not modifying pset, twf, H during the constructor call
          // PairCorrelation ported from legacy adds a distance table (DT) in pset.
          // Thus, we remove const, namely altering pset.
          // A potential clean solution is to create the needed DT inside the estimator
          // if pset doesn't have one already. In this way, there will be no side effect
          // when PairCorrelation is not used in the next QMC driver section.
          createEstimator<PairCorrelationInput>(est_input, pset_pool, const_cast<ParticleSet&>(pset))))
      throw UniformCommunicateError(std::string(error_tag_) +
                                    "cannot construct an estimator from estimator input object.");

  const auto primitive_cell = operator_ests_.empty() ? std::nullopt : findPrimitiveCell(twf);
  const auto tiling         = primitive_cell ? getTiling(*primitive_cell, pset.getLattice()) : std::nullopt;
  for (auto& estimator : operator_ests_)
  {
    estimator->setOutputParticles(pset);
    estimator->setOutputNames(twf.getName(), H.getName());
    if (tiling)
      estimator->setOutputTiling(*tiling, *primitive_cell);
  }

  for (auto& scalar_input : emi.get_scalar_estimator_inputs())
    if (!(createScalarEstimator<LocalEnergyInput>(scalar_input, H) ||
          createScalarEstimator<CSLocalEnergyInput>(scalar_input, H) ||
          createScalarEstimator<RMCLocalEnergyInput>(scalar_input, H)))
      throw UniformCommunicateError(std::string(error_tag_) +
                                    "cannot construct a scalar estimator from scalar estimator input object.");

  if (main_estimator_ == nullptr)
  {
    app_log() << "  Adding a default LocalEnergyEstimator for the MainEstimator " << std::endl;
    max4ascii = H.sizeOfObservables() + 3;
    addMainEstimator(std::make_unique<LocalEnergyEstimator>(H, true));
  }

  makeConfigReport(app_log());
}

EstimatorManagerNew::~EstimatorManagerNew() = default;

/** reset names of the properties
 *
 * \todo this should be in in constructor object shouldn't be reused
 * Warning this is different from some "resets" in the code, it does not clear the object
 *
 * The number of estimators and their order can vary from the previous state.
 * reinitialized properties before setting up a new BlockAverage data list.
 *
 * The object is still not completely valid.
 *
 */
void EstimatorManagerNew::reset()
{
  BlockProperties.clear();
  //It's essential that this one is first, other code assumes weightInd always == 0
  weightInd = BlockProperties.add("BlockWeight");
  assert(weightInd == 0);
  cpuInd         = BlockProperties.add("BlockCPU");
  acceptRatioInd = BlockProperties.add("AcceptRatio");
  BlockAverages.clear(); //cleaup the records
  // Side effect of this is that BlockAverages becomes size to number of scalar values tracked by all the
  // scalar estimators
  main_estimator_->add2Record(BlockAverages);
  for (int i = 0; i < scalar_ests_.size(); i++)
    scalar_ests_[i]->add2Record(BlockAverages);
  // possibly redundant variable
  max4ascii  = BlockAverages.size();
  FieldWidth = 20;
  validateOperatorNames();
}

void EstimatorManagerNew::makeConfigReport(std::ostream& os) const
{
  os << "EstimatorManager setup for this section:\n"
     << "  Main Estimator:  " << main_estimator_->getSubTypeStr() << '\n';
  if (scalar_ests_.size() > 0)
  {
    os << "  ScalarEstimators:\n";
    for (auto& scalar_est : scalar_ests_)
      os << "    " << scalar_est->getSubTypeStr() << '\n';
  }
  if (operator_ests_.size() > 0)
  {
    os << "  General Estimators:\n";
    for (auto& est : operator_ests_)
      os << "    " << est->getMyType() << "  (" << est->getMyName() << ")\n";
  }
}

void EstimatorManagerNew::addHeader(std::ostream& o)
{
  o.setf(std::ios::scientific, std::ios::floatfield);
  o.setf(std::ios::left, std::ios::adjustfield);
  o.precision(10);
  for (int i = 0; i < BlockAverages.size(); i++)
    FieldWidth = std::max(FieldWidth, BlockAverages.Names[i].size() + 2);
  for (int i = 0; i < BlockProperties.size(); i++)
    FieldWidth = std::max(FieldWidth, BlockProperties.Names[i].size() + 2);
  int maxobjs = std::min(BlockAverages.size(), max4ascii);
  o << "#   index    ";
  for (int i = 0; i < maxobjs; i++)
    o << std::setw(FieldWidth) << BlockAverages.Names[i];
  for (int i = 0; i < BlockProperties.size(); i++)
    o << std::setw(FieldWidth) << BlockProperties.Names[i];
  o << std::endl;
  o.setf(std::ios::right, std::ios::adjustfield);
}

/// \todo clean up this method its a mess
void EstimatorManagerNew::startDriverRun(const std::string& root_name, bool append, std::string_view method)
{
  if (root_name.empty())
    throw UniformCommunicateError("EstimatorManagerNew: output root name must be nonempty");
  stopDriverRun();
  reset();
  RecordCount = 0;
  qmc_method_ = method;
  qmc_sections_.assign(operator_ests_.size(), -1);
  energyAccumulator.clear();
  varAccumulator.clear();
  BlockAverages.setValues(0.0);
  AverageCache.resize(BlockAverages.size());
  AverageCache = 0;
  PropertyCache.resize(BlockProperties.size());
  PropertyCache = 0.0;
  // Now Estimatormanager New is actually valid i.e. in the state you would expect after the constructor.
  // Until the put is dropped this isn't feasible to fix.
#if defined(DEBUG_ESTIMATOR_ARCHIVE)
  if (!DebugArchive)
  {
    const std::string fname = root_name + ".p" + zeroPadInteger(my_comm_.rank(), 3) + ".scalar.dat";
    DebugArchive            = std::make_unique<std::ofstream>(fname);
    if (*DebugArchive)
      addHeader(*DebugArchive);
    else
      app_warning() << "Could not open estimator debug archive " << fname << '\n';
  }
#endif
  std::string io_error;
  if (my_comm_.rank() == 0)
    try
    {
      openOutputFiles(root_name, append);
    }
    catch (const std::exception& error)
    {
      io_error = error.what();
      stopDriverRun();
    }
  bool opened = io_error.empty();
  my_comm_.bcast(opened);
  if (!opened)
  {
    my_comm_.bcast(io_error);
    throw UniformCommunicateError("EstimatorManagerNew: " + io_error);
  }
  my_comm_.bcast(RecordCount);
}

void EstimatorManagerNew::openOutputFiles(const std::string& root_name, bool append)
{
  const std::filesystem::path scalar_path = root_name + ".scalar.dat";
  const std::filesystem::path stat_path   = root_name + ".stat.h5";
  const bool continuing                   = append && std::filesystem::exists(stat_path);
  const bool scalar_header =
      !continuing || !std::filesystem::exists(scalar_path) || std::filesystem::file_size(scalar_path) == 0;
  Archive = std::make_unique<std::ofstream>(scalar_path, continuing ? std::ios::app : std::ios::out);
  if (!*Archive)
    throw std::runtime_error("cannot open scalar output " + scalar_path.string());
  if (scalar_header)
    addHeader(*Archive);
  else
    *Archive << std::scientific << std::right << std::setprecision(10);

  h5desc.clear();
  h_file            = std::make_unique<hdf_archive>();
  const bool opened = continuing ? h_file->open(stat_path, H5F_ACC_RDWR) : h_file->create(stat_path);
  if (!opened)
    throw std::runtime_error("cannot open HDF output " + stat_path.string());
  main_estimator_->registerObservables(h5desc, *h_file);
  for (auto& estimator : scalar_ests_)
    estimator->registerObservables(h5desc, *h_file);
  for (auto& estimator : operator_ests_)
    estimator->registerOperatorEstimator(*h_file);

  if (!continuing)
    return;
  if (h5desc.empty())
    RecordCount = scalarHistoryRecords(scalar_path);
  for (auto& descriptor : h5desc)
  {
    const auto records = descriptor.resume(*h_file);
    if (records > std::numeric_limits<int>::max())
      throw std::runtime_error("existing output history exceeds supported record count");
    RecordCount = std::max(RecordCount, static_cast<int>(records));
  }
  for (auto& estimator : operator_ests_)
    estimator->resumeOutput(*h_file);
}

void EstimatorManagerNew::stopDriverRun()
{
  h5desc.clear();
  h_file.reset();
  Archive.reset();
  DebugArchive.reset();
}

void EstimatorManagerNew::startBlock(int steps)
{
  block_timer_.restart();
  for (auto& op_est : operator_ests_)
    op_est->startBlock(steps);
}

void EstimatorManagerNew::stopBlock(unsigned long accept, unsigned long reject, FullPrecRealType block_weight)
{
  /* Need a redesign of how accept, reject and block_weight are handled from driver to this manager.
   * DMC needs to add non-local move counters.
   * also need to add num_samples which differs from block_weight
   */
  //take block averages and update properties per block
  PropertyCache[weightInd] = block_weight;
  makeBlockAverages(accept, reject);
  reduceOperatorEstimators();
  writeOperatorEstimators();
  // This is an entry point for rank level estimators to do one last
  // thing before being zerod
  for (auto& op_est : operator_ests_)
    op_est->stopBlock();
  zeroOperatorEstimators();
  // intentionally put after all the estimator I/O
  PropertyCache[cpuInd] = block_timer_.elapsed();
  writeScalarH5();
  RecordCount++;
}

void EstimatorManagerNew::collectMainEstimators(const RefVector<ScalarEstimatorBase>& main_estimators)
{
  for (const ScalarEstimatorBase& est : main_estimators)
    validateScalarStorage(est, AverageCache.size());
  AverageCache = 0.0;
  for (ScalarEstimatorBase& est : main_estimators)
    est.addAccumulated(AverageCache.begin());
}

void EstimatorManagerNew::collectScalarEstimators(const std::vector<RefVector<ScalarEstimatorBase>>& crowd_scalar_ests)
{
  for (const auto& crowd : crowd_scalar_ests)
  {
    if (crowd.size() != scalar_ests_.size())
      throw std::runtime_error("EstimatorManagerNew: crowd scalar estimator layout differs from rank layout");
    for (const ScalarEstimatorBase& estimator : crowd)
      validateScalarStorage(estimator, AverageCache.size());
  }
  for (std::size_t estimator = 0; estimator < scalar_ests_.size(); ++estimator)
    for (const auto& crowd : crowd_scalar_ests)
      crowd[estimator].get().addAccumulated(AverageCache.begin());
}

void EstimatorManagerNew::collectOperatorEstimators(std::vector<RefVector<OperatorEstBase>>& crowds)
{
  // Validate the complete layout before modifying any rank or crowd accumulator.
  for (const auto& crowd : crowds)
  {
    if (crowd.size() != operator_ests_.size())
      throw std::runtime_error("EstimatorManagerNew: crowd operator count differs from rank layout");
    for (std::size_t i = 0; i < operator_ests_.size(); ++i)
      if (crowd[i].get().getMyName() != operator_ests_[i]->getMyName() ||
          crowd[i].get().getMyType() != operator_ests_[i]->getMyType() ||
          crowd[i].get().getFullDataSize() != operator_ests_[i]->getFullDataSize() ||
          crowd[i].get().getCounterDataSize() != operator_ests_[i]->getCounterDataSize())
        throw std::runtime_error("EstimatorManagerNew: crowd operator configuration differs from rank layout");
  }
  crowd_operator_refs_.reserve(crowds.size());
  for (std::size_t estimator = 0; estimator < operator_ests_.size(); ++estimator)
  {
    crowd_operator_refs_.clear();
    for (const auto& crowd : crowds)
      crowd_operator_refs_.emplace_back(crowd[estimator]);
    operator_ests_[estimator]->collect(crowd_operator_refs_);
    operator_ests_[estimator]->zero(crowd_operator_refs_);
  }
  crowd_operator_refs_.clear();
}

void EstimatorManagerNew::reduceBlockData()
{
  //Transfer FullPrecisionRead data
  const size_t n1 = AverageCache.size();
  const size_t n2 = n1 + PropertyCache.size();

  // This is a hack but it needs to be the correct size

  scalar_reduce_buffer_.resize(n2);
  auto& reduce_buffer = scalar_reduce_buffer_;
  {
    auto cur = reduce_buffer.begin();
    copy(AverageCache.begin(), AverageCache.end(), cur);
    copy(PropertyCache.begin(), PropertyCache.end(), cur + n1);
  }

  my_comm_.reduce_in_place(reduce_buffer.data(), reduce_buffer.size());
  bool valid_weight = true;
  if (my_comm_.rank() == 0)
    valid_weight = qmcplusplus::isfinite(reduce_buffer[n1 + weightInd]) && reduce_buffer[n1 + weightInd] > 0;
  my_comm_.bcast(valid_weight);
  if (!valid_weight)
    throw UniformCommunicateError("EstimatorManagerNew: block has no finite positive global walker weight");
  if (my_comm_.rank() == 0)
  {
    auto cur = reduce_buffer.begin();
    copy(cur, cur + n1, AverageCache.begin());
    copy(cur + n1, cur + n2, PropertyCache.begin());
    const FullPrecRealType invTotWgt = 1.0 / PropertyCache[weightInd];
    AverageCache *= invTotWgt;
    //do not weight weightInd i.e. its index 0!
    for (int i = 1; i < PropertyCache.size(); i++)
      PropertyCache[i] *= invTotWgt;
  }
}

void EstimatorManagerNew::makeBlockAverages(unsigned long accepts, unsigned long rejects)
{
  const std::array<std::uint64_t, 2> local{{accepts, rejects}};
  TinyVector<std::uint64_t, 4> limbs;
  encodeCounters(local.data(), local.size(), limbs.data());
  my_comm_.allreduce(limbs);
  std::array<std::uint64_t, 2> total;
  if (!decodeCounterSums(limbs.data(), total.size(), total.data()))
    throw UniformCommunicateError("EstimatorManagerNew: global acceptance counter exceeds uint64 range");

  reduceBlockData();
  const FullPrecRealType attempts = FullPrecRealType(total[0]) + FullPrecRealType(total[1]);
  // A measured block may contain no attempted moves. Its acceptance is defined as zero.
  PropertyCache[acceptRatioInd] = attempts > 0 ? FullPrecRealType(total[0]) / attempts : 0;

  //add the block average to summarize
  energyAccumulator(AverageCache[0]);
  varAccumulator(AverageCache[1]);
}

void EstimatorManagerNew::writeScalarH5()
{
  //Do not assume h_file is valid
  if (h_file)
  {
    for (int o = 0; o < h5desc.size(); ++o)
      // cheating here, remove SquaredAverageCache from API
      h5desc[o].write(AverageCache.data(), *h_file);
    h_file->flush();
  }

  if (Archive)
  {
    *Archive << std::setw(10) << RecordCount;
    int maxobjs = std::min(BlockAverages.size(), max4ascii);
    for (int j = 0; j < maxobjs; j++)
      *Archive << std::setw(FieldWidth) << AverageCache[j];
    for (int j = 0; j < PropertyCache.size(); j++)
      *Archive << std::setw(FieldWidth) << PropertyCache[j];
    *Archive << std::endl;
  }
}

bool EstimatorManagerNew::reduceOperatorCounters(OperatorEstBase& estimator)
{
  const std::size_t counter_count = estimator.getCounterDataSize();
  if (counter_count == 0)
    return true;
  if (counter_count > static_cast<std::size_t>(std::numeric_limits<int>::max()) / 2)
    throw std::runtime_error("EstimatorManagerNew: counter payload exceeds MPI count capacity");
  counter_send_buffer_.resize(counter_count);
  counter_recv_buffer_.resize(counter_count);
  estimator.packCounters(counter_send_buffer_);
  if (counter_send_buffer_.size() != counter_count)
    throw std::runtime_error("EstimatorManagerNew: counter serialized size mismatch");
  counter_send_limbs_.resize(2 * counter_count);
  counter_recv_limbs_.resize(2 * counter_count);
  encodeCounters(counter_send_buffer_.data(), counter_count, counter_send_limbs_.data());
  my_comm_.reduce(counter_send_limbs_.data(), counter_recv_limbs_.data(), 2 * counter_count, 0);
  if (my_comm_.rank() == 0)
  {
    if (!decodeCounterSums(counter_recv_limbs_.data(), counter_count, counter_recv_buffer_.data()))
      return false;
    estimator.unpackCounters(counter_recv_buffer_);
  }
  return true;
}

void EstimatorManagerNew::reduceOperatorEstimators()
{
  if (operator_ests_.empty())
    return;
  static auto& timer = createGlobalTimer("OperatorEstimatorReduction", timer_level_fine);
  ScopedTimer measured(timer);
  reduced_operator_weights_.resize(operator_ests_.size());
  int status = 0; // root bits: invalid statistical weight, overflowing integral count
  for (std::size_t iop = 0; iop < operator_ests_.size(); ++iop)
  {
    auto& estimator = *operator_ests_[iop];
    if (!reduceOperatorCounters(estimator))
      status |= 2;

    const std::size_t payload_size = estimator.getFullDataSize();
    // Diagnostics without statistical payloads do not participate in weighted reduction.
    if (payload_size == 0)
    {
      reduced_operator_weights_[iop] = 0;
      continue;
    }
    if (payload_size >= static_cast<std::size_t>(std::numeric_limits<int>::max()))
      throw std::runtime_error("EstimatorManagerNew: operator payload exceeds MPI count capacity");
    const std::size_t size = payload_size + 1;
    operator_send_buffer_.clear();
    operator_send_buffer_.reserve(size);
    estimator.packData(operator_send_buffer_);
    auto weight = estimator.get_walkers_weight();
    operator_send_buffer_.add(weight);
    if (operator_send_buffer_.size() != size)
      throw std::runtime_error("EstimatorManagerNew: operator serialized size does not match its declared size");
    operator_recv_buffer_.resize(size);
    my_comm_.reduce(operator_send_buffer_.data(), operator_recv_buffer_.data(), size, 0);
    if (my_comm_.rank() == 0)
    {
      estimator.unpackData(operator_recv_buffer_);
      operator_recv_buffer_.get(reduced_operator_weights_[iop]);
      const auto reduced_weight = reduced_operator_weights_[iop];
      if (!qmcplusplus::isfinite(reduced_weight) || reduced_weight <= 0)
        status |= 1;
    }
  }
  // Complete every reduction before reporting an error, so all ranks take the same path.
  my_comm_.bcast(status);
  if (status & 2)
    throw UniformCommunicateError("EstimatorManagerNew: additive counter sum exceeds uint64 range");
  if (status & 1)
    throw UniformCommunicateError("EstimatorManagerNew: operator block has no finite positive global walker weight");
  if (my_comm_.rank() == 0)
    for (std::size_t iop = 0; iop < operator_ests_.size(); ++iop)
      if (reduced_operator_weights_[iop] > 0)
        operator_ests_[iop]->normalize(1.0 / reduced_operator_weights_[iop]);
}

void EstimatorManagerNew::writeOperatorEstimators()
{
  static auto& timer = createGlobalTimer("OperatorEstimatorHDFWrite", timer_level_fine);
  ScopedTimer measured(timer);
  if (my_comm_.rank() == 0)
  {
    if (h_file)
    {
      for (std::size_t index = 0; index < operator_ests_.size(); ++index)
      {
        auto& estimator = *operator_ests_[index];
        estimator.write(*h_file);
        if (!qmc_method_.empty())
          writeQMCMethod(*h_file, estimator.getMyName(), qmc_sections_[index]);
      }
      h_file->flush();
    }
  }
}

void EstimatorManagerNew::writeQMCMethod(hdf_archive& file, const std::string& estimator_name, int& section) const
{
  const auto metadata = hdf_path(estimator_name) / "output_metadata";
  if (!file.is_group(metadata.string()))
    return;
  if (section < 0)
  {
    file.push(metadata);
    const bool has_sections = file.is_group("qmc_sections");
    std::vector<std::string> method;
    if (has_sections)
      file.read(method, "qmc_method");
    const bool same_method = method.empty() || method.front() == qmc_method_;
    // Keep the label variable length because a continued series can span methods.
    file.write(std::vector<std::string>{same_method ? qmc_method_ : "mixed"}, "qmc_method");
    file.push("qmc_sections", true);
    int count = 0;
    if (has_sections)
      file.read(count, "count");
    section = count;
    if (count > 0)
    {
      std::string previous_method;
      int previous_end           = -1;
      const std::string previous = std::to_string(count - 1);
      file.read(previous_method, previous + "/method");
      file.read(previous_end, previous + "/block_end");
      if (previous_method == qmc_method_ && previous_end == RecordCount)
        --section;
    }
    if (section == count)
    {
      file.write(count + 1, "count");
      file.push(std::to_string(section), true);
      file.write(qmc_method_, "method");
      file.write(RecordCount, "block_start");
      file.pop();
    }
    file.pop();
    file.pop();
  }
  file.push(metadata / "qmc_sections" / std::to_string(section));
  file.write(RecordCount + 1, "block_end");
  file.pop();
}

void EstimatorManagerNew::zeroOperatorEstimators()
{
  for (auto& op_est : operator_ests_)
    op_est->zero();
}

void EstimatorManagerNew::getApproximateEnergyVariance(FullPrecRealType& e, FullPrecRealType& var)
{
  FullPrecRealType tmp[3];
  tmp[0] = energyAccumulator.count();
  tmp[1] = energyAccumulator.result();
  tmp[2] = varAccumulator.result();
  my_comm_.bcast(tmp, 3);
  if (tmp[0] <= 0)
    throw UniformCommunicateError("EstimatorManagerNew: no measured blocks for energy summary");
  e   = tmp[1] / tmp[0];
  var = tmp[2] / tmp[0] - e * e;
}

void EstimatorManagerNew::addMainEstimator(std::unique_ptr<ScalarEstimatorBase>&& estimator)
{
  if (main_estimator_ != nullptr)
    app_log() << "  EstimatorManagerNew replaced its main estimator with " << estimator->getSubTypeStr()
              << " estimator." << std::endl;
  main_estimator_ = std::move(estimator);
}

int EstimatorManagerNew::addScalarEstimator(std::unique_ptr<ScalarEstimatorBase>&& estimator)
{
  scalar_ests_.push_back(std::move(estimator));
  return scalar_ests_.size() - 1;
}

} // namespace qmcplusplus
