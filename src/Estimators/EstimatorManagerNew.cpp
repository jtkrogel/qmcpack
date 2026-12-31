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
#include <fstream>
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
#include "Particle/Lattice/LatticeAnalyzer.h"
#include "QMCWaveFunctions/OrbitalSource.h"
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
bool ordinaryGroupName(const std::string& name)
{
  return !name.empty() && name != "." && name != ".." && name.find('/') == std::string::npos &&
      name.find('\0') == std::string::npos;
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
  // Each instance owns one top-level HDF group. Instances of the same type can use different names.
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
  // Scalar paths and operator instances share the top level of stat.h5.
  std::set<std::string> names;
  for (const auto& name : BlockAverages.Names)
    names.insert(name.substr(0, name.find('/')));
  names.insert(BlockProperties.Names.begin(), BlockProperties.Names.end());
  for (const auto& estimator : operator_ests_)
    if (names.count(estimator->getMyName()))
      throw UniformCommunicateError("EstimatorManagerNew: operator name conflicts with scalar output " +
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
  for (auto& est_input : emi.get_estimator_inputs())
  {
    // These estimators size their arrays from a named set in the pool. During accumulation they
    // receive the driver's walker particle sets, so species indices and populations must agree.
    if (const auto* energy = std::get_if<EnergyDensityInput>(&est_input))
      validateTarget(energy->get_name(), energy->get_dynamic(), pset, pset_pool);
    else if (const auto* structure = std::get_if<StructureFactorInput>(&est_input))
      validateTarget(structure->get_name(), structure->get_target(), pset, pset_pool);

    if (!(createEstimator<SpinDensityInput>(est_input, pset) ||
          createEstimator<MomentumDistributionInput>(est_input, pset) ||
          createEstimator<SelfHealingOverlapInput>(est_input, twf) ||
          createEstimator<OneBodyDensityMatricesInput>(est_input, pset.getLattice(), pset.getSpeciesSet(),
                                                       twf.getSPOMap(), pset, &my_comm_) ||
          createEstimator<MagnetizationDensityInput>(est_input, pset) ||
          createEstimator<PerParticleHamiltonianLoggerInput>(est_input, my_comm_.rank()) ||
          createEstimator<EnergyDensityInput>(est_input, pset_pool, H) ||
          createEstimator<StructureFactorInput>(est_input, pset_pool) ||
          // PairCorrelation adds its distance tables to the reference ParticleSet so that
          // the walker copies inherit the same table indices.
          createEstimator<PairCorrelationInput>(est_input, pset_pool, const_cast<ParticleSet&>(pset))))
      throw UniformCommunicateError(std::string(error_tag_) +
                                    "cannot construct an estimator from estimator input object.");
  }

  // Resolve the cell information once for all operator outputs. Report the primitive cell
  // only when an integer tiling relates it to the fully periodic simulation cell.
  const auto& lattice       = pset.getLattice();
  const auto primitive_cell = !operator_ests_.empty() && lattice.SuperCellEnum == SUPERCELL_BULK
      ? orbital_source::findPrimitiveCell(twf.getSPOMap())
      : std::nullopt;
  const auto tiling         = primitive_cell ? findTilingMatrix(*primitive_cell, lattice.R, 1e-6) : std::nullopt;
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

/// Rebuild the record layout for the current estimator list. The estimators themselves survive a reset.
void EstimatorManagerNew::reset()
{
  BlockProperties.clear();
  // reduceBlockData preserves the first entry as the unnormalized block weight.
  weightInd = BlockProperties.add("BlockWeight");
  assert(weightInd == 0);
  cpuInd         = BlockProperties.add("BlockCPU");
  acceptRatioInd = BlockProperties.add("AcceptRatio");

  // Each scalar estimator appends its own columns in output order.
  BlockAverages.clear();
  main_estimator_->add2Record(BlockAverages);
  for (int i = 0; i < scalar_ests_.size(); i++)
    scalar_ests_[i]->add2Record(BlockAverages);

  max4ascii  = BlockAverages.size();
  FieldWidth = 20;
  // All scalar column names are now known. Detect collisions before opening either output file.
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

void EstimatorManagerNew::startDriverRun(const std::string& root_name, const std::string& method)
{
  if (root_name.empty())
    throw UniformCommunicateError("EstimatorManagerNew: output root name must be nonempty");

  // A driver can reuse this manager. Release the previous files and descriptors before
  // rebuilding the record layout and starting a fresh set of block statistics.
  stopDriverRun();
  reset();
  RecordCount = 0;
  energyAccumulator.clear();
  varAccumulator.clear();
  BlockAverages.setValues(0.0);
  AverageCache.resize(BlockAverages.size());
  AverageCache = 0;
  PropertyCache.resize(BlockProperties.size());
  PropertyCache = 0.0;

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

  // Only rank zero opens the files. Report any failure to all ranks before starting the run.
  std::string io_error;
  if (my_comm_.rank() == 0)
    try
    {
      openOutputFiles(root_name, method);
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
}

void EstimatorManagerNew::openOutputFiles(const std::string& root_name, const std::string& method)
{
  const std::string scalar_path = root_name + ".scalar.dat";
  Archive                       = std::make_unique<std::ofstream>(scalar_path);
  if (!*Archive)
    throw std::runtime_error("cannot open scalar output " + scalar_path);
  addHeader(*Archive);

  const std::string stat_path = root_name + ".stat.h5";
  h_file                      = std::make_unique<hdf_archive>();
  if (!h_file->create(stat_path))
    throw std::runtime_error("cannot create HDF output " + stat_path);

  // Scalar descriptors index the shared AverageCache. Each operator registers and writes
  // its own datasets because it controls the layout of its accumulated data.
  main_estimator_->registerObservables(h5desc, *h_file);
  for (auto& estimator : scalar_ests_)
    estimator->registerObservables(h5desc, *h_file);
  for (auto& estimator : operator_ests_)
  {
    estimator->registerOperatorEstimator(*h_file);
    // Diagnostics that write outside stat.h5 may have no metadata group.
    const auto metadata = estimator->getMyName() + "/output_metadata";
    if (!method.empty() && h_file->is_group(metadata))
      h_file->write(method, metadata + "/qmc_method");
  }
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
  PropertyCache[weightInd] = block_weight;
  makeBlockAverages(accept, reject);
  reduceOperatorEstimators();
  writeOperatorEstimators();

  // Give rank estimators access to the completed block before clearing their buffers.
  for (auto& op_est : operator_ests_)
    op_est->stopBlock();
  zeroOperatorEstimators();

  // Include operator output in the recorded block time.
  PropertyCache[cpuInd] = block_timer_.elapsed();
  writeScalarH5();
  RecordCount++;
}

void EstimatorManagerNew::collectMainEstimators(const RefVector<ScalarEstimatorBase>& main_estimators)
{
  // The driver collects the main estimator first. Clear the shared record only here.
  // addAccumulated uses each estimator's FirstIndex and clears its crowd accumulators.
  AverageCache = 0.0;
  for (ScalarEstimatorBase& est : main_estimators)
    est.addAccumulated(AverageCache.begin());
}

void EstimatorManagerNew::collectScalarEstimators(const std::vector<RefVector<ScalarEstimatorBase>>& crowd_scalar_ests)
{
  for (std::size_t estimator = 0; estimator < scalar_ests_.size(); ++estimator)
    for (const auto& crowd : crowd_scalar_ests)
    {
      assert(crowd.size() == scalar_ests_.size());
      crowd[estimator].get().addAccumulated(AverageCache.begin());
    }
}

void EstimatorManagerNew::collectOperatorEstimators(std::vector<RefVector<OperatorEstBase>>& crowds)
{
  // Crowd clones retain registration order, including distinct instances of the same type.
  // Gather references at one index so collect() can combine the crowds without copying their arrays.
  crowd_operator_refs_.reserve(crowds.size());
  for (std::size_t estimator = 0; estimator < operator_ests_.size(); ++estimator)
  {
    crowd_operator_refs_.clear();
    for (const auto& crowd : crowds)
    {
      assert(crowd.size() == operator_ests_.size());
      assert(crowd[estimator].get().getMyType() == operator_ests_[estimator]->getMyType());
      crowd_operator_refs_.emplace_back(crowd[estimator]);
    }

    operator_ests_[estimator]->collect(crowd_operator_refs_);
    // Clear the crowd contributions now. The rank estimator keeps its sums for the MPI reduction.
    operator_ests_[estimator]->zero(crowd_operator_refs_);
  }
  crowd_operator_refs_.clear();
}

void EstimatorManagerNew::reduceBlockData()
{
  // Pack averages followed by block properties for one full-precision reduction.
  const size_t n1 = AverageCache.size();
  const size_t n2 = n1 + PropertyCache.size();

  scalar_reduce_buffer_.resize(n2);
  auto& reduce_buffer = scalar_reduce_buffer_;
  {
    auto cur = reduce_buffer.begin();
    copy(AverageCache.begin(), AverageCache.end(), cur);
    copy(PropertyCache.begin(), PropertyCache.end(), cur + n1);
  }

  my_comm_.reduce_in_place(reduce_buffer.data(), reduce_buffer.size());

  // A rank may contribute zero weight. Only rank zero has the global sum, and all ranks
  // must agree to proceed before entering the operator reductions.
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

    // Leave the total weight in slot zero for output.
    for (int i = 1; i < PropertyCache.size(); i++)
      PropertyCache[i] *= invTotWgt;
  }
}

void EstimatorManagerNew::makeBlockAverages(unsigned long accepts, unsigned long rejects)
{
  // Ranks can attempt different numbers of moves. Form the ratio from global counts
  // so each attempted move contributes equally, independent of walker weight.
  TinyVector<std::uint64_t, 2> total(accepts, rejects);
  my_comm_.allreduce(total);

  reduceBlockData();
  const FullPrecRealType attempts = FullPrecRealType(total[0]) + FullPrecRealType(total[1]);
  // A measured block may contain no attempted moves. Its acceptance is defined as zero.
  PropertyCache[acceptRatioInd] = attempts > 0 ? FullPrecRealType(total[0]) / attempts : 0;

  // The run summary assumes the first two columns hold <E> and <E^2>. It weights blocks equally
  // and broadcasts rank zero's results in getApproximateEnergyVariance().
  energyAccumulator(AverageCache[0]);
  varAccumulator(AverageCache[1]);
}

void EstimatorManagerNew::writeScalarH5()
{
  // All ranks reach this point, but only rank zero owns the output files.
  if (h_file)
  {
    for (int o = 0; o < h5desc.size(); ++o)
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

void EstimatorManagerNew::reduceOperatorCounters(OperatorEstBase& estimator)
{
  const std::size_t counter_count = estimator.getCounterDataSize();
  if (counter_count == 0)
    return;
  if (counter_count > static_cast<std::size_t>(std::numeric_limits<int>::max()))
    throw std::runtime_error("EstimatorManagerNew: counter payload exceeds MPI count capacity");

  // Reduce integer counters separately so large sample counts remain exact.
  counter_send_buffer_.resize(counter_count);
  counter_recv_buffer_.resize(counter_count);
  estimator.packCounters(counter_send_buffer_);
  assert(counter_send_buffer_.size() == counter_count);
  my_comm_.reduce(counter_send_buffer_.data(), counter_recv_buffer_.data(), counter_count, 0);
  if (my_comm_.rank() == 0)
    estimator.unpackCounters(counter_recv_buffer_);
}

void EstimatorManagerNew::reduceOperatorEstimators()
{
  if (operator_ests_.empty())
    return;

  static auto& timer = createGlobalTimer("OperatorEstimatorReduction", timer_level_fine);
  ScopedTimer measured(timer);
  reduced_operator_weights_.resize(operator_ests_.size());
  bool valid_weight = true;
  for (std::size_t iop = 0; iop < operator_ests_.size(); ++iop)
  {
    auto& estimator = *operator_ests_[iop];
    // Counter and payload sizes must agree across ranks even when a rank has no walkers.
    // Counters such as EnergyDensity's sample count are independent of the weight below.
    reduceOperatorCounters(estimator);

    const std::size_t payload_size = estimator.getFullDataSize();
    // Diagnostics without statistical payloads do not participate in weighted reduction.
    if (payload_size == 0)
    {
      reduced_operator_weights_[iop] = 0;
      continue;
    }

    if (payload_size >= static_cast<std::size_t>(std::numeric_limits<int>::max()))
      throw std::runtime_error("EstimatorManagerNew: operator payload exceeds MPI count capacity");

    // Append this estimator's weight to its payload so both are reduced in one collective.
    const std::size_t size = payload_size + 1;
    operator_send_buffer_.clear();
    operator_send_buffer_.reserve(size);
    estimator.packData(operator_send_buffer_);
    auto weight = estimator.get_walkers_weight();
    operator_send_buffer_.add(weight);
    assert(operator_send_buffer_.size() == size);

    operator_recv_buffer_.resize(size);
    my_comm_.reduce(operator_send_buffer_.data(), operator_recv_buffer_.data(), size, 0);
    if (my_comm_.rank() == 0)
    {
      // unpackData advances the buffer cursor past the estimator's data to the trailing weight.
      estimator.unpackData(operator_recv_buffer_);
      operator_recv_buffer_.get(reduced_operator_weights_[iop]);
      const auto reduced_weight = reduced_operator_weights_[iop];
      if (!qmcplusplus::isfinite(reduced_weight) || reduced_weight <= 0)
        valid_weight = false;
    }
  }

  // Complete every reduction before reporting an error, so all ranks take the same path.
  my_comm_.bcast(valid_weight);
  if (!valid_weight)
    throw UniformCommunicateError("EstimatorManagerNew: operator block has no finite positive global walker weight");

  // Normalize each measured operator by the weight it accumulated. A zero entry here
  // marks a diagnostic that skipped the weighted reduction.
  if (my_comm_.rank() == 0)
    for (std::size_t iop = 0; iop < operator_ests_.size(); ++iop)
      if (reduced_operator_weights_[iop] > 0)
        operator_ests_[iop]->normalize(1.0 / reduced_operator_weights_[iop]);
}

void EstimatorManagerNew::writeOperatorEstimators()
{
  static auto& timer = createGlobalTimer("OperatorEstimatorHDFWrite", timer_level_fine);
  ScopedTimer measured(timer);

  if (my_comm_.rank() == 0 && h_file)
  {
    for (auto& estimator : operator_ests_)
      estimator->write(*h_file);
    h_file->flush();
  }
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
