//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
//
// Copyright (c) 2025 QMCPACK developers.
//
// File developed by: Peter W. Doak, doakpw@ornl.gov, Oak Ridge National Lab
//
// File refactored from: EstimatorManagerBase.h
//////////////////////////////////////////////////////////////////////////////////////

#ifndef QMCPLUSPLUS_ESTIMATORMANAGERNEW_H
#define QMCPLUSPLUS_ESTIMATORMANAGERNEW_H

#include <memory>

#include "Configuration.h"
#include "Utilities/Timer.h"
#include "Pools/PooledData.h"
#include "Message/Communicate.h"
#include "Estimators/ScalarEstimatorBase.h"
#include "OperatorEstBase.h"
#include "Particle/Walker.h"
#include <ParticleSetPool.h>
#include "OhmmsPETE/OhmmsVector.h"
#include "type_traits/template_types.hpp"
#include "EstimatorManagerInput.h"
#include <bitset>

namespace qmcplusplus
{
class QMCHamiltonian;
class hdf_archive;

namespace testing
{
class EstimatorManagerNewTest;
class EstimatorManagerNewTestAccess;
} // namespace testing


/** Manage scalar and operator estimators on one MPI rank.
 *  EstimatorManagerCrowd accumulates walker contributions in crowd-local clones.
 *  At the end of each block the driver collects those contributions here, then
 *  calls stopBlock() to reduce across ranks and write the results on rank zero.
 */
class EstimatorManagerNew
{
public:
  /// This is to deal with vague expression of precision in legacy code. Don't use in new code.
  using QMCT             = QMCTraits;
  using RealType         = QMCTraits::RealType;
  using FullPrecRealType = QMCTraits::FullPrecRealType;
  using MCPWalker        = Walker<QMCT, PtclOnLatticeTraits>;
  using PSPool           = typename ParticleSetPool::PoolType;
  /// default constructor
  EstimatorManagerNew(const QMCHamiltonian& ham, Communicate& comm);
  ///copy constructor, deleted
  EstimatorManagerNew(EstimatorManagerNew& em) = delete;
  ///destructor
  ~EstimatorManagerNew();

  /** Transfer ownership of an operator with a unique ordinary HDF group name.
   *  Returns its index. The manager validates scalar path collisions at run setup.
   */
  int addEstOperator(std::unique_ptr<OperatorEstBase> op_est);

  /** Construct the rank estimators from merged global and section inputs.
   *  The driver supplies the reference particle set, wavefunction and Hamiltonian.
   *  Estimators that select particle sets by name resolve them through pset_pool.
   */
  void constructEstimators(EstimatorManagerInput&& emi,
                           const ParticleSet& pset_primary,
                           const TrialWaveFunction& twf_primary,
                           const QMCHamiltonian& H,
                           const PSPool& pset_pool);

  /// Reset block statistics and create new output files for this QMC method.
  void startDriverRun(const std::string& root_name, const std::string& method = {});

  /** Stop the manager at the end of a driver run().
   * Flush/close files.
   */
  void stopDriverRun();

  /** start  a block
   * @param steps number of steps in a block
   */
  void startBlock(int steps);

  /** Complete the block after collecting all crowds on this rank.
   *  accept and reject count attempted moves by outcome. block_weight is the
   *  sum of walker weights over all measurements on this rank.
   */
  void stopBlock(unsigned long accept, unsigned long reject, FullPrecRealType block_weight);

  /// Start the rank's scalar record with the main estimator from each crowd.
  void collectMainEstimators(const RefVector<ScalarEstimatorBase>& scalar_estimators);

  /// Add the remaining scalar columns to the same record, with scalar_ests indexed by crowd then estimator.
  void collectScalarEstimators(const std::vector<RefVector<ScalarEstimatorBase>>& scalar_ests);

  /// Combine the crowd clones of each operator into its rank estimator and clear the clones.
  void collectOperatorEstimators(std::vector<RefVector<OperatorEstBase>>& op_ests);

  /** get the average of per-block energy and variance of all the blocks
   * Note: this is not weighted average. It can be the same as weighted average only when block weights are identical.
   */
  void getApproximateEnergyVariance(FullPrecRealType& e, FullPrecRealType& var);

  auto& get_AverageCache() { return AverageCache; }

  std::size_t getNumEstimators() { return operator_ests_.size(); }
  std::size_t getNumScalarEstimators() { return scalar_ests_.size(); }

  /** Do any of the instantiated estimators in operator_ests_ listen to per particle hamiltonian values?
   *  Listeners are lambda functions captured from crowd scope estimators and passed to QMCHamiltonian leaders.
   */
  bool areThereListeners() const;

private:
  /// Transfer a matching input to its operator estimator and register the instance.
  template<typename EstInputType, typename... Args>
  bool createEstimator(EstimatorInput& input, Args&&... args);

  /// A matching scalar input either selects the main estimator or adds columns to the record.
  template<typename EstInputType, typename... Args>
  bool createScalarEstimator(ScalarEstimatorInput& input, Args&&... args);

  /** Return a string with information about which estimators estimator manager is holding.
   */
  void makeConfigReport(std::ostream& os) const;

  /** reset the estimator
   */
  void reset();

  /// Register scalar and operator outputs on rank zero.
  void openOutputFiles(const std::string& root_name, const std::string& method);

  /** add an Estimator
   * @param[in]    estimator New Estimator
   * @return       index of newestimator
   */
  int addScalarEstimator(std::unique_ptr<ScalarEstimatorBase>&& estimator);

  /** add an Scalar Estimator marked main.
   *  this drops the previous main estimator if any.
   */
  void addMainEstimator(std::unique_ptr<ScalarEstimatorBase>&& estimator);

  // ///return a pointer to the estimator aname
  // ScalarEstimatorBase* getEstimator(const std::string& a);

  /** reduce accepts and rejects across all ranks
   *  call reduceBlockData
   *  add block averages to the energy and var accumulators
   */
  void makeBlockAverages(unsigned long accept, unsigned long reject);

  /** Does the mpi reduction over the Property and Average caches */
  void reduceBlockData();

  /// write scalars to scalar.dat and h5
  void writeScalarH5();

  /** Reduce one operator at a time so the manager can reuse the same buffers.
   *  Each operator defines the layout through getFullDataSize(), packData() and
   *  unpackData(). The manager supplies the MPI calls and the global weight.
   */
  void reduceOperatorEstimators();
  /// Reduce integral counters separately from weighted observables.
  void reduceOperatorCounters(OperatorEstBase& estimator);
  /** Write OperatorEstimator data to *.stat.h5
   *
   *  Note that OperatorEstimator owns its own observable_helpers
   */
  void writeOperatorEstimators();

  /** OperatorEstimators need to be zeroed out after the block is finished.
   */
  void zeroOperatorEstimators();

  /// Index of the next block in this run.
  int RecordCount;
  ///index for the block weight PropertyCache(weightInd)
  int weightInd;
  ///index for the block cpu PropertyCache(cpuInd)
  int cpuInd;
  ///index for the accept counter PropertyCache(acceptInd)
  int acceptRatioInd;
  ///hdf5 handler
  std::unique_ptr<hdf_archive> h_file;
  ///file handler to write data
  std::unique_ptr<std::ofstream> Archive;
  ///file handler to write data for debugging
  std::unique_ptr<std::ofstream> DebugArchive;
  ///communicator to handle communication
  Communicate& my_comm_;
  /** accumulator for the energy
   *
   * @todo expand it for all the scalar observables to report the final results
   */
  ScalarEstimatorBase::accumulator_type energyAccumulator;
  /** accumulator for the variance **/
  ScalarEstimatorBase::accumulator_type varAccumulator;
  ///cached block averages of the values

  Vector<FullPrecRealType> AverageCache;
  ///cached block averages of properties, e.g. BlockCPU
  Vector<FullPrecRealType> PropertyCache;
  // Reuse scratch storage across blocks. Complex operator data use interleaved real and imaginary parts.
  std::vector<FullPrecRealType> scalar_reduce_buffer_;
  PooledData<FullPrecRealType> operator_send_buffer_;
  PooledData<FullPrecRealType> operator_recv_buffer_;
  std::vector<FullPrecRealType> reduced_operator_weights_;
  OperatorEstBase::Counters counter_send_buffer_;
  OperatorEstBase::Counters counter_recv_buffer_;
  RefVector<OperatorEstBase> crowd_operator_refs_;
  void validateOperatorNames() const;
  ///manager of scalar data
  RecordNamedProperty<FullPrecRealType> BlockAverages;
  ///manager of property data
  RecordNamedProperty<FullPrecRealType> BlockProperties;
  /// main estimator i.e. some version of a local energy estimator.
  UPtr<ScalarEstimatorBase> main_estimator_;
  /// Additional scalar estimators in column order after the main estimator.
  UPtrVector<ScalarEstimatorBase> scalar_ests_;
  /// Descriptors for scalar fields in AverageCache.
  std::vector<ObservableHelper> h5desc;
  /// Rank estimators in the same order as their clones in each crowd.
  UPtrVector<OperatorEstBase> operator_ests_;

  ///block timer
  Timer block_timer_;

  ///number of maximum data for a scalar.dat
  int max4ascii;

  ///add header to an std::ostream
  void addHeader(std::ostream& o);
  size_t FieldWidth;

  static constexpr std::string_view error_tag_{"EstimatorManagerNew "};

  friend class EstimatorManagerCrowd;
  friend class qmcplusplus::testing::EstimatorManagerNewTest;
  friend class qmcplusplus::testing::EstimatorManagerNewTestAccess;
};
} // namespace qmcplusplus
#endif
