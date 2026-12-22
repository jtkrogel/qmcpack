//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
//
// Copyright (c) 2024 QMCPACK developers.
//
// File developed by: Peter Doak, doakpw@ornl.gov, Oak Ridge National Laboratory
//
// File created by: Peter Doak, doakpw@ornl.gov, Oak Ridge National Laboratory
//////////////////////////////////////////////////////////////////////////////////////


#ifndef QMCPLUSPLUS_ESTIMATORMANAGERNEWTEST_HPP
#define QMCPLUSPLUS_ESTIMATORMANAGERNEWTEST_HPP

#include "Estimators/EstimatorManagerNew.h"
#include "Estimators/tests/FakeEstimator.h"
#include <array>

class Communicate;

namespace qmcplusplus
{
namespace testing
{

/** Testing class breaking EstimatorManagerNew encapsultation
 *
 *  Wraps and does tests on EstimatorManagerNew
 */
class EstimatorManagerNewTest
{
public:
  using QMCT = QMCTraits;

  EstimatorManagerNewTest(const QMCHamiltonian& ham, Communicate& comm, int ranks);
  /** Quickly add main scalar samples using FakeEstimator mock estimator. */
  void fakeMainScalarSamples();
  /** Quickly add scalar samples using FakeEstimator mock estimator. */
  void fakeScalarSamplesAndCollect();
  /** Quickly add scalar samples using FakeOperatorEstimator mock estimator. */
  void fakeSomeOperatorEstimatorSamples(int rank);
  /** call private EMB method and collect EMBTs estimators_ as main_estimators*/
  void collectMainEstimators();
  /** call private EMB method and colelct EMBTs estimators_ */
  void collectScalarEstimators();
  /** reduce the OperatorEstimators onto the EstimatorManagerNew copy. */
  void collectOperatorEstimators();
  /** for mpi test (it's trivial for 1 rank)
   *
   * only used by test_manager_mpi.cpp so implemented there.
   */
  OperatorEstBase::Data generateGoodOperatorData(int num_ranks);
  /// test replacing the main estimator
  bool testReplaceMainEstimator();

  bool testMakeBlockAverages();
  void testReduceOperatorEstimators();

  OperatorEstBase::Data& get_operator_data() { return em.operator_ests_[0]->get_data(); }

  EstimatorManagerNew em;

private:
  Communicate& comm_;
  std::vector<FakeEstimator> estimators_;
  std::vector<RefVector<ScalarEstimatorBase>> scalar_estimators_;
};

/** Simple private access for integration testing with EstimatorManagerNew
 */
class EstimatorManagerNewTestAccess
{
public:
  EstimatorManagerNewTestAccess(EstimatorManagerNew& emn) : emn_(emn) {}

  void reduceOperatorEstimators() { emn_.reduceOperatorEstimators(); }
  void writeOperators() { emn_.writeOperatorEstimators(); }
  void zeroOperators() { emn_.zeroOperatorEstimators(); }
  std::array<std::size_t, 6> operatorBufferCapacity() const
  { return {{emn_.operator_send_buffer_.myData.capacity() * sizeof(double),
             emn_.operator_recv_buffer_.myData.capacity() * sizeof(double),
             emn_.counter_send_buffer_.capacity() * sizeof(std::uint64_t),
             emn_.counter_recv_buffer_.capacity() * sizeof(std::uint64_t),
             emn_.counter_send_limbs_.capacity() * sizeof(std::uint64_t),
             emn_.counter_recv_limbs_.capacity() * sizeof(std::uint64_t)}}; }

  void addScalar(std::unique_ptr<ScalarEstimatorBase> estimator)
  { emn_.scalar_ests_.push_back(std::move(estimator)); }
  void addOperator(std::unique_ptr<OperatorEstBase> estimator)
  { emn_.addEstOperator(std::move(estimator)); }

  void stopBlockUpToWrite(unsigned long accept, unsigned long reject, double weight);
  // Set up normal scalar records without creating files for collective tests.
  void prepareBlockStorage()
  {
    emn_.reset();
    emn_.AverageCache.resize(emn_.BlockAverages.size());
    emn_.AverageCache = 0;
    emn_.PropertyCache.resize(emn_.BlockProperties.size());
    emn_.PropertyCache = 0;
  }
  void makeBlockAverages(unsigned long accept, unsigned long reject, double weight)
  {
    emn_.PropertyCache[emn_.weightInd] = weight;
    emn_.makeBlockAverages(accept, reject);
  }

  const ScalarEstimatorBase& getMainEstimator() { return *(emn_.main_estimator_.get()); }
  auto getBlockWeight() const { return emn_.PropertyCache[emn_.weightInd]; }
  auto getAcceptanceRatio() const { return emn_.PropertyCache[emn_.acceptRatioInd]; }
  int getRecordCount() const { return emn_.RecordCount; }
  void setMainEstimator(std::unique_ptr<ScalarEstimatorBase> estimator)
  { emn_.addMainEstimator(std::move(estimator)); }
  RefVector<OperatorEstBase> getOperatorEstimators() { return convertUPtrToRefVector(emn_.operator_ests_); }

private:
  EstimatorManagerNew& emn_;
};

} // namespace testing
} // namespace qmcplusplus

#endif /* QMCPLUSPLUS_ESTIMATORMANAGERNEWTEST_HPP */
