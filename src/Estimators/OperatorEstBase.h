//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
//
// Copyright (c) 2020 QMCPACK developers.
//
// File developed by: Peter Doak, doakpw@ornl.gov, Oak Ridge National Laboratory
//
// File refactored from: OperatorBase.h
//////////////////////////////////////////////////////////////////////////////////////


/**@file
 */
#ifndef QMCPLUSPLUS_OPERATORESTBASE_H
#define QMCPLUSPLUS_OPERATORESTBASE_H

#include "Particle/ParticleSet.h"
#include "OhmmsData/RecordProperty.h"
#include "Utilities/RandomGenerator.h"
#include "QMCHamiltonians/ObservableHelper.h"
#include "QMCHamiltonians/QMCHamiltonian.h"
#include "QMCWaveFunctions/OrbitalSetTraits.h"
#include "type_traits/DataLocality.h"
#include <cstdint>
#include <optional>
#include "hdf/hdf_archive.h"
#include <bitset>
#include "InputSection.h"

namespace qmcplusplus
{
class TrialWaveFunction;
namespace testing
{
class OEBAccessor;
}
/** @ingroup Estimators
 * @brief An abstract class for gridded estimators
 *
 */
class OperatorEstBase
{
public:
  using QMCT             = QMCTraits;
  using FullPrecRealType = QMCT::FullPrecRealType;
  using MCPWalker        = Walker<QMCTraits, PtclOnLatticeTraits>;
  // Evaluation precision may be mixed, but block sums and MPI payloads are full precision.
  using Real             = FullPrecRealType;
  using Data             = std::vector<Real>;

  ///constructor
  OperatorEstBase(DataLocality data_locality, const std::string& name, const std::string& type);
  ///virtual destructor
  virtual ~OperatorEstBase() = default;

  /** Accumulate whatever it is you are accumulating with respect to walkers
   *
   *  This method is assumed to be called from the crowd context
   *  It provides parallelism with respect to computational effort of the estimator
   *  without causing a global sync.
   *  Depending on data locality the accumlation of the result may be different from
   *  the single thread write directly into the OperatorEstimator
   *  data.
   *
   *  Assumptions:
   *  * when accumulate is not called for a step, the estimator still
   *  receives reports to its listener's from Hamiltonian operators.
   *  Existing estimators deal with this by using reporting functions
   *  that maintain only the last step per walker per operator
   *  (sometimes per particle)
   *
   *  \param[in]      walkers
   *  \param[inout]   pset_target   crowd scope target pset (should be returned to starting state after call)
   *  \param[in]      psets         per walker psets
   *  \param[in]      wnfs          per walker TrialWaveFunction
   *  \param[inout]   rng           crowd scope RandomGenerator
   */
  virtual void accumulate(const RefVector<MCPWalker>& walkers,
                          const RefVector<ParticleSet>& psets,
                          const RefVector<TrialWaveFunction>& wfns,
                          const RefVector<QMCHamiltonian>& hams,
                          RandomBase<FullPrecRealType>& rng) = 0;

  /** Reduce estimator result data from crowds to rank
   *
   *  This is assumed to be called from only from one thread per crowds->rank
   *  reduction. Implied is this is during a global sync or there is a guarantee
   *  that the crowd operator estimators accumulation data is not
   *  being written to.
   *
   *  It is assumed by derived classes and it is necessary to support
   *  derived type data locality schemes that the OperatorEstBase
   *  derived types in the refvector match.
   *
   *  The input operators are not zeroed after collect is called,
   *  the owner of the operators must handle the accumulated state explicitly.
   *
   *  A side effect is walker_weights_ are collected
   *  as well, so if this is not called from an override the
   *  walker_weights_ must be collected there.  If it is called they
   *  must not be collected there.
   *
   *  There could be concurrent operations inside the scope of the collect call.
   */
  virtual void collect(const RefVector<OperatorEstBase>& oebs);
  virtual void zero(RefVector<OperatorEstBase>& oebs);

  virtual void normalize(Real invToWgt);

  /** Entry point for an estimator  to do something at the start of each block.
   *
   *  Called on rank scope estimator from
   *  EstimatorManagerNew::startBlock()
   *  Called on crowd scope estimators from
   *  Crowd::startBlock())
   */
  virtual void startBlock(int steps) = 0;

  /** Entry point for estimator to do something at the end of each block.
   *
   *  Called on rank scope estimator from
   *  EstimatorManagerNew::stopBlock()
   *  Called on crowd scope estimators from
   *  Crowd::stopBlock())
   */
  virtual void stopBlock() {};

  bool hasParticleContext() const { return particle_context_known_; }
  void setParticleContext(bool spinor) { particle_context_known_ = true; particle_is_spinor_ = spinor; }
  void setOutputParticles(const ParticleSet& particles)
  {
    if (!output_particles_)
      output_particles_ = &particles;
    if (!hasParticleContext())
      setParticleContext(particles.isSpinor());
  }

  void setOutputTiling(const Tensor<int, 3>& matrix, const Tensor<Real, 3>& primitive_cell)
  {
    output_tile_matrix_ = matrix;
    output_primitive_cell_ = primitive_cell;
  }

  void setOutputNames(std::string wavefunction, std::string hamiltonian)
  {
    output_wavefunction_ = std::move(wavefunction);
    output_hamiltonian_ = std::move(hamiltonian);
  }

  void writeParticleContext(hdf_archive& file) const
  {
    file.push("_context", true);
    writeInputBoolean(file, "particle_context_known", particle_context_known_);
    if (particle_context_known_) writeInputBoolean(file, "is_spinor", particle_is_spinor_);
    file.pop();
  }

  /// Called with the instance group open by each operator's registration.
  template<class INPUT>
  void writeMetadata(hdf_archive& file, const INPUT& input) const
  {
    file.write(my_type_, "type");
    file.write(my_name_, "name");
    file.push("input", true);
    input.writeHDF(file);
    writeParticleContext(file);
    file.pop();
  }

  const Data& get_data() const { return data_; }
  Data& get_data() { return data_; }

  virtual std::size_t getFullDataSize() const { return data_.size(); }

  // Additive integral metadata is reduced separately and is never weight-normalized.
  using Counters = std::vector<std::uint64_t>;
  virtual std::size_t getCounterDataSize() const { return 0; }
  // The manager provides exactly getCounterDataSize() writable elements.
  // Consumers fill them without changing the size; unpack receives that same shape.
  virtual void packCounters(Counters& buffer) const {}
  virtual void unpackCounters(const Counters& buffer) {}

  /** @ingroup Functions to add or remove estimator data from PooledData<Real>
   *  @brief   used for MPI reduction.
   *           These are only used on the rank estimator owned by EstimatorManagerNew.
   *           The rank EstimatorManagerNew owns the buffer.
   *           It is not intended to store the state of the estimator.
   *           The packing and unpacking functions must follow the same sequence of adds or gets
   *           as PooledData is a stateful sequence of bytes with an internal position cursor.
   *  @{
   */

  /** Packs data from native container types in a subtype of Operator est base
   *  to buffer of type Real for reduction over MPI.
   *  I.e. writes to pooled data.
   */
  virtual void packData(PooledData<Real>& buffer) const;
  /** Unpacks data from mpi buffer of type Real into native container types
   *  after a reduction over MPI.
   *  i.e. reads from pooled data.
   */
  virtual void unpackData(PooledData<Real>& buffer);
  ///@}

  /*** create and tie OperatorEstimator's observable_helper hdf5 wrapper to stat.h5 file
   * @param gid hdf5 group to which the observables belong
   *
   * The default implementation does nothing. The derived classes which compute
   * big data, e.g. density, should overwrite this function.
   */
  virtual void registerOperatorEstimator(hdf_archive& file) {}

  virtual std::unique_ptr<OperatorEstBase> spawnCrowdClone() const = 0;

  /** Write to previously registered observable_helper hdf5 wrapper.
   *
   *  if you haven't registered Operator Estimator
   *  this will do nothing.
   */
  virtual void write(hdf_archive& file);

  /// Resume the registered histories under the unchanged-basis assumption.
  virtual void resumeOutput(hdf_archive& file);

  /** Calls zero on every OperatorEstBase in refvector
   *
   *  like collect this is intended to be called with a refvector
   *  where the OperatorEstBase derived types are all the same.
   *  Derived types overriding this can assume this.
   */
  virtual void zero(RefVector<OperatorEstBase>& oebs) const;

  /** zero data appropriately for the DataLocality
   *
   *  Derived classes that don't solely rely on data_ for
   *  their accumulated data must override this function.
   */
  virtual void zero();

  /** Return the total walker weight for this block
   */
  QMCT::FullPrecRealType get_walkers_weight() const { return walkers_weight_; }

  const std::string& getMyName() const { return my_name_; }
  const std::string& getMyType() const { return my_type_; }

  /** Register 0-many listeners with a leading QMCHamiltonian instance i.e. a QMCHamiltonian
   *  that has acquired the crowd scope QMCHamiltonianMultiWalkerResource.
   *  This must be called for each crowd scope estimator that listens to register listeners into
   *  the crowd scope QMCHamiltonianMultiWalkerResource.
   *
   *  Many estimators don't need per particle values so the default
   *  implementation is no op.
   *
   *  Assumption:
   *  The form of the listener function registered with the
   *  QMCHamiltonian deals with reporting being per step while
   *  accumulation may be step % measurement period.
   */
  virtual void registerListeners(QMCHamiltonian& ham_leader) {};

  bool isListenerRequired() { return requires_listener_; }

  DataLocality get_data_locality() const { return data_locality_; }

protected:
  /// Register the instance identity and typed XML settings with the parent group open.
  template<class INPUT>
  void writeVersionedMetadata(hdf_archive& file,
                              const INPUT& input,
                              int schema_version,
                              const std::string& representation) const
  {
    validateOutputIdentity(file, schema_version);
    const bool continuing = file.is_group(my_name_);
    if (continuing)
    {
      validateHistoryLayout(file);
      if (output_particles_)
        validateSpeciesMetadata(file, *output_particles_);
    }
    file.push(my_name_, true);
    if (!continuing)
    {
      file.push("input", true);
      input.writeHDF(file, false);
      file.pop();
    }

    file.push("output_metadata", true);
    file.write(my_type_, "type");
    file.write(my_name_, "name");
    file.write(schema_version, "schema_version");
    file.write(representation, "representation");
    if (!output_wavefunction_.empty())
      file.write(output_wavefunction_, "wavefunction");
    if (!output_hamiltonian_.empty())
      file.write(output_hamiltonian_, "hamiltonian");
    writeParticleContext(file);
    if (output_particles_)
    {
      writeMeasurementCell(file, *output_particles_);
      writeSpeciesMetadata(file, *output_particles_);
    }
    if (output_tile_matrix_)
    {
      file.write(*output_tile_matrix_, "tile_matrix");
      file.write(output_primitive_cell_, "primitive_cell");
      file.write(std::string("Bohr"), "primitive_cell_units");
      file.write(std::string("simulation_cell=tile_matrix*primitive_cell"), "tile_matrix_convention");
    }
    file.pop();
    file.pop();
  }

  /// With output_metadata open, write resolved context for the measured set.
  static void writeMeasurementCell(hdf_archive& file, const ParticleSet& particles);

  /// Store ordered and independently identified dynamic or fixed species metadata.
  static void writeSpeciesMetadata(hdf_archive& file, const ParticleSet& particles, bool fixed = false);

  static void writeSpeciesProperties(hdf_archive& file, const SpeciesSet& species, int group, int population);
  /// Validate identity and retain the file version when continuing a compatible history.
  int validateOutputIdentity(hdf_archive& file,
                             int schema_version,
                             std::optional<int> append_compatible_version = std::nullopt) const;
  void validateHistoryLayout(hdf_archive& file) const;
  void validateSpeciesMetadata(hdf_archive& file, const ParticleSet& particles, bool fixed = false) const;

  template<class T>
  void requireOutputField(hdf_archive& file, const std::string& field, const T& expected) const
  {
    T existing{};
    if (!file.readEntry(existing, my_name_ + "/output_metadata/" + field) || !(existing == expected))
      throw std::runtime_error(my_type_ + " " + my_name_ + ": changed output field " + field +
                               " on continuation; use a new output series");
  }

  /** Validate the whole local batch before any block sums or RNG state change.
   * Batched VMC/DMC weights are finite and nonnegative; individual zeros are valid.
   * Runtime faults can be rank-local and must not enter a communicator barrier.
   */
  void validateWeights(const RefVector<MCPWalker>& walkers) const;

  /** Shallow copy constructor!
   *  This alows us to keep the default copy constructors for derived classes which
   *  is quite useful to the spawnCrowdClone design. But this is a
   *  code smell for sure.
   *
   *  Data is likely to be quite large and since the OperatorEstBase design is that the children
   *  reduce to the parent it is infact undesirable for them to copy the data the parent has.
   *  Initialization of Data (i.e. call to resize) if any is the responsibility of the derived class.
   */
  OperatorEstBase(const OperatorEstBase& oth);

  /** locality for accumulation of estimator data.
   *  This designates the memory scheme used for the estimator
   *  The default is:
   *  DataLocality::Crowd, each crowd and the rank level estimator have a full representation of the data
   *  Memory Savings Schemes:
   *  One:
   *  DataLocality::Rank,  This estimator has the full representation of the data but its crowd spawn will have
   *  One per crowd:
   *  DataLocality::Queue  This estimator accumulates queue of values to collect to the Rank estimator data
   *  DataLocality::?      Another way to reduce memory use on thread/crowd local estimators.
   */
  DataLocality data_locality_;

  ///name of this object -- only used for debugging and h5 output
  std::string my_name_;
  std::string my_type_;
  const ParticleSet* output_particles_ = nullptr;
  std::optional<Tensor<int, 3>> output_tile_matrix_;
  Tensor<Real, 3> output_primitive_cell_;
  std::string output_wavefunction_;
  std::string output_hamiltonian_;
  bool particle_context_known_ = false;
  bool particle_is_spinor_ = false;

  QMCT::FullPrecRealType walkers_weight_;

  // convenient Descriptors hdf5 for Operator Estimators only populated for rank scope OperatorEstimator
  std::vector<ObservableHelper> h5desc_;

  Data data_;

  bool requires_listener_ = false;

  friend testing::OEBAccessor;
};
} // namespace qmcplusplus
#endif
