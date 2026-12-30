//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
//
// Copyright (c) 2021 QMCPACK developers.
//
// File developed by: Peter Doak, doakpw@ornl.gov, Oak Ridge National Laboratory
//
// Based on code from: QMCHamiltonians/DensityMatrices1B.h (removed)
//////////////////////////////////////////////////////////////////////////////////////

#ifndef QMCPLUSPLUS_ONE_BODY_DENSITY_MATRICES_H
#define QMCPLUSPLUS_ONE_BODY_DENSITY_MATRICES_H

#include "Estimators/OperatorEstBase.h"
#include "QMCWaveFunctions/CompositeSPOSet.h"
#include "OneBodyDensityMatricesInput.h"
#include "OneBodyDensityMatrixBasis.h"
#include "ParticleBase/RandomSeqGenerator.h"
#include <array>
#include "type_traits/complex_help.hpp"

class Communicate;

namespace qmcplusplus
{
namespace testing
{
template<typename T>
class OneBodyDensityMatricesTests;
class OneBodyDensityMatricesAnalyticAccess;
} // namespace testing

/** Direct 1RDM convention: P(i,b)=phi_b(r_i), Q(i,m)=weight_m*Psi_i(x_m)/Psi.
 * N=B^H Q^T P with B(m,a)=phi_a(x_m). Finite-sample mixed-estimator matrices
 * retain their independently sampled elements.
 */
class OneBodyDensityMatrices : public OperatorEstBase
{
public:
  using Value              = QMCTraits::ValueType;
  using FullPrecValue      = QMCTraits::FullPrecValueType;
  using MeasurementComplex = std::complex<QMCTraits::FullPrecRealType>;
  using Real               = QMCTraits::FullPrecRealType;
  using FullPrecReal       = Real;
  using Position           = TinyVector<Real, OHMMS_DIM>;
  using Grad               = QMCTraits::GradType;
  using Evaluator          = OneBodyDensityMatricesInput::Evaluator;
  using Integrator         = OneBodyDensityMatricesInput::Integrator;
  using SPOMap             = SPOSet::SPOMap;
  enum class Sampling
  {
    VOLUME_BASED,
    METROPOLIS,
    NO_SAMPLING
  };

  /// Clone the selected SPOs. With a communicator, all ranks must participate in basis setup.
  OneBodyDensityMatrices(OneBodyDensityMatricesInput&& input,
                         const Lattice& lattice,
                         const SpeciesSet& species,
                         const SPOMap& spomap,
                         const ParticleSet& particles,
                         Communicate* comm = nullptr);
  /// Share immutable transformations and block layouts. Each crowd owns its SPOs and scratch.
  OneBodyDensityMatrices(const OneBodyDensityMatrices& other, DataLocality locality);
  std::unique_ptr<OperatorEstBase> spawnCrowdClone() const override;
  void accumulate(const RefVector<MCPWalker>& walkers,
                  const RefVector<ParticleSet>& psets,
                  const RefVector<TrialWaveFunction>& wfns,
                  const RefVector<QMCHamiltonian>& hams,
                  RandomBase<FullPrecReal>& rng) override;
  void startBlock(int) override {}
  /// Register dense or k-resolved matrices and describe the orbital ordering for each output axis.
  void registerOperatorEstimator(hdf_archive& file) override;

private:
  /// One selected orbital basis, potentially shared by several species within a crowd.
  struct Basis
  {
    CompositeSPOSet<Value> functions;
    std::vector<std::string> names;
    int representative;
    /// Scale factors on measurement axes. Proposal weights have their own normalization.
    Vector<Real> norms;
    Vector<Real> proposal_norms;
    Vector<Real> effective_all_space_squared_norms;
    Real full_space_normalization_error = 0;
    std::vector<orbital_provenance::Normalization> source_normalizations;
    std::vector<Real> numerical_squared_norms;
    int normalization_grid   = 0;
    Real normalization_error = 0;
    SPOSet::ValueVector values, laplacians, spin_gradients;
    SPOSet::GradVector gradients;
    std::shared_ptr<const obdm::BasisConstruction> construction;
    std::shared_ptr<const obdm::KpointBlockLayout> kpoint_layout;
    std::size_t sample_block_start = 0;
    std::size_t blockCount() const { return kpoint_layout ? kpoint_layout->blocks().size() : 1; }
    std::size_t blockSize(std::size_t block) const
    {
      return kpoint_layout ? kpoint_layout->blocks()[block].orbital_indices.size() : size();
    }
    std::size_t orbitalIndex(std::size_t block, std::size_t index) const
    {
      return kpoint_layout ? kpoint_layout->blocks()[block].orbital_indices[index] : index;
    }
    struct AuxiliaryComponent
    {
      std::unique_ptr<SPOSet> functions;
      AuxiliaryComponent() = default;
      AuxiliaryComponent(const AuxiliaryComponent& other)
          : functions(other.functions ? other.functions->makeClone() : nullptr)
      {}
      AuxiliaryComponent& operator=(const AuxiliaryComponent& other)
      {
        functions = other.functions ? other.functions->makeClone() : nullptr;
        return *this;
      }
      AuxiliaryComponent(AuxiliaryComponent&&)            = default;
      AuxiliaryComponent& operator=(AuxiliaryComponent&&) = default;
    };
    /// Recover missing complex contributions without changing the trial wavefunction.
    std::vector<AuxiliaryComponent> imaginary_components;
    std::vector<AuxiliaryComponent> primary_measurement_components;
    std::vector<std::size_t> component_evaluation_sizes, selected_native_axes;
    std::vector<MeasurementComplex> transformed_values, transformed_spin_gradients;
    std::vector<std::array<MeasurementComplex, OHMMS_DIM>> transformed_gradients;
    template<class T>
    T value(std::size_t b) const
    {
      if constexpr (IsComplex_t<T>::value)
        return construction && construction->reconstructed() ? T(transformed_values[b]) : T(values[b]);
      else
        return construction && construction->reconstructed() ? T(transformed_values[b].real()) : T(values[b]);
    }
    template<class T>
    T gradient(std::size_t b, int d) const
    {
      if constexpr (IsComplex_t<T>::value)
        return construction && construction->reconstructed() ? T(transformed_gradients[b][d]) : T(gradients[b][d]);
      else
        return construction && construction->reconstructed() ? T(transformed_gradients[b][d].real())
                                                             : T(gradients[b][d]);
    }
    template<class T>
    T spinGradient(std::size_t b) const
    {
      if constexpr (IsComplex_t<T>::value)
        return construction && construction->reconstructed() ? T(transformed_spin_gradients[b]) : T(spin_gradients[b]);
      else
        return construction && construction->reconstructed() ? T(transformed_spin_gradients[b].real())
                                                             : T(spin_gradients[b]);
    }
    Basis(const SPOMap& spomap, const std::vector<std::string>& names, int representative, size_t tile);
    void evaluate(ParticleSet& particles,
                  const Position& r,
                  Real spin,
                  bool spinor,
                  bool derivatives,
                  int particle = -1);
    size_t size() const { return functions.size(); }
  };
  OneBodyDensityMatrices(const OneBodyDensityMatrices& other);
  void implAccumulate(const RefVector<MCPWalker>& walkers,
                      const RefVector<ParticleSet>& psets,
                      const RefVector<TrialWaveFunction>& wfns,
                      RandomBase<FullPrecReal>& rng);
  void evaluateMatrix(ParticleSet& particles,
                      TrialWaveFunction& psi,
                      const MCPWalker& walker,
                      RandomBase<FullPrecReal>& rng);
  void validateParticles(const ParticleSet& particles) const;
  /// Reusable contraction storage. Real trial functions may require complex measurement arithmetic.
  template<class T>
  struct MeasurementBuffers
  {
    std::vector<Matrix<T>> samples, particle_basis, ratios, integrated_basis, projected_ratios, number_matrix;
  };
  void allocate();
  template<class T>
  void allocateBuffers(MeasurementBuffers<T>& buffers);
  template<class T>
  void evaluateMatrixImpl(ParticleSet& particles,
                          TrialWaveFunction& psi,
                          const MCPWalker& walker,
                          RandomBase<FullPrecReal>& rng,
                          MeasurementBuffers<T>& buffers);
  template<class T>
  void generateParticleBasis(ParticleSet& particles, std::vector<Matrix<T>>& particle_basis);
  template<class T>
  void generateSampleBasis(ParticleSet& particles, size_t begin, size_t count, std::vector<Matrix<T>>& sample_basis);
  template<class T>
  void generateSampleRatios(ParticleSet& particles,
                            TrialWaveFunction& psi,
                            size_t begin,
                            size_t count,
                            bool individual_ratios,
                            std::vector<Matrix<T>>& ratios);
  bool preferBasisFirst(int particles) const;
  void setupSpeciesBases(const SpeciesSet& species, const SPOMap& spomap, const ParticleSet& particles);
  void setupProposalNormalization(const ParticleSet& particles, Communicate* comm, bool numerical);
  /// Supply missing contributors on private measurement objects and construct the transformation.
  void completeBasis(Basis& basis,
                     const OrbitalProvenance& native,
                     const std::vector<orbital_provenance::Normalization>& native_norms) const;
  /// Resolve native contributors, measurement axes and normalization before allocating tiles.
  void prepareSourceBasis(Basis& basis);
  /// Coordinate setup failures and measurement arithmetic across ranks.
  void applySourceNormalization(Communicate* comm);
  void setupKpointLayouts(Communicate* comm);
  void normalizeBasis(ParticleSet& particles, Communicate* comm = nullptr);
  void normalizeBasisImpl(ParticleSet& particles);
  void initializeProposalContext(const ParticleSet& particles, Communicate* comm = nullptr);
  void validateProposalSources() const;
  struct OutputChannel;
  /// Validate existing channel layouts and register each dense or k-point value history.
  std::vector<OutputChannel> registerMatrixChannels(hdf_archive& file, bool continuing);
  /// The following writers expect the estimator's output_metadata group to be open.
  void writeOrbitalManifest(hdf_archive& file) const;
  void writeMatrixChannels(hdf_archive& file,
                           const std::vector<OutputChannel>& channels,
                           const std::string& instance_path) const;
  void writeProposalReference(hdf_archive& file) const;
  void generateSamples(Real weight, ParticleSet& particles, RandomBase<FullPrecReal>& rng, int steps = 0);
  void generateUniformGrid(RandomBase<FullPrecReal>& rng);
  void generateUniformSamples(RandomBase<FullPrecReal>& rng);
  void generateDensitySamples(bool save, int steps, RandomBase<FullPrecReal>& rng, ParticleSet& particles);
  void warmupSampling(ParticleSet& particles, RandomBase<FullPrecReal>& rng);
  void proposal(const Position& r,
                Real spin,
                Real& density,
                Position& drift,
                Real& spin_drift,
                ParticleSet& particles,
                bool derivatives);
  Position diffuse(Real sqrt_timestep, RandomBase<FullPrecReal>& rng);
  Real diffuseSpin(Real sqrt_timestep, RandomBase<FullPrecReal>& rng);
  static Real logProposalRatio(Real noise_dot_drift_sum, Real drift_sum_squared, Real inverse_timestep);

  OneBodyDensityMatricesInput input_;
  Lattice lattice_;
  const bool is_spinor_;
  bool complex_output_ = IsComplex_t<Value>::value;
  size_t samples_      = 0;
  size_t tile_         = 0;
  Sampling sampling_   = Sampling::NO_SAMPLING;
  Position center_, rcorner_;
  Real volume_            = 0;
  Real metric_            = 0;
  Real density_fraction_  = 0.95;
  bool all_space_density_ = false;
  int basis_size_         = 0; // Historical shared-basis shape, retained for testing clients.
  // The importance proposal has a fixed target throughout a crowd chain.
  // Measured orbitals/ratios still use the actual physical walker.
  struct ProposalSource
  {
    const ParticleSet* source = nullptr;
    std::string name;
    ParticleSet::ParticlePos positions;
    Tensor<Real, OHMMS_DIM> cell;
    std::vector<Real> spins;
    std::vector<int> groups;
    std::vector<std::string> species, attributes;
    SpeciesSet::AttribList_t attribute_values;
    Position twist;
    std::array<int, OHMMS_DIM> boundary_axes;
    int boundary = 0, table = 0;
    bool spinor = false;
  };
  std::unique_ptr<ParticleSet> proposal_context_;
  std::vector<ProposalSource> proposal_sources_;
  std::vector<Basis> bases_;
  std::vector<int> species_basis_;
  std::vector<int> species_sizes_, species_firsts_;
  std::vector<size_t> data_offsets_;
  struct MatrixBlock
  {
    std::size_t species, basis, block, sample_slot, data_offset;
  };
  std::vector<MatrixBlock> matrix_blocks_;
  std::vector<std::size_t> species_block_offsets_;
  std::vector<Real> proposal_weights_;
  // Favor the smaller quadratic-basis product with a conservative tiled-call
  // crossover. Each crowd owns its bounded intermediate arrays.
  std::vector<bool> basis_first_;
  MeasurementBuffers<FullPrecValue> matrices_;
  // Empty for the native arithmetic path; real trial builds allocate this only
  // when their selected measurement functions require complex arithmetic.
  MeasurementBuffers<MeasurementComplex> complex_matrices_;
  std::vector<Value> psi_ratios_;
  std::vector<Position> rsamples_;
  std::vector<Real> ssamples_, samples_weights_;
  std::uint64_t nmoves_ = 0, naccepted_ = 0;
  Real acceptance_ratio_ = 0;
  bool warmed_up_        = false;
  Position rpcur_, dpcur_;
  Real rhocur_ = 0, spcur_ = 0, dspcur_ = 0;

  struct Timers
  {
    NewTimer& eval;
    NewTimer& sampling;
    NewTimer& sample_basis;
    NewTimer& ratios;
    NewTimer& particle_basis;
    NewTimer& products;
    NewTimer& accumulate;
    Timers();
  } timers_;

public:
  template<typename T>
  friend class testing::OneBodyDensityMatricesTests;
  friend class testing::OneBodyDensityMatricesAnalyticAccess;
};
} // namespace qmcplusplus
#endif
