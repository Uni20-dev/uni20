/**
 * \file block_tensor_svd.hpp
 * \ingroup symmetry
 * \brief Staged host and CUDA singular value decompositions of BlockTensor values with unique fusion.
 */

#pragma once

#include <uni20/common/performance_measurements.hpp>
#include <uni20/common/trace.hpp>
#include <uni20/core/math.hpp>
#include <uni20/core/scalar_concepts.hpp>
#include <uni20/linalg/backends/lapack/leading_svd.hpp>
#include <uni20/linalg/elementwise_functions.hpp>
#include <uni20/linalg/ops/gemm.hpp>
#if UNI20_BACKEND_CUSOLVER
#include <uni20/linalg/ops/lq.hpp>
#include <uni20/linalg/ops/matrix_set.hpp>
#include <uni20/linalg/ops/qr.hpp>
#endif
#include <uni20/linalg/ops/scale_columns.hpp>
#include <uni20/linalg/ops/self_adjoint_eigh.hpp>
#include <uni20/linalg/ops/svd.hpp>
#include <uni20/linalg/ops/truncated_svd.hpp>
#include <uni20/mdspan/layout_signed_stride.hpp>
#include <uni20/symmetry/block_sector_matrix.hpp>
#include <uni20/symmetry/block_tensor.hpp>
#include <uni20/symmetry/block_tensor_concepts.hpp>
#include <uni20/symmetry/block_tensor_linear.hpp>
#include <uni20/symmetry/block_tensor_precision.hpp>
#include <uni20/tensor/conjugate.hpp>
#include <uni20/tensor/copy.hpp>
#include <uni20/tensor/mdspec_tensor_view.hpp>
#include <uni20/tensor/permute.hpp>
#include <uni20/tensor/reductions.hpp>
#include <uni20/tensor/tensor.hpp>
#include <uni20/tensor/transform.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace uni20
{

namespace detail
{
// Probe the same selector, descriptors and precision argument as the consuming host SVD.
template <RealOrComplex S> consteval bool has_host_sector_svd()
{
  using matrix = ColumnMajorTensor<S, 2>;
  using values = linalg::detail::svd_value_tensor_t<matrix>;
  using factor = linalg::detail::svd_reuse_factor_t<matrix>;
  using selector = decltype(linalg::select_backend_for<values, factor, factor, matrix>(linalg::svd_op{}));
  using a = decltype(std::declval<matrix&>().mdspan());
  using f = decltype(std::declval<factor&>().mdspan());
  using v = decltype(std::declval<values&>().mdspan());
  if constexpr (has_runtime_precision_v<S>)
    return linalg::probe_dispatch_kernel_types<selector, linalg::svd_op, v&, f&, f&, a&, Precision>() !=
           linalg::KernelTypeAcceptance::no;
  else
    return linalg::probe_dispatch_kernel_types<selector, linalg::svd_op, v&, f&, f&, a&>() !=
           linalg::KernelTypeAcceptance::no;
}

template <class S>
concept HostSectorSvdScalar = RealOrComplex<S> && has_host_sector_svd<S>();

template <class Context> class BlockSvdAllocationContextBinding {
  public:
    explicit BlockSvdAllocationContextBinding(Context& context) noexcept : context_(std::addressof(context)) {}

    [[nodiscard]] auto get() const noexcept -> Context& { return *context_; }

  private:
    Context* context_;
};

template <> class BlockSvdAllocationContextBinding<void> {
  public:
    BlockSvdAllocationContextBinding() noexcept = default;
};
} // namespace detail

/// \brief Stable identity of one paired or side-specific block-SVD state.
/// \details The index is local to one charge-sector factorization and does not
///          depend on the state's position in the globally sorted spectrum.
struct BlockSvdStateId
{
    symmetry::QNum sector;
    std::size_t index;

    /// \brief Compare sector and local index for exact equality.
    auto operator==(BlockSvdStateId const&) const -> bool = default;
};

/// \brief One charge-labelled entry in a globally sorted singular spectrum.
/// \details Selection takes a span of states, so the state type retains the
///          category even after the spectrum is detached from its decomposition.
template <uni20::Real Real, class CategoryType = symmetry::BosonicAbelian> struct BlockSvdState
{
    using category_type = CategoryType;
    BlockSvdStateId id;
    Real singular_value;
};

template <uni20::Real Real> class BlockSvdSelection;

template <uni20::Real Real, symmetry::UniqueFusionCategory CategoryType>
[[nodiscard]] auto make_svd_selection(std::span<BlockSvdState<Real, CategoryType> const> spectrum,
                                      std::span<BlockSvdStateId const> requested) -> BlockSvdSelection<Real>;

template <uni20::Real Real, symmetry::UniqueFusionCategory CategoryType>
[[nodiscard]] auto select_svd_states(std::span<BlockSvdState<Real, CategoryType> const> spectrum,
                                     linalg::SvdTruncationPolicy<Real> const& policy = {}) -> BlockSvdSelection<Real>;

/// \brief Arbitrary paired-state selection from a block-SVD spectrum.
template <uni20::Real Real> class BlockSvdSelection {
  public:
    /// \brief Return selected state identities in global spectrum order.
    auto state_ids() const noexcept -> std::span<BlockSvdStateId const> { return state_ids_; }

    /// \brief Return statistics for this exact state set.
    auto truncation() const noexcept -> linalg::SvdTruncationInfo<Real> const& { return truncation_; }

  private:
    BlockSvdSelection(std::vector<BlockSvdStateId> state_ids, linalg::SvdTruncationInfo<Real> truncation)
        : state_ids_(std::move(state_ids)), truncation_(std::move(truncation))
    {}

    template <uni20::Real OtherReal, symmetry::UniqueFusionCategory CategoryType>
    friend auto make_svd_selection(std::span<BlockSvdState<OtherReal, CategoryType> const> spectrum,
                                   std::span<BlockSvdStateId const> requested) -> BlockSvdSelection<OtherReal>;

    template <uni20::Real OtherReal, symmetry::UniqueFusionCategory CategoryType>
    friend auto select_svd_states(std::span<BlockSvdState<OtherReal, CategoryType> const> spectrum,
                                  linalg::SvdTruncationPolicy<OtherReal> const& policy) -> BlockSvdSelection<OtherReal>;

    std::vector<BlockSvdStateId> state_ids_;
    linalg::SvdTruncationInfo<Real> truncation_;
};

/// \brief Selection of singular vectors which need not form paired triplets.
class BlockSvdVectorSelection {
  public:
    /// \brief Construct from charge-sector vector identities.
    explicit BlockSvdVectorSelection(std::vector<BlockSvdStateId> state_ids) : state_ids_(std::move(state_ids)) {}

    /// \brief Return selected vector identities in canonical sector order.
    auto state_ids() const noexcept -> std::span<BlockSvdStateId const> { return state_ids_; }

  private:
    std::vector<BlockSvdStateId> state_ids_;
};

/// \brief Options controlling one selected block-SVD materialization.
struct BlockSvdMaterializationOptions
{
    std::string bond_label = {};
};

/// \brief Materialized paired factors and statistics for one SVD selection.
template <class LeftTensor, class SingularValues, class RightAdjointTensor, class TruncationInfo>
struct BlockSvdMaterialization
{
    LeftTensor left_singular_vectors;
    SingularValues singular_values;
    RightAdjointTensor right_singular_vectors_adjoint;
    TruncationInfo truncation;
};

namespace detail
{

template <uni20::Real Real> class SvdNonnegativeSum {
  public:
    void add(Real value)
    {
      Real const next = sum_ + value;
      if (sum_ >= value)
        correction_ += (sum_ - next) + value;
      else
        correction_ += (value - next) + sum_;
      sum_ = next;
    }

    auto value() const -> Real { return sum_ + correction_; }

  private:
    Real sum_{};
    Real correction_{};
};

template <uni20::Real Real, symmetry::UniqueFusionCategory CategoryType>
auto summarize_svd_selection(std::span<BlockSvdState<Real, CategoryType> const> spectrum,
                             std::span<unsigned char const> selected) -> linalg::SvdTruncationInfo<Real>
{
  Real scale{};
  if (!spectrum.empty()) scale = spectrum.front().singular_value;

  SvdNonnegativeSum<Real> total;
  SvdNonnegativeSum<Real> discarded;
  std::optional<Real> smallest_retained;
  std::optional<Real> largest_discarded;
  std::size_t retained_rank = 0;
  for (std::size_t ordinal = 0; ordinal < spectrum.size(); ++ordinal)
  {
    Real const value = spectrum[ordinal].singular_value;
    if (!uni20::isfinite(value) || value < Real{})
    {
      throw std::runtime_error("block-SVD spectrum contains an invalid singular value");
    }
    Real const square = scale == Real{} ? Real{} : (value / scale) * (value / scale);
    total.add(square);
    if (selected[ordinal])
    {
      ++retained_rank;
      if (!smallest_retained || value < *smallest_retained) smallest_retained = value;
    }
    else if (!largest_discarded || value > *largest_discarded)
    {
      largest_discarded = value;
    }
    if (!selected[ordinal]) discarded.add(square);
  }

  Real const total_scaled = total.value();
  return {.available_rank = spectrum.size(),
          .retained_rank = retained_rank,
          .original_squared_norm = scale * scale * total_scaled,
          .discarded_weight = total_scaled == Real{} ? Real{} : discarded.value() / total_scaled,
          .smallest_retained_singular_value = smallest_retained,
          .largest_discarded_singular_value = largest_discarded};
}

template <class Selection>
concept BlockSvdStateSelection = requires(Selection const& selection) {
  { selection.state_ids() } -> std::same_as<std::span<BlockSvdStateId const>>;
};

template <class LeftTensor, class SingularValueTensor, class RightAdjointTensor> struct BlockSvdFactorizationResult
{
    using left_tensor_type = LeftTensor;
    using singular_value_tensor_type = SingularValueTensor;
    using right_adjoint_tensor_type = RightAdjointTensor;
    using real_type = tensor_element_t<singular_value_tensor_type>;

    left_tensor_type left_singular_vectors;
    singular_value_tensor_type singular_values;
    std::vector<real_type> host_singular_values;
    right_adjoint_tensor_type right_singular_vectors_adjoint;
};

template <class Exact> [[nodiscard]] auto retain_host_svd_result(Exact exact)
{
  using exact_type = std::remove_cvref_t<Exact>;
  using left_type = typename exact_type::left_singular_vector_tensor_type;
  using value_type = typename exact_type::singular_value_tensor_type;
  using right_type = typename exact_type::right_singular_vector_adjoint_tensor_type;
  using real_type = tensor_element_t<value_type>;
  std::vector<real_type> host_values(static_cast<std::size_t>(exact.singular_values.extent(0)));
  for (std::size_t index = 0; index < host_values.size(); ++index)
    host_values[index] = exact.singular_values[static_cast<uni20::index_type>(index)];
  return BlockSvdFactorizationResult<left_type, value_type, right_type>{
      .left_singular_vectors = std::move(exact.left_singular_vectors),
      .singular_values = std::move(exact.singular_values),
      .host_singular_values = std::move(host_values),
      .right_singular_vectors_adjoint = std::move(exact.right_singular_vectors_adjoint)};
}

template <class State> void sort_svd_spectrum(std::vector<State>& spectrum)
{
  std::ranges::sort(spectrum, [](auto const& lhs, auto const& rhs) {
    if (lhs.singular_value != rhs.singular_value) return lhs.singular_value > rhs.singular_value;
    if (auto const order = lhs.id.sector <=> rhs.id.sector; order != 0) return order < 0;
    return lhs.id.index < rhs.id.index;
  });
}

} // namespace detail

/// \brief Intermediate per-sector block SVD retaining factors and logical basis maps.
/// \tparam Scalar Dense provider scalar type.
/// \tparam CodomainType Original tensor codomain.
/// \tparam DomainType Original tensor domain.
/// \tparam BlockExecutionPolicy Execution policy inherited from the factorized tensor view.
/// \tparam MatrixTensor Owning storage type retained for left and right provider factors.
/// \tparam SingularValueTensor Owning storage type retained for provider singular values.
/// \tparam AllocationContext Optional allocation context retained for factor materialization.
/// \tparam CategoryType Category of the factorized tensor and its materialized factors.
template <uni20::RealOrComplex Scalar, class CodomainType, class DomainType, class BlockExecutionPolicy,
          class MatrixTensor = ColumnMajorTensor<Scalar, 2>,
          class SingularValueTensor = ColumnMajorTensor<uni20::make_real_t<Scalar>, 1>, class AllocationContext = void,
          class CategoryType = symmetry::BosonicAbelian>
class BlockSvdDecomposition {
  public:
    using category_type = CategoryType;
    using scalar_type = Scalar;
    using real_type = uni20::make_real_t<scalar_type>;
    using domain_type = DomainType;
    using codomain_type = CodomainType;
    using block_execution_policy = BlockExecutionPolicy;
    using domain_shape = detail::BoundaryBlockShape<domain_type>;
    using codomain_shape = detail::BoundaryBlockShape<codomain_type>;
    using domain_fragment_type =
        detail::SectorFragment<domain_shape::key_coordinate_count, domain_shape::dense_block_order>;
    using codomain_fragment_type =
        detail::SectorFragment<codomain_shape::key_coordinate_count, codomain_shape::dense_block_order>;
    using source_key_type = BlockKey<domain_shape::key_coordinate_count + codomain_shape::key_coordinate_count>;
    using matrix_type = MatrixTensor;
    using singular_value_tensor_type = SingularValueTensor;
    using allocation_context_type = AllocationContext;

    /// \brief Provider result and logical fragment maps for one charge sector.
    struct Sector
    {
        symmetry::QNum charge;
        std::vector<domain_fragment_type> domain_fragments;
        std::vector<codomain_fragment_type> codomain_fragments;
        std::vector<source_key_type> stored_source_keys;
        matrix_type left_singular_vectors;
        singular_value_tensor_type singular_values;
        std::vector<real_type> host_singular_values;
        matrix_type right_singular_vectors_adjoint;
        /// \brief Exact driver that produced this sector in block_svd, including any fallback.
        linalg::SvdDriver exact_driver = linalg::SvdDriver::Default;
    };

    /// \brief Construct a completed decomposition from sector provider results.
    BlockSvdDecomposition(symmetry::Symmetry symmetry, codomain_type codomain, domain_type domain,
                          linalg::SvdOptions options, std::vector<Sector> sectors, Precision p)
      requires std::same_as<allocation_context_type, void>
        : symmetry_(symmetry), codomain_(std::move(codomain)), domain_(std::move(domain)), options_(options),
          sectors_(std::move(sectors)), precision_(p)
    {
      this->build_spectrum();
    }

    /// \brief Construct a completed decomposition retaining an explicit factor allocation context.
    template <class Context = allocation_context_type>
    BlockSvdDecomposition(symmetry::Symmetry symmetry, codomain_type codomain, domain_type domain,
                          linalg::SvdOptions options, std::vector<Sector> sectors, Context& allocation_context)
      requires(!std::same_as<Context, void>) && std::same_as<Context, allocation_context_type>
        : symmetry_(symmetry), codomain_(std::move(codomain)), domain_(std::move(domain)), options_(options),
          sectors_(std::move(sectors)), precision_(native_precision<Scalar>()), allocation_context_(allocation_context)
    {
      this->build_spectrum();
    }

    /// \brief Return the factor allocation context retained from the source tensor.
    decltype(auto) allocation_context() const noexcept
      requires(!std::same_as<allocation_context_type, void>)
    {
      return allocation_context_.get();
    }

  private:
    void build_spectrum()
    {
      for (Sector const& sector : sectors_)
      {
        ERROR_IF(sector.host_singular_values.size() != static_cast<std::size_t>(sector.singular_values.extent(0)),
                 "block-SVD host spectrum does not match the retained provider values");
        for (std::size_t index = 0; index < sector.host_singular_values.size(); ++index)
        {
          spectrum_.push_back(
              {.id = {.sector = sector.charge, .index = index}, .singular_value = sector.host_singular_values[index]});
        }
      }
      detail::sort_svd_spectrum(spectrum_);
    }

  public:
    /// \brief Return the symmetry shared by the input and every sector.
    auto symmetry() const noexcept -> symmetry::Symmetry { return symmetry_; }

    /// \brief Return the original domain boundary.
    auto domain() const noexcept -> domain_type const& { return domain_; }

    /// \brief Return the original codomain boundary.
    auto codomain() const noexcept -> codomain_type const& { return codomain_; }

    /// \brief Return the requested options. Each sector records its effective exact driver.
    auto options() const noexcept -> linalg::SvdOptions { return options_; }

    /// \brief Working precision inherited by every materialized factor.
    Precision working_precision() const noexcept { return precision_; }

    /// \brief Return charge sectors in canonical charge order.
    auto sectors() const noexcept -> std::span<Sector const> { return sectors_; }

    /// \brief Return paired singular states in deterministic descending order.
    auto spectrum() const noexcept -> std::span<BlockSvdState<real_type, category_type> const> { return spectrum_; }

    /// \brief Return unpaired full left vectors in the dimensional-excess null space.
    auto left_null_space() const -> BlockSvdVectorSelection
      requires symmetry::UniqueFusionCategory<category_type>
    {
      std::vector<BlockSvdStateId> result;
      for (Sector const& sector : sectors_)
      {
        auto const rank = static_cast<std::size_t>(sector.singular_values.extent(0));
        auto const extent = static_cast<std::size_t>(sector.left_singular_vectors.extent(1));
        for (std::size_t index = rank; index < extent; ++index)
          result.push_back({.sector = sector.charge, .index = index});
      }
      return BlockSvdVectorSelection{std::move(result)};
    }

    /// \brief Return unpaired full right vectors in the dimensional-excess null space.
    auto right_null_space() const -> BlockSvdVectorSelection
      requires symmetry::UniqueFusionCategory<category_type>
    {
      std::vector<BlockSvdStateId> result;
      for (Sector const& sector : sectors_)
      {
        auto const rank = static_cast<std::size_t>(sector.singular_values.extent(0));
        auto const extent = static_cast<std::size_t>(sector.right_singular_vectors_adjoint.extent(0));
        for (std::size_t index = rank; index < extent; ++index)
          result.push_back({.sector = sector.charge, .index = index});
      }
      return BlockSvdVectorSelection{std::move(result)};
    }

  private:
    symmetry::Symmetry symmetry_;
    codomain_type codomain_;
    domain_type domain_;
    linalg::SvdOptions options_;
    std::vector<Sector> sectors_;
    Precision precision_;
    std::vector<BlockSvdState<real_type, category_type>> spectrum_;
    [[no_unique_address]] detail::BlockSvdAllocationContextBinding<allocation_context_type> allocation_context_;
};

namespace detail
{
template <BlockTensorView Tensor> auto svd_sector_inputs(Tensor const& tensor, linalg::SvdOptions options)
{
  auto domain_sectors =
      detail::group_sector_fragments(detail::make_sector_fragments(tensor.symmetry(), tensor.domain()));
  auto codomain_sectors =
      detail::group_sector_fragments(detail::make_sector_fragments(tensor.symmetry(), tensor.codomain()));

  using domain_sector_type = typename decltype(domain_sectors)::value_type;
  using codomain_sector_type = typename decltype(codomain_sectors)::value_type;
  struct SectorInput
  {
      domain_sector_type domain;
      codomain_sector_type codomain;
  };

  std::vector<SectorInput> sector_inputs;
  std::size_t domain_sector = 0;
  std::size_t codomain_sector = 0;
  while (domain_sector < domain_sectors.size() || codomain_sector < codomain_sectors.size())
  {
    bool const has_domain = domain_sector < domain_sectors.size();
    bool const has_codomain = codomain_sector < codomain_sectors.size();
    if (has_domain &&
        (!has_codomain || domain_sectors[domain_sector].charge < codomain_sectors[codomain_sector].charge))
    {
      if (options.right == linalg::SvdVectorExtent::Full)
      {
        auto& domain = domain_sectors[domain_sector];
        symmetry::QNum const charge = domain.charge;
        sector_inputs.push_back({.domain = std::move(domain), .codomain = codomain_sector_type{.charge = charge}});
      }
      ++domain_sector;
      continue;
    }
    if (has_codomain &&
        (!has_domain || codomain_sectors[codomain_sector].charge < domain_sectors[domain_sector].charge))
    {
      if (options.left == linalg::SvdVectorExtent::Full)
      {
        auto& codomain = codomain_sectors[codomain_sector];
        symmetry::QNum const charge = codomain.charge;
        sector_inputs.push_back({.domain = domain_sector_type{.charge = charge}, .codomain = std::move(codomain)});
      }
      ++codomain_sector;
      continue;
    }

    sector_inputs.push_back(
        {.domain = std::move(domain_sectors[domain_sector]), .codomain = std::move(codomain_sectors[codomain_sector])});
    ++domain_sector;
    ++codomain_sector;
  }

  return sector_inputs;
}

/// \brief Throw `std::invalid_argument` for a driver that BlockTensor SVD does not run.
inline void require_block_svd_driver(linalg::SvdDriver driver)
{
  if (driver != linalg::SvdDriver::Default && driver != linalg::SvdDriver::DivideAndConquer)
    throw std::invalid_argument("BlockTensor SVD does not support SvdDriver::" +
                                std::string(linalg::svd_driver_name(driver)));
}

template <class Scalar>
constexpr linalg::SvdDriver host_sector_svd_driver(linalg::SvdOptions options, std::size_t rows, std::size_t cols)
{
  if constexpr (LapackScalar<Scalar>)
  {
    if (options.driver == linalg::SvdDriver::DivideAndConquer)
    {
      // Match try_svd: only extra vectors on the longer axis require JOBZ='A'.
      bool const full = (rows > cols && options.left == linalg::SvdVectorExtent::Full) ||
                        (cols > rows && options.right == linalg::SvdVectorExtent::Full);
      if (!linalg::lapack_detail::try_gesdd_workspace<Scalar>(full, std::min(rows, cols), std::max(rows, cols)))
        return linalg::SvdDriver::Default;
    }
  }
  return options.driver;
}
} // namespace detail

/// \brief Factorize an immediate BlockTensorView independently by conserved charge with performance measurements.
/// \details Missing stored blocks are assembled as zero submatrices inside
///          their symmetry sector. The returned intermediate retains provider
///          factors, logical fragment maps, and the source block execution
///          policy for repeatable materialization. Scheduler-batch storage
///          assembles and factorizes independent sectors concurrently, with
///          estimated-expensive sectors submitted first. LAPACK execution
///          within one sector remains an ordinary synchronous provider call.
///          Use the default driver for sectors whose divide-and-conquer workspace
///          exceeds the LAPACK integer range. If a solve fails to converge,
///          reassemble only that sector and retry it once with the default driver.
/// \throws std::invalid_argument For `SvdDriver::Jacobi`, before any sector is factored; this holds for every
///         BlockTensor SVD entry point.
/// \tparam Tensor Immediate BlockTensor-level input view.
/// \tparam Measurements Compile-time-selected performance measurement policy.
/// \tparam Event Event identifier used for the sector batch.
/// \param tensor Immediate tensor to factorize.
/// \param options Dense provider driver and singular-vector extents.
/// \param measurements Explicit measurement policy or collector.
/// \param batch_event Event identifying the sector-factorization batch.
/// \param factorizer Receives the assembled sector matrix as an rvalue and may reuse its storage.
/// \return Reusable per-charge decomposition and globally ordered spectrum.
template <ImmediateBlockTensorView Tensor, class Measurements, class Event, class Factorizer>
  requires PlanarBlockTensor<Tensor> && uni20::RealOrComplex<block_tensor_value_t<Tensor>> &&
           performance::BatchMeasurementPolicy<Measurements, Event>
[[nodiscard]] auto block_svd(Tensor const& tensor, linalg::SvdOptions options, Measurements& measurements,
                             Event batch_event, Factorizer&& factorizer)
{
  using scalar_type = block_tensor_value_t<Tensor>;
  using block_execution_policy = typename block_tensor_type_t<Tensor>::storage_policy::block_execution_policy;
  using provider_result_type =
      std::invoke_result_t<Factorizer&, ColumnMajorTensor<scalar_type, 2>&&, linalg::SvdOptions>;
  using factorization_type = decltype(detail::retain_host_svd_result(std::declval<provider_result_type>()));
  static_assert(std::same_as<typename factorization_type::left_tensor_type,
                             typename factorization_type::right_adjoint_tensor_type>,
                "block SVD requires one matrix storage type for both provider factors");
  using decomposition_type =
      BlockSvdDecomposition<scalar_type, block_tensor_codomain_t<Tensor>, block_tensor_domain_t<Tensor>,
                            block_execution_policy, typename factorization_type::left_tensor_type,
                            typename factorization_type::singular_value_tensor_type, void,
                            block_tensor_category_t<Tensor>>;
  using sector_type = typename decomposition_type::Sector;
  detail::require_block_svd_driver(options.driver);
  auto sector_inputs = detail::svd_sector_inputs(tensor, options);
  std::vector<std::optional<sector_type>> sector_results(sector_inputs.size());
  auto const p = precision_of(tensor);
  auto factorize_sector = [&](std::size_t sector) {
    auto& domain = sector_inputs[sector].domain;
    auto& codomain = sector_inputs[sector].codomain;
    auto sector_options = options;
    sector_options.driver =
        detail::host_sector_svd_driver<scalar_type>(options, codomain.flattened_extent, domain.flattened_extent);
    if (sector_options.driver != options.driver)
      TRACE("block SVD: gesdd workspace exceeds LAPACK integer range, using gesvd", sector);
    auto [matrix, stored_source_keys] = detail::assemble_host_sector(tensor, codomain, domain, p);
    auto factor = [&]() -> provider_result_type {
      try
      {
        return std::invoke(factorizer, std::move(matrix), sector_options);
      }
      catch (linalg::lapack_detail::GesddNonconvergence const& failure)
      {
        if (sector_options.driver != linalg::SvdDriver::DivideAndConquer) throw;
        // GESDD has destroyed its input. Only the failing sector needs a fresh copy.
        auto retry = detail::assemble_host_sector(tensor, codomain, domain, p).first;
        for (auto const& value : retry.storage())
          if (!uni20::isfinite(value)) throw std::runtime_error("cannot retry SVD of a nonfinite sector");
        TRACE("block SVD: gesdd failed to converge, retrying sector with gesvd", sector, failure.info);
        sector_options.driver = linalg::SvdDriver::Default;
        return std::invoke(factorizer, std::move(retry), sector_options);
      }
    };
    auto exact = detail::retain_host_svd_result(factor());
    sector_results[sector].emplace(
        sector_type{.charge = domain.charge,
                    .domain_fragments = std::move(domain.fragments),
                    .codomain_fragments = std::move(codomain.fragments),
                    .stored_source_keys = std::move(stored_source_keys),
                    .left_singular_vectors = std::move(exact.left_singular_vectors),
                    .singular_values = std::move(exact.singular_values),
                    .host_singular_values = std::move(exact.host_singular_values),
                    .right_singular_vectors_adjoint = std::move(exact.right_singular_vectors_adjoint),
                    .exact_driver = sector_options.driver});
  };

  std::vector<std::size_t> sector_order(sector_inputs.size());
  std::iota(sector_order.begin(), sector_order.end(), 0);
  auto estimated_cost = [&](std::size_t sector) {
    std::size_t const rows = sector_inputs[sector].codomain.flattened_extent;
    std::size_t const columns = sector_inputs[sector].domain.flattened_extent;
    return rows * columns * std::min(rows, columns);
  };
  std::ranges::stable_sort(sector_order,
                           [&](std::size_t lhs, std::size_t rhs) { return estimated_cost(lhs) > estimated_cost(rhs); });

  performance::measure_batch(
      measurements, batch_event, sector_order.size(),
      [&](auto& function) { detail::execute_sector_batch(block_execution_policy{}, sector_order.size(), function); },
      [&](std::size_t task) { factorize_sector(sector_order[task]); });

  std::vector<sector_type> sectors;
  sectors.reserve(sector_results.size());
  for (auto& sector : sector_results)
    sectors.push_back(std::move(sector).value());

  return decomposition_type{tensor.symmetry(), tensor.codomain(), tensor.domain(), options, std::move(sectors), p};
}

/// \brief Factorize an immediate BlockTensorView with performance measurements.
template <ImmediateBlockTensorView Tensor, class Measurements, class Event>
  requires PlanarBlockTensor<Tensor> && detail::HostSectorSvdScalar<block_tensor_value_t<Tensor>> &&
           performance::BatchMeasurementPolicy<Measurements, Event>
[[nodiscard]] auto block_svd(Tensor const& tensor, linalg::SvdOptions options, Measurements& measurements,
                             Event batch_event)
{
  auto factorizer = [](auto&& matrix, linalg::SvdOptions sector_options) {
    linalg::svd_op const operation{.left = sector_options.left,
                                   .right = sector_options.right,
                                   .driver = sector_options.driver,
                                   .recover_nonconvergence = true};
    return linalg::detail::svd_from_transferable_matrix(std::move(matrix), operation, precision_of(matrix));
  };
  return block_svd(tensor, options, measurements, batch_event, factorizer);
}

/// \brief Factorize an immediate BlockTensorView independently by conserved charge.
/// \details This ordinary overload instantiates no performance measurements.
/// \tparam Tensor Immediate BlockTensor-level input view.
/// \param tensor Immediate tensor to factorize.
/// \param options Dense provider driver and singular-vector extents.
/// \return Reusable per-charge decomposition and globally ordered spectrum.
template <ImmediateBlockTensorView Tensor>
  requires PlanarBlockTensor<Tensor> && detail::HostSectorSvdScalar<block_tensor_value_t<Tensor>>
[[nodiscard]] auto block_svd(Tensor const& tensor, linalg::SvdOptions options = {})
{
  performance::NoMeasurements measurements;
  return block_svd(tensor, options, measurements, nullptr);
}

#if UNI20_BACKEND_CUSOLVER
namespace detail
{
template <std::size_t Rank, MutableTensorView Tensor>
  requires std::same_as<tensor_storage_policy_t<Tensor>, CudaStorage>
[[nodiscard]] auto make_cuda_strided_view(Tensor& tensor, std::array<std::size_t, Rank> const& extents,
                                          std::array<std::size_t, Rank> const& strides, std::size_t offset)
{
  auto mutable_base = mdspec_of(tensor);
  auto const_base = mdspec_of(std::as_const(tensor));
  using mutable_base_type = std::remove_cvref_t<decltype(mutable_base)>;
  using const_base_type = std::remove_cvref_t<decltype(const_base)>;
  using index_type = typename mutable_base_type::index_type;
  using extents_type = uni20::dextents<index_type, Rank>;
  using layout_type = uni20::layout_stride;
  using mapping_type = typename layout_type::template mapping<extents_type>;
  using mutable_mdspec_type =
      mdspec<typename mutable_base_type::element_type, extents_type, layout_type,
             typename mutable_base_type::accessor_type, typename mutable_base_type::data_descriptor_type>;
  using const_mdspec_type =
      mdspec<typename const_base_type::element_type, extents_type, layout_type, typename const_base_type::accessor_type,
             typename const_base_type::data_descriptor_type>;

  auto view_extents = [&]<std::size_t... Axis>(std::index_sequence<Axis...>) {
    return extents_type{static_cast<index_type>(extents[Axis])...};
  }(std::make_index_sequence<Rank>{});
  std::array<index_type, Rank> view_strides{};
  for (std::size_t axis = 0; axis < Rank; ++axis)
    view_strides[axis] = static_cast<index_type>(strides[axis]);
  mapping_type mapping(view_extents, view_strides);
  return MdspecTensorView<mutable_mdspec_type, const_mdspec_type, CudaStorage>{
      mutable_mdspec_type{mutable_base.data_descriptor().offset_by(offset), mapping, mutable_base.accessor()},
      const_mdspec_type{const_base.data_descriptor().offset_by(offset), mapping, const_base.accessor()}};
}

template <std::size_t Rank, TensorView Tensor>
  requires std::same_as<tensor_storage_policy_t<Tensor>, CudaStorage>
[[nodiscard]] auto make_const_cuda_strided_view(Tensor const& tensor, std::array<std::size_t, Rank> const& extents,
                                                std::array<std::size_t, Rank> const& strides, std::size_t offset)
{
  auto base = mdspec_of(tensor);
  using base_type = std::remove_cvref_t<decltype(base)>;
  using index_type = typename base_type::index_type;
  using extents_type = uni20::dextents<index_type, Rank>;
  using layout_type = uni20::layout_stride;
  using mapping_type = typename layout_type::template mapping<extents_type>;
  using mdspec_type = mdspec<typename base_type::element_type, extents_type, layout_type,
                             typename base_type::accessor_type, typename base_type::data_descriptor_type>;

  auto view_extents = [&]<std::size_t... Axis>(std::index_sequence<Axis...>) {
    return extents_type{static_cast<index_type>(extents[Axis])...};
  }(std::make_index_sequence<Rank>{});
  std::array<index_type, Rank> view_strides{};
  for (std::size_t axis = 0; axis < Rank; ++axis)
    view_strides[axis] = static_cast<index_type>(strides[axis]);
  mapping_type mapping(view_extents, view_strides);
  mdspec_type view{base.data_descriptor().offset_by(offset), mapping, base.accessor()};
  return MdspecTensorView<mdspec_type, mdspec_type, CudaStorage>{view, view};
}

template <MutableRankedTensorView<2> Output, RankedTensorView<2> Input>
  requires std::same_as<tensor_storage_policy_t<Output>, CudaStorage> &&
           std::same_as<tensor_storage_policy_t<Input>, CudaStorage>
void copy_transposed_cuda_matrix(Output& output, Input const& input)
{
  ERROR_IF(output.extent(0) != input.extent(1) || output.extent(1) != input.extent(0),
           "CUDA transpose copy requires reversed matrix extents");
  auto input_spec = mdspec_of(input);
  auto transposed = make_const_cuda_strided_view<2>(
      input, {static_cast<std::size_t>(input.extent(1)), static_cast<std::size_t>(input.extent(0))},
      {static_cast<std::size_t>(input_spec.stride(1)), static_cast<std::size_t>(input_spec.stride(0))}, 0);
  uni20::copy(output, transposed);
}

template <class Scalar> void set_cuda_identity(CudaMatrix<Scalar>& matrix)
{
  uni20::fill(matrix, Scalar{});
  std::size_t const diagonal_extent =
      std::min(static_cast<std::size_t>(matrix.extent(0)), static_cast<std::size_t>(matrix.extent(1)));
  if (diagonal_extent == 0) return;

  auto matrix_spec = mdspec_of(matrix);
  auto diagonal = make_cuda_strided_view<1>(
      matrix, {diagonal_extent},
      {static_cast<std::size_t>(matrix_spec.stride(0)) + static_cast<std::size_t>(matrix_spec.stride(1))}, 0);
  uni20::fill(diagonal, Scalar{1});
}

template <BlockTensorView Tensor, class DomainSector, class CodomainSector>
[[nodiscard]] auto assemble_cuda_sector(cuda::DeviceResources& resources, Tensor const& tensor,
                                        DomainSector const& domain, CodomainSector const& codomain,
                                        std::vector<typename block_tensor_type_t<Tensor>::key_type>& stored_keys)
{
  using scalar_type = block_tensor_value_t<Tensor>;
  CudaMatrix<scalar_type> matrix(uninitialized, resources, static_cast<index_type>(codomain.flattened_extent),
                                 static_cast<index_type>(domain.flattened_extent));
  auto const spec = mdspec_of(matrix);
  auto const row_stride = static_cast<std::size_t>(spec.stride(0));
  auto const column_stride = static_cast<std::size_t>(spec.stride(1));
  auto rectangle = [&](auto const& rows, auto const& columns) {
    return make_cuda_strided_view<2>(matrix, {rows.flattened_extent, columns.flattened_extent},
                                     {row_stride, column_stride},
                                     rows.sector_offset * row_stride + columns.sector_offset * column_stride);
  };
  stored_keys = assemble_sector_blocks(
      tensor, codomain, domain,
      [&](auto const& block, auto const& rows, auto const& columns) { uni20::copy(rectangle(rows, columns), block); },
      [&](auto const& rows, auto const& columns) { uni20::fill(rectangle(rows, columns), scalar_type{}); });
  return matrix;
}

template <class Scalar>
[[nodiscard]] auto cuda_svd_resident_result(cuda::DeviceResources& resources, CudaMatrix<Scalar>& matrix_work,
                                            linalg::SvdOptions options)
{
  std::size_t const rows = static_cast<std::size_t>(matrix_work.extent(0));
  std::size_t const columns = static_cast<std::size_t>(matrix_work.extent(1));
  std::size_t const rank = std::min(rows, columns);
  std::size_t const left_columns = options.left == linalg::SvdVectorExtent::Full ? rows : rank;
  std::size_t const right_rows = options.right == linalg::SvdVectorExtent::Full ? columns : rank;
  using real_type = make_real_t<Scalar>;
  CudaTensor<real_type, 1> device_values(uninitialized, resources, rank);
  CudaMatrix<Scalar> device_left(uninitialized, resources, rows, left_columns);
  CudaMatrix<Scalar> device_right(uninitialized, resources, right_rows, columns);

  if (rank == 0)
  {
    set_cuda_identity(device_left);
    set_cuda_identity(device_right);
    return BlockSvdFactorizationResult<decltype(device_left), decltype(device_values), decltype(device_right)>{
        .left_singular_vectors = std::move(device_left),
        .singular_values = std::move(device_values),
        .host_singular_values = {},
        .right_singular_vectors_adjoint = std::move(device_right)};
  }

  if (rows >= columns)
  {
    linalg::singular_value_decomposition(linalg::CusolverBackend{}, device_values, device_left, device_right,
                                         matrix_work, options);
  }
  else
  {
    // A^T = U S Vh implies A = (Vh)^T S U^T, also for complex entries.
    CudaMatrix<Scalar> transposed_work(uninitialized, resources, columns, rows);
    copy_transposed_cuda_matrix(transposed_work, matrix_work);
    CudaMatrix<Scalar> transposed_left(uninitialized, resources, columns, right_rows);
    CudaMatrix<Scalar> transposed_right(uninitialized, resources, left_columns, rows);
    std::swap(options.left, options.right);
    linalg::singular_value_decomposition(linalg::CusolverBackend{}, device_values, transposed_left, transposed_right,
                                         transposed_work, options);
    copy_transposed_cuda_matrix(device_left, transposed_right);
    copy_transposed_cuda_matrix(device_right, transposed_left);
  }

  ColumnMajorTensor<real_type, 1> values(uninitialized, rank);
  uni20::copy(values, device_values);
  std::vector<real_type> host_values(rank);
  for (std::size_t index = 0; index < rank; ++index)
    host_values[index] = values[static_cast<uni20::index_type>(index)];
  return BlockSvdFactorizationResult<decltype(device_left), decltype(device_values), decltype(device_right)>{
      .left_singular_vectors = std::move(device_left),
      .singular_values = std::move(device_values),
      .host_singular_values = std::move(host_values),
      .right_singular_vectors_adjoint = std::move(device_right)};
}
// Borrowed, strided matrices already have the required axes. Combining
// multiple axes requires a contiguous column-major block.
template <class Tensor>
concept CudaSectorSource =
    PlanarBlockTensor<Tensor> && (!ImmediateBlockTensorView<Tensor>) && (!DiagonalBlockTensorView<Tensor>) &&
    linalg::detail::cusolver_backend::CusolverScalar<block_tensor_value_t<Tensor>> &&
    cuda::BufferMdspec<tensor_mdspec_t<block_tensor_const_block_t<Tensor>>> &&
    (ColumnMajorSectorBlock<block_tensor_const_block_t<Tensor>> ||
     (BoundaryBlockShape<block_tensor_codomain_t<Tensor>>::dense_block_order == 1 &&
      BoundaryBlockShape<block_tensor_domain_t<Tensor>>::dense_block_order == 1)) &&
    requires(Tensor const& tensor) {
      { tensor.allocation_context() } -> std::same_as<cuda::DeviceResources&>;
    };
} // namespace detail

/// \brief Factorize a packed CUDA BlockTensor by charge through cuSOLVER.
/// \details CUDA sector assembly writes each stored block and zeros only missing rectangles.
///          Each contiguous boundary group is combined in column-major order.
///          Tall sectors are factorized directly; wide sectors factor their
///          transpose and transpose the resulting factors on-device. Provider
///          factors and singular-value tensors remain CUDA-resident. Only a
///          compact singular-value copy is retained on the host for global
///          truncation selection.
/// \throws std::invalid_argument For any driver other than `Default`.
/// \param tensor Descriptor-backed CUDA tensor to factorize.
/// \param options Dense provider driver and singular-vector extents.
/// \param measurements Explicit measurement policy or collector.
/// \param batch_event Event identifying the sector-factorization batch.
/// \return Reusable per-charge resident decomposition and globally ordered spectrum.
template <BlockTensorView Tensor, class Measurements, class Event>
  requires detail::CudaSectorSource<Tensor> && performance::BatchMeasurementPolicy<Measurements, Event>
[[nodiscard]] auto block_svd(Tensor const& tensor, linalg::SvdOptions options, Measurements& measurements,
                             Event batch_event)
{
  using scalar_type = block_tensor_value_t<Tensor>;
  using block_execution_policy = typename block_tensor_type_t<Tensor>::storage_policy::block_execution_policy;
  using decomposition_type =
      BlockSvdDecomposition<scalar_type, block_tensor_codomain_t<Tensor>, block_tensor_domain_t<Tensor>,
                            block_execution_policy, CudaMatrix<scalar_type>, CudaTensor<make_real_t<scalar_type>, 1>,
                            cuda::DeviceResources, block_tensor_category_t<Tensor>>;
  using sector_type = typename decomposition_type::Sector;

  linalg::detail::validate_cuda_svd_driver(options);
  detail::require_block_svd_driver(options.driver);
  auto& resources = tensor.allocation_context();

  auto sector_inputs = detail::svd_sector_inputs(tensor, options);
  std::vector<std::optional<sector_type>> sector_results(sector_inputs.size());
  auto factorize_sector = [&](std::size_t sector) {
    auto& domain = sector_inputs[sector].domain;
    auto& codomain = sector_inputs[sector].codomain;
    std::vector<typename decomposition_type::source_key_type> stored_source_keys;
    auto matrix = detail::assemble_cuda_sector(resources, tensor, domain, codomain, stored_source_keys);
    auto exact = detail::cuda_svd_resident_result(resources, matrix, options);
    sector_results[sector].emplace(
        sector_type{.charge = domain.charge,
                    .domain_fragments = std::move(domain.fragments),
                    .codomain_fragments = std::move(codomain.fragments),
                    .stored_source_keys = std::move(stored_source_keys),
                    .left_singular_vectors = std::move(exact.left_singular_vectors),
                    .singular_values = std::move(exact.singular_values),
                    .host_singular_values = std::move(exact.host_singular_values),
                    .right_singular_vectors_adjoint = std::move(exact.right_singular_vectors_adjoint)});
  };

  std::vector<std::size_t> sector_order(sector_inputs.size());
  std::iota(sector_order.begin(), sector_order.end(), 0);
  auto estimated_cost = [&](std::size_t sector) {
    std::size_t const rows = sector_inputs[sector].codomain.flattened_extent;
    std::size_t const columns = sector_inputs[sector].domain.flattened_extent;
    return rows * columns * std::min(rows, columns);
  };
  std::ranges::stable_sort(sector_order,
                           [&](std::size_t lhs, std::size_t rhs) { return estimated_cost(lhs) > estimated_cost(rhs); });
  performance::measure_batch(
      measurements, batch_event, sector_order.size(),
      [&](auto& function) { detail::execute_sector_batch(block_execution_policy{}, sector_order.size(), function); },
      [&](std::size_t task) { factorize_sector(sector_order[task]); });

  std::vector<sector_type> sectors;
  sectors.reserve(sector_results.size());
  for (auto& sector : sector_results)
    sectors.push_back(std::move(sector).value());
  return decomposition_type{tensor.symmetry(), tensor.codomain(),  tensor.domain(),
                            options,           std::move(sectors), resources};
}

/// \brief Factorize a packed CUDA BlockTensor without measurements.
template <BlockTensorView Tensor>
  requires detail::CudaSectorSource<Tensor>
[[nodiscard]] auto block_svd(Tensor const& tensor, linalg::SvdOptions options = {})
{
  performance::NoMeasurements measurements;
  return block_svd(tensor, options, measurements, nullptr);
}
#endif

/// \brief Build an arbitrary paired-state selection and its exact statistics.
template <uni20::Real Real, symmetry::UniqueFusionCategory CategoryType>
[[nodiscard]] auto make_svd_selection(std::span<BlockSvdState<Real, CategoryType> const> spectrum,
                                      std::span<BlockSvdStateId const> requested) -> BlockSvdSelection<Real>
{
  auto [canonical, selected] = detail::canonical_sector_selection(spectrum, requested);
  auto statistics = detail::summarize_svd_selection(spectrum, std::span<unsigned char const>{selected});
  return BlockSvdSelection<Real>{std::move(canonical), std::move(statistics)};
}

/// \brief Apply the standard truncation policy to a globally sorted block-SVD spectrum.
template <uni20::Real Real, symmetry::UniqueFusionCategory CategoryType>
[[nodiscard]] auto select_svd_states(std::span<BlockSvdState<Real, CategoryType> const> spectrum,
                                     linalg::SvdTruncationPolicy<Real> const& policy) -> BlockSvdSelection<Real>
{
  std::vector<Real> values;
  values.reserve(spectrum.size());
  for (auto const& state : spectrum)
    values.push_back(state.singular_value);
  auto statistics = linalg::select_svd_truncation(std::span<Real const>{values}, policy);

  std::vector<BlockSvdStateId> selected;
  selected.reserve(statistics.retained_rank);
  for (std::size_t ordinal = 0; ordinal < statistics.retained_rank; ++ordinal)
    selected.push_back(spectrum[ordinal].id);
  return BlockSvdSelection<Real>{std::move(selected), std::move(statistics)};
}

/// \brief Select every paired state not present in an existing selection.
template <uni20::Real Real, symmetry::UniqueFusionCategory CategoryType>
[[nodiscard]] auto complement_svd_selection(std::span<BlockSvdState<Real, CategoryType> const> spectrum,
                                            BlockSvdSelection<Real> const& selection) -> BlockSvdSelection<Real>
{
  auto [canonical, selected] = detail::canonical_sector_selection(spectrum, selection.state_ids());
  static_cast<void>(canonical);
  std::vector<BlockSvdStateId> complement;
  complement.reserve(spectrum.size() - selection.state_ids().size());
  for (std::size_t ordinal = 0; ordinal < spectrum.size(); ++ordinal)
  {
    if (!selected[ordinal]) complement.push_back(spectrum[ordinal].id);
  }
  return make_svd_selection(spectrum, std::span<BlockSvdStateId const>{complement});
}

namespace detail
{

template <class Decomposition>
concept PlanarBlockSvd = symmetry::UniqueFusionCategory<typename Decomposition::category_type> &&
                         requires(Decomposition const& decomposition) {
                           decomposition.sectors().front().singular_values;
                           decomposition.spectrum();
                         };

// Two-site MPS splitting also relies on the crossing rules of the network.
template <class Decomposition>
concept BosonicAbelianSvd =
    PlanarBlockSvd<Decomposition> && std::same_as<typename Decomposition::category_type, symmetry::BosonicAbelian>;

#if UNI20_BACKEND_CUSOLVER
// View both factors as columns of vectors. For Vh this swaps the strides
// without moving or conjugating any entries. A prefix needs just one run.
template <std::size_t VectorAxis, class Output, class Input, class Values, class Fragment>
void write_cuda_svd_vectors(Output& output, Input const& input, Values const& values, Fragment const& fragment,
                            std::span<std::size_t const> indices, bool absorb)
{
  constexpr std::size_t entry_axis = 1 - VectorAxis;
  auto strides = [](auto const& matrix) {
    auto const spec = mdspec_of(matrix);
    return std::array{static_cast<std::size_t>(spec.stride(entry_axis)),
                      static_cast<std::size_t>(spec.stride(VectorAxis))};
  };
  auto const dst = strides(output);
  auto const src = strides(input);
  for (std::size_t first = 0; first < indices.size();)
  {
    std::size_t end = first + 1;
    while (end < indices.size() && indices[end] == indices[end - 1] + 1)
      ++end;
    auto const shape = std::array{fragment.flattened_extent, end - first};
    auto target = make_cuda_strided_view<2>(output, shape, dst, first * dst[1]);
    auto source =
        make_const_cuda_strided_view<2>(input, shape, src, fragment.sector_offset * src[0] + indices[first] * src[1]);
    uni20::copy(target, source);
    if (absorb)
    {
      auto weights = make_const_cuda_strided_view<1>(values, {end - first}, {1}, indices[first]);
      linalg::scale_columns(target, weights);
    }
    first = end;
  }
}
#endif

template <class Decomposition>
auto make_left_singular_vectors(Decomposition const& decomposition, SectorSelectionPlan const& plan,
                                bool absorb_singular_values = false)
{
  return make_sector_columns(
      decomposition, plan,
      [&](auto& output, auto const& source, auto const& fragment, std::span<std::size_t const> indices) {
        if constexpr (ImmediateTensorView<typename Decomposition::matrix_type>)
        {
          write_host_sector_columns(output, fragment, indices, [&](index_type row, std::size_t column) {
            auto value = source.left_singular_vectors[row, static_cast<index_type>(column)];
            if (absorb_singular_values) value *= source.host_singular_values[column];
            return value;
          });
        }
#if UNI20_BACKEND_CUSOLVER
        else
        {
          write_cuda_svd_vectors<1>(output, source.left_singular_vectors, source.singular_values, fragment, indices,
                                    absorb_singular_values);
        }
#endif
      });
}

template <class Decomposition>
auto make_right_singular_vectors_adjoint(Decomposition const& decomposition, SectorSelectionPlan const& plan,
                                         bool absorb_singular_values = false)
{
  using scalar_type = typename Decomposition::scalar_type;
  using output_type = BlockTensor<scalar_type, Codomain<BlockSpace>, typename Decomposition::domain_type,
                                  sector_factor_storage_t<Decomposition>, typename Decomposition::category_type>;
  using key_type = typename output_type::key_type;

  std::vector<key_type> keys;
  for (std::size_t sector = 0; sector < decomposition.sectors().size(); ++sector)
  {
    if (!plan.bond_coordinates[sector]) continue;
    for (auto const& fragment : decomposition.sectors()[sector].domain_fragments)
    {
      auto const coordinates =
          concatenate_coordinates(std::array{*plan.bond_coordinates[sector]}, fragment.coordinates);
      keys.emplace_back(coordinates);
    }
  }

  auto result = [&] {
    if constexpr (requires {
                    output_type(uninitialized, decomposition.symmetry(), Codomain{plan.bond_space},
                                decomposition.domain(), keys, decomposition.allocation_context());
                  })
      return output_type(uninitialized, decomposition.symmetry(), Codomain{plan.bond_space}, decomposition.domain(),
                         std::move(keys), decomposition.allocation_context());
    else
      return output_type(uninitialized, decomposition.symmetry(), Codomain{plan.bond_space}, decomposition.domain(),
                         std::move(keys), decomposition.working_precision());
  }();
  for (std::size_t sector = 0; sector < decomposition.sectors().size(); ++sector)
  {
    if (!plan.bond_coordinates[sector]) continue;
    auto const& source = decomposition.sectors()[sector];
    for (auto const& fragment : source.domain_fragments)
    {
      auto const coordinates =
          concatenate_coordinates(std::array{*plan.bond_coordinates[sector]}, fragment.coordinates);
      auto block = result.block(key_type{coordinates});
      auto const& indices = plan.sector_indices[sector];
      auto output = sector_matrix_view(block, indices.size(), fragment.flattened_extent);
      if constexpr (ImmediateTensorView<typename Decomposition::matrix_type>)
      {
        for (std::size_t column = 0; column < fragment.flattened_extent; ++column)
          for (std::size_t selected_index = 0; selected_index < indices.size(); ++selected_index)
          {
            auto const index = indices[selected_index];
            auto value = source.right_singular_vectors_adjoint[index, fragment.sector_offset + column];
            if (absorb_singular_values) value *= source.host_singular_values[index];
            output[selected_index, column] = value;
          }
      }
#if UNI20_BACKEND_CUSOLVER
      else
      {
        write_cuda_svd_vectors<0>(output, source.right_singular_vectors_adjoint, source.singular_values, fragment,
                                  indices, absorb_singular_values);
      }
#endif
    }
  }
  return result;
}

template <class Decomposition>
[[nodiscard]] auto
materialize_svd_with_absorption(Decomposition const& decomposition,
                                BlockSvdSelection<typename Decomposition::real_type> const& selection,
                                BlockSvdMaterializationOptions options, bool absorb_left, bool absorb_right)
{
  auto [state_ids, selected] = canonical_sector_selection(decomposition.spectrum(), selection.state_ids());
  auto truncation = summarize_svd_selection(decomposition.spectrum(), std::span<unsigned char const>{selected});
  // The rank adjustment describes the original choice of IDs, even when replayed on another spectrum.
  truncation.cluster_adjustment = selection.truncation().cluster_adjustment;
  auto plan =
      make_sector_selection_plan(decomposition, state_ids, std::move(options.bond_label), [](auto const& sector) {
        return static_cast<std::size_t>(sector.singular_values.extent(0));
      });
  auto left = make_left_singular_vectors(decomposition, plan, absorb_left);
  auto values = make_host_sector_diagonal(
      decomposition, plan, [](auto const& sector, std::size_t index) { return sector.host_singular_values[index]; });
  auto right = make_right_singular_vectors_adjoint(decomposition, plan, absorb_right);
  return BlockSvdMaterialization<decltype(left), decltype(values), decltype(right),
                                 linalg::SvdTruncationInfo<typename Decomposition::real_type>>{
      .left_singular_vectors = std::move(left),
      .singular_values = std::move(values),
      .right_singular_vectors_adjoint = std::move(right),
      .truncation = std::move(truncation)};
}

} // namespace detail

/// \brief Materialize paired left, singular-value, and right-adjoint factors.
/// \details Selection identities are canonicalized against this decomposition.
///          Returned truncation statistics are derived from this decomposition's
///          spectrum, even when the selection was created from a compatible
///          decomposition with different singular values.
template <detail::PlanarBlockSvd Decomposition>
[[nodiscard]] auto materialize_svd(Decomposition const& decomposition,
                                   BlockSvdSelection<typename Decomposition::real_type> const& selection,
                                   BlockSvdMaterializationOptions options = {})
{
  return detail::materialize_svd_with_absorption(decomposition, selection, std::move(options), false, false);
}

/// \brief Materialize selected left singular vectors, including full null-space vectors.
template <detail::PlanarBlockSvd Decomposition, detail::BlockSvdStateSelection Selection>
[[nodiscard]] auto materialize_left_singular_vectors(Decomposition const& decomposition, Selection const& selection,
                                                     BlockSvdMaterializationOptions options = {})
{
  auto plan = detail::make_sector_selection_plan(
      decomposition, selection.state_ids(), std::move(options.bond_label),
      [](auto const& sector) { return static_cast<std::size_t>(sector.left_singular_vectors.extent(1)); });
  return detail::make_left_singular_vectors(decomposition, plan);
}

/// \brief Materialize selected right singular vectors adjoint, including full null-space vectors.
template <detail::PlanarBlockSvd Decomposition, detail::BlockSvdStateSelection Selection>
[[nodiscard]] auto materialize_right_singular_vectors_adjoint(Decomposition const& decomposition,
                                                              Selection const& selection,
                                                              BlockSvdMaterializationOptions options = {})
{
  auto plan = detail::make_sector_selection_plan(
      decomposition, selection.state_ids(), std::move(options.bond_label),
      [](auto const& sector) { return static_cast<std::size_t>(sector.right_singular_vectors_adjoint.extent(0)); });
  return detail::make_right_singular_vectors_adjoint(decomposition, plan);
}

/// \brief Dense driver actually used for one sector solve.
enum class BlockSvdDriver
{
  Gesvd,
  Gesdd,
  Bdsdc,
  SelectedEigh
};

/// \brief One charge sector solve. The staged host driver counts only transformed triplets.
struct BlockSvdSolve
{
    symmetry::QNum charge;
    BlockSvdDriver driver;
    std::size_t available_rank;
    std::size_t computed_rank;
};

using BlockSvdReport = std::vector<BlockSvdSolve>;

namespace detail
{
template <class A>
concept BlockSvdInput = BlockTensorView<A> && requires(A const& a) { block_svd(a); };

template <class Decomposition> void append_exact_svd_report(BlockSvdReport& report, Decomposition const& decomposition)
{
  for (auto const& sector : decomposition.sectors())
  {
    auto const rank = sector.host_singular_values.size();
    auto const driver =
        sector.exact_driver == linalg::SvdDriver::DivideAndConquer ? BlockSvdDriver::Gesdd : BlockSvdDriver::Gesvd;
    report.push_back({sector.charge, driver, rank, rank});
  }
}

inline void require_paired_svd(linalg::SvdOptions options)
{
  if (options.left != linalg::SvdVectorExtent::Reduced || options.right != linalg::SvdVectorExtent::Reduced)
    throw std::invalid_argument("paired BlockTensor SVD requires reduced vectors. Use block_svd for full bases");
}

template <class Decomposition>
auto paired_svd_diagonal(Decomposition const& decomposition, SectorSelectionPlan const& plan)
{
  if constexpr (ImmediateTensorView<typename Decomposition::matrix_type>)
    return make_host_sector_diagonal(decomposition, plan,
                                     [](auto const& sector, std::size_t i) { return sector.host_singular_values[i]; });
#if UNI20_BACKEND_CUSOLVER
  else
    // A global prefix keeps a prefix of each sector, including when a tie is split by index.
    return make_sector_diagonal<CudaStorage>(decomposition, plan, [](auto& diagonal, auto const& sector, auto const&) {
      linalg::detail::copy_prefix(diagonal, sector.singular_values);
    });
#endif
}

template <class Decomposition>
auto paired_svd_factors(Decomposition const& decomposition,
                        BlockSvdSelection<typename Decomposition::real_type> const& selection)
{
  auto plan = make_sector_selection_plan(decomposition, selection.state_ids(), {}, [](auto const& sector) {
    return static_cast<std::size_t>(sector.singular_values.extent(0));
  });
  return linalg::SvdResult{make_left_singular_vectors(decomposition, plan), paired_svd_diagonal(decomposition, plan),
                           make_right_singular_vectors_adjoint(decomposition, plan)};
}
#if UNI20_BACKEND_CUSOLVER
// An eigenvector of [0 A; A† 0] for a positive eigenvalue is (u,v)/sqrt(2).
// Only the upper triangle is read. Reverse the ascending eigenpairs in device memory.
template <std::size_t N, class Matrix>
auto reversed_eigenpairs(Matrix const& input, std::size_t offset, std::array<index_type, N> shape,
                         std::array<index_type, N> strides)
{
  auto base = mdspec_of(input);
  using M = decltype(base);
  using E = dextents<index_type, N>;
  using S = mdspec<typename M::element_type, E, layout_signed_stride, typename M::accessor_type,
                   typename M::data_descriptor_type>;
  S view{base.data_descriptor().offset_by(offset), layout_signed_stride::mapping<E>{E{shape}, strides},
         base.accessor()};
  return MdspecTensorView<S, S, CudaStorage>{view, view};
}

template <class T> auto cuda_leading_svd(cuda::DeviceResources& resources, CudaMatrix<T> const& a, std::size_t count)
{
  using R = make_real_t<T>;
  auto const m = a.extent(0), n = a.extent(1), h = m + n, k = static_cast<index_type>(count);
  CudaMatrix<T> work(resources, h, h);
  auto upper = make_cuda_strided_view<2>(work, {static_cast<std::size_t>(m), static_cast<std::size_t>(n)},
                                         {1, static_cast<std::size_t>(h)}, static_cast<std::size_t>(m * h));
  copy(upper, a);
  CudaTensor<R, 1> values(uninitialized, resources, k);
  CudaMatrix<T> vectors(uninitialized, resources, h, k);
  auto w = mdspec_of(values), z = mdspec_of(vectors), matrix = mdspec_of(work);
  linalg::dispatch_kernel(
      linalg::CusolverBackend{},
      linalg::selected_self_adjoint_eigh_op{.indices = {h - k, h}, .triangle = linalg::MatrixTriangle::Upper}, w, z,
      matrix);
  CudaMatrix<T> u(uninitialized, resources, m, k), vh(uninitialized, resources, k, n);
  CudaTensor<R, 1> s(uninitialized, resources, k);
  auto const scale = linalg::scale{math::sqrt(R{2})};
  assign_transform(u, scale, reversed_eigenpairs<2>(vectors, 0, {m, k}, {1, -h}));
  assign_transform(vh, scale, reversed_eigenpairs<2>(vectors, m, {k, n}, {-h, 1}));
  if constexpr (Complex<T>) conjugate_inplace(vh);
  assign_transform(s, linalg::scale{R{1}}, reversed_eigenpairs<1>(values, 0, {k}, {-1}));
  return linalg::SvdResult{std::move(u), std::move(s), std::move(vh)};
}

template <class R> struct OmittedSvdNorm
{
    R unit{};
    R value{};
};

// CUDA measures the uncomputed tail from the residual. Subtracting nearly
// equal squared norms can erase the entire discarded weight.
template <class Matrix, class Result> auto omitted_svd_norm(Matrix& matrix, Result const& result)
{
  using T = tensor_element_t<Matrix>;
  auto scaled =
      make_tensor_like(uninitialized, matrix, result.left_singular_vectors.extent(0), result.singular_values.extent(0));
  // Split the leading value into two square roots so the unit and its
  // reciprocal stay representable even at the ends of the scalar range.
  // Scale both terms during the existing copy and GEMM.
  using R = make_real_t<T>;
  R const unit = math::sqrt(result.host_singular_values.front());
  R const inverse = R{1} / unit;
  assign_transform(scaled, linalg::scale{inverse}, result.left_singular_vectors);
  linalg::scale_columns(scaled, result.singular_values);
  linalg::gemm(matrix, T{-1}, scaled, result.right_singular_vectors_adjoint, T{inverse});
  return OmittedSvdNorm<R>{unit, uni20::norm_host(matrix)};
}
#endif

// The staged decomposition stores the factor type of the consuming full SVD,
// which can differ from a selected driver's factors in the mapping type alone.
// Adopting the column-major storage changes the type without a copy.
template <class Factor, class Tensor> Factor as_sector_factor(Tensor&& tensor)
{
  if constexpr (std::same_as<std::remove_cvref_t<Tensor>, Factor>)
    return std::forward<Tensor>(tensor);
  else
  {
    auto const rows = static_cast<std::size_t>(tensor.extent(0));
    auto const columns = static_cast<std::size_t>(tensor.extent(1));
    return linalg::detail::adopt_svd_factor<Factor>(std::move(tensor), rows, columns,
                                                    blas::checked_blas_int(std::max<std::size_t>(rows, 1)));
  }
}

template <class Decomposition, class Result> auto as_sector_result(Result&& result)
{
  using Matrix = typename Decomposition::matrix_type;
  return BlockSvdFactorizationResult<Matrix, typename Decomposition::singular_value_tensor_type, Matrix>{
      .left_singular_vectors = as_sector_factor<Matrix>(std::move(result.left_singular_vectors)),
      .singular_values = std::move(result.singular_values),
      .host_singular_values = std::move(result.host_singular_values),
      .right_singular_vectors_adjoint = as_sector_factor<Matrix>(std::move(result.right_singular_vectors_adjoint))};
}

template <BlockSvdInput A, class R>
auto host_truncated_svd(A const& input, linalg::SvdTruncationPolicy<R> const& policy, BlockSvdReport* report)
{
  using D = decltype(block_svd(input));
  using Sector = typename D::Sector;
  using State = BlockSvdState<R, typename D::category_type>;
  using Reduction = linalg::lapack_detail::SvdReduction<typename D::scalar_type>;
  auto inputs = svd_sector_inputs(input, {});
  auto const precision = precision_of(input);
  std::vector<std::optional<Reduction>> reductions(inputs.size());
  std::vector<Sector> sectors;
  sectors.reserve(inputs.size());
  for (auto const& sector : inputs)
    sectors.push_back({sector.domain.charge, {}, {}, {}, {}, {}, {}, {}});

  auto store = [&](Sector& sector, auto&& factors) {
    auto result = as_sector_result<D>(retain_host_svd_result(std::move(factors)));
    sector.left_singular_vectors = std::move(result.left_singular_vectors);
    sector.singular_values = std::move(result.singular_values);
    sector.host_singular_values = std::move(result.host_singular_values);
    sector.right_singular_vectors_adjoint = std::move(result.right_singular_vectors_adjoint);
  };
  execute_sector_batch(typename D::block_execution_policy{}, inputs.size(), [&](std::size_t i) {
    auto& [domain, codomain] = inputs[i];
    auto [work, keys] = assemble_host_sector(input, codomain, domain, precision);
    auto& sector = sectors[i];
    sector.domain_fragments = std::move(domain.fragments);
    sector.codomain_fragments = std::move(codomain.fragments);
    sector.stored_source_keys = std::move(keys);
    auto plan = linalg::lapack_detail::try_leading_svd_plan(codomain.flattened_extent, domain.flattened_extent);
    if (plan)
      reductions[i].emplace(linalg::lapack_detail::reduce_svd(std::move(work), *plan));
    else
      // The full driver also handles empty sectors without calling LAPACK.
      store(sector, linalg::svd(std::move(work)));
  });

  std::vector<State> spectrum;
  for (std::size_t i = 0; i < sectors.size(); ++i)
  {
    auto const& s = reductions[i] ? reductions[i]->spectrum : sectors[i].host_singular_values;
    for (std::size_t j = 0; j < s.size(); ++j)
      spectrum.push_back({{sectors[i].charge, j}, s[j]});
  }
  sort_svd_spectrum(spectrum);
  auto selection = select_svd_states(std::span<State const>{spectrum}, policy);
  // Each selected set is a prefix in its charge. Equal values use the same
  // charge and local-index tie break as the reusable decomposition.
  std::vector<std::size_t> counts(inputs.size());
  for (auto const& id : selection.state_ids())
  {
    auto const it = std::ranges::lower_bound(sectors, id.sector, {}, &Sector::charge);
    ++counts[it - sectors.begin()];
  }

  execute_sector_batch(typename D::block_execution_policy{}, inputs.size(), [&](std::size_t i) {
    if (!reductions[i]) return;
    store(sectors[i], linalg::lapack_detail::transform_svd(std::move(*reductions[i]), counts[i]));
  });
  if (report)
    for (std::size_t i = 0; i < sectors.size(); ++i)
    {
      auto const& [domain, codomain] = inputs[i];
      auto const rank = std::min(domain.flattened_extent, codomain.flattened_extent);
      auto const count = sectors[i].host_singular_values.size();
      auto const driver = reductions[i] ? BlockSvdDriver::Bdsdc : BlockSvdDriver::Gesvd;
      report->push_back({sectors[i].charge, driver, rank, count});
    }
  D decomposition(input.symmetry(), input.codomain(), input.domain(), {}, std::move(sectors), precision);
  return linalg::detail::with_truncation_info(paired_svd_factors(decomposition, selection), selection.truncation());
}

#if UNI20_BACKEND_CUSOLVER
template <class T>
auto device_svd_candidates(cuda::DeviceResources& resources, CudaMatrix<T> const& matrix, std::size_t count)
{
  using R = make_real_t<T>;
  auto [u, s, vh] = cuda_leading_svd(resources, matrix, count);

  // Positive and negative eigenvectors can mix. The split factors then lose
  // orthogonality even though U S Vh is accurate. Write U = Qu R and
  // Vh = L Qh, then factor the small core R S L to preserve the product.
  auto const k = s.extent(0);
  CudaMatrix<T> qu(uninitialized, resources, u.extent(0), k);
  CudaMatrix<T> qh(uninitialized, resources, k, vh.extent(1));
  CudaMatrix<T> r(uninitialized, resources, k, k);
  CudaMatrix<T> l(uninitialized, resources, k, k);
  CudaMatrix<T> core(uninitialized, resources, k, k);
  linalg::qr_factorization(linalg::CusolverBackend{}, qu, r, u);
  linalg::lq_factorization(linalg::CusolverBackend{}, l, qh, vh);
  linalg::scale_columns(r, s);
  linalg::gemm(core, T{1}, r, l, T{});
  linalg::singular_value_decomposition(linalg::CusolverBackend{}, s, r, l, core);
  linalg::gemm(u, T{1}, qu, r, T{});
  linalg::gemm(vh, T{1}, l, qh, T{});

  // One Newton step toward the polar factors reduces the rounding error
  // from the two rotations. Reuse the triangular and basis workspaces.
  auto ut = permute<1, 0>(u);
  auto vt = permute<1, 0>(vh);
  linalg::set_matrix(r, T{1}, T{});
  linalg::set_matrix(l, T{1}, T{});
  linalg::gemm(r, T{-0.5}, uni20::conj(ut), u, T{1.5});
  linalg::gemm(l, T{-0.5}, vh, uni20::conj(vt), T{1.5});
  linalg::gemm(qu, T{1}, u, r, T{});
  linalg::gemm(qh, T{1}, l, vh, T{});

  auto host = to_host(s);
  return BlockSvdFactorizationResult<decltype(qu), decltype(s), decltype(qh)>{
      std::move(qu), std::move(s), std::vector<R>(host.data(), host.data() + count), std::move(qh)};
}

template <class R, class Decomposition>
void complete_svd_statistics(linalg::SvdTruncationInfo<R>& info, Decomposition const& decomposition,
                             std::span<OmittedSvdNorm<R> const> omitted, std::size_t available)
{
  if (available == info.available_rank) return;
  info.available_rank = available;
  auto const spectrum = decomposition.spectrum();
  R const scale = spectrum.front().singular_value;
  if (scale == R{}) return;
  SvdNonnegativeSum<R> total, discarded;
  for (auto norm : omitted)
  {
    R const ratio = norm.value * (norm.unit / scale);
    total.add(ratio * ratio);
    discarded.add(ratio * ratio);
  }
  for (std::size_t i = 0; i < spectrum.size(); ++i)
  {
    R const ratio = spectrum[i].singular_value / scale;
    total.add(ratio * ratio);
    if (i >= info.retained_rank) discarded.add(ratio * ratio);
  }
  info.original_squared_norm = scale * scale * total.value();
  info.discarded_weight = discarded.value() / total.value();
}

template <BlockSvdInput A, class R>
auto device_truncated_svd(A const& input, linalg::SvdTruncationPolicy<R> const& policy, BlockSvdReport* report)
{
  using D = decltype(block_svd(input));
  using Sector = typename D::Sector;
  auto inputs = svd_sector_inputs(input, {});
  auto const limit = policy.maximum_retained_extent;
  std::vector<std::optional<Sector>> sectors(inputs.size());
  std::vector<BlockSvdReport> history(inputs.size());
  std::vector<OmittedSvdNorm<R>> omitted(inputs.size());
  std::vector<std::size_t> ranks(inputs.size());
  for (std::size_t i = 0; i < inputs.size(); ++i)
    ranks[i] = std::min(inputs[i].domain.flattened_extent, inputs[i].codomain.flattened_extent);

  auto solve = [&](std::size_t i, std::size_t count) {
    auto const& [domain, codomain] = inputs[i];
    auto const rank = ranks[i];
    std::vector<typename D::source_key_type> keys;
    auto matrix = assemble_cuda_sector(input.allocation_context(), input, domain, codomain, keys);
    auto record = [&](BlockSvdDriver driver, std::size_t computed) {
      if (report) history[i].push_back({domain.charge, driver, rank, computed});
    };
    auto factor = [&] {
      if (count < rank && std::max(domain.flattened_extent, codomain.flattened_extent) <= 3 * rank)
      {
        record(BlockSvdDriver::SelectedEigh, count);
        auto candidates = device_svd_candidates(input.allocation_context(), matrix, count);
        // Near zero, a dilation eigenvector may not split into two normalized factors.
        auto const& s = candidates.host_singular_values;
        if (s.back() > math::sqrt(numeric_limits<R>::epsilon()) * s.front())
        {
          omitted[i] = omitted_svd_norm(matrix, candidates);
          return as_sector_result<D>(std::move(candidates));
        }
      }
      omitted[i] = {};
      record(BlockSvdDriver::Gesvd, rank);
      return as_sector_result<D>(cuda_svd_resident_result(input.allocation_context(), matrix, {}));
    };
    auto result = factor();
    sectors[i].emplace(Sector{domain.charge, domain.fragments, codomain.fragments, std::move(keys),
                              std::move(result.left_singular_vectors), std::move(result.singular_values),
                              std::move(result.host_singular_values),
                              std::move(result.right_singular_vectors_adjoint)});
  };
  execute_sector_batch(typename D::block_execution_policy{}, inputs.size(),
                       [&](std::size_t i) { solve(i, std::min(ranks[i], limit + 1)); });
  // The value at the cut can come from any charge. Extend only sectors whose last
  // probe belongs to the globally retained cluster, then resolve the boundary again.
  while (policy.clusters.mode == linalg::ClusterMode::Keep)
  {
    std::vector<R> values;
    for (auto const& sector : sectors)
      values.insert(values.end(), sector->host_singular_values.begin(), sector->host_singular_values.end());
    std::ranges::sort(values, std::greater<>{});
    auto info = linalg::select_svd_truncation(std::span<R const>{values}, policy);
    if (!info.retained_rank || info.retained_rank <= limit) break;
    bool extended = false;
    for (std::size_t i = 0; i < sectors.size(); ++i)
    {
      auto const& s = sectors[i]->host_singular_values;
      if (s.size() == ranks[i] || s.back() < *info.smallest_retained_singular_value) continue;
      solve(i, s.size() + std::min(s.size(), ranks[i] - s.size()));
      extended = true;
    }
    if (!extended) break;
  }
  std::vector<Sector> completed;
  completed.reserve(sectors.size());
  for (std::size_t i = 0; i < sectors.size(); ++i)
  {
    completed.push_back(std::move(*sectors[i]));
    if (report) report->insert(report->end(), history[i].begin(), history[i].end());
  }
  D decomposition(input.symmetry(), input.codomain(), input.domain(), {}, std::move(completed),
                  input.allocation_context());
  auto selection = select_svd_states(decomposition.spectrum(), policy);
  auto info = selection.truncation();
  complete_svd_statistics(info, decomposition, std::span<OmittedSvdNorm<R> const>{omitted},
                          std::accumulate(ranks.begin(), ranks.end(), std::size_t{}));
  return linalg::detail::with_truncation_info(paired_svd_factors(decomposition, selection), std::move(info));
}
#endif
} // namespace detail

namespace linalg
{
/// \brief Factor the map from the tensor's domain to its codomain synchronously.
/// \throws std::invalid_argument For `SvdDriver::Jacobi`, before any sector is factored.
/// \return Reduced maps U, real diagonal S and Vh on the source device, with a shared sector bond.
template <uni20::detail::BlockSvdInput A> [[nodiscard]] auto svd(A const& input, SvdOptions options = {})
{
  uni20::detail::require_paired_svd(options);
  auto decomposition = block_svd(input, options);
  return uni20::detail::paired_svd_factors(decomposition, select_svd_states(decomposition.spectrum()));
}

/// \brief Select a common bond across all charge sectors of a map synchronously.
/// \throws std::invalid_argument For `SvdDriver::Jacobi`, before any sector is factored.
/// \param policy Global rank, cutoff, discarded weight and cluster criteria.
/// \param options Exact driver with reduced vector extents.
/// \param report Optional per-charge solve history, replaced on each call. The staged host path records
///               one entry per charge, including a zero count for a discarded sector.
/// \return U, real diagonal S, Vh and statistics for the retained bond.
template <uni20::detail::BlockSvdInput A>
[[nodiscard]] auto truncated_svd(A const& input, SvdTruncationPolicy<make_real_t<block_tensor_value_t<A>>> policy = {},
                                 SvdOptions options = {}, BlockSvdReport* report = nullptr)
{
  uni20::detail::require_paired_svd(options);
  detail::validate_svd_truncation_policy(policy);
  if (report) report->clear();
  using R = make_real_t<block_tensor_value_t<A>>;
  if constexpr (std::same_as<R, float> || std::same_as<R, double>)
  {
    if (options.driver == SvdDriver::Default)
    {
      bool const bounded = policy.maximum_retained_extent != numeric_limits<std::size_t>::max();
      if constexpr (ImmediateBlockTensorView<A>)
      {
        if (bounded || detail::svd_rank_needs_values(policy))
          return uni20::detail::host_truncated_svd(input, policy, report);
      }
#if UNI20_BACKEND_CUSOLVER
      else if (bounded && !policy.normalized_squared_singular_value_cutoff && !policy.maximum_discarded_weight &&
               policy.clusters.gap_window == 0)
        return uni20::detail::device_truncated_svd(input, policy, report);
#endif
    }
  }
  auto decomposition = block_svd(input, options);
  if (report) uni20::detail::append_exact_svd_report(*report, decomposition);
  auto selection = select_svd_states(decomposition.spectrum(), policy);
  return detail::with_truncation_info(uni20::detail::paired_svd_factors(decomposition, selection),
                                      selection.truncation());
}
} // namespace linalg

} // namespace uni20
