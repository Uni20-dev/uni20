#pragma once

/**
 * \file truncated_svd.hpp
 * \ingroup linalg
 * \brief Tensor-facing truncated dense singular value decompositions.
 * \details Precision may be inferred from the input matrix or supplied explicitly.
 *          Fixed results require their native precision; runtime decompositions
 *          require finite precision. Owning results record the selected default.
 */

#include <uni20/common/trace.hpp>
#include <uni20/core/math.hpp>
#include <uni20/linalg/detail/decomposition_partition.hpp>
#include <uni20/linalg/detail/factor_prefix.hpp>
#include <uni20/linalg/ops/spectral_clusters.hpp>
#include <uni20/linalg/ops/svd.hpp>
#include <uni20/tensor/allocate_like.hpp>
#include <uni20/tensor/permute.hpp>
#include <uni20/tensor/tensor.hpp>

#include <algorithm>
#include <cstddef>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace uni20::linalg
{

/// \brief Rank-selection policy for a truncated singular value decomposition.
/// \details Active cutoff and discarded-weight criteria each impose a minimum
///          rank. Clamp their maximum to the extent bounds, then resolve a
///          cluster at the cut. Use Drop or Split for a hard upper bound.
template <uni20::Real Real> struct SvdTruncationPolicy
{
    std::size_t minimum_retained_extent = 0;
    std::size_t maximum_retained_extent = uni20::numeric_limits<std::size_t>::max();
    std::optional<Real> singular_value_cutoff = std::nullopt;
    std::optional<Real> normalized_squared_singular_value_cutoff = std::nullopt;
    std::optional<Real> maximum_discarded_weight = std::nullopt;
    ClusterPolicy<Real> clusters = {};
};

/// \brief Statistics describing a completed SVD truncation.
template <uni20::Real Real> struct SvdTruncationInfo
{
    std::size_t available_rank;
    std::size_t retained_rank;
    Real original_squared_norm;
    Real discarded_weight;
    std::optional<Real> smallest_retained_singular_value;
    std::optional<Real> largest_discarded_singular_value;
    std::ptrdiff_t cluster_adjustment = 0; ///< States added (+) or removed (-) by the selection policy.
};

/// \brief Owning factors and statistics returned by `truncated_svd`.
/// \details Aggregate member order supports
///          `auto [u, s, vh, info] = truncated_svd(matrix, policy)`.
template <class LeftTensor, class SingularValueTensor, class RightAdjointTensor, class TruncationInfo>
struct TruncatedSvdResult
{
    using left_singular_vector_tensor_type = LeftTensor;
    using singular_value_tensor_type = SingularValueTensor;
    using right_singular_vector_adjoint_tensor_type = RightAdjointTensor;
    using truncation_info_type = TruncationInfo;

    LeftTensor left_singular_vectors;
    SingularValueTensor singular_values;
    RightAdjointTensor right_singular_vectors_adjoint;
    TruncationInfo truncation;
};

namespace detail
{
template <uni20::Real Real> class CompensatedNonnegativeSum {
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

    [[nodiscard]] Real value() const { return sum_ + correction_; }

  private:
    Real sum_{};
    Real correction_{};
};

template <uni20::Real Real> void validate_svd_truncation_policy(SvdTruncationPolicy<Real> const& policy)
{
  validate_cluster_policy(policy.clusters);
  ERROR_IF(policy.minimum_retained_extent > policy.maximum_retained_extent,
           "SVD minimum retained extent exceeds maximum retained extent", policy.minimum_retained_extent,
           policy.maximum_retained_extent);

  auto validate_nonnegative = [](std::optional<Real> const& value, char const* name) {
    ERROR_IF(value && (!uni20::isfinite(*value) || *value < Real{}), name, "must be finite and nonnegative");
  };
  validate_nonnegative(policy.singular_value_cutoff, "SVD singular-value cutoff");
  validate_nonnegative(policy.normalized_squared_singular_value_cutoff, "SVD normalized squared singular-value cutoff");
  validate_nonnegative(policy.maximum_discarded_weight, "SVD maximum discarded weight");

  ERROR_IF(
      policy.normalized_squared_singular_value_cutoff && *policy.normalized_squared_singular_value_cutoff > Real{1},
      "SVD normalized squared singular-value cutoff exceeds one", *policy.normalized_squared_singular_value_cutoff);
  ERROR_IF(policy.maximum_discarded_weight && *policy.maximum_discarded_weight > Real{1},
           "SVD maximum discarded weight exceeds one", *policy.maximum_discarded_weight);
}

template <uni20::Real Real> bool svd_rank_needs_values(SvdTruncationPolicy<Real> const& policy)
{
  return policy.singular_value_cutoff || policy.normalized_squared_singular_value_cutoff ||
         policy.maximum_discarded_weight;
}

template <uni20::Real Real, class ValueAt>
[[nodiscard]] auto select_svd_truncation_values(std::size_t available_rank, ValueAt&& value_at,
                                                SvdTruncationPolicy<Real> const& policy)
{
  using real_type = Real;
  validate_svd_truncation_policy(policy);

  std::vector<real_type> scaled_squares(available_rank);
  std::vector<real_type> discarded_scaled_squares(available_rank + 1, real_type{});

  real_type scale{};
  if (available_rank > 0)
  {
    scale = value_at(std::size_t{0});
    CHECK(uni20::isfinite(scale), scale);
    CHECK(scale >= real_type{}, scale);

    for (std::size_t index = 1; index < available_rank; ++index)
    {
      real_type const previous = value_at(index - 1);
      real_type const value = value_at(index);
      CHECK(uni20::isfinite(value), value);
      CHECK(value >= real_type{}, value);
      CHECK(previous >= value, previous, value);
    }
  }

  if (scale != real_type{})
  {
    CompensatedNonnegativeSum<real_type> sum;
    for (std::size_t index = available_rank; index > 0; --index)
    {
      std::size_t const value_index = index - 1;
      real_type const ratio = value_at(value_index) / scale;
      real_type const square = ratio * ratio;
      scaled_squares[value_index] = square;
      sum.add(square);
      discarded_scaled_squares[value_index] = sum.value();
    }
  }

  real_type const total_scaled_squared_norm = discarded_scaled_squares[0];
  std::size_t retained_rank = svd_rank_needs_values(policy) ? 0 : available_rank;

  if (policy.singular_value_cutoff)
  {
    auto const cutoff = spectral_threshold(*policy.singular_value_cutoff, available_rank, value_at);
    std::size_t cutoff_rank = 0;
    while (cutoff_rank < available_rank && value_at(cutoff_rank) >= cutoff)
      ++cutoff_rank;
    retained_rank = std::max(retained_rank, cutoff_rank);
  }

  if (policy.normalized_squared_singular_value_cutoff)
  {
    auto const cutoff = spectral_threshold(*policy.normalized_squared_singular_value_cutoff, available_rank, value_at);
    std::size_t cutoff_rank = 0;
    if (total_scaled_squared_norm == real_type{})
    {
      if (cutoff == real_type{}) cutoff_rank = available_rank;
    }
    else
    {
      real_type const threshold = cutoff * total_scaled_squared_norm;
      while (cutoff_rank < available_rank && scaled_squares[cutoff_rank] >= threshold)
        ++cutoff_rank;
    }
    retained_rank = std::max(retained_rank, cutoff_rank);
  }

  if (policy.maximum_discarded_weight)
  {
    std::size_t error_rank = 0;
    if (total_scaled_squared_norm != real_type{})
    {
      real_type const maximum_discarded =
          spectral_threshold(*policy.maximum_discarded_weight, available_rank, value_at) * total_scaled_squared_norm;
      while (error_rank < available_rank && discarded_scaled_squares[error_rank] > maximum_discarded)
        ++error_rank;
    }
    retained_rank = std::max(retained_rank, error_rank);
  }

  retained_rank = std::max(retained_rank, std::min(policy.minimum_retained_extent, available_rank));
  retained_rank = std::min(retained_rank, std::min(policy.maximum_retained_extent, available_rank));

  auto const requested_rank = retained_rank;
  retained_rank = clustered_rank(available_rank, requested_rank, value_at, policy.clusters);

  real_type original_squared_norm{};
  real_type discarded_weight{};
  if (scale != real_type{})
  {
    original_squared_norm = scale * scale * total_scaled_squared_norm;
    discarded_weight = discarded_scaled_squares[retained_rank] / total_scaled_squared_norm;
  }

  return SvdTruncationInfo<real_type>{
      .available_rank = available_rank,
      .retained_rank = retained_rank,
      .original_squared_norm = original_squared_norm,
      .discarded_weight = discarded_weight,
      .smallest_retained_singular_value =
          retained_rank == 0 ? std::nullopt : std::optional<real_type>{value_at(retained_rank - 1)},
      .largest_discarded_singular_value =
          retained_rank == available_rank ? std::nullopt : std::optional<real_type>{value_at(retained_rank)},
      .cluster_adjustment = static_cast<std::ptrdiff_t>(retained_rank) - static_cast<std::ptrdiff_t>(requested_rank)};
}

template <uni20::RankedImmediateTensorView<1> SingularValueTensor>
[[nodiscard]] auto
select_svd_truncation(SingularValueTensor const& singular_values,
                      SvdTruncationPolicy<uni20::tensor_element_t<SingularValueTensor>> const& policy)
{
  using real_type = uni20::tensor_element_t<SingularValueTensor>;
  return select_svd_truncation_values<real_type>(
      static_cast<std::size_t>(singular_values.extent(0)),
      [&](std::size_t index) { return singular_values[static_cast<uni20::index_type>(index)]; }, policy);
}

template <class Values, class R> auto truncation_info(Values const& values, SvdTruncationPolicy<R> const& policy)
{
  if constexpr (uni20::detail::HostReadableTensor<Values>)
    return select_svd_truncation(values, policy);
  else
  {
    Tensor<R, 1> host(uninitialized, values.extent(0));
    if (host.extent(0) != 0) copy(host, values);
    return select_svd_truncation(host, policy);
  }
}

inline void validate_truncated_svd_options(SvdOptions options)
{
  if (options.left != SvdVectorExtent::Reduced || options.right != SvdVectorExtent::Reduced)
    throw std::invalid_argument("truncated_svd requires reduced singular vectors");
}

// The device provider takes a tall column-major workspace. For a wide matrix we
// factor its transpose and copy directly from the transposed factors when selecting the prefix.
template <class Selector, RankedTensorView<2> Matrix>
auto reduced_svd_for_truncation(Selector selector, Matrix&& matrix, SvdOptions options,
                                std::optional<Precision> requested)
{
  validate_truncated_svd_options(options);
  if constexpr (uni20::detail::HostReadableTensor<Matrix>)
    return svd(std::move(selector), std::forward<Matrix>(matrix), options, requested);
  else
  {
    validate_cuda_svd_driver(options);
    auto const p = decomposition_precision(matrix, requested);
    auto const rows = matrix.extent(0), cols = matrix.extent(1);
    auto const rank = std::min(rows, cols), height = std::max(rows, cols);
    auto u = make_tensor_like(uninitialized, matrix, p, height, rank);
    auto s = svd_spectrum_like(u, p, rank);
    auto vh = make_tensor_like(uninitialized, matrix, p, rank, rank);
    if (rank != 0)
    {
      auto work = [&] {
        if constexpr (std::same_as<Matrix, decltype(u)>)
          if (rows >= cols) return std::move(matrix);
        auto result = make_tensor_like(uninitialized, matrix, p, height, rank);
        if (rows < cols)
          copy(result, permute<1, 0>(matrix));
        else
          copy(result, matrix);
        return result;
      }();
      singular_value_decomposition(std::move(selector), s, u, vh, work, options, p);
    }
    return SvdResult<decltype(u), decltype(s), decltype(vh)>{std::move(u), std::move(s), std::move(vh)};
  }
}

template <class Left, class Values, class Right>
auto svd_prefix_factors(Left const& left_vectors, Values const& values, Right const& right_vectors_adjoint,
                        index_type rows, index_type cols, std::size_t maximum_extent)
{
  auto const k = static_cast<index_type>(std::min(maximum_extent, static_cast<std::size_t>(values.extent(0))));
  auto const p = precision_of(values);
  auto u = make_tensor_like(uninitialized, left_vectors, p, rows, k);
  auto s = make_tensor_like(uninitialized, values, p, k);
  auto vh = make_tensor_like(uninitialized, right_vectors_adjoint, p, k, cols);
  if (k != 0)
  {
    copy_prefix(s, values);
    auto copy_vectors = [&](auto const& left, auto const& right) {
      copy_prefix(u, left);
      copy_prefix(vh, right);
    };
    if constexpr (uni20::detail::HostReadableTensor<decltype(values)>)
      copy_vectors(left_vectors, right_vectors_adjoint);
    else if (rows < cols)
      copy_vectors(permute<1, 0>(right_vectors_adjoint), permute<1, 0>(left_vectors));
    else
      copy_vectors(left_vectors, right_vectors_adjoint);
  }
  return SvdResult<decltype(u), decltype(s), decltype(vh)>{std::move(u), std::move(s), std::move(vh)};
}

template <class Factors, class Info> auto with_truncation_info(Factors factors, Info info)
{
  return TruncatedSvdResult<decltype(factors.left_singular_vectors), decltype(factors.singular_values),
                            decltype(factors.right_singular_vectors_adjoint), Info>{
      std::move(factors.left_singular_vectors), std::move(factors.singular_values),
      std::move(factors.right_singular_vectors_adjoint), std::move(info)};
}
} // namespace detail

/// \brief Select a retained prefix from descending singular values.
/// \details This is the common numerical policy layer used by dense and
///          symmetry-sector SVD. The input must contain finite, nonnegative
///          singular values in descending order.
/// \param singular_values Singular values in descending order.
/// \param policy Rank, cutoff, and discarded-weight criteria.
/// \return Truncation statistics including the selected prefix extent.
template <uni20::Real Real>
[[nodiscard]] auto select_svd_truncation(std::span<Real const> singular_values,
                                         SvdTruncationPolicy<Real> const& policy = {}) -> SvdTruncationInfo<Real>
{
  return detail::select_svd_truncation_values<Real>(
      singular_values.size(), [&](std::size_t index) { return singular_values[index]; }, policy);
}

/// \brief Return right-sized reduced SVD factors and immediate host truncation statistics.
/// \details The selector controls the exact decomposition. For device inputs, only the full
///          singular-value vector is transferred to the host to evaluate the policy and statistics.
///          Factors stay on the input device. An owning rvalue may supply destructive workspace.
/// \throws JacobiNotConvergedError `SvdDriver::Jacobi` reached its sweep limit on a CUDA matrix.
/// \param options Exact driver with reduced vector extents.
template <KernelBackendSelector Selector, RankedTensorView<2> Matrix>
[[nodiscard]] auto truncated_svd(Selector&& selector, Matrix&& matrix,
                                 SvdTruncationPolicy<make_real_t<tensor_element_t<Matrix>>> policy = {},
                                 SvdOptions options = {}, std::optional<Precision> requested = {})
{
  auto const rows = matrix.extent(0), cols = matrix.extent(1);
  auto exact = detail::reduced_svd_for_truncation(std::forward<Selector>(selector), std::forward<Matrix>(matrix),
                                                  options, requested);
  auto info = detail::truncation_info(exact.singular_values, policy);
  auto factors = detail::svd_prefix_factors(exact.left_singular_vectors, exact.singular_values,
                                            exact.right_singular_vectors_adjoint, rows, cols, info.retained_rank);
  return detail::with_truncation_info(std::move(factors), std::move(info));
}

/// \brief Return right-sized reduced SVD factors and statistics using the input's storage domain.
template <RankedTensorView<2> Matrix>
[[nodiscard]] auto truncated_svd(Matrix&& matrix,
                                 SvdTruncationPolicy<make_real_t<tensor_element_t<Matrix>>> policy = {},
                                 SvdOptions options = {}, std::optional<Precision> requested = {})
{
  return truncated_svd(detail::svd_input_backend<Matrix>(options), std::forward<Matrix>(matrix), std::move(policy),
                       options, requested);
}

/// \brief Compute and truncate at explicit working precision; cutoff scalars retain their precision rules.
template <RankedTensorView<2> Matrix>
[[nodiscard]] auto truncated_svd(Matrix&& matrix, Precision p,
                                 SvdTruncationPolicy<make_real_t<tensor_element_t<Matrix>>> policy = {},
                                 SvdOptions options = {})
{
  return uni20::linalg::truncated_svd(std::forward<Matrix>(matrix), std::move(policy), options,
                                      std::optional<Precision>{p});
}

/// \brief Compute and truncate at explicit working precision; cutoff scalars retain their precision rules.
template <KernelBackendSelector Selector, RankedTensorView<2> Matrix>
[[nodiscard]] auto truncated_svd(Selector&& selector, Matrix&& matrix, Precision p,
                                 SvdTruncationPolicy<make_real_t<tensor_element_t<Matrix>>> policy = {},
                                 SvdOptions options = {})
{
  return uni20::linalg::truncated_svd(std::forward<Selector>(selector), std::forward<Matrix>(matrix), std::move(policy),
                                      options, std::optional<Precision>{p});
}

/// \brief Truncate a dense tensor SVD across ordered row and column axes with Uni20's rank policy.
/// \details The bond is the last axis of U and the first axis of V†. The full singular-value
///          vector supplies the same statistics as the matrix overload.
template <KernelBackendSelector Selector, TensorView A, std::integral Axis, std::size_t L, std::size_t R>
  requires(L > 0 && R > 0 && tensor_mdspec_t<A>::rank() == L + R)
[[nodiscard]] auto
truncated_svd(Selector selector, A const& input, std::array<Axis, L> row_axes, std::array<Axis, R> column_axes,
              SvdTruncationPolicy<make_real_t<tensor_element_t<A>>> policy = {}, SvdOptions options = {})
{
  detail::validate_svd_truncation_policy(policy);
  detail::validate_truncated_svd_options(options);
  auto part = detail::decomposition_partition(input, row_axes, column_axes);
  auto [u, s, vh] = detail::grouped_svd(std::move(selector), input, part, options);
  auto info = detail::truncation_info(s, policy);
  auto k = static_cast<index_type>(info.retained_rank);
  if (k != part.rank)
  {
    auto kept_u = part.left_tensor(input, k);
    auto kept_vh = part.right_tensor(input, k);
    auto kept_s = detail::svd_spectrum_like(u, precision_of(input), k);
    if (k)
    {
      detail::copy_prefix(kept_u, u);
      detail::copy_prefix(kept_s, s);
      detail::copy_prefix(kept_vh, vh);
    }
    u = std::move(kept_u);
    vh = std::move(kept_vh);
    s = std::move(kept_s);
  }
  return TruncatedSvdResult{std::move(u), std::move(s), std::move(vh), std::move(info)};
}

/// \brief Truncate a tensor across ordered row and column axes in its storage domain.
template <TensorView A, std::integral Axis, std::size_t L, std::size_t R>
  requires(L > 0 && R > 0 && tensor_mdspec_t<A>::rank() == L + R)
[[nodiscard]] auto truncated_svd(A const& input, std::array<Axis, L> row_axes, std::array<Axis, R> column_axes,
                                 SvdTruncationPolicy<make_real_t<tensor_element_t<A>>> policy = {},
                                 SvdOptions options = {})
{
  return truncated_svd(detail::svd_input_backend<A>(options), input, row_axes, column_axes, std::move(policy), options);
}

} // namespace uni20::linalg
