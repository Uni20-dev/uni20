#pragma once

/**
 * \file truncated_svd.hpp
 * \ingroup linalg
 * \brief Async Tensor wrappers for truncated dense singular value decompositions.
 * \details Precision may be inferred from the input matrix or supplied explicitly.
 *          Fixed results require their native precision; runtime decompositions
 *          require finite precision. Owning results record the selected default.
 *          Inference occurs only after the input epoch is readable.
 */

#include <uni20/async/async.hpp>
#include <uni20/async/debug_scheduler.hpp>
#include <uni20/linalg/async/copy.hpp>
#include <uni20/linalg/ops/truncated_svd.hpp>

#include <type_traits>
#include <utility>

namespace uni20::linalg
{
namespace detail
{
template <class MatrixTensor>
using svd_truncation_policy_t = SvdTruncationPolicy<uni20::make_real_t<uni20::tensor_element_t<MatrixTensor>>>;

// The spectrum has its own epoch, so statistics never retain the full vector matrices.
template <class U, class Vh> struct TruncationVectors
{
    index_type rows;
    index_type cols;
    U left;
    Vh right_adjoint;
};

template <class Selector, class MatrixBuffer, class U, class S, class Vh, class R>
async::AsyncTask co_decompose_for_truncation(Selector selector, MatrixBuffer matrix,
                                             async::WriteBuffer<TruncationVectors<U, Vh>> vectors,
                                             async::WriteBuffer<S> values, SvdTruncationPolicy<R> policy,
                                             SvdOptions options, std::optional<Precision> requested)
{
  auto& vector_storage = co_await vectors.storage();
  auto& value_storage = co_await values.storage();
  decltype(auto) input = co_await [&]() -> decltype(auto) {
    if constexpr (requires { matrix.take(); })
      return matrix.take();
    else
      return (matrix);
  }();
  validate_svd_truncation_policy(policy);
  auto const rows = input.extent(0), cols = input.extent(1);
  auto exact =
      reduced_svd_for_truncation(std::move(selector), std::forward<decltype(input)>(input), options, requested);
  vector_storage.emplace(rows, cols, std::move(exact.left_singular_vectors),
                         std::move(exact.right_singular_vectors_adjoint));
  value_storage.emplace(std::move(exact.singular_values));
}

template <class S, class R>
async::AsyncTask co_truncation_statistics(async::ReadBuffer<S> spectrum,
                                          async::WriteBuffer<SvdTruncationInfo<R>> output,
                                          SvdTruncationPolicy<R> policy)
{
  auto& storage = co_await output.storage();
  auto const& host_values = co_await spectrum;
  storage.emplace(select_svd_truncation(host_values, policy));
}

template <class Vectors, class S, class U, class Vh, class Info>
async::AsyncTask co_truncated_factors(async::ReadBuffer<Vectors> vectors, async::ReadBuffer<S> spectrum,
                                      async::WriteBuffer<U> left, async::WriteBuffer<S> values,
                                      async::WriteBuffer<Vh> right, std::size_t maximum_extent,
                                      std::optional<async::ReadBuffer<Info>> rank_input)
{
  auto& left_storage = co_await left.storage();
  auto& value_storage = co_await values.storage();
  auto& right_storage = co_await right.storage();
  auto const& exact = co_await vectors;
  auto const& full_spectrum = co_await spectrum;
  if (rank_input)
  {
    auto const& info = co_await *rank_input;
    maximum_extent = info.retained_rank;
  }
  auto factors =
      svd_prefix_factors(exact.left, full_spectrum, exact.right_adjoint, exact.rows, exact.cols, maximum_extent);
  left_storage.emplace(std::move(factors.left_singular_vectors));
  value_storage.emplace(std::move(factors.singular_values));
  right_storage.emplace(std::move(factors.right_singular_vectors_adjoint));
}

template <class Selector, class MatrixBuffer, class R>
auto schedule_truncated_svd(Selector selector, MatrixBuffer matrix, SvdTruncationPolicy<R> policy, SvdOptions options,
                            std::optional<Precision> requested)
{
  using Matrix = typename MatrixBuffer::value_type;
  using Input = std::conditional_t<std::same_as<MatrixBuffer, async::WriteBuffer<Matrix>>, Matrix, Matrix const&>;
  using Exact = decltype(reduced_svd_for_truncation(selector, std::declval<Input>(), options, requested));
  using Vectors = TruncationVectors<typename Exact::left_singular_vector_tensor_type,
                                    typename Exact::right_singular_vector_adjoint_tensor_type>;
  using S = typename Exact::singular_value_tensor_type;
  using U =
      decltype(make_tensor_like(uninitialized, std::declval<typename Exact::left_singular_vector_tensor_type const&>(),
                                index_type{}, index_type{}));
  using Info = SvdTruncationInfo<R>;
  TruncatedSvdResult<async::Async<U>, async::Async<S>, async::Async<U>, async::Async<Info>> outputs;
  outputs.left_singular_vectors.debug_name("truncated_svd.left_singular_vectors");
  outputs.singular_values.debug_name("truncated_svd.singular_values");
  outputs.right_singular_vectors_adjoint.debug_name("truncated_svd.right_singular_vectors_adjoint");
  outputs.truncation.debug_name("truncated_svd.truncation");

  async::Async<Vectors> vectors;
  async::Async<S> spectrum;
  auto solve = co_decompose_for_truncation(std::move(selector), std::move(matrix), vectors.write(), spectrum.write(),
                                           policy, options, requested);
  auto host_spectrum = [&] {
    if constexpr (uni20::detail::HostReadableTensor<S>)
      return spectrum.read();
    else
    {
      async::Async<Tensor<R, 1>> host;
      uni20::copy(host, spectrum);
      return host.read();
    }
  }();
  auto statistics = co_truncation_statistics(std::move(host_spectrum), outputs.truncation.write(), policy);
  std::optional<async::ReadBuffer<Info>> rank_input;
  bool const cluster_cut = policy.clusters.mode != ClusterMode::Split && policy.maximum_retained_extent != 0 &&
                           policy.maximum_retained_extent != uni20::numeric_limits<std::size_t>::max();
  if (uni20::detail::HostReadableTensor<Matrix> || svd_rank_needs_values(policy) || cluster_cut)
    rank_input.emplace(outputs.truncation.read());
  auto prefix = co_truncated_factors(vectors.read(), spectrum.read(), outputs.left_singular_vectors.write(),
                                     outputs.singular_values.write(), outputs.right_singular_vectors_adjoint.write(),
                                     policy.maximum_retained_extent, std::move(rank_input));
  solve.debug_name("truncated_svd.solve");
  prefix.debug_name("truncated_svd.factors");
  statistics.debug_name("truncated_svd.statistics");
  async::schedule(std::move(solve));
  async::schedule(std::move(prefix));
  async::schedule(std::move(statistics));
  return outputs;
}
} // namespace detail

/// \brief Schedule a preserving truncated SVD through an explicit selector.
template <KernelBackendSelector BackendSelector, uni20::RankedTensorView<2> MatrixTensor>
[[nodiscard]] auto truncated_svd(BackendSelector selector, async::Async<MatrixTensor> const& matrix,
                                 detail::svd_truncation_policy_t<MatrixTensor> policy = {}, SvdOptions options = {},
                                 std::optional<Precision> requested = {})
{
  return detail::schedule_truncated_svd(std::move(selector), matrix.read(), std::move(policy), options, requested);
}

/// \brief Schedule a preserving truncated SVD using the static Tensor selector.
template <uni20::RankedTensorView<2> MatrixTensor>
[[nodiscard]] auto truncated_svd(async::Async<MatrixTensor> const& matrix,
                                 detail::svd_truncation_policy_t<MatrixTensor> policy = {}, SvdOptions options = {},
                                 std::optional<Precision> requested = {})
{
  auto selector = detail::svd_input_backend<MatrixTensor>(options);
  return detail::schedule_truncated_svd(std::move(selector), matrix.read(), std::move(policy), options, requested);
}

/// \brief Schedule a consuming truncated SVD through an explicit selector.
template <KernelBackendSelector BackendSelector, class MatrixTensor>
  requires uni20::OwningTensor<MatrixTensor> && uni20::MutableRankedTensorView<MatrixTensor, 2>
[[nodiscard]] auto truncated_svd(BackendSelector selector, async::Async<MatrixTensor>&& matrix,
                                 detail::svd_truncation_policy_t<MatrixTensor> policy = {}, SvdOptions options = {},
                                 std::optional<Precision> requested = {})
{
  return detail::schedule_truncated_svd(std::move(selector), matrix.write(), std::move(policy), options, requested);
}

/// \brief Schedule a consuming truncated SVD using the static Tensor selector.
template <class MatrixTensor>
  requires uni20::OwningTensor<MatrixTensor> && uni20::MutableRankedTensorView<MatrixTensor, 2>
[[nodiscard]] auto truncated_svd(async::Async<MatrixTensor>&& matrix,
                                 detail::svd_truncation_policy_t<MatrixTensor> policy = {}, SvdOptions options = {},
                                 std::optional<Precision> requested = {})
{
  auto selector = detail::svd_input_backend<MatrixTensor>(options);
  return detail::schedule_truncated_svd(std::move(selector), matrix.write(), std::move(policy), options, requested);
}

/// \brief Compute and truncate at explicit working precision; cutoff scalars retain their precision rules.
template <RankedTensorView<2> Matrix>
[[nodiscard]] auto truncated_svd(async::Async<Matrix> const& matrix, Precision p,
                                 SvdTruncationPolicy<make_real_t<tensor_element_t<Matrix>>> policy = {},
                                 SvdOptions options = {})
{
  return uni20::linalg::truncated_svd(matrix, std::move(policy), options, std::optional<Precision>{p});
}

/// \brief Compute and truncate at explicit working precision; cutoff scalars retain their precision rules.
template <RankedTensorView<2> Matrix>
[[nodiscard]] auto truncated_svd(async::Async<Matrix>&& matrix, Precision p,
                                 SvdTruncationPolicy<make_real_t<tensor_element_t<Matrix>>> policy = {},
                                 SvdOptions options = {})
{
  return uni20::linalg::truncated_svd(std::move(matrix), std::move(policy), options, std::optional<Precision>{p});
}

/// \brief Compute and truncate at explicit working precision; cutoff scalars retain their precision rules.
template <KernelBackendSelector Selector, RankedTensorView<2> Matrix>
[[nodiscard]] auto truncated_svd(Selector&& selector, async::Async<Matrix> const& matrix, Precision p,
                                 SvdTruncationPolicy<make_real_t<tensor_element_t<Matrix>>> policy = {},
                                 SvdOptions options = {})
{
  return uni20::linalg::truncated_svd(std::forward<Selector>(selector), matrix, std::move(policy), options,
                                      std::optional<Precision>{p});
}

/// \brief Compute and truncate at explicit working precision; cutoff scalars retain their precision rules.
template <KernelBackendSelector Selector, RankedTensorView<2> Matrix>
[[nodiscard]] auto truncated_svd(Selector&& selector, async::Async<Matrix>&& matrix, Precision p,
                                 SvdTruncationPolicy<make_real_t<tensor_element_t<Matrix>>> policy = {},
                                 SvdOptions options = {})
{
  return uni20::linalg::truncated_svd(std::forward<Selector>(selector), std::move(matrix), std::move(policy), options,
                                      std::optional<Precision>{p});
}

} // namespace uni20::linalg
