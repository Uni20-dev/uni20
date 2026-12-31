#pragma once

/**
 * \file least_squares.hpp
 * \brief Precision-generic full-column-rank least squares with recoverable diagnostics.
 */
#include <uni20/linalg/backends/cpu/least_squares.hpp>
#include <uni20/linalg/backends/lapack/least_squares.hpp>
#if UNI20_BACKEND_CUSOLVER
#include <uni20/linalg/backends/cuda/mdspec_traits.hpp>
#include <uni20/linalg/backends/cusolver/least_squares.hpp>
#endif
#include <uni20/tensor/allocate_like.hpp>
#include <uni20/tensor/copy.hpp>
#include <uni20/tensor/precision.hpp>

namespace uni20::linalg
{
/// \brief Preserving least-squares result; solution and residuals are published only on success.
template <RealOrComplex S, class Storage = HostStorage> struct LeastSquaresResult
{
    LeastSquaresInfo info = {};
    std::optional<Tensor<S, 2, Storage>> solution = {};
    /// \brief Recomputed Euclidean residual norm per RHS, in working precision; not an error bound.
    std::vector<make_real_t<S>> residual_norms = {};
};

/// \brief Minimize each column's Euclidean residual for m-by-n A with m >= n.
/// \details Both inputs are preserved. A finite precision is required; fixed
///          scalars accept their native precision only. Runtime inputs and the
///          tolerance convert in the backend. Zero RHS columns are a no-op;
///          zero unknowns return the norms of B. Unsupported underdetermined
///          shapes and invalid options are errors, not numerical outcomes.
/// \return Owning solution in the coefficient matrix domain and host residual norms on success, otherwise only failure
/// diagnostics.
template <KernelBackendSelector Backend, RankedTensorView<2> A, RankedTensorView<2> B>
  requires RealOrComplex<tensor_element_t<A>> && std::same_as<tensor_element_t<A>, tensor_element_t<B>>
[[nodiscard]] auto least_squares_with_info(Backend&& backend, A const& a, B const& b, Precision p,
                                           LeastSquaresOptions<make_real_t<tensor_element_t<A>>> const& options = {})
{
  using S = tensor_element_t<A>;
  require_precision<S>(p);
  (void)p.bit_count();
  uni20::detail::require_tensor_precision(a, p, "coefficients");
  uni20::detail::require_tensor_precision(b, p, "right-hand side");
  ERROR_IF(a.extent(0) < a.extent(1) || a.extent(0) != b.extent(0),
           "least squares requires m >= n and matching RHS rows");
  least_squares_detail::require_options(options);
  auto x = make_tensor_like(uninitialized, a, p, a.extent(1), b.extent(1));
  LeastSquaresResult<S, tensor_storage_policy_t<decltype(x)>> result;
  result.solution.emplace(std::move(x));
  result.residual_norms.resize(b.extent(1));
  if (!b.extent(1)) return result;
  auto operand = []<class T>(T const& matrix) -> decltype(auto) {
#if UNI20_BACKEND_CUSOLVER
    using D = tensor_mdspec_t<T>;
    using Accessor = typename D::accessor_type;
    if constexpr (std::same_as<uni20::detail::materialized_storage_t<Accessor>, CudaStorage> &&
                  !(std::same_as<typename D::layout_type, ColumnMajor> &&
                    detail::cuda_reference::RawCudaAccessorTraits<Accessor>::is_raw))
      return make_tensor<ColumnMajor>(matrix);
    else
#endif
      return (matrix);
  };
  auto const& lhs = operand(a);
  auto const& rhs = operand(b);
  auto ad = mdspec_of(lhs);
  auto bd = mdspec_of(rhs);
  auto xd = mdspec_of(*result.solution);
  detail::dispatch_at_precision<S>(std::forward<Backend>(backend), least_squares_op{}, p, xd, ad, bd,
                                   std::span(result.residual_norms), result.info, options);
  if (!result.info.succeeded())
  {
    result.solution.reset();
    result.residual_norms.clear();
  }
  return result;
}

/// \brief Infer working precision from input defaults, requiring matching finite defaults when both exist.
template <KernelBackendSelector Backend, RankedTensorView<2> A, RankedTensorView<2> B>
  requires RealOrComplex<tensor_element_t<A>> && std::same_as<tensor_element_t<A>, tensor_element_t<B>>
[[nodiscard]] auto least_squares_with_info(Backend&& backend, A const& a, B const& b,
                                           LeastSquaresOptions<make_real_t<tensor_element_t<A>>> const& options = {})
{
  return least_squares_with_info(std::forward<Backend>(backend), a, b, common_default_precision(a, b), options);
}

/// \brief Use the backend selector for the input storage domain.
template <RankedTensorView<2> A, RankedTensorView<2> B>
  requires RealOrComplex<tensor_element_t<A>> && std::same_as<tensor_element_t<A>, tensor_element_t<B>>
[[nodiscard]] auto least_squares_with_info(A const& a, B const& b, Precision p,
                                           LeastSquaresOptions<make_real_t<tensor_element_t<A>>> const& options = {})
{
  return least_squares_with_info(select_backend(least_squares_op{}, a, b), a, b, p, options);
}

/// \brief Infer precision and select the ordinary storage-domain backends.
template <RankedTensorView<2> A, RankedTensorView<2> B>
  requires RealOrComplex<tensor_element_t<A>> && std::same_as<tensor_element_t<A>, tensor_element_t<B>>
[[nodiscard]] auto least_squares_with_info(A const& a, B const& b,
                                           LeastSquaresOptions<make_real_t<tensor_element_t<A>>> const& options = {})
{
  return least_squares_with_info(a, b, common_default_precision(a, b), options);
}

/// \brief Return a preserving least-squares solution; numerical failure uses the ordinary terminal error policy.
template <class... Args>
  requires requires(Args&&... args) { least_squares_with_info(std::forward<Args>(args)...); }
[[nodiscard]] auto least_squares(Args&&... args)
{
  auto result = least_squares_with_info(std::forward<Args>(args)...);
  ERROR_IF(!result.info.succeeded(), "least squares failed", static_cast<int>(result.info.status));
  return std::move(*result.solution);
}
} // namespace uni20::linalg
