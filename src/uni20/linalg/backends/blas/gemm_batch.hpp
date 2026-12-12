#pragma once

/**
 * \file gemm_batch.hpp
 * \ingroup linalg
 * \brief Host BLAS batch dispatch for uniform matrix products.
 */

#include <uni20/linalg/backends/blas/gemm.hpp>

#include <optional>

namespace uni20::linalg
{
namespace detail::blas_backend
{
enum class GemmBatchCall
{
  loop,
  parallel_loop,
  strided,
  grouped
};

template <class S>
void run_prepared_batch_entry(gemm_batch_op batch, blas::detail::GemmPlan<S> entry, S alpha, S beta, std::size_t i)
{
  entry.output.data += i * batch.output_stride;
  entry.lhs.data += i * batch.lhs_stride;
  entry.rhs.data += i * batch.rhs_stride;
  blas::detail::execute_gemm(entry, alpha, beta);
}

template <class S>
void run_prepared_batch_loop(gemm_batch_op batch, blas::detail::GemmPlan<S> const& plan, S alpha, S beta)
{
  for (std::size_t i = 0; i < batch.count; ++i)
    run_prepared_batch_entry(batch, plan, alpha, beta, i);
}

template <class S>
GemmBatchCall run_prepared_batch(gemm_batch_op batch, blas::detail::GemmPlan<S> const& plan, S alpha, S beta);

#if UNI20_USE_CBLAS_GEMM_BATCH || UNI20_USE_CBLAS_GEMM_BATCH_STRIDED
// The result identifies a submitted native call. A loop result leaves the output untouched.
// The benchmark can request a particular call while retaining its layout and provider checks.
template <class S>
GemmBatchCall try_native_batch(gemm_batch_op batch, blas::detail::GemmPlan<S> const& plan, S alpha, S beta,
                               std::optional<GemmBatchCall> requested = std::nullopt);
#endif
} // namespace detail::blas_backend

// Only immediate host operands promise direct access to the backing batch.
// A custom deferred guard may expose just the requested rank-two slice.
template <MutableRankedMdspecLike<2> C, Scalar S, RankedMdspecLike<2> A, RankedMdspecLike<2> B>
consteval auto kernel_accepts_types(BlasBackend, gemm_batch_op const&, C&, S const&, A&, B&, S const&)
{
  if constexpr (BlasScalar<S> && HostWritableMdspec<C> && HostReadableMdspec<A> && HostReadableMdspec<B> &&
                blas::detail::writable_blas_mdspan_for<C, S> && blas::detail::readable_blas_mdspan_for<A, S> &&
                blas::detail::readable_blas_mdspan_for<B, S>)
    return kernel_types_maybe;
  else
    return kernel_types_no;
}

template <class C, class S, class A, class B>
KernelAttempt try_kernel(BlasBackend, gemm_batch_op batch, C& output, S alpha, A& lhs, B& rhs, S beta)
{
  if (batch.count == 0) return KernelAttempt::success;
  auto preparation = blas::detail::prepare_gemm<S>(output, lhs, rhs);
  auto const& plan = preparation.plan;
  if (!kernel_attempt_succeeded(preparation.attempt) || !plan.has_work) return preparation.attempt;
  if (plan.swapped_inputs) std::swap(batch.lhs_stride, batch.rhs_stride);
  if constexpr (uni20::detail::has_builtin_blas_real_backend_v<S> ||
                uni20::detail::has_builtin_blas_complex_backend_v<S>)
    detail::blas_backend::run_prepared_batch(batch, plan, alpha, beta);
  else
    detail::blas_backend::run_prepared_batch_loop(batch, plan, alpha, beta);
  return KernelAttempt::success;
}
} // namespace uni20::linalg
