#pragma once

/**
 * \file gemm_batch.hpp
 * \ingroup linalg
 * \brief Host BLAS batch dispatch for uniform matrix products.
 */

#include <uni20/linalg/backends/blas/gemm.hpp>
#include <uni20/linalg/blas/gemm_batch.hpp>

#include <optional>

namespace uni20::linalg
{
namespace detail::blas_backend
{
enum class GemmBatchCall
{
  loop,
  scheduled,
  strided,
  grouped
};

template <class S>
void run_prepared_batch_loop(gemm_batch_op batch, blas::detail::GemmPlan<S> const& plan, S alpha, S beta)
{
  auto const transa = blas::blas_trans_char<S>(plan.lhs.transform);
  auto const transb = blas::blas_trans_char<S>(plan.rhs.transform);
  auto const k = blas::transformed_cols(plan.lhs.rows, plan.lhs.cols, plan.lhs.transform);
  blas::detail::for_each_gemm(batch, plan.output.data, plan.lhs.data, plan.rhs.data, [&](S* c, S const* a, S const* b) {
    uni20::blas::gemm(transa, transb, plan.output.rows, plan.output.cols, k, alpha, a, plan.lhs.leading_dimension, b,
                      plan.rhs.leading_dimension, beta, c, plan.output.leading_dimension);
  });
}

template <class S>
GemmBatchCall run_large_batch(gemm_batch_op batch, blas::detail::GemmPlan<S> const& plan, S alpha, S beta);

#if UNI20_USE_CBLAS_GEMM_BATCH || UNI20_USE_CBLAS_GEMM_BATCH_STRIDED
// The result identifies a submitted native call. A loop result leaves the output untouched.
// The benchmark can request a particular call while retaining its layout and provider checks.
template <class S>
GemmBatchCall try_native_batch(gemm_batch_op batch, blas::detail::GemmPlan<S> const& plan, S alpha, S beta,
                               std::optional<GemmBatchCall> requested = std::nullopt);
#endif

template <class S>
GemmBatchCall run_prepared_batch(gemm_batch_op batch, blas::detail::GemmPlan<S> const& plan, S alpha, S beta)
{
  if (batch.count > 1)
  {
    // Keep tiny batches on the ordinary provider path. Estimate work in
    // floating point to avoid integer overflow, independent of concurrency.
    constexpr double parallel_threshold = 16 * 1024 * 1024;
    auto const k = blas::transformed_cols(plan.lhs.rows, plan.lhs.cols, plan.lhs.transform);
    double const work = static_cast<double>(batch.count) * plan.output.rows * plan.output.cols * k;
    if (work >= parallel_threshold) return run_large_batch(batch, plan, alpha, beta);
#if UNI20_USE_CBLAS_GEMM_BATCH || UNI20_USE_CBLAS_GEMM_BATCH_STRIDED
    auto const submitted = try_native_batch(batch, plan, alpha, beta);
    if (submitted != GemmBatchCall::loop) return submitted;
#endif
  }
  run_prepared_batch_loop(batch, plan, alpha, beta);
  return GemmBatchCall::loop;
}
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
