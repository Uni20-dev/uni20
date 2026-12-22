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
// Copies of the synchronous selector share one layout for the lifetime of
// a looped contraction. Only the matrix origins change between outer tuples.
struct UniformBlasBackend : BlasBackend
{
    std::optional<blas::detail::GemmMetadataPreparation>& layout;
};

template <bool Portable, class C, class S, class A, class B>
KernelAttempt submit_batch(blas::detail::GemmMetadataPreparation const& layout, gemm_batch_op batch, C& output, S alpha,
                           A& lhs, B& rhs, S beta)
{
#if UNI20_HAS_BLIS_GEMM
  if constexpr (Portable)
  {
    if (layout.attempt == KernelAttempt::unsupported_layout)
      return try_strided_gemm<S>(layout.attempt, output, lhs, rhs, [&](auto c, auto a, auto b) {
        blas::detail::for_each_gemm<S>(batch, output.data_handle(), lhs.data_handle(), rhs.data_handle(),
                                       [&](S* dest, S const* left, S const* right) {
                                         ::uni20::blas::blis::Operations<S>::strided_gemm(
                                             mdspan_needs_conjugation_v<A>, mdspan_needs_conjugation_v<B>, c.rows,
                                             c.cols, a.cols, alpha, left, a.row_stride, a.col_stride, right,
                                             b.row_stride, b.col_stride, beta, dest, c.row_stride, c.col_stride);
                                       });
      });
  }
#endif
  if (!layout.has_work) return layout.attempt;
  auto const plan = blas::detail::bind_gemm<S>(layout, output.data_handle(), lhs.data_handle(), rhs.data_handle());
  if (plan.swapped_inputs) std::swap(batch.lhs_stride, batch.rhs_stride);
  if constexpr (!Portable && (uni20::detail::has_builtin_blas_real_backend_v<S> ||
                              uni20::detail::has_builtin_blas_complex_backend_v<S>))
    run_prepared_batch(batch, plan, alpha, beta);
  else
    run_prepared_batch_loop(batch, plan, alpha, beta);
  return KernelAttempt::success;
}

template <bool Portable, class Backend, class C, class S, class A, class B>
KernelAttempt try_batch(Backend backend, gemm_batch_op batch, C& output, S alpha, A& lhs, B& rhs, S beta)
{
  if (batch.count == 0) return KernelAttempt::success;
  if constexpr (std::same_as<Backend, UniformBlasBackend>)
  {
    if (!backend.layout) backend.layout = blas::detail::prepare_gemm_metadata<S>(output, lhs, rhs);
    return submit_batch<Portable>(*backend.layout, batch, output, alpha, lhs, rhs, beta);
  }
  else
  {
    auto const layout = blas::detail::prepare_gemm_metadata<S>(output, lhs, rhs);
    return submit_batch<Portable>(layout, batch, output, alpha, lhs, rhs, beta);
  }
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
  return detail::blas_backend::try_batch<false>(BlasBackend{}, batch, output, alpha, lhs, rhs, beta);
}

template <class C, class S, class A, class B>
KernelAttempt try_kernel(detail::blas_backend::UniformBlasBackend backend, gemm_batch_op batch, C& output, S alpha,
                         A& lhs, B& rhs, S beta)
{
  return detail::blas_backend::try_batch<false>(backend, batch, output, alpha, lhs, rhs, beta);
}
} // namespace uni20::linalg
