#pragma once

/**
 * \file gemm_batch.hpp
 * \ingroup linalg
 * \brief Single-stream cuBLAS loops over uniform matrix products.
 */

#include <uni20/linalg/backends/cublas/gemm.hpp>
#include <uni20/linalg/blas/gemm_batch.hpp>

namespace uni20::linalg
{
namespace detail::cublas_backend
{
template <class Matrix> void require_view_covers_batch(Matrix const& matrix, std::size_t count, std::size_t stride)
{
  // prepare_gemm has already checked the first slice. Test remaining capacity
  // by division so an out-of-range last origin cannot wrap around.
  if (count > 1 && stride != 0)
  {
    auto const remaining = matrix.data.buffer().size() - matrix.data.element_offset() - required_elements(matrix);
    CHECK(stride <= remaining / (count - 1), "CUDA buffer is too small for GEMM batch");
  }
}
} // namespace detail::cublas_backend

template <MutableRankedMdspecLike<2> C, Scalar S, RankedMdspecLike<2> A, RankedMdspecLike<2> B>
consteval auto kernel_accepts_types(CublasBackend, gemm_batch_op const&, C&, S const&, A&, B&, S const&)
{
  if constexpr (detail::cublas_backend::accepts_gemm_types<S, C, A, B>())
    return kernel_types_maybe;
  else
    return kernel_types_no;
}

template <MutableRankedMdspecLike<2> C, Scalar S, RankedMdspecLike<2> A, RankedMdspecLike<2> B>
KernelAttempt try_kernel(CublasBackend, gemm_batch_op batch, C& output, S alpha, A& lhs, B& rhs, S beta)
{
  if (batch.count == 0) return KernelAttempt::success;
  auto preparation = detail::cublas_backend::prepare_gemm<S>(output, lhs, rhs);
  auto const& plan = preparation.plan;
  if (!kernel_attempt_succeeded(preparation.attempt) || !plan.has_work) return preparation.attempt;
  if (plan.swapped_inputs) std::swap(batch.lhs_stride, batch.rhs_stride);
  if (plan.inner == 0) batch.lhs_stride = batch.rhs_stride = 0;
  detail::cublas_backend::require_view_covers_batch(plan.output, batch.count, batch.output_stride);
  detail::cublas_backend::require_view_covers_batch(plan.lhs, batch.count, batch.lhs_stride);
  detail::cublas_backend::require_view_covers_batch(plan.rhs, batch.count, batch.rhs_stride);

  using cublas::detail::cublas_int;
  auto const m = cublas_int(plan.output.rows), n = cublas_int(plan.output.cols), k = cublas_int(plan.inner);
  auto const lda = cublas_int(plan.lhs.leading_dimension), ldb = cublas_int(plan.rhs.leading_dimension);
  auto const ldc = cublas_int(plan.output.leading_dimension);
  auto const transa = uni20::cublas::detail::operation(blas::blas_trans_char<S>(plan.lhs.transform));
  auto const transb = uni20::cublas::detail::operation(blas::blas_trans_char<S>(plan.rhs.transform));
  auto execution = uni20::cublas::execution_pool(plan.resources()).acquire();
  cuda::ScopedDevice guard(plan.device);
  auto handle = execution.handle().native_handle();
  detail::cublas_backend::with_gemm_access(execution, plan, [&](auto c, auto a, auto b) {
    blas::detail::for_each_gemm(batch, c.data, a.data, b.data, [&](S* ci, S const* ai, S const* bi) {
      uni20::cublas::detail::gemm_call(handle, transa, transb, m, n, k, alpha, ai, lda, bi, ldb, beta, ci, ldc,
                                       plan.device);
    });
  });
  return KernelAttempt::success;
}
} // namespace uni20::linalg
