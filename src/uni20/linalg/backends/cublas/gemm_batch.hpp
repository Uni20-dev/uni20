#pragma once

/**
 * \file gemm_batch.hpp
 * \ingroup linalg
 * \brief Single-stream cuBLAS execution of uniform matrix batches.
 */

#include <uni20/backend/cublas/gemm_batch.hpp>
#include <uni20/linalg/backends/cublas/gemm.hpp>
#include <uni20/linalg/blas/gemm_batch.hpp>
#include <utility>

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

template <class Plan> bool can_use_strided_batch(gemm_batch_op batch, Plan const& plan)
{
  // The strided API requires nonzero strides. Submit only separate matrix
  // spans. Shared inputs and interleaved outputs need individual pointers.
  auto separate = [](std::size_t stride, auto const& matrix) {
    return stride > 0 && std::in_range<long long>(stride) && stride >= required_elements(matrix);
  };
  return separate(batch.lhs_stride, plan.lhs) && separate(batch.rhs_stride, plan.rhs) &&
         separate(batch.output_stride, plan.output);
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

template <class Admission, class C, class S, class A, class B>
typename Admission::result_type prepare_kernel(Admission admission, CublasBackend, gemm_batch_op batch, C& output,
                                               S alpha, A& lhs, B& rhs, S beta)
{
  if (batch.count == 0) return admission.complete(KernelAttempt::success);
  auto preparation = detail::cublas_backend::prepare_gemm<S>(output, lhs, rhs);
  auto const& plan = preparation.plan;
  if (!kernel_attempt_succeeded(preparation.attempt) || !plan.has_work) return admission.complete(preparation.attempt);
  if (plan.swapped_inputs) std::swap(batch.lhs_stride, batch.rhs_stride);
  detail::cublas_backend::require_view_covers_batch(plan.output, batch.count, batch.output_stride);
  if (plan.inner == 0)
    return detail::cublas_backend::admit_empty_products(admission, plan, beta, batch.count, batch.output_stride);
  detail::cublas_backend::require_view_covers_batch(plan.lhs, batch.count, batch.lhs_stride);
  detail::cublas_backend::require_view_covers_batch(plan.rhs, batch.count, batch.rhs_stride);

  return admission(uni20::cublas::execution_pool(plan.resources()), [plan, batch, alpha, beta](auto& execution) {
    using cublas::detail::cublas_int;
    auto const m = cublas_int(plan.output.rows), n = cublas_int(plan.output.cols), k = cublas_int(plan.inner);
    auto const lda = cublas_int(plan.lhs.leading_dimension), ldb = cublas_int(plan.rhs.leading_dimension);
    auto const ldc = cublas_int(plan.output.leading_dimension);
    auto const transa = uni20::cublas::detail::operation(blas::blas_trans_char<S>(plan.lhs.transform));
    auto const transb = uni20::cublas::detail::operation(blas::blas_trans_char<S>(plan.rhs.transform));
    cuda::ScopedDevice guard(plan.device);
    auto handle = execution.handle().native_handle();
    detail::cublas_backend::with_gemm_access(execution, plan, [&](auto c, auto a, auto b) {
      if (batch.count > 1 && std::in_range<int>(batch.count))
      {
        bool const strided = detail::cublas_backend::can_use_strided_batch(batch, plan);
        if (strided || plan.resources().device().capabilities().memory_pools_supported)
        {
          uni20::cublas::detail::gemm_batch_call(execution, strided, transa, transb, m, n, k, alpha, a.data, lda,
                                                 batch.lhs_stride, b.data, ldb, batch.rhs_stride, beta, c.data, ldc,
                                                 batch.output_stride, static_cast<int>(batch.count));
          return;
        }
      }
      blas::detail::for_each_gemm(batch, c.data, a.data, b.data, [&](S* ci, S const* ai, S const* bi) {
        uni20::cublas::detail::gemm_call(handle, transa, transb, m, n, k, alpha, ai, lda, bi, ldb, beta, ci, ldc,
                                         plan.device);
      });
    });
  });
}
} // namespace uni20::linalg
