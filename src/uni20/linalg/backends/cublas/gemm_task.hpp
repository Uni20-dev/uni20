#pragma once

/**
 * \file gemm_task.hpp
 * \ingroup linalg
 * \brief Coroutine kernel-dispatch customization for CublasBackend GEMM.
 */

#include <uni20/async/cuda_task.hpp>
#include <uni20/backend/cublas/task_awaiters.hpp>
#include <uni20/backend/cuda/task_awaiters.hpp>
#include <uni20/linalg/async/kernel_task.hpp>
#include <uni20/linalg/backends/cublas/gemm.hpp>
#include <uni20/linalg/backends/cuda/product_output_task.hpp>

#include <utility>

namespace uni20::linalg
{
namespace detail::cublas_backend
{

template <uni20::cublas::CublasScalar Scalar>
async::CudaTask co_gemm_submission(GemmPlan<Scalar> plan, Scalar alpha, Scalar beta)
{
  auto& resources = plan.resources();
  co_await uni20::cuda::set_device(resources.device());
  if (plan.inner == 0)
  {
    auto stream = co_await uni20::cuda::acquire_stream(resources.streams());
    scale_empty_products(plan, beta, stream);
    co_return;
  }
  auto execution = co_await uni20::cublas::acquire_execution(uni20::cublas::execution_pool(resources));
  execute_gemm(execution, plan, alpha, beta);
  co_return;
}

/// \brief Prepare cuBLAS GEMM and return a deferred non-blocking submission task.
/// \details Runtime operand acceptance is decided before the task is created.
///          A decline submits no work. Once the returned task is awaited,
///          resource or provider failures are terminal and cannot fall through
///          to another backend.
template <uni20::cublas::CublasScalar Scalar, class OutputMdspan, class LhsMdspan, class RhsMdspan>
  requires GemmMdspans<Scalar, OutputMdspan, LhsMdspan, RhsMdspan>
auto try_make_gemm_task(OutputMdspan& output, Scalar const& alpha, LhsMdspan& lhs, RhsMdspan& rhs,
                        Scalar const& beta) -> KernelTaskAttempt<async::CudaTask>
{
  auto preparation = prepare_gemm<Scalar>(output, lhs, rhs);
  if (!kernel_attempt_succeeded(preparation.attempt) || !preparation.plan.has_work)
  {
    return KernelTaskAttempt<async::CudaTask>{preparation.attempt};
  }

  if (preparation.plan.inner == 0 && beta == Scalar{1})
    return KernelTaskAttempt<async::CudaTask>{KernelAttempt::success};
  int const device = preparation.plan.device;
  auto task = co_gemm_submission(std::move(preparation.plan), alpha, beta);
  async::cuda_promise(task.handle()).bind_device(device);
  return KernelTaskAttempt<async::CudaTask>{std::move(task)};
}
} // namespace detail::cublas_backend

/// \brief Prepare asynchronous cuBLAS work from normalized mdspecs.
template <uni20::cublas::CublasScalar Scalar, class OutputMdspan, class LhsMdspan, class RhsMdspan>
  requires uni20::MutableRankedMdspecLike<OutputMdspan, 2> && uni20::RankedMdspecLike<LhsMdspan, 2> &&
               uni20::RankedMdspecLike<RhsMdspan, 2>
auto try_make_kernel_task(CublasBackend, gemm_op const&, OutputMdspan& output, Scalar const& alpha, LhsMdspan& lhs,
                          RhsMdspan& rhs, Scalar const& beta) -> KernelTaskAttempt<async::CudaTask>
{
  return detail::cublas_backend::try_make_gemm_task(output, alpha, lhs, rhs, beta);
}

/// \brief Prepare a replaceable output and lower normalized operands for asynchronous cuBLAS work.
template <uni20::cublas::CublasScalar Scalar, class OutputTensor, class LhsMdspan, class RhsMdspan>
  requires uni20::MutableRankedTensorView<OutputTensor, 2> && uni20::RankedMdspecLike<LhsMdspan, 2> &&
               uni20::RankedMdspecLike<RhsMdspan, 2>
auto try_make_kernel_task(CublasBackend, assign_product_op const&, OutputTensor& output, Scalar const& alpha,
                          LhsMdspan& lhs, RhsMdspan& rhs) -> KernelTaskAttempt<async::CudaTask>
{
  return detail::with_cuda_product_output(output, lhs, rhs, [&](auto& c) {
    return detail::cublas_backend::try_make_gemm_task(c, alpha, lhs, rhs, Scalar{});
  });
}

/// \brief Prepare asynchronous cuBLAS assignment into deferred Tensor storage.
template <uni20::cublas::CublasScalar Scalar, uni20::MutableRankedTensorView<2> OutputTensor, class LhsMdspan,
          class RhsMdspan>
  requires uni20::RankedMdspecLike<LhsMdspan, 2> && uni20::RankedMdspecLike<RhsMdspan, 2> &&
               requires(async::shared_storage<OutputTensor>& storage, detail::matrix_product_extents const& shape,
                        uni20::cuda::Device device) { uni20::prepare_output(storage, shape, device); }
auto try_make_kernel_task(CublasBackend, assign_product_op const&, async::shared_storage<OutputTensor>& output_storage,
                          Scalar const& alpha, LhsMdspan& lhs, RhsMdspan& rhs) -> KernelTaskAttempt<async::CudaTask>
{
  return detail::with_cuda_product_output(output_storage, lhs, rhs, [&](auto& c) {
    return detail::cublas_backend::try_make_gemm_task(c, alpha, lhs, rhs, Scalar{});
  });
}

} // namespace uni20::linalg
