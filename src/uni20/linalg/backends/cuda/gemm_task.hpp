#pragma once

#include <uni20/backend/cuda/task_awaiters.hpp>
#include <uni20/linalg/async/kernel_task.hpp>
#include <uni20/linalg/backends/cuda/gemm.hpp>
#include <uni20/linalg/backends/cuda/product_output_task.hpp>

namespace uni20::linalg
{
namespace detail::cuda_reference
{
template <class S> async::CudaTask co_reference_gemm(ReferenceGemm<S> job)
{
  auto& resources = job.out.buffer().resources();
  co_await cuda::set_device(resources.device());
  auto stream = co_await cuda::acquire_stream(resources.streams());
  submit_reference_gemm(job, stream);
}
} // namespace detail::cuda_reference

template <class C, class S, class A, class B>
auto try_make_kernel_task(CudaReferenceBackend, gemm_op, C& c, S alpha, A& a, B& b,
                          S beta) -> KernelTaskAttempt<async::CudaTask>
{
  using namespace detail::cuda_reference;
  ReferenceGemm<S> job{c.data_descriptor(), a.data_descriptor(), b.data_descriptor(), alpha, beta};
  auto result = prepare_reference_gemm(job, c, a, b);
  if (result != KernelAttempt::success || !job.has_work) return KernelTaskAttempt<async::CudaTask>{result};
  int const device = job.out.buffer().device().ordinal();
  auto task = co_reference_gemm(std::move(job));
  async::cuda_promise(task.handle()).bind_device(device);
  return KernelTaskAttempt<async::CudaTask>{std::move(task)};
}

template <class Out, class S, class A, class B>
auto try_make_kernel_task(CudaReferenceBackend backend, assign_product_op, Out& out, S alpha, A& a,
                          B& b) -> KernelTaskAttempt<async::CudaTask>
{
  return detail::with_cuda_product_output(
      out, a, b, [&](auto& c) { return try_make_kernel_task(backend, gemm_op{}, c, alpha, a, b, S{}); });
}
} // namespace uni20::linalg
