#pragma once

#include <uni20/backend/cuda/task_awaiters.hpp>
#include <uni20/linalg/async/kernel_task.hpp>
#include <uni20/linalg/backends/cuda/copy_task.hpp>
#include <uni20/linalg/backends/cutensor/reduction.hpp>

namespace uni20::linalg
{
namespace detail::cutensor_backend
{
template <class S> async::CudaTask co_submit(SumSubmission<S> job)
{
  auto& resources = job.output.buffer().resources();
  co_await cuda::set_device(resources.device());
  auto stream = co_await cuda::acquire_stream(resources.streams());
  submit(job, stream);
}
} // namespace detail::cutensor_backend

template <std::size_t N, std::size_t K, class Out, class In>
auto try_make_kernel_task(CutensorBackend, sum_reduction_op<N, K> const& op, Out& out,
                          In& in) -> KernelTaskAttempt<async::CudaTask>
{
  using namespace detail::cutensor_backend;
  auto validation = validate_sum(op, out, in);
  if (validation != KernelAttempt::success) return KernelTaskAttempt<async::CudaTask>{validation};
  if constexpr (K == 0)
  {
    auto [dest, source] = identity_sum_operands(out, in);
    return try_make_kernel_task(CudaReferenceBackend{}, copy_op{}, dest, source);
  }
  else
  {
    SumSubmission<typename Out::value_type> job{out.data_descriptor(), in.data_descriptor()};
    auto result = prepare(job, op, out, in);
    if (result != KernelAttempt::success || !job.has_work()) return KernelTaskAttempt<async::CudaTask>{result};
    int const device = job.output.buffer().device().ordinal();
    auto task = co_submit(std::move(job));
    async::cuda_promise(task.handle()).bind_device(device);
    return KernelTaskAttempt<async::CudaTask>{std::move(task)};
  }
}
} // namespace uni20::linalg
