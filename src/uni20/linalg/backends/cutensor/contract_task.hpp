#pragma once

#include <uni20/backend/cuda/task_awaiters.hpp>
#include <uni20/linalg/async/kernel_task.hpp>
#include <uni20/linalg/backends/cutensor/contract.hpp>

namespace uni20::linalg
{
namespace detail::cutensor_backend
{
template <class S> async::CudaTask co_submit(Submission<S> job, S alpha, S beta)
{
  auto& resources = job.output.buffer().resources();
  co_await cuda::set_device(resources.device());
  auto stream = co_await cuda::acquire_stream(resources.streams());
  submit(job, alpha, beta, stream);
}
} // namespace detail::cutensor_backend

/// \brief Decide provider support before suspending for a device stream.
template <std::size_t L, std::size_t R, std::size_t K, class C, class S, class A, class B>
auto try_make_kernel_task(CutensorBackend, contract_op<L, R, K> const& op, C& output, S alpha, A& lhs, B& rhs,
                          S beta) -> KernelTaskAttempt<async::CudaTask>
{
  namespace ct = detail::cutensor_backend;
  ct::Submission<S> job{output.data_descriptor(), lhs.data_descriptor(), rhs.data_descriptor()};
  auto result = ct::prepare(job, op.axes, output, alpha, lhs, rhs, beta);
  if (result != KernelAttempt::success || !job.has_work()) return KernelTaskAttempt<async::CudaTask>{result};
  int const device = job.output.buffer().device().ordinal();
  auto task = ct::co_submit(std::move(job), alpha, beta);
  async::cuda_promise(task.handle()).bind_device(device);
  return KernelTaskAttempt<async::CudaTask>{std::move(task)};
}
} // namespace uni20::linalg
