#pragma once
#include <uni20/backend/cuda/task_awaiters.hpp>
#include <uni20/linalg/async/kernel_task.hpp>
namespace uni20::linalg::detail::cuda_reference
{
template <class Job> async::CudaTask co_reference(Job job)
{
  co_await cuda::set_device(job.resources->device());
  auto stream = co_await cuda::acquire_stream(job.resources->streams());
  job.submit(stream);
}
template <class Job> KernelTaskAttempt<async::CudaTask> reference_task(Job job)
{
  if (job.attempt != KernelAttempt::success || !job.resources) return KernelTaskAttempt<async::CudaTask>{job.attempt};
  int const device = job.resources->device().ordinal();
  auto task = co_reference(std::move(job));
  async::cuda_promise(task.handle()).bind_device(device);
  return KernelTaskAttempt<async::CudaTask>{std::move(task)};
}
} // namespace uni20::linalg::detail::cuda_reference
