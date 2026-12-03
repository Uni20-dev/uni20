#pragma once

#include <uni20/backend/cuda/buffer.hpp>
#include <uni20/linalg/kernel_attempt.hpp>

namespace uni20::linalg::detail::cuda_reference
{
// Preparation inspects descriptors only. Empty operations succeed without a lease.
struct ReferenceJob
{
    KernelAttempt attempt = KernelAttempt::success;
    cuda::DeviceResources* resources = nullptr;
};

template <class Job> KernelAttempt run_reference(Job const& job)
{
  if (job.attempt == KernelAttempt::success && job.resources) job.submit(job.resources->streams().acquire());
  return job.attempt;
}
} // namespace uni20::linalg::detail::cuda_reference
