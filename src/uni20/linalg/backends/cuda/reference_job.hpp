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

template <class Admission, class Job>
auto admit_reference(Admission admission, Job job) -> typename Admission::result_type
{
  if (job.attempt != KernelAttempt::success || !job.resources) return admission.complete(job.attempt);
  auto& pool = job.resources->streams();
  return admission(pool, [job = std::move(job)](cuda::Stream const& stream) { job.submit(stream); });
}
} // namespace uni20::linalg::detail::cuda_reference
