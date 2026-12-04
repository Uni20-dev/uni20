#pragma once

#include <utility>

#include <uni20/linalg/kernel_attempt.hpp>

namespace uni20::linalg
{
/// \brief Submit a prepared kernel inline after acquiring its requested execution lease.
struct BlockingKernelAdmission
{
    using result_type = KernelAttempt;
    static constexpr KernelAttempt complete(KernelAttempt result) { return result; }

    template <class Pool, class Submit> KernelAttempt operator()(Pool& pool, Submit submit) const
    {
      auto lease = pool.acquire();
      submit(lease);
      return KernelAttempt::success;
    }
};

/// \brief Run a prepared kernel through synchronous resource admission.
template <class Backend, class Op, class... Args>
auto try_kernel(Backend const& backend, Op const& op, Args&&... args)
    -> decltype(prepare_kernel(BlockingKernelAdmission{}, backend, op, std::forward<Args>(args)...))
{
  return prepare_kernel(BlockingKernelAdmission{}, backend, op, std::forward<Args>(args)...);
}
} // namespace uni20::linalg
