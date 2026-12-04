#pragma once

#include <uni20/backend/cuda/execution_awaiter.hpp>
#include <uni20/backend/cusolver/execution.hpp>

namespace uni20::cusolver
{
/// \brief Reserve a provider handle before awaiting an idle stream on its device.
[[nodiscard]] inline auto acquire_execution(ExecutionPool& pool) noexcept
{
  return cuda::detail::ExecutionAcquireAwaiter<ExecutionPool, HandleSlot>(pool);
}
} // namespace uni20::cusolver
