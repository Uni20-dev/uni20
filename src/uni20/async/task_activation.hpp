#pragma once

/**
 * \file task_activation.hpp
 * \brief Execution-local diagnostics for a coroutine resumption.
 */

#include <atomic>
#include <cstddef>
#include <string_view>
#include <utility>

namespace uni20::async
{
class TaskHandle;

namespace detail
{
struct TaskActivation
{
    void* address{};
    std::size_t id{};
    std::string_view dispatch_path{};
    bool emitting_dispatch{};
};

// A TBB-linked application supplies suspend-aware storage. Ordinary serial
// programs use their thread's stack without acquiring a scheduler dependency.
inline constinit std::atomic<TaskActivation* (*)() noexcept> scheduler_activation{};
inline constinit std::atomic<std::string_view (*)(TaskHandle const&)> task_dispatch_path{};

inline TaskActivation& current_activation() noexcept
{
  if (auto lookup = scheduler_activation.load(std::memory_order_acquire))
    if (auto* slot = lookup()) return *slot;
  static thread_local TaskActivation slot;
  return slot;
}
class ScopedTaskActivation {
  public:
    explicit ScopedTaskActivation(TaskActivation activation) noexcept
        : slot_(current_activation()), previous_(std::exchange(slot_, activation))
    {}
    ~ScopedTaskActivation() { slot_ = previous_; }
    ScopedTaskActivation(ScopedTaskActivation const&) = delete;
    ScopedTaskActivation& operator=(ScopedTaskActivation const&) = delete;

  private:
    TaskActivation& slot_;
    TaskActivation previous_;
};
} // namespace detail
} // namespace uni20::async
