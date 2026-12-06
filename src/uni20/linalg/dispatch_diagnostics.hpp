#pragma once

/**
 * \file dispatch_diagnostics.hpp
 * \ingroup linalg
 * \brief Opt-in structured diagnostics for kernel-dispatch walks.
 */

#include <uni20/config.hpp>
#if UNI20_DEBUG_DAG && UNI20_ENABLE_DISPATCH_DIAGNOSTICS
#include <uni20/async/task_registry_snapshot.hpp>
#endif
#include <uni20/linalg/dispatch_error.hpp>

#include <atomic>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace uni20::async
{
class TaskHandle;
}

namespace uni20::linalg::dispatch_diagnostics
{

/// \brief Structured result of one ordered kernel-dispatch walk.
struct event
{
    std::string operation;
    std::vector<KernelBackendAttempt> backend_attempts;
#if UNI20_DEBUG_DAG && UNI20_ENABLE_DISPATCH_DIAGNOSTICS
    /// Owning coroutine and async argument or await dependencies observed at dispatch.
    std::optional<TaskRegistryOperationOrigin> task{};
#endif

    /// \brief Return whether one backend completed the operation.
    [[nodiscard]] bool succeeded() const noexcept
    {
      for (auto const& attempt : backend_attempts)
      {
        if (attempt.runtime_result && kernel_attempt_succeeded(*attempt.runtime_result)) return true;
      }
      return false;
    }

    /// \brief Return the selected backend name, if the dispatch succeeded.
    [[nodiscard]] std::optional<std::string_view> selected_backend() const noexcept
    {
      for (auto const& attempt : backend_attempts)
      {
        if (attempt.runtime_result && kernel_attempt_succeeded(*attempt.runtime_result)) return attempt.backend;
      }
      return std::nullopt;
    }
};

/// \brief Callable receiving structured dispatch events after backend walks.
using sink = std::function<void(event const&)>;

namespace detail
{
#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS
extern std::atomic<unsigned char> enabled_flag;
#endif
} // namespace detail

/// \brief Return whether runtime kernel-dispatch diagnostics are enabled.
/// \details Disabled dispatches pay one relaxed atomic flag check and do not
///          construct diagnostic records, allocate, lock, or invoke a sink.
///          Compiling with UNI20_ENABLE_DISPATCH_DIAGNOSTICS=OFF removes the flag check.
#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS
[[nodiscard]] inline bool enabled() noexcept { return detail::enabled_flag.load(std::memory_order_relaxed); }
#else
[[nodiscard]] inline constexpr bool enabled() noexcept { return false; }
#endif

/// \brief Replace the process-wide kernel-dispatch diagnostic sink.
/// \details An empty callable removes the programmatic observer. The environment profile is independent.
void set_sink(sink replacement);

/// \brief Remove the programmatic observer.
void reset_sink();

/// \brief Return a copy of the active diagnostic sink.
[[nodiscard]] sink current_sink();

/// \brief Temporarily replace the diagnostic sink and restore it on destruction.
class scoped_sink {
  public:
    explicit scoped_sink(sink replacement);
    scoped_sink(scoped_sink const&) = delete;
    scoped_sink& operator=(scoped_sink const&) = delete;
    scoped_sink(scoped_sink&& other) noexcept;
    scoped_sink& operator=(scoped_sink&& other) noexcept;
    ~scoped_sink();

  private:
    sink previous_;
    bool active_ = true;
};

namespace detail
{
// Owns a profiled coroutine's path until all of its awaited children have returned.
class coroutine_path {
  public:
    coroutine_path(async::TaskHandle task, std::string_view operation);
    ~coroutine_path();
    coroutine_path(coroutine_path const&) = delete;
    coroutine_path& operator=(coroutine_path const&) = delete;
    [[nodiscard]] std::string_view path() const noexcept { return path_; }

  private:
    void* task_;
    std::string path_;
};

std::string nested_path(std::string_view operation);
std::string_view current_path() noexcept;

// Borrows the path while a synchronous provider runs on this execution stack.
class scoped_path {
  public:
    explicit scoped_path(std::string_view path) noexcept;
    ~scoped_path();
    scoped_path(scoped_path const&) = delete;
    scoped_path& operator=(scoped_path const&) = delete;

  private:
    std::string_view& slot_;
    std::string_view previous_;
};

void emit(event const& diagnostic, std::string_view path);
} // namespace detail

} // namespace uni20::linalg::dispatch_diagnostics
