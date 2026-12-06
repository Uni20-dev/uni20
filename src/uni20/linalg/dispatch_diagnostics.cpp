#include "dispatch_diagnostics.hpp"
#include "dispatch_profile.hpp"

#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS
#include <uni20/async/async_task.hpp>
#include <unordered_map>
#endif
#include <atomic>
#include <mutex>
#include <utility>

namespace uni20::linalg::dispatch_diagnostics
{
namespace
{
#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS
constexpr unsigned char observer_bit = 1;
constexpr unsigned char profile_bit = 2;
#endif
constinit std::atomic<bool> sink_retired = false;

std::mutex& sink_mutex()
{
  static std::mutex value;
  return value;
}

sink& sink_storage()
{
  // The callback can own objects whose destructors themselves dispatch work.
  // Retire the observer before its captures are released. sink_mutex() is
  // initialized before this storage on every path.
  struct storage
  {
      sink value;
      ~storage()
      {
        std::lock_guard lock(sink_mutex());
        sink_retired.store(true, std::memory_order_relaxed);
#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS
        detail::enabled_flag.fetch_and(static_cast<unsigned char>(~observer_bit), std::memory_order_relaxed);
#endif
      }
  };
  static storage registered;
  return registered.value;
}

} // namespace

namespace detail
{
#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS
constinit std::atomic<unsigned char> enabled_flag = 0;
namespace
{
std::string_view& active_path() { return async::detail::current_activation().dispatch_path; }

struct coroutine_paths
{
    std::mutex mutex;
    std::unordered_map<void*, std::string_view> paths;
};

coroutine_paths& live_coroutines()
{
  // The activation hook remains callable during application shutdown.
  static auto* const state = new coroutine_paths;
  return *state;
}

std::string append_operation(std::string_view parent, std::string_view operation)
{
  if (parent.empty()) return std::string(operation);
  std::string result(parent);
  result.append(" -> ").append(operation);
  return result;
}

std::string_view path_for_task(async::TaskHandle const& task)
{
  auto& state = live_coroutines();
  std::lock_guard lock(state.mutex);
  // Continuations remain suspended (and alive) while this child runs, even
  // when a scheduler resumes the child on a different worker.
  for (auto h = task; h; h = h.promise().continuation_)
    if (auto it = state.paths.find(h.coroutine().address()); it != state.paths.end()) return it->second;
  return {};
}

// Register the environment collector before main, including for executables which
// use dispatch exclusively through inline operations and never install their own sink.
[[maybe_unused]] bool const initialized = [] {
  if (profile_enabled())
  {
    async::detail::task_dispatch_path.store(path_for_task, std::memory_order_release);
    enabled_flag.fetch_or(profile_bit, std::memory_order_relaxed);
  }
  return true;
}();
} // namespace

std::string_view current_path() noexcept { return active_path(); }

coroutine_path::coroutine_path(async::TaskHandle task, std::string_view operation) : task_(task.coroutine().address())
{
  auto& state = live_coroutines();
  std::lock_guard lock(state.mutex);
  path_ = append_operation(current_path(), operation);
  state.paths.emplace(task_, path_);
}

coroutine_path::~coroutine_path()
{
  auto& state = live_coroutines();
  std::lock_guard lock(state.mutex);
  state.paths.erase(task_);
  if (active_path().data() == path_.data()) active_path() = {};
}
void finish_profile_observation() noexcept
{
  enabled_flag.fetch_and(static_cast<unsigned char>(~profile_bit), std::memory_order_relaxed);
}


std::string nested_path(std::string_view operation)
{
  if (!profile_enabled()) return {};
  return append_operation(current_path(), operation);
}

scoped_path::scoped_path(std::string_view path) noexcept : slot_(active_path()), previous_(std::exchange(slot_, path))
{}
scoped_path::~scoped_path() { slot_ = previous_; }
#endif
} // namespace detail

void set_sink(sink replacement)
{
  if (sink_retired.load(std::memory_order_relaxed)) return;
  std::lock_guard lock(sink_mutex());
  if (sink_retired.load(std::memory_order_relaxed)) return;
  auto& installed = sink_storage();
  installed.swap(replacement); // Release the previous captures after unlocking.
#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS
  // A user observer can run other tasks while its own calls into dispatch
  // are suppressed. Start independent activations with an empty observer scope.
  if (!detail::profile_enabled())
  {
    constexpr auto empty_path = +[](async::TaskHandle const&) -> std::string_view { return {}; };
    async::detail::task_dispatch_path.store(installed ? empty_path : nullptr, std::memory_order_release);
  }
  if (installed)
    detail::enabled_flag.fetch_or(observer_bit, std::memory_order_relaxed);
  else
    detail::enabled_flag.fetch_and(static_cast<unsigned char>(~observer_bit), std::memory_order_relaxed);
#endif
}

void reset_sink() { set_sink({}); }

sink current_sink()
{
  if (sink_retired.load(std::memory_order_relaxed)) return {};
  std::lock_guard lock(sink_mutex());
  if (sink_retired.load(std::memory_order_relaxed)) return {};
  return sink_storage();
}

scoped_sink::scoped_sink(sink replacement) : previous_(current_sink()) { set_sink(std::move(replacement)); }

scoped_sink::scoped_sink(scoped_sink&& other) noexcept
    : previous_(std::move(other.previous_)), active_(std::exchange(other.active_, false))
{}

scoped_sink& scoped_sink::operator=(scoped_sink&& other) noexcept
{
  if (this != &other)
  {
    if (active_) set_sink(std::move(previous_));
    previous_ = std::move(other.previous_);
    active_ = std::exchange(other.active_, false);
  }
  return *this;
}

scoped_sink::~scoped_sink()
{
  if (active_) set_sink(std::move(previous_));
}

namespace detail
{
#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS
void emit(event const& diagnostic, std::string_view path)
{
  auto& emitting = async::detail::current_activation().emitting_dispatch;
  if (emitting) return;

  auto const enabled = enabled_flag.load(std::memory_order_relaxed);
  auto destination = (enabled & observer_bit) ? current_sink() : sink{};

  emitting = true;
  try
  {
    if (enabled & profile_bit) record_profile(diagnostic, path);
    if (destination) destination(diagnostic);
  }
  catch (...)
  {
    emitting = false;
    throw;
  }
  emitting = false;
}
#endif
} // namespace detail

} // namespace uni20::linalg::dispatch_diagnostics
