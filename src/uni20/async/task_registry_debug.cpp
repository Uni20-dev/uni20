#include "epoch_context.hpp"
#include "task_registry.hpp"
#if UNI20_DEBUG_DAG && UNI20_ENABLE_DISPATCH_DIAGNOSTICS
#include "task_activation.hpp"
#endif
#include "task_registry_presentation.hpp"
#include <uni20/common/display.hpp>
#include <uni20/common/presentation.hpp>
#include <uni20/config.hpp>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fmt/chrono.h>
#include <fmt/core.h>
#include <fmt/format.h>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#if UNI20_HAS_STACKTRACE
#include <stacktrace>
#endif
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <pthread.h>
#include <signal.h>
#include <unistd.h>
#endif

namespace
{

using TaskState = uni20::TaskRegistry::TaskState;
using EpochTaskRole = uni20::TaskRegistry::EpochTaskRole;
using DumpMode = uni20::TaskRegistry::DumpMode;
using EpochContext = uni20::async::EpochContext;
using NodeInfo = uni20::async::NodeInfo;
using GraphvizDumpOptions = uni20::TaskRegistry::GraphvizDumpOptions;
using CoroutineExceptionDiagnosticsOptions = uni20::TaskRegistry::CoroutineExceptionDiagnosticsOptions;
using DiagnosticsServiceOptions = uni20::TaskRegistry::DiagnosticsServiceOptions;
using GraphSnapshot = uni20::TaskRegistry::GraphSnapshot;
using GraphDiagnostics = uni20::TaskRegistry::GraphDiagnostics;
using GraphDataNode = uni20::TaskRegistryGraphDataNode;
using GraphTask = uni20::TaskRegistryGraphTask;
using GraphEpoch = uni20::TaskRegistryGraphEpoch;
using GraphAwaitDependency = uni20::TaskRegistryGraphAwaitDependency;
using GraphProvenance = uni20::TaskRegistryGraphProvenance;
using GraphRole = uni20::TaskRegistryGraphRole;
using StacktraceOptions = uni20::TaskRegistry::StacktraceOptions;

char const* to_string(TaskState state) noexcept
{
  switch (state)
  {
    case TaskState::Constructed:
      return "constructed";
    case TaskState::Running:
      return "running";
    case TaskState::Suspended:
      return "suspended";
    case TaskState::Failed:
      return "failed";
    case TaskState::Leaked:
      return "leaked";
  }

  return "unknown";
}

std::string_view to_string(EpochContext::Phase phase) noexcept { return uni20::async::format_as(phase); }

std::string format_timestamp(std::chrono::system_clock::time_point timestamp)
{
  auto us =
      std::chrono::duration_cast<std::chrono::microseconds>(timestamp.time_since_epoch()) % std::chrono::seconds(1);
  auto const time = std::chrono::system_clock::to_time_t(timestamp);
  auto const local_time = fmt::localtime(time);
  return fmt::format("{:%F %T}.{:06} {:%z}", local_time, us.count(), local_time);
}

std::string dot_escape(std::string_view text)
{
  std::string escaped;
  escaped.reserve(text.size());
  for (char c : text)
  {
    switch (c)
    {
      case '\\':
        escaped += "\\\\";
        break;
      case '"':
        escaped += "\\\"";
        break;
      case '\n':
        escaped += "\\n";
        break;
      case '\r':
        break;
      default:
        escaped += c;
        break;
    }
  }
  return escaped;
}

bool has_provenance(GraphProvenance const& provenance) noexcept
{
  return !provenance.location.empty() || !provenance.function.empty() || !provenance.stacktrace.empty();
}

void append_label_provenance(std::string& label, std::string_view name, GraphProvenance const& provenance)
{
  if (!provenance.location.empty()) label += fmt::format("\n{}={}", name, provenance.location);
}

void append_tooltip_provenance(std::string& tooltip, std::string_view name, GraphProvenance const& provenance)
{
  if (!has_provenance(provenance)) return;
  if (!tooltip.empty()) tooltip += "\n\n";
  tooltip += fmt::format("{}:", name);
  if (!provenance.location.empty()) tooltip += fmt::format("\nlocation: {}", provenance.location);
  if (!provenance.function.empty()) tooltip += fmt::format("\nfunction: {}", provenance.function);
  if (!provenance.stacktrace.empty()) tooltip += fmt::format("\nstacktrace:\n{}", provenance.stacktrace);
}

std::string tooltip_attribute(std::string_view tooltip)
{
  if (tooltip.empty()) return {};

  constexpr std::size_t TooltipWidth = 100;
  auto const lines = uni20::presentation::wrap_text(tooltip, TooltipWidth, uni20::presentation::plain_policy());

  // xdot renders tooltips as Pango markup but leaves Graphviz \n escapes
  // untouched. Numeric newline entities survive DOT parsing and give Pango
  // real line breaks. Escape all markup metacharacters from provenance text.
  std::string markup_safe;
  markup_safe.reserve(tooltip.size() + lines.size() * 5);
  for (std::size_t line = 0; line < lines.size(); ++line)
  {
    if (line > 0) markup_safe += "&#10;";
    for (char const c : lines[line])
    {
      switch (c)
      {
        case '&':
          markup_safe += "&amp;";
          break;
        case '<':
          markup_safe += "&lt;";
          break;
        case '>':
          markup_safe += "&gt;";
          break;
        default:
          markup_safe += c;
          break;
      }
    }
  }
  return fmt::format(", tooltip=\"{}\"", dot_escape(markup_safe));
}

void append_unique_node(std::vector<NodeInfo const*>& nodes, NodeInfo const* node)
{
  if (!node) return;
  if (std::find(nodes.begin(), nodes.end(), node) == nodes.end()) nodes.push_back(node);
}

void append_unique_edge(std::vector<std::string>& edges, std::string edge)
{
  if (std::find(edges.begin(), edges.end(), edge) == edges.end()) edges.push_back(std::move(edge));
}

template <typename T> bool contains_value(std::vector<T> const& values, T const& value)
{
  return std::find(values.begin(), values.end(), value) != values.end();
}

template <typename T> void append_unique_value(std::vector<T>& values, T value)
{
  if (!contains_value(values, value)) values.push_back(std::move(value));
}

template <typename T> std::vector<T> sorted_values(std::unordered_set<T> const& values)
{
  std::vector<T> out(values.begin(), values.end());
  std::sort(out.begin(), out.end());
  return out;
}

std::atomic<unsigned> pending_graphviz_dump_requests{0};
std::atomic<unsigned long long> graphviz_dump_sequence{0};

long current_process_id() noexcept
{
#if defined(__unix__) || defined(__APPLE__)
  return static_cast<long>(::getpid());
#else
  return 0;
#endif
}

std::string trim_trailing_slash(std::string path)
{
  while (path.size() > 1 && path.back() == '/')
    path.pop_back();
  return path;
}

std::string default_dump_path(GraphvizDumpOptions const& options)
{
  auto output_dir = trim_trailing_slash(options.output_dir.empty() ? std::string(".") : options.output_dir);
  auto const prefix = options.file_prefix.empty() ? std::string("uni20-dag") : options.file_prefix;
  auto const sequence = graphviz_dump_sequence.fetch_add(1, std::memory_order_relaxed);
  return fmt::format("{}/{}.{}.{}.dot", output_dir, prefix, current_process_id(), sequence);
}

bool write_text_file(std::string const& path, std::string_view contents)
{
  auto* stream = std::fopen(path.c_str(), "w");
  if (!stream) return false;
  auto const write_ok = std::fwrite(contents.data(), 1, contents.size(), stream) == contents.size();
  auto const close_ok = std::fclose(stream) == 0;
  return write_ok && close_ok;
}

bool consume_request_file(std::string const& request_file)
{
  if (request_file.empty()) return false;
  std::error_code ec;
  if (!std::filesystem::exists(request_file, ec) || ec) return false;
  std::filesystem::remove(request_file, ec);
  return true;
}

void ensure_output_dir(std::string const& output_dir)
{
  if (output_dir.empty() || output_dir == ".") return;
  std::error_code ec;
  std::filesystem::create_directories(output_dir, ec);
}

char const* nonempty_env(char const* name) noexcept
{
  auto const* value = std::getenv(name);
  return value && value[0] != '\0' ? value : nullptr;
}

int parse_positive_int(char const* value, int fallback) noexcept
{
  if (!value || value[0] == '\0') return fallback;
  char* end = nullptr;
  errno = 0;
  auto parsed = std::strtol(value, &end, 10);
  if (errno != 0 || end == value || *end != '\0' || parsed <= 0) return fallback;
  if (parsed > static_cast<long>(std::numeric_limits<int>::max())) return fallback;
  return static_cast<int>(parsed);
}

std::string normalized_env_value(char const* raw_value)
{
  if (!raw_value || raw_value[0] == '\0') return {};
  std::string value(raw_value);
  auto const is_space = [](unsigned char c) { return std::isspace(c) != 0; };
  value.erase(value.begin(), std::find_if_not(value.begin(), value.end(), is_space));
  value.erase(std::find_if_not(value.rbegin(), value.rend(), is_space).base(), value.end());
  std::transform(value.begin(), value.end(), value.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return value;
}

bool parse_bool_env(char const* raw_value, bool fallback)
{
  auto const value = normalized_env_value(raw_value);
  if (value.empty()) return fallback;
  if (value == "1" || value == "on" || value == "true" || value == "yes") return true;
  if (value == "0" || value == "off" || value == "false" || value == "no") return false;
  return fallback;
}

std::size_t parse_stacktrace_frame_count(char const* raw_value, std::size_t fallback)
{
  auto const value = normalized_env_value(raw_value);
  if (value.empty()) return fallback;
  if (value == "all" || value == "full" || value == "unlimited" || value == "max")
    return std::numeric_limits<std::size_t>::max();
  if (value.front() == '-') return fallback;

  char* end = nullptr;
  errno = 0;
  auto const parsed = std::strtoull(value.c_str(), &end, 10);
  if (errno != 0 || end == value.c_str() || *end != '\0') return fallback;
  if (parsed > static_cast<unsigned long long>(std::numeric_limits<std::size_t>::max())) return fallback;
  return static_cast<std::size_t>(parsed);
}

// Only the two signals reserved for applications. The kernel raises a fault
// signal such as SIGFPE at the faulting instruction, which traps again when a
// handler returns, and the other signals belong to the program or its shell.
bool is_diagnostics_signal(int signal) noexcept
{
#if defined(SIGUSR1) && defined(SIGUSR2)
  return signal == SIGUSR1 || signal == SIGUSR2;
#else
  (void)signal;
  return false;
#endif
}

// 0 when the value asks for no signal, -1 when it names one the service does not accept.
int parse_signal_number(char const* value) noexcept
{
  if (!value || value[0] == '\0') return 0;
  std::string signal(value);
  std::transform(signal.begin(), signal.end(), signal.begin(),
                 [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
  if (signal == "0" || signal == "NONE" || signal == "OFF" || signal == "FALSE" || signal == "NO") return 0;
#if defined(SIGUSR1)
  if (signal == "USR1" || signal == "SIGUSR1") return SIGUSR1;
#endif
#if defined(SIGUSR2)
  if (signal == "USR2" || signal == "SIGUSR2") return SIGUSR2;
#endif
  auto const number = parse_positive_int(value, -1);
  return is_diagnostics_signal(number) ? number : -1;
}

GraphvizDumpOptions default_graphviz_dump_options()
{
  GraphvizDumpOptions options;
  if (auto const* output_dir = nonempty_env("UNI20_DEBUG_DAG_OUTPUT_DIR")) options.output_dir = output_dir;
  if (auto const* prefix = nonempty_env("UNI20_DEBUG_DAG_FILE_PREFIX")) options.file_prefix = prefix;
  return options;
}

CoroutineExceptionDiagnosticsOptions default_coroutine_exception_diagnostics_options()
{
  CoroutineExceptionDiagnosticsOptions options;
  options.enabled = parse_bool_env(nonempty_env("UNI20_DEBUG_DAG_DUMP_ON_EXCEPTION"), false);
  options.dump_options = default_graphviz_dump_options();
  return options;
}

DiagnosticsServiceOptions default_diagnostics_service_options()
{
  DiagnosticsServiceOptions options;
  options.dump_options = default_graphviz_dump_options();
  if (auto const* request_file = nonempty_env("UNI20_DEBUG_DAG_REQUEST_FILE")) options.request_file = request_file;
  if (auto const* poll_ms = nonempty_env("UNI20_DEBUG_DAG_POLL_MS"))
    options.poll_interval_ms = parse_positive_int(poll_ms, options.poll_interval_ms);
  if (auto const* signal = nonempty_env("UNI20_DEBUG_DAG_SIGNAL")) options.signal_number = parse_signal_number(signal);
  return options;
}

StacktraceOptions default_stacktrace_options()
{
  StacktraceOptions options;
  if (auto const* frames = nonempty_env("UNI20_DEBUG_DAG_STACKTRACE_FRAMES"))
    options.max_frames = parse_stacktrace_frame_count(frames, options.max_frames);
  if (auto const* internal = nonempty_env("UNI20_DEBUG_DAG_STACKTRACE_INTERNAL_FRAMES"))
    options.include_internal_frames = parse_bool_env(internal, options.include_internal_frames);
  return options;
}

DumpMode parse_dump_mode(char const* raw_value) noexcept
{
  if (!raw_value || *raw_value == '\0') return DumpMode::Basic;

  std::string value(raw_value);
  auto const is_space = [](unsigned char c) { return std::isspace(c) != 0; };
  value.erase(value.begin(), std::find_if_not(value.begin(), value.end(), is_space));
  value.erase(std::find_if_not(value.rbegin(), value.rend(), is_space).base(), value.end());
  std::transform(value.begin(), value.end(), value.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });

  if (value == "0" || value == "none" || value == "off" || value == "false" || value == "no") return DumpMode::None;
  if (value == "2" || value == "full" || value == "all" || value == "verbose") return DumpMode::Full;
  if (value == "1" || value == "basic" || value == "on" || value == "true" || value == "yes") return DumpMode::Basic;

  return DumpMode::Basic;
}

DumpMode runtime_dump_mode() noexcept
{
  static DumpMode const mode = parse_dump_mode(std::getenv("UNI20_DEBUG_ASYNC_TASKS"));
  return mode;
}

#if UNI20_HAS_STACKTRACE
bool contains_text(std::string_view text, std::string_view needle) noexcept
{
  return text.find(needle) != std::string_view::npos;
}

bool is_internal_source_file(std::string_view file) noexcept
{
  return contains_text(file, "/src/uni20/async/") || contains_text(file, "/src/uni20/common/") ||
         contains_text(file, "/usr/include/") || contains_text(file, "/opt/gcc-") ||
         contains_text(file, "/include/c++/");
}

bool is_internal_description(std::string_view description) noexcept
{
  constexpr std::string_view anonymous_namespace = "(anonymous namespace)::";
  if (description.starts_with(anonymous_namespace)) description.remove_prefix(anonymous_namespace.size());

  // Parameter types are user code, even when they are Uni20 buffers or standard-library types.
  auto const parameter_list = description.find('(');
  auto const callable = description.substr(0, parameter_list);
  return contains_text(callable, "uni20::TaskRegistry") || contains_text(callable, "TaskRegistryImpl") ||
         contains_text(callable, "TaskPromiseBase") || contains_text(callable, "AsyncTaskPromise") ||
         contains_text(callable, "CudaTaskPromise") || contains_text(callable, "BasicTask") ||
         contains_text(callable, "TaskAwaiter") || contains_text(callable, "TaskFactoryAwaiter") ||
         contains_text(callable, "AllAwaiter") || contains_text(callable, "ReadBuffer<") ||
         contains_text(callable, "WriteBuffer<") || contains_text(callable, "ReadMaybeAwaiter") ||
         contains_text(callable, "ReadOrCancelAwaiter") || contains_text(callable, "StorageAwaiter") ||
         contains_text(callable, "TakeAwaiter") || contains_text(callable, "OwningReadAwaiter") ||
         contains_text(callable, "OwningWriteAwaiter") || contains_text(callable, "DebugScheduler::") ||
         contains_text(callable, "TbbScheduler::") || contains_text(callable, "TbbNumaScheduler::") ||
         contains_text(callable, "TbbCudaScheduler::") || contains_text(callable, "uni20::async::schedule") ||
         contains_text(callable, "std::") || contains_text(callable, "__gnu_cxx::");
}

std::string shorten_source_file(std::string file)
{
  for (std::string_view marker : {"/examples/", "/tests/", "/src/"})
  {
    auto const pos = file.find(marker);
    if (pos != std::string::npos) return file.substr(pos + 1);
  }
  return file;
}

std::optional<std::stacktrace_entry> source_frame(std::stacktrace const& trace, bool skip_internal,
                                                  std::size_t skip_user_frames)
{
  for (auto const& frame : trace)
  {
    auto const file = frame.source_file();
    if (file.empty() || frame.source_line() == 0) continue;
    auto const description = frame.description();
    if (skip_internal && (is_internal_source_file(file) || is_internal_description(description))) continue;
    if (skip_user_frames > 0)
    {
      --skip_user_frames;
      continue;
    }
    return frame;
  }
  return std::nullopt;
}

std::optional<std::stacktrace_entry> named_frame(std::stacktrace const& trace, bool skip_internal,
                                                 std::size_t skip_user_frames)
{
  for (auto const& frame : trace)
  {
    auto const description = frame.description();
    if (description.empty()) continue;
    auto const file = frame.source_file();
    if (skip_internal && (is_internal_source_file(file) || is_internal_description(description))) continue;
    if (skip_user_frames > 0)
    {
      --skip_user_frames;
      continue;
    }
    return frame;
  }
  return std::nullopt;
}

bool stacktrace_frame_enabled(std::stacktrace_entry const& frame, StacktraceOptions const& options)
{
  if (options.include_internal_frames) return true;
  return !is_internal_source_file(frame.source_file()) && !is_internal_description(frame.description());
}

std::string format_stacktrace_frame(std::stacktrace_entry const& frame)
{
  if (frame.source_line() > 0)
    return fmt::format("{} ({}:{})", frame.description(), frame.source_file(), frame.source_line());
  return frame.description();
}

std::string format_stacktrace(std::stacktrace const& trace, StacktraceOptions const& options)
{
  std::string out;
  if (options.max_frames == 0) return out;

  std::size_t emitted = 0;
  std::size_t skipped_by_limit = 0;
  for (auto const& frame : trace)
  {
    if (!stacktrace_frame_enabled(frame, options)) continue;
    if (emitted >= options.max_frames)
    {
      ++skipped_by_limit;
      continue;
    }
    if (!out.empty()) out += "\n";
    out += format_stacktrace_frame(frame);
    ++emitted;
  }
  if (skipped_by_limit > 0)
  {
    if (!out.empty()) out += "\n";
    out += fmt::format("... {} more stack frame{}", skipped_by_limit, skipped_by_limit == 1 ? "" : "s");
  }
  return out;
}

GraphProvenance summarize_stacktrace(std::stacktrace const& trace, StacktraceOptions const& options,
                                     std::size_t skip_user_frames = 0)
{
  GraphProvenance provenance;
  if (trace.empty()) return provenance;

  auto frame = source_frame(trace, true, skip_user_frames);
  if (!frame && skip_user_frames > 0) frame = source_frame(trace, true, 0);
  if (!frame) frame = source_frame(trace, false, skip_user_frames);
  if (!frame && skip_user_frames > 0) frame = source_frame(trace, false, 0);
  if (!frame) frame = named_frame(trace, true, skip_user_frames);
  if (!frame && skip_user_frames > 0) frame = named_frame(trace, true, 0);
  if (!frame) frame = named_frame(trace, false, skip_user_frames);
  if (!frame && skip_user_frames > 0) frame = named_frame(trace, false, 0);

  if (frame)
  {
    auto const file = frame->source_file();
    if (!file.empty() && frame->source_line() > 0)
      provenance.location = fmt::format("{}:{}", shorten_source_file(file), frame->source_line());
    else if (!file.empty())
      provenance.location = shorten_source_file(file);
    else
      provenance.location = frame->description();
    provenance.function = frame->description();
  }
  provenance.stacktrace = format_stacktrace(trace, options);
  return provenance;
}

#endif

struct TaskNodeDependency
{
    NodeInfo const* node{nullptr};
    EpochTaskRole role{EpochTaskRole::Reader};
#if UNI20_HAS_STACKTRACE
    std::stacktrace await_trace{};
#endif
};

struct TaskDebugInfo
{
    std::size_t id{0};
    TaskState state{TaskState::Constructed};
    std::size_t transition_count{0};
    std::chrono::system_clock::time_point creation_timestamp{};
    std::chrono::system_clock::time_point last_state_change_timestamp{};
    std::string display_name{};
    std::string waiting_on{};
    std::string failure{};
#if UNI20_DEBUG_DAG && UNI20_ENABLE_DISPATCH_DIAGNOSTICS
    void* parent_address{};
    void* operation_owner{};
#endif
    std::vector<NodeInfo const*> read_dependencies{};
    std::vector<NodeInfo const*> write_dependencies{};
    std::vector<TaskNodeDependency> await_dependencies{};
#if UNI20_HAS_STACKTRACE
    std::stacktrace creation_trace{};
    std::stacktrace schedule_trace{};
    std::stacktrace last_state_change_trace{};
    std::stacktrace last_await_trace{};
#endif
};

struct EpochDebugInfo
{
    std::size_t id{0};
    std::chrono::system_clock::time_point creation_timestamp{};
#if UNI20_HAS_STACKTRACE
    std::stacktrace creation_trace{};
#endif
};

/// \brief Registry entry for a live epoch.
/// \details Only a weak reference is kept, so registration never extends an epoch's lifetime.
struct EpochRegistration
{
    std::weak_ptr<EpochContext> epoch{};
    EpochDebugInfo info{};
};

struct EpochDotRecord
{
    EpochContext* epoch{nullptr};
    EpochDebugInfo info{};
    EpochContext::DebugSnapshot snapshot{};
    bool snapshot_available{true};
};

#if UNI20_DEBUG_DAG
/// \brief A diagnostic reader of one value's reading epoch, if one can be admitted.
/// \details A snapshot formats a live value only while it holds one, so no writer can change or
///          destroy the value meanwhile. The snapshot that creates it is counted as in progress
///          for its whole run (see `SnapshotInProgress`), so this reader is too.
class DiagnosticRead {
  public:
    DiagnosticRead(NodeInfo const* node, std::vector<EpochDotRecord> const& epochs, bool wait_for_lock) noexcept
    {
      using Admission = EpochContext::DiagnosticReadAdmission;
      for (auto const& record : epochs)
      {
        // An epoch whose best-effort snapshot failed may still belong to this node; admission checks.
        if (record.snapshot_available && record.snapshot.node != node) continue;
        switch (record.epoch->diagnostic_reader_admit(node, wait_for_lock))
        {
          case Admission::Admitted:
            epoch_ = record.epoch;
            return;
          case Admission::WriterActive:
            refusal_ = Refusal::writer_active;
            break;
          case Admission::Busy:
            refusal_ = std::max(refusal_, Refusal::epoch_busy);
            break;
          case Admission::NotReadable:
            refusal_ = std::max(refusal_, Refusal::not_reading);
            break;
          case Admission::OtherNode:
            break;
        }
      }
    }

    DiagnosticRead(DiagnosticRead const&) = delete;
    DiagnosticRead& operator=(DiagnosticRead const&) = delete;

    ~DiagnosticRead() { this->release_reader(); }

    [[nodiscard]] bool admitted() const noexcept { return epoch_ != nullptr; }

    [[nodiscard]] std::string_view refusal() const noexcept
    {
      switch (refusal_)
      {
        case Refusal::no_live_epoch:
          return "no live epoch";
        case Refusal::not_reading:
          return "not in a reading phase";
        case Refusal::epoch_busy:
          return "epoch busy";
        case Refusal::writer_active:
          return "writer active";
      }
      return "no live epoch";
    }

    /// Release the reader, which may start the next epoch.
    void release_reader() noexcept
    {
      if (epoch_) std::exchange(epoch_, nullptr)->diagnostic_reader_release();
    }

  private:
    // Ordered by how much each explains a refusal; the most informative one is reported.
    enum class Refusal
    {
      no_live_epoch,
      not_reading,
      epoch_busy,
      writer_active,
    };

    EpochContext* epoch_{nullptr};
    Refusal refusal_{Refusal::no_live_epoch};
};
#endif

/// \brief Counts one snapshot as in progress for as long as it exists.
/// \details See `TaskRegistry::snapshots_in_progress()`. A snapshot declares it first, so that the
///          count covers everything the snapshot holds: diagnostic readers, value pins and epoch
///          references. Releasing any of them can wake a waiting task, for example when the
///          destructor of a payload or of an epoch's stored exception releases an async buffer.
class SnapshotInProgress {
  public:
    explicit SnapshotInProgress(std::atomic<std::size_t>& count) noexcept : count_(count)
    {
      count_.fetch_add(1, std::memory_order_seq_cst);
    }

    SnapshotInProgress(SnapshotInProgress const&) = delete;
    SnapshotInProgress& operator=(SnapshotInProgress const&) = delete;

    ~SnapshotInProgress() { count_.fetch_sub(1, std::memory_order_seq_cst); }

  private:
    std::atomic<std::size_t>& count_;
};

std::string join_lines(std::vector<std::string> const& lines)
{
  std::string out;
  for (auto const& line : lines)
  {
    if (!out.empty()) out += "\n";
    out += line;
  }
  return out;
}

GraphRole to_graph_role(EpochTaskRole role) noexcept
{
  return role == EpochTaskRole::Writer ? GraphRole::Writer : GraphRole::Reader;
}

GraphDiagnostics diagnose_snapshot(GraphSnapshot const& snapshot)
{
  GraphDiagnostics diagnostics;
  if (!snapshot.snapshot_available) return diagnostics;

  std::unordered_set<std::size_t> blocked_read_tasks;
  std::unordered_set<std::size_t> blocked_write_tasks;
  std::unordered_set<std::size_t> cycle_tasks;
  std::unordered_set<std::uint64_t> cycle_nodes;
  std::unordered_set<std::uint64_t> missing_writer_nodes;
  std::unordered_set<std::size_t> missing_writer_epochs;
  std::unordered_set<std::size_t> failed_tasks;
  std::unordered_map<std::uint64_t, std::vector<std::size_t>> producers_by_node;
  std::unordered_map<std::string, std::vector<std::string>> wait_graph_edges;
  std::unordered_map<std::string, std::size_t> task_id_by_key;
  std::unordered_map<std::string, std::uint64_t> node_id_by_key;
  std::unordered_set<std::string> graph_keys;
  std::unordered_set<std::string> graph_edge_keys;

  auto task_key = [](std::size_t task_id) { return fmt::format("task:{}", task_id); };
  auto node_key = [](std::uint64_t node_id) { return fmt::format("data:{}", node_id); };

  auto register_task_key = [&](std::size_t task_id) {
    auto key = task_key(task_id);
    task_id_by_key.emplace(key, task_id);
    graph_keys.insert(key);
    return key;
  };

  auto register_node_key = [&](std::uint64_t node_id) {
    auto key = node_key(node_id);
    node_id_by_key.emplace(key, node_id);
    graph_keys.insert(key);
    return key;
  };

  auto add_wait_graph_edge = [&](std::string const& from, std::string const& to) {
    auto edge_key = from + "->" + to;
    if (!graph_edge_keys.insert(edge_key).second) return;
    wait_graph_edges[from].push_back(to);
    graph_keys.insert(from);
    graph_keys.insert(to);
  };

  for (auto const& task_record : snapshot.tasks)
  {
    if (task_record.state == "failed") failed_tasks.insert(task_record.id);
    auto const task = register_task_key(task_record.id);
    for (auto const node_id : task_record.read_dependencies)
      register_node_key(node_id);
    for (auto const node_id : task_record.write_dependencies)
    {
      producers_by_node[node_id].push_back(task_record.id);
      add_wait_graph_edge(task, register_node_key(node_id));
    }
    for (auto const& dependency : task_record.await_dependencies)
    {
      if (dependency.role == GraphRole::Reader)
      {
        register_node_key(dependency.node_id);
      }
      else
      {
        producers_by_node[dependency.node_id].push_back(task_record.id);
        add_wait_graph_edge(task, register_node_key(dependency.node_id));
      }
    }
  }

  for (auto const& epoch : snapshot.epochs)
  {
    if (!epoch.snapshot_available) continue;
    for (auto const task_id : epoch.reader_task_ids)
    {
      blocked_read_tasks.insert(task_id);
      if (epoch.has_node)
      {
        add_wait_graph_edge(register_node_key(epoch.node_id), register_task_key(task_id));
      }
    }
    for (auto const task_id : epoch.writer_task_ids)
      blocked_write_tasks.insert(task_id);

    if (!epoch.reader_task_ids.empty() && epoch.phase != "Reading" && epoch.phase != "Finished")
    {
      bool writer_known = epoch.num_writers > 0 || epoch.writer_active || !epoch.writer_task_ids.empty();
      if (epoch.has_node)
      {
        auto const producer_it = producers_by_node.find(epoch.node_id);
        writer_known = writer_known || (producer_it != producers_by_node.end() && !producer_it->second.empty());
      }
      if (!writer_known)
      {
        missing_writer_epochs.insert(epoch.id);
        if (epoch.has_node) missing_writer_nodes.insert(epoch.node_id);
      }
    }
  }

  std::unordered_map<std::string, int> color;
  std::vector<std::string> stack;
  std::unordered_set<std::string> cycle_keys;

  auto mark_cycle = [&](std::string const& repeated_key) {
    auto const it = std::find(stack.begin(), stack.end(), repeated_key);
    if (it == stack.end()) return;
    for (auto pos = it; pos != stack.end(); ++pos)
      cycle_keys.insert(*pos);
    cycle_keys.insert(repeated_key);
  };

  auto dfs = [&](auto&& self, std::string const& key) -> void {
    color[key] = 1;
    stack.push_back(key);
    auto const edge_it = wait_graph_edges.find(key);
    if (edge_it != wait_graph_edges.end())
    {
      for (auto const& next : edge_it->second)
      {
        auto const next_color = color.find(next);
        if (next_color == color.end() || next_color->second == 0)
        {
          self(self, next);
        }
        else if (next_color->second == 1)
        {
          mark_cycle(next);
        }
      }
    }
    stack.pop_back();
    color[key] = 2;
  };

  for (auto const& key : graph_keys)
  {
    auto const it = color.find(key);
    if (it == color.end() || it->second == 0) dfs(dfs, key);
  }

  for (auto const& key : cycle_keys)
  {
    if (auto const task_it = task_id_by_key.find(key); task_it != task_id_by_key.end())
    {
      cycle_tasks.insert(task_it->second);
    }
    if (auto const node_it = node_id_by_key.find(key); node_it != node_id_by_key.end())
    {
      cycle_nodes.insert(node_it->second);
    }
  }

  auto const blocked_tasks = blocked_read_tasks.size() + blocked_write_tasks.size();
  if (!failed_tasks.empty())
    diagnostics.notes.push_back(fmt::format("failed coroutine tasks: {}", failed_tasks.size()));
  if (blocked_tasks > 0) diagnostics.notes.push_back(fmt::format("blocked tasks: {}", blocked_tasks));
  if (!missing_writer_epochs.empty())
  {
    diagnostics.notes.push_back(fmt::format("missing writers: {}", missing_writer_epochs.size()));
  }
  if (!cycle_tasks.empty() || !cycle_nodes.empty())
  {
    diagnostics.notes.push_back(
        fmt::format("dependency cycle: {} task(s), {} data node(s)", cycle_tasks.size(), cycle_nodes.size()));
  }

  diagnostics.blocked_read_task_ids = sorted_values(blocked_read_tasks);
  diagnostics.blocked_write_task_ids = sorted_values(blocked_write_tasks);
  diagnostics.cycle_task_ids = sorted_values(cycle_tasks);
  diagnostics.cycle_node_ids = sorted_values(cycle_nodes);
  diagnostics.missing_writer_node_ids = sorted_values(missing_writer_nodes);
  diagnostics.missing_writer_epoch_ids = sorted_values(missing_writer_epochs);
  diagnostics.failed_task_ids = sorted_values(failed_tasks);
  return diagnostics;
}

std::string render_graphviz(GraphSnapshot const& snapshot, GraphDiagnostics const& diagnostics)
{
  if (!snapshot.snapshot_available)
  {
    auto const label = snapshot.unavailable_reason.empty() ? std::string("TaskRegistry snapshot unavailable")
                                                           : snapshot.unavailable_reason;
    return fmt::format("digraph uni20_async_dag {{\n"
                       "  rankdir=LR;\n"
                       "  registry_locked [shape=note, label=\"{}\"];\n"
                       "}}\n",
                       dot_escape(label));
  }

  std::vector<std::string> edges;
  auto add_edge = [&](std::string edge) { append_unique_edge(edges, std::move(edge)); };

  std::string dot;
  fmt::format_to(std::back_inserter(dot), "digraph uni20_async_dag {{\n");
  fmt::format_to(std::back_inserter(dot), "  rankdir=LR;\n");
  fmt::format_to(std::back_inserter(dot), "  graph [fontname=\"monospace\"];\n");
  fmt::format_to(std::back_inserter(dot), "  node [fontname=\"monospace\"];\n");
  fmt::format_to(std::back_inserter(dot), "  edge [fontname=\"monospace\"];\n\n");

  if (!diagnostics.notes.empty())
  {
    auto const label = "DAG diagnostics\n" + join_lines(diagnostics.notes);
    fmt::format_to(std::back_inserter(dot),
                   "  diagnostics [shape=note, style=filled, fillcolor=\"#fff0f0\", color=\"#d62728\", "
                   "label=\"{}\"];\n\n",
                   dot_escape(label));
  }

  for (auto const& node : snapshot.data_nodes)
  {
    auto detail = fmt::format("storage={}\nstate={}", node.storage_address, node.state);
    if (!node.value.empty())
      detail += fmt::format("\nvalue={}", node.value);
    else if (!node.value_unavailable.empty())
      detail += fmt::format("\nvalue not read: {}", node.value_unavailable);
    auto label = node.label.empty() ? fmt::format("data {}\n{}\n{}", node.id, node.type, detail)
                                    : fmt::format("{}\ndata {}\n{}\n{}", node.label, node.id, node.type, detail);
    if (contains_value(diagnostics.missing_writer_node_ids, node.id)) label += "\ndiagnostic: missing writer";
    if (contains_value(diagnostics.cycle_node_ids, node.id)) label += "\ndiagnostic: dependency cycle";
    auto const fillcolor = contains_value(diagnostics.missing_writer_node_ids, node.id)
                               ? "#ffd6d6"
                               : (contains_value(diagnostics.cycle_node_ids, node.id) ? "#ffe1e1" : "#eef7ff");
    auto const color = (contains_value(diagnostics.missing_writer_node_ids, node.id) ||
                        contains_value(diagnostics.cycle_node_ids, node.id))
                           ? "#d62728"
                           : "#7aa6c2";
    auto const penwidth = (contains_value(diagnostics.missing_writer_node_ids, node.id) ||
                           contains_value(diagnostics.cycle_node_ids, node.id))
                              ? "2"
                              : "1";
    fmt::format_to(std::back_inserter(dot),
                   "  data_{} [shape=cylinder, style=filled, fillcolor=\"{}\", color=\"{}\", penwidth={}, "
                   "label=\"{}\"];\n",
                   node.id, fillcolor, color, penwidth, dot_escape(label));
  }

  if (!snapshot.data_nodes.empty()) dot += "\n";

  for (auto const& epoch : snapshot.epochs)
  {
    auto label = epoch.snapshot_available
                     ? fmt::format("epoch {}\ngen={}\nphase={}", epoch.id, epoch.generation, epoch.phase)
                     : fmt::format("epoch {}\nsnapshot unavailable\nlock busy", epoch.id);
    append_label_provenance(label, "created_at", epoch.creation_site);
    if (contains_value(diagnostics.missing_writer_epoch_ids, epoch.id)) label += "\ndiagnostic: missing writer";
    std::string tooltip;
    append_tooltip_provenance(tooltip, "epoch creation", epoch.creation_site);
    auto const fillcolor = contains_value(diagnostics.missing_writer_epoch_ids, epoch.id) ? "#ffd6d6" : "#f7f7f7";
    auto const color = contains_value(diagnostics.missing_writer_epoch_ids, epoch.id) ? "#d62728" : "#999999";
    auto const penwidth = contains_value(diagnostics.missing_writer_epoch_ids, epoch.id) ? "2" : "1";
    fmt::format_to(std::back_inserter(dot),
                   "  epoch_{} [shape=oval, style=filled, fillcolor=\"{}\", color=\"{}\", penwidth={}, "
                   "label=\"{}\"{}];\n",
                   epoch.id, fillcolor, color, penwidth, dot_escape(label), tooltip_attribute(tooltip));
  }

  if (!snapshot.epochs.empty()) dot += "\n";

  for (auto const& task : snapshot.tasks)
  {
    auto label = task.label.empty() ? fmt::format("task {}\n{}\ntransitions={}\nptr={}", task.id, task.state,
                                                  task.transition_count, task.address)
                                    : fmt::format("{}\ntask {}\n{}\ntransitions={}\nptr={}", task.label, task.id,
                                                  task.state, task.transition_count, task.address);
    append_label_provenance(label, "created_at", task.creation_site);
    append_label_provenance(label, "scheduled_at", task.schedule_site);
    if (task.state == "suspended")
      append_label_provenance(label, "awaiting_at", task.last_await_site);
    else
      append_label_provenance(label, "last_await_at", task.last_await_site);
    if (contains_value(diagnostics.blocked_read_task_ids, task.id)) label += "\nblocked: read";
    if (contains_value(diagnostics.blocked_write_task_ids, task.id)) label += "\nblocked: write";
    if (contains_value(diagnostics.cycle_task_ids, task.id)) label += "\ndiagnostic: dependency cycle";
    if (!task.failure.empty())
    {
      constexpr std::size_t LabelFailureLimit = 120;
      auto const summary = task.failure.size() <= LabelFailureLimit
                               ? task.failure
                               : task.failure.substr(0, LabelFailureLimit - 3) + "...";
      label += fmt::format("\nexception={}", summary);
    }
    std::string tooltip;
    append_tooltip_provenance(tooltip, "task creation", task.creation_site);
    append_tooltip_provenance(tooltip, "task schedule", task.schedule_site);
    append_tooltip_provenance(tooltip, "last transition", task.last_transition_site);
    append_tooltip_provenance(tooltip, "last await", task.last_await_site);
    if (!task.failure.empty())
    {
      if (!tooltip.empty()) tooltip += "\n\n";
      tooltip += "exception:\n" + task.failure;
    }
    auto const failed = contains_value(diagnostics.failed_task_ids, task.id);
    auto const fillcolor = failed ? "#ffd6d6"
                           : contains_value(diagnostics.cycle_task_ids, task.id)
                               ? "#ffe1e1"
                               : ((contains_value(diagnostics.blocked_read_task_ids, task.id) ||
                                   contains_value(diagnostics.blocked_write_task_ids, task.id))
                                      ? "#fff0cc"
                                      : "#fff7e8");
    auto const color = (failed || contains_value(diagnostics.cycle_task_ids, task.id)) ? "#d62728" : "#c48b33";
    auto const penwidth = (failed || contains_value(diagnostics.cycle_task_ids, task.id) ||
                           contains_value(diagnostics.blocked_read_task_ids, task.id) ||
                           contains_value(diagnostics.blocked_write_task_ids, task.id))
                              ? "2"
                              : "1";
    fmt::format_to(std::back_inserter(dot),
                   "  task_{} [shape=box, style=\"rounded,filled\", fillcolor=\"{}\", color=\"{}\", "
                   "penwidth={}, label=\"{}\"{}];\n",
                   task.id, fillcolor, color, penwidth, dot_escape(label), tooltip_attribute(tooltip));
  }

  if (!snapshot.tasks.empty()) dot += "\n";

  for (auto const& task : snapshot.tasks)
  {
    for (auto const node_id : task.read_dependencies)
    {
      auto const cycle_edge =
          contains_value(diagnostics.cycle_node_ids, node_id) && contains_value(diagnostics.cycle_task_ids, task.id);
      add_edge(fmt::format("  data_{} -> task_{} [label=\"arg read\", style=\"{}\", color=\"{}\"{}];\n", node_id,
                           task.id, cycle_edge ? "dashed,bold" : "dashed", cycle_edge ? "#d62728" : "#4c78a8",
                           cycle_edge ? ", penwidth=2" : ""));
    }
    for (auto const node_id : task.write_dependencies)
    {
      auto const cycle_edge =
          contains_value(diagnostics.cycle_node_ids, node_id) && contains_value(diagnostics.cycle_task_ids, task.id);
      add_edge(fmt::format("  task_{} -> data_{} [label=\"arg write\", style=\"{}\", color=\"{}\"{}];\n", task.id,
                           node_id, cycle_edge ? "dashed,bold" : "dashed", cycle_edge ? "#d62728" : "#f58518",
                           cycle_edge ? ", penwidth=2" : ""));
    }
    for (auto const& dependency : task.await_dependencies)
    {
      auto const cycle_edge = contains_value(diagnostics.cycle_node_ids, dependency.node_id) &&
                              contains_value(diagnostics.cycle_task_ids, task.id);
      auto edge_label =
          dependency.role == GraphRole::Reader ? std::string("co_await read") : std::string("co_await write");
      if (!dependency.await_site.location.empty()) edge_label += "\nat " + dependency.await_site.location;
      std::string tooltip;
      append_tooltip_provenance(tooltip, "await dependency", dependency.await_site);
      auto const extra_attrs = tooltip_attribute(tooltip);
      if (dependency.role == GraphRole::Reader)
      {
        add_edge(fmt::format("  data_{} -> task_{} [label=\"{}\", color=\"{}\"{}{}];\n", dependency.node_id, task.id,
                             dot_escape(edge_label), cycle_edge ? "#d62728" : "#4c78a8",
                             cycle_edge ? ", penwidth=2" : "", extra_attrs));
      }
      else
      {
        add_edge(fmt::format("  task_{} -> data_{} [label=\"{}\", color=\"{}\"{}{}];\n", task.id, dependency.node_id,
                             dot_escape(edge_label), cycle_edge ? "#d62728" : "#f58518",
                             cycle_edge ? ", penwidth=2" : "", extra_attrs));
      }
    }
  }

  for (auto const& epoch : snapshot.epochs)
  {
    if (!epoch.snapshot_available) continue;
    if (epoch.has_node)
    {
      add_edge(fmt::format("  data_{} -> epoch_{} [label=\"epochs\", style=dotted, color=\"#888888\"];\n",
                           epoch.node_id, epoch.id));
    }
    if (epoch.has_next_epoch)
    {
      add_edge(
          fmt::format("  epoch_{} -> epoch_{} [label=\"next\", color=\"#888888\"];\n", epoch.id, epoch.next_epoch_id));
    }
    for (auto const task_id : epoch.reader_task_ids)
    {
      add_edge(fmt::format("  epoch_{} -> task_{} [label=\"await read\", color=\"#4c78a8\"];\n", epoch.id, task_id));
    }
    for (auto const task_id : epoch.writer_task_ids)
    {
      add_edge(fmt::format("  task_{} -> epoch_{} [label=\"await write\", color=\"#f58518\"];\n", task_id, epoch.id));
    }
  }

  for (auto const& edge : edges)
    dot += edge;

  dot += "}\n";
  return dot;
}

class TaskRegistryImpl {
  public:
    void register_task(std::coroutine_handle<> h)
    {
      if (!h) return;
      std::lock_guard lock(mutex_);
      auto [it, inserted] = tasks_.try_emplace(h.address());
      if (inserted)
      {
        auto const now = std::chrono::system_clock::now();
        it->second.id = next_task_id_++;
        it->second.creation_timestamp = now;
#if UNI20_HAS_STACKTRACE
        auto const trace = std::stacktrace::current(2);
        it->second.creation_trace = trace;
        this->update_state_locked(it->second, TaskState::Constructed, now, trace);
#else
        this->update_state_locked(it->second, TaskState::Constructed, now);
#endif
      }
    }

    void destroy_task(std::coroutine_handle<> h)
    {
      if (!h) return;
      std::lock_guard lock(mutex_);
      tasks_.erase(h.address());
    }

    void leak_task(std::coroutine_handle<> h) { this->set_state(h, TaskState::Leaked); }

    void mark_running(std::coroutine_handle<> h)
    {
      auto id = this->set_state(h, TaskState::Running);
#if UNI20_DEBUG_DAG && UNI20_ENABLE_DISPATCH_DIAGNOSTICS
      auto& slot = uni20::async::detail::current_activation();
      slot.address = h.address();
      slot.id = id;
#else
      static_cast<void>(id);
#endif
    }

    void mark_suspended(std::coroutine_handle<> h) { this->set_state(h, TaskState::Suspended); }

    void record_unhandled_exception(std::coroutine_handle<> h, std::exception_ptr exception, bool originating_failure)
    {
      std::string failure = "non-standard exception";
      try
      {
        if (exception) std::rethrow_exception(exception);
        failure = "empty exception";
      }
      catch (std::exception const& error)
      {
        failure = error.what();
      }
      catch (...)
      {}

      {
        std::lock_guard lock(mutex_);
        auto it = tasks_.find(h.address());
        if (it != tasks_.end())
        {
          it->second.failure = std::move(failure);
          auto const now = std::chrono::system_clock::now();
#if UNI20_HAS_STACKTRACE
          auto const trace = std::stacktrace::current(2);
          this->update_state_locked(it->second, TaskState::Failed, now, trace);
#else
          this->update_state_locked(it->second, TaskState::Failed, now);
#endif
        }
      }

      if (!originating_failure) return;
      auto const options = this->coroutine_exception_diagnostics_options();
      if (!options.enabled) return;

      auto const graph = this->snapshot(true);
      auto const diagnostics = diagnose_snapshot(graph);
      std::string graphviz_path;
      std::optional<bool> graphviz_written;
      if (options.write_graphviz)
      {
        ensure_output_dir(options.dump_options.output_dir);
        graphviz_path = default_dump_path(options.dump_options);
        graphviz_written = write_text_file(graphviz_path, render_graphviz(graph, diagnostics));
      }

      uni20::display::emit(
          uni20::task_registry_report(
              graph, diagnostics,
              {.title = "Async coroutine exception snapshot",
               .reason = "captured before the originating exception was propagated to downstream async values"}),
          uni20::display::stream::err, true);

      if (!graphviz_written) return;
      if (*graphviz_written)
      {
        uni20::display::failure("Exception escaped an async coroutine; Graphviz DAG snapshot written to {}",
                                graphviz_path);
      }
      else
      {
        uni20::display::warning("Exception escaped an async coroutine; could not write Graphviz DAG snapshot to {}",
                                graphviz_path);
      }
    }

#if UNI20_DEBUG_DAG && UNI20_ENABLE_DISPATCH_DIAGNOSTICS
    void record_parent(std::coroutine_handle<> child, std::coroutine_handle<> parent)
    {
      std::lock_guard lock(mutex_);
      auto it = tasks_.find(child.address());
      auto owner = tasks_.find(parent.address());
      if (it == tasks_.end() || owner == tasks_.end()) return;
      it->second.parent_address = parent.address();
      it->second.operation_owner = owner->second.operation_owner;
    }

    // Dispatch helpers accept descriptors. The operation coroutine owns the
    // original buffer arguments. An implementation task can await other values
    // (workspace, staging, or a scheduler gate) while it executes that operation.
    auto owner_of(uni20::async::detail::TaskActivation activation)
    {
      auto task = tasks_.find(activation.address);
      if (task == tasks_.end() || task->second.id != activation.id) return tasks_.end();
      if (task->second.operation_owner) return tasks_.find(task->second.operation_owner);
      auto awaited = tasks_.end();
      for (;;)
      {
        auto const& info = task->second;
        if (!info.read_dependencies.empty() || !info.write_dependencies.empty()) return task;
        if (awaited == tasks_.end() && !info.await_dependencies.empty()) awaited = task;
        auto parent = tasks_.find(info.parent_address);
        if (parent == tasks_.end()) return awaited == tasks_.end() ? task : awaited;
        task = parent;
      }
    }

    void begin_operation(uni20::async::detail::TaskActivation activation)
    {
      std::lock_guard lock(mutex_);
      auto owner = this->owner_of(activation);
      if (owner != tasks_.end()) tasks_.at(activation.address).operation_owner = owner->first;
    }

    std::optional<uni20::TaskRegistryOperationOrigin> operation_origin(uni20::async::detail::TaskActivation activation)
    {
      std::lock_guard lock(mutex_);
      auto task = this->owner_of(activation);
      if (task == tasks_.end()) return std::nullopt;
      auto const& info = task->second;
      uni20::TaskRegistryOperationOrigin origin{.task_id = info.id};
      for (auto const* node : info.read_dependencies)
        origin.read_node_ids.push_back(node->global_index());
      for (auto const* node : info.write_dependencies)
        origin.write_node_ids.push_back(node->global_index());
      for (auto const& dep : info.await_dependencies)
        append_unique_value(dep.role == EpochTaskRole::Reader ? origin.read_node_ids : origin.write_node_ids,
                            dep.node->global_index());
      return origin;
    }
#endif

    void record_task_scheduled(std::coroutine_handle<> h)
    {
      if (!h) return;
#if UNI20_HAS_STACKTRACE
      auto const trace = std::stacktrace::current(1);
#endif
      std::lock_guard lock(mutex_);
      auto it = tasks_.find(h.address());
      if (it == tasks_.end()) return;
#if UNI20_HAS_STACKTRACE
      if (it->second.schedule_trace.empty()) it->second.schedule_trace = trace;
#endif
    }

    void record_task_dependencies(std::coroutine_handle<> h, std::vector<NodeInfo const*> const& read_dependencies,
                                  std::vector<NodeInfo const*> const& write_dependencies)
    {
      if (!h) return;
      std::lock_guard lock(mutex_);
      auto it = tasks_.find(h.address());
      if (it == tasks_.end()) return;
      for (auto* node : read_dependencies)
        append_unique_node(it->second.read_dependencies, node);
      for (auto* node : write_dependencies)
        append_unique_node(it->second.write_dependencies, node);
    }

    void record_await_dependency(std::coroutine_handle<> h, NodeInfo const* node, EpochTaskRole role)
    {
      if (!h || !node) return;
#if UNI20_HAS_STACKTRACE
      auto const trace = std::stacktrace::current(1);
#endif
      std::lock_guard lock(mutex_);
      auto it = tasks_.find(h.address());
      if (it == tasks_.end()) return;
      auto& dependencies = it->second.await_dependencies;
      auto const found = std::find_if(dependencies.begin(), dependencies.end(), [&](TaskNodeDependency const& dep) {
        return dep.node == node && dep.role == role;
      });
      if (found == dependencies.end())
      {
        dependencies.push_back(TaskNodeDependency{node, role});
#if UNI20_HAS_STACKTRACE
        dependencies.back().await_trace = trace;
#endif
      }
#if UNI20_HAS_STACKTRACE
      else
      {
        found->await_trace = trace;
      }
      it->second.last_await_trace = trace;
#endif
    }

    void name_task(std::coroutine_handle<> h, std::string const& label)
    {
      if (!h) return;
      std::lock_guard lock(mutex_);
      auto it = tasks_.find(h.address());
      if (it == tasks_.end()) return;
      it->second.display_name = label;
    }

    void name_async_value(NodeInfo const* node, std::string const& label)
    {
      if (!node) return;
      std::lock_guard lock(mutex_);
      if (label.empty())
        node_names_.erase(node);
      else
        node_names_[node] = label;
    }

    void register_epoch_context(std::shared_ptr<EpochContext> const& epoch_context)
    {
      if (!epoch_context) return;
      std::lock_guard lock(mutex_);
      auto [it, inserted] = epoch_contexts_.try_emplace(epoch_context.get());
      if (inserted)
      {
        it->second.epoch = epoch_context;
        it->second.info.id = next_epoch_id_++;
        it->second.info.creation_timestamp = std::chrono::system_clock::now();
#if UNI20_HAS_STACKTRACE
        it->second.info.creation_trace = std::stacktrace::current(2);
#endif
      }
    }

    void destroy_epoch_context(EpochContext const* epoch_context)
    {
      if (!epoch_context) return;
      std::lock_guard lock(mutex_);
      epoch_contexts_.erase(epoch_context);
    }

    void bind_epoch_task(EpochContext const*, std::coroutine_handle<>, EpochTaskRole) {}

    void unbind_epoch_task(EpochContext const*, std::coroutine_handle<>, EpochTaskRole) {}

    std::vector<std::coroutine_handle<>> epoch_reader_tasks(EpochContext const* epoch_context) const
    {
      if (!epoch_context) return {};
      return epoch_context->reader_task_handles();
    }

    std::vector<std::coroutine_handle<>> epoch_writer_tasks(EpochContext const* epoch_context) const
    {
      if (!epoch_context) return {};
      return epoch_context->writer_task_handles();
    }

    void dump()
    {
      auto const graph = this->snapshot(false);
      auto const diagnostics = diagnose_snapshot(graph);
      uni20::display::emit(uni20::task_registry_report(graph, diagnostics), uni20::display::stream::err, true);
    }

    GraphSnapshot snapshot(bool best_effort)
    {
      // First, so that it is destroyed after everything below that the snapshot holds.
      SnapshotInProgress in_progress(snapshots_in_progress_);
      std::unordered_map<void*, TaskDebugInfo> tasks_copy;
      std::unordered_map<NodeInfo const*, std::string> node_names_copy;
      // Strong references taken under the registry lock keep each listed epoch alive until this
      // snapshot has read it. Declared outside the locked scope so that, on every path, they are
      // released after the lock: the last release runs ~EpochContext, which takes the registry lock.
      std::vector<std::pair<std::shared_ptr<EpochContext>, EpochDebugInfo>> epoch_records;
      StacktraceOptions stacktrace_options;
      {
        std::unique_lock<std::mutex> lock;
        if (best_effort)
          lock = std::unique_lock<std::mutex>(mutex_, std::try_to_lock);
        else
          lock = std::unique_lock<std::mutex>(mutex_);
        if (!lock.owns_lock())
        {
          GraphSnapshot snapshot;
          snapshot.snapshot_available = false;
          snapshot.unavailable_reason = "TaskRegistry snapshot unavailable: registry lock busy";
          return snapshot;
        }
        tasks_copy = tasks_;
        node_names_copy = node_names_;
        stacktrace_options = stacktrace_options_;
        epoch_records.reserve(epoch_contexts_.size());
        for (auto const& [address, registration] : epoch_contexts_)
        {
          // Empty once the epoch's count has reached zero: its destructor is waiting for this lock
          // to unregister it.
          if (auto epoch = registration.epoch.lock()) epoch_records.emplace_back(std::move(epoch), registration.info);
        }
      }
      if (auto* hook = snapshot_unlock_hook_.load(std::memory_order_acquire)) hook();

      std::vector<EpochDotRecord> epochs;
      epochs.reserve(epoch_records.size());
      for (auto const& [epoch, info] : epoch_records)
      {
        EpochDotRecord record{epoch.get(), info, {}, true};
        if (best_effort)
          record.snapshot_available = epoch->try_debug_snapshot(record.snapshot);
        else
          record.snapshot = epoch->debug_snapshot();
        epochs.push_back(std::move(record));
      }

      std::sort(epochs.begin(), epochs.end(),
                [](EpochDotRecord const& lhs, EpochDotRecord const& rhs) { return lhs.info.id < rhs.info.id; });

      std::unordered_map<EpochContext const*, std::size_t> epoch_id_by_ptr;
      epoch_id_by_ptr.reserve(epochs.size());
      for (auto const& epoch : epochs)
        epoch_id_by_ptr.emplace(epoch.epoch, epoch.info.id);

      std::vector<std::pair<void*, TaskDebugInfo const*>> sorted_tasks;
      sorted_tasks.reserve(tasks_copy.size());
      for (auto const& [addr, info] : tasks_copy)
        sorted_tasks.emplace_back(addr, &info);
      std::sort(sorted_tasks.begin(), sorted_tasks.end(),
                [](auto const& lhs, auto const& rhs) { return lhs.second->id < rhs.second->id; });

      std::vector<NodeInfo const*> data_nodes;
      for (auto const& [addr, info_ptr] : sorted_tasks)
      {
        (void)addr;
        for (auto* node : info_ptr->read_dependencies)
          append_unique_node(data_nodes, node);
        for (auto* node : info_ptr->write_dependencies)
          append_unique_node(data_nodes, node);
        for (auto const& dependency : info_ptr->await_dependencies)
          append_unique_node(data_nodes, dependency.node);
      }
#if UNI20_DEBUG_DAG
      for (auto const& epoch : epochs)
        append_unique_node(data_nodes, epoch.snapshot.node);
#endif
      std::sort(data_nodes.begin(), data_nodes.end(),
                [](NodeInfo const* lhs, NodeInfo const* rhs) { return lhs->global_index() < rhs->global_index(); });

      GraphSnapshot graph;
      graph.data_nodes.reserve(data_nodes.size());
      for (auto* node : data_nodes)
      {
        if (!node) continue;
        GraphDataNode record;
        record.id = node->global_index();
        if (auto const name_it = node_names_copy.find(node); name_it != node_names_copy.end())
        {
          record.label = name_it->second;
        }
        record.type = std::string(node->type());
        record.storage_address = node->storage_address() ? fmt::format("{}", node->storage_address()) : "(unknown)";
#if UNI20_DEBUG_DAG
        // Admitted before observing, so that the state read below is the one the reader protects.
        // No registry or epoch mutex is held from here on, while the value's formatter runs.
        DiagnosticRead read(node, epochs, !best_effort);
#endif
        {
          auto const observation = node->observe();
          auto const state = observation.state();
          record.value_constructed = state == uni20::async::NodeValueState::Constructed;
          record.state = std::string(uni20::async::node_value_state_label(state));
          if (observation.address())
            record.address = fmt::format("{}", observation.address());
          else
            record.address = state == uni20::async::NodeValueState::Expired ? "(expired)" : "(unconstructed)";
#if UNI20_DEBUG_DAG
          if (read.admitted())
            record.value = observation.value_text();
          else if (record.value_constructed)
            record.value_unavailable = std::string(read.refusal());
          // Let the next writer go before the observation's pin is released.
          read.release_reader();
#endif
        }
        graph.data_nodes.push_back(std::move(record));
      }

      graph.tasks.reserve(sorted_tasks.size());
      for (auto const& [addr, info_ptr] : sorted_tasks)
      {
        auto const& info = *info_ptr;
        GraphTask task;
        task.id = info.id;
        task.address = fmt::format("{}", static_cast<void const*>(addr));
        task.label = info.display_name;
        task.state = to_string(info.state);
        task.transition_count = info.transition_count;
        task.creation_timestamp = format_timestamp(info.creation_timestamp);
        task.last_transition_timestamp = format_timestamp(info.last_state_change_timestamp);
        task.waiting_on = info.waiting_on;
        task.failure = info.failure;
#if UNI20_HAS_STACKTRACE
        task.creation_site = summarize_stacktrace(info.creation_trace, stacktrace_options, 1);
        task.schedule_site = summarize_stacktrace(info.schedule_trace, stacktrace_options);
        task.last_transition_site = summarize_stacktrace(info.last_state_change_trace, stacktrace_options);
        task.last_await_site = summarize_stacktrace(info.last_await_trace, stacktrace_options);
#endif
        for (auto* node : info.read_dependencies)
        {
          if (!node) continue;
          append_unique_value(task.read_dependencies, node->global_index());
        }
        for (auto* node : info.write_dependencies)
        {
          if (!node) continue;
          append_unique_value(task.write_dependencies, node->global_index());
        }
        for (auto const& dependency : info.await_dependencies)
        {
          if (!dependency.node) continue;
          GraphAwaitDependency record;
          record.node_id = dependency.node->global_index();
          record.role = to_graph_role(dependency.role);
#if UNI20_HAS_STACKTRACE
          record.await_site = summarize_stacktrace(dependency.await_trace, stacktrace_options);
#endif
          task.await_dependencies.push_back(std::move(record));
        }
        graph.tasks.push_back(std::move(task));
      }

      std::unordered_map<void*, std::size_t> task_id_by_addr;
      task_id_by_addr.reserve(tasks_copy.size());
      for (auto const& [addr, info] : tasks_copy)
        task_id_by_addr.emplace(addr, info.id);

      graph.epochs.reserve(epochs.size());
      for (auto const& epoch : epochs)
      {
        GraphEpoch record;
        record.id = epoch.info.id;
        record.address = fmt::format("{}", static_cast<void const*>(epoch.epoch));
        record.snapshot_available = epoch.snapshot_available;
        record.creation_timestamp = format_timestamp(epoch.info.creation_timestamp);
#if UNI20_HAS_STACKTRACE
        record.creation_site = summarize_stacktrace(epoch.info.creation_trace, stacktrace_options);
#endif
        if (!epoch.snapshot_available)
        {
          graph.epochs.push_back(std::move(record));
          continue;
        }
        record.generation = epoch.snapshot.generation;
        record.phase = std::string(to_string(epoch.snapshot.phase));
        record.total_writers = epoch.snapshot.total_writers;
        record.num_writers = epoch.snapshot.num_writers;
        record.num_readers = epoch.snapshot.num_readers;
        record.writer_active = epoch.snapshot.writer_active;
#if UNI20_DEBUG_DAG
        if (epoch.snapshot.node)
        {
          record.has_node = true;
          record.node_id = epoch.snapshot.node->global_index();
        }
#endif
        if (epoch.snapshot.next_epoch)
        {
          auto const next_it = epoch_id_by_ptr.find(epoch.snapshot.next_epoch);
          if (next_it != epoch_id_by_ptr.end())
          {
            record.has_next_epoch = true;
            record.next_epoch_id = next_it->second;
          }
        }
        for (auto const& reader : epoch.snapshot.reader_tasks)
        {
          if (!reader) continue;
          auto const task_it = task_id_by_addr.find(reader.address());
          if (task_it == task_id_by_addr.end()) continue;
          append_unique_value(record.reader_task_ids, task_it->second);
        }
        for (auto const& writer : epoch.snapshot.writer_tasks)
        {
          if (!writer) continue;
          auto const task_it = task_id_by_addr.find(writer.address());
          if (task_it == task_id_by_addr.end()) continue;
          append_unique_value(record.writer_task_ids, task_it->second);
        }
        graph.epochs.push_back(std::move(record));
      }

      return graph;
    }

    GraphSnapshot snapshot() { return this->snapshot(false); }

    GraphSnapshot snapshot_best_effort() { return this->snapshot(true); }

    bool snapshots_in_progress() const noexcept { return snapshots_in_progress_.load(std::memory_order_seq_cst) != 0; }

    void set_snapshot_unlock_hook_for_testing(void (*hook)()) noexcept
    {
      snapshot_unlock_hook_.store(hook, std::memory_order_release);
    }

    std::string graphviz_dot(bool best_effort)
    {
      auto const graph = this->snapshot(best_effort);
      return render_graphviz(graph, diagnose_snapshot(graph));
    }

    std::string graphviz_dot() { return this->graphviz_dot(false); }

    std::string graphviz_dot_best_effort() { return this->graphviz_dot(true); }

    void dump_graphviz(std::FILE* stream)
    {
      if (!stream) return;
      auto dot = this->graphviz_dot();
      std::fputs(dot.c_str(), stream);
    }

    bool dump_graphviz_file(std::string const& path) { return write_text_file(path, this->graphviz_dot()); }

    bool dump_graphviz_file_best_effort(std::string const& path)
    {
      return write_text_file(path, this->graphviz_dot_best_effort());
    }

    /// \brief Write one DOT file now with `options`, for a dump the diagnostics service itself was asked for.
    bool dump_graphviz_now(GraphvizDumpOptions const& options)
    {
      ensure_output_dir(options.output_dir);
      return this->dump_graphviz_file_best_effort(default_dump_path(options));
    }

    bool service_debug_requests(GraphvizDumpOptions const& options)
    {
      auto requests = pending_graphviz_dump_requests.exchange(0, std::memory_order_acq_rel);
      ensure_output_dir(options.output_dir);
      bool serviced = false;
      for (unsigned i = 0; i < requests; ++i)
      {
        serviced = this->dump_graphviz_file_best_effort(default_dump_path(options)) || serviced;
      }
      return serviced;
    }

    DumpMode dump_mode() const noexcept { return runtime_dump_mode(); }

    StacktraceOptions stacktrace_options()
    {
      std::lock_guard lock(mutex_);
      return stacktrace_options_;
    }

    void set_stacktrace_options(StacktraceOptions const& options)
    {
      std::lock_guard lock(mutex_);
      stacktrace_options_ = options;
    }

    CoroutineExceptionDiagnosticsOptions coroutine_exception_diagnostics_options()
    {
      std::lock_guard lock(mutex_);
      return coroutine_exception_diagnostics_options_;
    }

    void set_coroutine_exception_diagnostics_options(CoroutineExceptionDiagnosticsOptions const& options)
    {
      std::lock_guard lock(mutex_);
      coroutine_exception_diagnostics_options_ = options;
    }

    void reset_coroutine_exception_diagnostics_options()
    {
      std::lock_guard lock(mutex_);
      coroutine_exception_diagnostics_options_ = default_coroutine_exception_diagnostics_options();
    }

    void reset_stacktrace_options()
    {
      std::lock_guard lock(mutex_);
      stacktrace_options_ = default_stacktrace_options();
    }

    void dump_epoch_context(EpochContext const* epoch_context, char const* reason)
    {
      GraphSnapshot graph;
      if (!epoch_context)
      {
        graph.snapshot_available = false;
        graph.unavailable_reason = "epoch context is null";
      }
      else
      {
        graph = this->snapshot(false);
        auto const address = fmt::format("{}", static_cast<void const*>(epoch_context));
        auto const epoch = std::ranges::find(graph.epochs, address, &GraphEpoch::address);
        if (epoch == graph.epochs.end())
        {
          graph.snapshot_available = false;
          graph.unavailable_reason = "epoch context is not tracked";
          graph.data_nodes.clear();
          graph.epochs.clear();
          graph.tasks.clear();
        }
        else
        {
          auto const target = *epoch;
          std::unordered_set<std::size_t> task_ids(target.reader_task_ids.begin(), target.reader_task_ids.end());
          task_ids.insert(target.writer_task_ids.begin(), target.writer_task_ids.end());
          if (target.has_node)
          {
            for (auto const& task : graph.tasks)
            {
              auto const has_read = contains_value(task.read_dependencies, target.node_id);
              auto const has_write = contains_value(task.write_dependencies, target.node_id);
              auto const has_await =
                  std::ranges::any_of(task.await_dependencies, [&](GraphAwaitDependency const& dependency) {
                    return dependency.node_id == target.node_id;
                  });
              if (has_read || has_write || has_await) task_ids.insert(task.id);
            }
            std::erase_if(graph.data_nodes, [&](GraphDataNode const& node) { return node.id != target.node_id; });
          }
          else
          {
            graph.data_nodes.clear();
          }
          graph.epochs.assign(1, target);
          std::erase_if(graph.tasks, [&](GraphTask const& task) { return !task_ids.contains(task.id); });
        }
      }

      auto const diagnostics = diagnose_snapshot(graph);
      auto const options = uni20::TaskRegistryReportOptions{
          .title = "Async epoch diagnostic", .reason = reason && reason[0] != '\0' ? reason : "focused epoch snapshot"};
      uni20::display::emit(uni20::task_registry_report(graph, diagnostics, options), uni20::display::stream::err, true);
    }

    static TaskRegistryImpl& instance()
    {
      static TaskRegistryImpl* inst = new TaskRegistryImpl(); // intentional leak
      return *inst;
    }

  private:
    std::size_t set_state(std::coroutine_handle<> h, TaskState state)
    {
      if (!h) return 0;
      std::lock_guard lock(mutex_);
      auto it = tasks_.find(h.address());
      if (it == tasks_.end()) return 0;
      auto const now = std::chrono::system_clock::now();
#if UNI20_HAS_STACKTRACE
      auto const trace = std::stacktrace::current(2);
      this->update_state_locked(it->second, state, now, trace);
#else
      this->update_state_locked(it->second, state, now);
#endif
      return it->second.id;
    }

    void update_state_locked(TaskDebugInfo& info, TaskState state, std::chrono::system_clock::time_point timestamp
#if UNI20_HAS_STACKTRACE
                             ,
                             std::stacktrace const& trace
#endif
    )
    {
      info.state = state;
      ++info.transition_count;
      info.last_state_change_timestamp = timestamp;
#if UNI20_HAS_STACKTRACE
      info.last_state_change_trace = trace;
#endif
    }

    using TaskDebugInfoMap = std::unordered_map<void*, TaskDebugInfo>;

    std::mutex mutex_;
    TaskDebugInfoMap tasks_;
    std::unordered_map<NodeInfo const*, std::string> node_names_;
    std::unordered_map<EpochContext const*, EpochRegistration> epoch_contexts_;
    StacktraceOptions stacktrace_options_{default_stacktrace_options()};
    CoroutineExceptionDiagnosticsOptions coroutine_exception_diagnostics_options_{
        default_coroutine_exception_diagnostics_options()};
    std::size_t next_task_id_{1};
    std::size_t next_epoch_id_{1};
    std::atomic<void (*)()> snapshot_unlock_hook_{nullptr};
    std::atomic<std::size_t> snapshots_in_progress_{0};
};

// Deliveries of the service's signal. The handler only increments it, so the
// counter must be lock-free to be safe in a signal handler.
std::atomic<unsigned> pending_signal_requests{0};
static_assert(std::atomic<unsigned>::is_always_lock_free);

#if defined(__linux__)
using signal_action = struct sigaction;

void record_diagnostics_signal(int) noexcept { pending_signal_requests.fetch_add(1, std::memory_order_relaxed); }

// The program's own handler, which the service must not replace. SIG_DFL and
// SIG_IGN are dispositions rather than handlers, even when an action keeps
// SA_SIGINFO set; on Linux sa_handler and sa_sigaction share storage.
bool has_handler(signal_action const& action) noexcept
{
  return action.sa_handler != SIG_DFL && action.sa_handler != SIG_IGN;
}

bool is_diagnostics_handler(signal_action const& action) noexcept
{
  return !(action.sa_flags & SA_SIGINFO) && action.sa_handler == record_diagnostics_signal;
}
#endif

class DiagnosticServiceState {
  public:
    bool start(DiagnosticsServiceOptions options)
    {
      std::lock_guard lifecycle(lifecycle_);
      if (options.signal_number != 0 && !is_diagnostics_signal(options.signal_number)) return false;
      if (thread_.joinable()) return true;

#if defined(__linux__)
      // A handler rather than a blocked signal: the kernel may deliver a
      // process-directed signal to any thread, including ones that existed
      // before the service started and so do not block it.
      if (options.signal_number > 0)
      {
        // Once per process. A handler can still be running on another thread
        // after stop() returns, and would count its delivery for a later service.
        if (signal_taken_) return false;
        // A signal the program handles itself, for example to checkpoint, stays its own.
        signal_action current{};
        if (sigaction(options.signal_number, nullptr, &current) != 0 || has_handler(current)) return false;
        signal_action action{};
        action.sa_handler = record_diagnostics_signal;
        sigemptyset(&action.sa_mask);
        action.sa_flags = SA_RESTART;
        if (sigaction(options.signal_number, &action, &previous_action_) != 0) return false;
        if (has_handler(previous_action_)) // installed by another thread since the check
        {
          sigaction(options.signal_number, &previous_action_, nullptr);
          return false;
        }
        signal_taken_ = true;
      }
#else
      if (options.signal_number > 0) return false;
#endif

      start_pid_.store(current_process_id(), std::memory_order_relaxed);
      signal_number_ = options.signal_number;
      {
        std::lock_guard lock(mutex_);
        stop_ = false;
      }
      try
      {
        thread_ = std::thread([this, options = std::move(options)] { this->run(options); });
      }
      catch (...)
      {
        this->restore_signal_action();
        throw;
      }
      return true;
    }

    void stop() noexcept
    {
      // After fork(), the child has a copy of the locks and no service thread.
      if (start_pid_.load(std::memory_order_relaxed) != current_process_id()) return;

      // Held through the join and the restoration, so that a concurrent start()
      // cannot reset the stopping thread's flag.
      std::lock_guard lifecycle(lifecycle_);
      if (!thread_.joinable()) return;
      {
        std::lock_guard lock(mutex_);
        stop_ = true;
      }
      wake_.notify_all();
      thread_.join();
      this->restore_signal_action();
    }

    ~DiagnosticServiceState() { this->stop(); }

  private:
    // Called with lifecycle_ held. A handler the program installed meanwhile is left in place.
    void restore_signal_action() noexcept
    {
#if defined(__linux__)
      signal_action current{};
      if (signal_number_ > 0 && sigaction(signal_number_, nullptr, &current) == 0 && is_diagnostics_handler(current))
        sigaction(signal_number_, &previous_action_, nullptr);
#endif
      signal_number_ = 0;
    }

    void run(DiagnosticsServiceOptions options)
    {
#if defined(__linux__)
      // This thread inherits its starter's signal mask. Unblocking the signal here
      // leaves it a receiver even when every other thread blocks it, as in a
      // program started with the signal blocked.
      if (options.signal_number > 0)
      {
        sigset_t set;
        sigemptyset(&set);
        sigaddset(&set, options.signal_number);
        pthread_sigmask(SIG_UNBLOCK, &set, nullptr);
      }
#endif
      auto const poll_interval =
          std::chrono::milliseconds(options.poll_interval_ms > 0 ? options.poll_interval_ms : 250);
      ensure_output_dir(options.dump_options.output_dir);

      std::unique_lock lock(mutex_);
      while (!wake_.wait_for(lock, poll_interval, [this] { return stop_; }))
      {
        lock.unlock();
        auto& registry = TaskRegistryImpl::instance();
        bool triggered =
            options.signal_number > 0 && pending_signal_requests.exchange(0, std::memory_order_relaxed) > 0;
        if (consume_request_file(options.request_file)) triggered = true;
        // Written here with the service's own options: through the shared
        // request counter, a scheduler progress point could take it first and
        // write it under the scheduler's directory instead.
        if (triggered) registry.dump_graphviz_now(options.dump_options);
        registry.service_debug_requests(options.dump_options);
        lock.lock();
      }
    }

    std::atomic<long> start_pid_{-1};
    static_assert(decltype(start_pid_)::is_always_lock_free);
    std::mutex lifecycle_; // start and stop: thread_, signal_number_, signal_taken_, previous_action_
    std::mutex mutex_;     // stop_, with wake_
    std::condition_variable wake_;
    std::thread thread_{};
    bool stop_{false};
    int signal_number_{0};
#if defined(__linux__)
    bool signal_taken_{false};
    signal_action previous_action_{};
#endif
};

DiagnosticServiceState& diagnostic_service()
{
  static DiagnosticServiceState* service = new DiagnosticServiceState(); // intentional leak
  return *service;
}

constinit bool environment_diagnostics_service_started = false;

} // anonymous namespace

namespace uni20::detail
{

void initialize_task_registry_diagnostics_from_environment() noexcept
{
  auto const* configured_signal = nonempty_env("UNI20_DEBUG_DAG_SIGNAL");
  if (!configured_signal) return;

  try
  {
    auto options = default_diagnostics_service_options();
    if (options.signal_number == 0) return;

    if (!diagnostic_service().start(std::move(options)))
    {
      std::fprintf(stderr,
                   "Uni20 could not start async diagnostics for UNI20_DEBUG_DAG_SIGNAL=%s: reserve SIGUSR1 or "
                   "SIGUSR2 for diagnostics with a default or ignored disposition\n",
                   configured_signal);
      return;
    }
    environment_diagnostics_service_started = true;
  }
  catch (std::exception const& e)
  {
    std::fprintf(stderr, "Uni20 could not start async diagnostics for UNI20_DEBUG_DAG_SIGNAL=%s: %s\n",
                 configured_signal, e.what());
  }
  catch (...)
  {
    std::fprintf(stderr, "Uni20 could not start async diagnostics for UNI20_DEBUG_DAG_SIGNAL=%s\n", configured_signal);
  }
}

void finalize_task_registry_diagnostics_from_environment() noexcept
{
  if (!environment_diagnostics_service_started) return;
  diagnostic_service().stop();
  environment_diagnostics_service_started = false;
}

} // namespace uni20::detail

namespace uni20
{

void TaskRegistry::register_task(std::coroutine_handle<> h) { TaskRegistryImpl::instance().register_task(h); }

void TaskRegistry::destroy_task(std::coroutine_handle<> h) { TaskRegistryImpl::instance().destroy_task(h); }

void TaskRegistry::leak_task(std::coroutine_handle<> h) { TaskRegistryImpl::instance().leak_task(h); }

#if UNI20_DEBUG_DAG && UNI20_ENABLE_DISPATCH_DIAGNOSTICS
void TaskRegistry::record_parent(std::coroutine_handle<> child, std::coroutine_handle<> parent)
{
  TaskRegistryImpl::instance().record_parent(child, parent);
}

void TaskRegistry::begin_operation()
{
  TaskRegistryImpl::instance().begin_operation(async::detail::current_activation());
}

std::optional<TaskRegistryOperationOrigin> TaskRegistry::current_operation_origin()
{
  auto const activation = async::detail::current_activation();
  if (!activation.address) return std::nullopt;
  return TaskRegistryImpl::instance().operation_origin(activation);
}
#endif

void TaskRegistry::mark_running(std::coroutine_handle<> h) { TaskRegistryImpl::instance().mark_running(h); }

void TaskRegistry::mark_suspended(std::coroutine_handle<> h) { TaskRegistryImpl::instance().mark_suspended(h); }

void TaskRegistry::record_unhandled_exception(std::coroutine_handle<> h, std::exception_ptr exception,
                                              bool originating_failure) noexcept
{
  try
  {
    TaskRegistryImpl::instance().record_unhandled_exception(h, std::move(exception), originating_failure);
  }
  catch (...)
  {
    std::fputs("Uni20 could not capture diagnostics for an exception escaping an async coroutine\n", stderr);
  }
}

void TaskRegistry::record_task_scheduled(std::coroutine_handle<> h)
{
  TaskRegistryImpl::instance().record_task_scheduled(h);
}

void TaskRegistry::record_task_dependencies(std::coroutine_handle<> h,
                                            std::vector<async::NodeInfo const*> const& read_dependencies,
                                            std::vector<async::NodeInfo const*> const& write_dependencies)
{
  TaskRegistryImpl::instance().record_task_dependencies(h, read_dependencies, write_dependencies);
}

void TaskRegistry::record_await_dependency(std::coroutine_handle<> h, async::NodeInfo const* node, EpochTaskRole role)
{
  TaskRegistryImpl::instance().record_await_dependency(h, node, role);
}

void TaskRegistry::name_task(std::coroutine_handle<> h, std::string const& label)
{
  TaskRegistryImpl::instance().name_task(h, label);
}

void TaskRegistry::name_async_value(async::NodeInfo const* node, std::string const& label)
{
  TaskRegistryImpl::instance().name_async_value(node, label);
}

void TaskRegistry::register_epoch_context(std::shared_ptr<async::EpochContext> const& epoch_context)
{
  TaskRegistryImpl::instance().register_epoch_context(epoch_context);
}

void TaskRegistry::destroy_epoch_context(async::EpochContext const* epoch_context)
{
  TaskRegistryImpl::instance().destroy_epoch_context(epoch_context);
}

void TaskRegistry::bind_epoch_task(async::EpochContext const* epoch_context, std::coroutine_handle<> h,
                                   EpochTaskRole role)
{
  TaskRegistryImpl::instance().bind_epoch_task(epoch_context, h, role);
}

void TaskRegistry::unbind_epoch_task(async::EpochContext const* epoch_context, std::coroutine_handle<> h,
                                     EpochTaskRole role)
{
  TaskRegistryImpl::instance().unbind_epoch_task(epoch_context, h, role);
}

std::vector<std::coroutine_handle<>> TaskRegistry::epoch_reader_tasks(async::EpochContext const* epoch_context)
{
  return TaskRegistryImpl::instance().epoch_reader_tasks(epoch_context);
}

std::vector<std::coroutine_handle<>> TaskRegistry::epoch_writer_tasks(async::EpochContext const* epoch_context)
{
  return TaskRegistryImpl::instance().epoch_writer_tasks(epoch_context);
}

TaskRegistry::DumpMode TaskRegistry::dump_mode() noexcept { return TaskRegistryImpl::instance().dump_mode(); }

void TaskRegistry::dump_epoch_context(async::EpochContext const* epoch_context, char const* reason)
{
  TaskRegistryImpl::instance().dump_epoch_context(epoch_context, reason);
}

TaskRegistry::GraphSnapshot TaskRegistry::snapshot() { return TaskRegistryImpl::instance().snapshot(); }

TaskRegistry::GraphSnapshot TaskRegistry::snapshot_best_effort()
{
  return TaskRegistryImpl::instance().snapshot_best_effort();
}

bool TaskRegistry::snapshots_in_progress() noexcept { return TaskRegistryImpl::instance().snapshots_in_progress(); }

void TaskRegistry::set_snapshot_unlock_hook_for_testing(void (*hook)()) noexcept
{
  TaskRegistryImpl::instance().set_snapshot_unlock_hook_for_testing(hook);
}

TaskRegistry::GraphDiagnostics TaskRegistry::diagnose_snapshot(GraphSnapshot const& snapshot)
{
  return ::diagnose_snapshot(snapshot);
}

std::string TaskRegistry::graphviz_dot() { return TaskRegistryImpl::instance().graphviz_dot(); }

std::string TaskRegistry::graphviz_dot_best_effort() { return TaskRegistryImpl::instance().graphviz_dot_best_effort(); }

std::string TaskRegistry::graphviz_dot(GraphSnapshot const& snapshot)
{
  return TaskRegistry::graphviz_dot(snapshot, TaskRegistry::diagnose_snapshot(snapshot));
}

std::string TaskRegistry::graphviz_dot(GraphSnapshot const& snapshot, GraphDiagnostics const& diagnostics)
{
  return render_graphviz(snapshot, diagnostics);
}

void TaskRegistry::dump_graphviz(std::FILE* stream) { TaskRegistryImpl::instance().dump_graphviz(stream); }

bool TaskRegistry::dump_graphviz_file(std::string const& path)
{
  return TaskRegistryImpl::instance().dump_graphviz_file(path);
}

bool TaskRegistry::dump_graphviz_file_best_effort(std::string const& path)
{
  return TaskRegistryImpl::instance().dump_graphviz_file_best_effort(path);
}

TaskRegistry::GraphvizDumpOptions TaskRegistry::default_graphviz_dump_options()
{
  return ::default_graphviz_dump_options();
}

TaskRegistry::CoroutineExceptionDiagnosticsOptions TaskRegistry::default_coroutine_exception_diagnostics_options()
{
  return ::default_coroutine_exception_diagnostics_options();
}

TaskRegistry::CoroutineExceptionDiagnosticsOptions TaskRegistry::coroutine_exception_diagnostics_options()
{
  return TaskRegistryImpl::instance().coroutine_exception_diagnostics_options();
}

void TaskRegistry::set_coroutine_exception_diagnostics_options(CoroutineExceptionDiagnosticsOptions const& options)
{
  TaskRegistryImpl::instance().set_coroutine_exception_diagnostics_options(options);
}

void TaskRegistry::reset_coroutine_exception_diagnostics_options()
{
  TaskRegistryImpl::instance().reset_coroutine_exception_diagnostics_options();
}

TaskRegistry::DiagnosticsServiceOptions TaskRegistry::default_diagnostics_service_options()
{
  return ::default_diagnostics_service_options();
}

TaskRegistry::StacktraceOptions TaskRegistry::default_stacktrace_options() { return ::default_stacktrace_options(); }

TaskRegistry::StacktraceOptions TaskRegistry::stacktrace_options()
{
  return TaskRegistryImpl::instance().stacktrace_options();
}

void TaskRegistry::set_stacktrace_options(StacktraceOptions const& options)
{
  TaskRegistryImpl::instance().set_stacktrace_options(options);
}

void TaskRegistry::reset_stacktrace_options() { TaskRegistryImpl::instance().reset_stacktrace_options(); }

std::string TaskRegistry::default_graphviz_dump_path() { return default_dump_path(default_graphviz_dump_options()); }

std::string TaskRegistry::default_graphviz_dump_path(GraphvizDumpOptions const& options)
{
  return default_dump_path(options);
}

void TaskRegistry::request_graphviz_dump() noexcept
{
  pending_graphviz_dump_requests.fetch_add(1, std::memory_order_release);
}

bool TaskRegistry::service_debug_requests()
{
  return TaskRegistry::service_debug_requests(default_graphviz_dump_options());
}

bool TaskRegistry::service_debug_requests(GraphvizDumpOptions const& options)
{
  return TaskRegistryImpl::instance().service_debug_requests(options);
}

bool TaskRegistry::start_diagnostics_service()
{
  return TaskRegistry::start_diagnostics_service(default_diagnostics_service_options());
}

bool TaskRegistry::start_diagnostics_service(DiagnosticsServiceOptions const& options)
{
  return diagnostic_service().start(options);
}

void TaskRegistry::stop_diagnostics_service() noexcept { diagnostic_service().stop(); }

void TaskRegistry::dump() { TaskRegistryImpl::instance().dump(); }

} // namespace uni20
