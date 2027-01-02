#include "dispatch_profile.hpp"

#include <cstdio>
#include <cstdlib>
#include <uni20/config.hpp>

#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS
#include "dispatch_diagnostics.hpp"
#if UNI20_BACKEND_CUTENSOR
#include <uni20/backend/cutensor/operations.hpp>
#endif
#include <uni20/common/display.hpp>
#include <uni20/common/json.hpp>
#include <uni20/common/output_session.hpp>
#include <uni20/common/presentation.hpp>

#include <algorithm>
#include <compare>
#include <iostream>
#include <map>
#include <mutex>
#include <set>
#include <string_view>
#include <tuple>
#include <vector>

#if UNI20_HAS_STACKTRACE
#include <stacktrace>
#include <uni20/common/stacktrace_frame.hpp>
#endif
#endif

namespace uni20::linalg::dispatch_diagnostics::detail
{
namespace
{
std::string_view environment(char const* name) noexcept
{
  auto const* value = std::getenv(name);
  return value ? std::string_view(value) : std::string_view{};
}

#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS
enum class mode
{
  counts,
  caller,
  stack
};

struct dispatch_key
{
    std::string path;
    std::string operation;
    std::string backend;
    auto operator<=>(dispatch_key const&) const = default;
};

#if UNI20_HAS_STACKTRACE
using trace_type = std::stacktrace;
#else
struct trace_type
{
    auto operator<=>(trace_type const&) const = default;
};
#endif

struct sampled_dispatch
{
    dispatch_key dispatch;
    trace_type trace;
    auto operator<=>(sampled_dispatch const&) const = default;
};

struct summary_row
{
    dispatch_key dispatch;
    std::string caller;
    std::optional<std::size_t> stack_id;
    auto operator<=>(summary_row const&) const = default;
};

#if UNI20_HAS_STACKTRACE
bool profile_capture_frame(diagnostics::stacktrace_frame const& frame)
{
  auto const name = diagnostics::stacktrace_function_name(frame.function);
  return frame.file.ends_with("/uni20/linalg/dispatch_profile.cpp") ||
         frame.file.ends_with("/uni20/linalg/dispatch_diagnostics.cpp") ||
         name.starts_with("uni20::linalg::dispatch_diagnostics::") ||
         (name.starts_with("std::") && name.ends_with("::basic_stacktrace::current")) ||
         (name == "current" && frame.file.ends_with("/stacktrace"));
}

// Retain the nearest operation wrapper as a fallback if unwinding stops before
// an algorithm frame. Installed application headers are valid caller locations.
bool operation_frame(std::string_view name, std::string_view file)
{
  auto const scope = name.rfind("::");
  auto const function = scope == name.npos ? name : name.substr(scope + 2);
  if (function == "try_kernel" || function == "try_make_kernel_task") return true;
  if (name.starts_with("uni20::linalg::detail::") || name.starts_with("uni20::detail::") ||
      name.starts_with("uni20::performance::"))
    return true;
  if (!file.empty())
    return file.contains("/uni20/linalg/ops/") || file.contains("/uni20/linalg/backends/") ||
           file.contains("/uni20/linalg/detail/") || file.ends_with("/uni20/linalg/precision.hpp") ||
           file.ends_with("/uni20/linalg/dispatch.hpp") ||
           file.ends_with("/uni20/common/performance_measurements.hpp") || file.contains("/uni20/linalg/async/") ||
           file.contains("/uni20/tensor/") || file.contains("/uni20/symmetry/block_tensor");
  // Without line information, these namespaces contain the public operation front ends.
  return name.starts_with("uni20::linalg::") || (name.starts_with("uni20::") && !name.substr(7).contains("::"));
}

struct frame_cache
{
    std::map<std::stacktrace_entry, diagnostics::stacktrace_frame> frames{};

    diagnostics::stacktrace_frame const& operator()(std::stacktrace_entry const& entry)
    {
      auto [it, inserted] = frames.try_emplace(entry);
      if (inserted) it->second = {entry.description(), entry.source_file(), entry.source_line()};
      return it->second;
    }
};

auto reported_frames(trace_type const& trace, frame_cache& resolve)
{
  auto first =
      std::ranges::find_if_not(trace, [&](auto const& entry) { return profile_capture_frame(resolve(entry)); });
  return std::ranges::subrange(first, trace.end());
}

struct stack_entry
{
    std::size_t id;
    bool logged = false;
};
using stack_table = std::map<std::vector<std::stacktrace_entry>, stack_entry>;

stack_table::value_type* intern_stack(stack_table& stacks, trace_type const& trace, frame_cache& resolve)
{
  auto const frames = reported_frames(trace, resolve);
  if (frames.empty()) return nullptr;
  auto const entry = stacks.try_emplace(std::vector(frames.begin(), frames.end()), stacks.size() + 1).first;
  return &*entry;
}

void write_stack_fields(std::ostream& record, stack_table::value_type const* stack, frame_cache& resolve)
{
  if (!stack)
  {
    record << ",\"stack_id\":null";
    return;
  }
  record << ",\"stack_id\":" << stack->second.id;
  if (stack->second.logged) return;

  record << ",\"stack\":[";
  bool first = true;
  for (auto const& entry : stack->first)
  {
    if (!std::exchange(first, false)) record << ',';
    auto const& frame = resolve(entry);
    record << "{\"function\":";
    presentation::write_json_string(record, frame.function);
    record << ",\"file\":";
    presentation::write_json_string(record, frame.file);
    record << fmt::format(",\"line\":{}}}", frame.line);
  }
  record << ']';
}

std::string caller_site(trace_type const& trace, frame_cache& resolve)
{
  std::string fallback;
  for (auto const& entry : trace)
  {
    auto const& frame = resolve(entry);
    auto name = diagnostics::stacktrace_function_name(frame.function);
    // Frames beyond a task resume can belong to a worker or an unrelated waiting application.
    if (diagnostics::is_stacktrace_execution_boundary(name, frame.file)) break;
    if (!diagnostics::is_stacktrace_runtime_frame(name, frame.file))
    {
      bool const operation = operation_frame(name, frame.file);
      if (!frame.file.empty() && frame.line)
        name = name.empty() ? fmt::format("{}:{}", frame.file, frame.line)
                            : fmt::format("{} ({}:{})", name, frame.file, frame.line);
      if (!name.empty())
      {
        if (!operation) return name;
        if (fallback.empty()) fallback = std::move(name);
      }
    }
    // An application coroutine may identify its own caller site above. Its caller on this
    // native stack is the resumer, even when inlining removes every scheduler frame.
    if (diagnostics::is_stacktrace_coroutine_body(frame.function)) break;
  }
  return fallback.empty() ? "<unknown>" : fallback;
}
#endif

struct dispatch_counts
{
    std::size_t calls{};
#if UNI20_DEBUG_DAG
    std::map<std::size_t, std::size_t> tasks{};
#endif
};

struct collector
{
    mode level;
    output_session output;
    output_format grouped_format = output_format::terminal;
    // The policy a terminal report renders with, so that its text columns are measured the same way.
    presentation::output_policy text_policy = presentation::plain_policy();
    std::optional<presentation::jsonl_writer> log{};
#if UNI20_HAS_STACKTRACE
    frame_cache resolve{};
    stack_table stacks{};
#endif
    std::map<sampled_dispatch, dispatch_counts> samples{};
#if UNI20_DEBUG_DAG
    std::set<std::tuple<std::size_t, TaskRegistryGraphRole, std::uint64_t>> task_values{};
#endif
};

// finish_profile runs from std::atexit, which can be after the destructors of
// this file's statics. libc++ rejects a lock on a destroyed mutex, so this one
// is never destroyed.
std::mutex& profile_mutex()
{
  static auto* const value = new std::mutex;
  return *value;
}
constinit collector* active = nullptr; // Owned until finish_profile detaches it under profile_mutex.

void write_event(collector& state, event const& diagnostic, std::string_view path, trace_type const& trace)
{
#if UNI20_HAS_STACKTRACE
  auto* stack = state.level == mode::stack ? intern_stack(state.stacks, trace, state.resolve) : nullptr;
#endif
  state.log->write_record([&](std::ostream& record) {
    record << "{\"path\":";
    presentation::write_json_string(record, path);
    record << ",\"operation\":";
    presentation::write_json_string(record, diagnostic.operation);
    record << ",\"backend\":";
    presentation::write_json_string(record, diagnostic.selected_backend().value_or("<none>"));
#if UNI20_HAS_STACKTRACE
    if (state.level != mode::counts)
    {
      record << ",\"caller\":";
      presentation::write_json_string(record, caller_site(trace, state.resolve));
      if (state.level == mode::stack) write_stack_fields(record, stack, state.resolve);
    }
#else
    (void)trace;
#endif
#if UNI20_DEBUG_DAG
    if (diagnostic.task)
    {
      auto const& task = *diagnostic.task;
      record << fmt::format(",\"task_id\":\"{}\",\"read_node_ids\":[", task.task_id);
      auto write_ids = [&](auto const& ids) {
        for (std::size_t i = 0; i < ids.size(); ++i)
          record << fmt::format("{}\"{}\"", i ? "," : "", ids[i]);
        record << ']';
      };
      write_ids(task.read_node_ids);
      record << ",\"write_node_ids\":[";
      write_ids(task.write_node_ids);
    }
#endif
    record << '}';
  });
#if UNI20_HAS_STACKTRACE
  // A later event may omit the frames only after their defining line has been written.
  if (stack) stack->second.logged = true;
#endif
}

void write_report(collector& state)
{
  std::map<summary_row, dispatch_counts> rows;
#if UNI20_HAS_STACKTRACE
  auto& resolve = state.resolve;
#endif
  for (auto const& [sample, count] : state.samples)
  {
    summary_row row{sample.dispatch, {}, {}};
#if UNI20_HAS_STACKTRACE
    if (state.level != mode::counts)
    {
      row.caller = caller_site(sample.trace, resolve);
      if (state.level == mode::stack)
      {
        if (auto* stack = intern_stack(state.stacks, sample.trace, resolve)) row.stack_id = stack->second.id;
      }
    }
#endif
    auto& total = rows[std::move(row)];
    total.calls += count.calls;
#if UNI20_DEBUG_DAG
    for (auto const& [task_id, calls] : count.tasks)
      total.tasks[task_id] += calls;
#endif
  }

  using presentation::data_column;
  using presentation::make_data_table;
  // Every row is known before the report is written, and a streaming table cannot widen rows it
  // has already written, so each text column asks to start as wide as its longest value. Within a
  // terminal's width a column that does not fit, such as a long caller, wraps its values instead.
  auto text_column = [&state](std::string_view name, auto const& rows, auto value) {
    auto const& policy = state.text_policy;
    std::size_t cells = presentation::display_width(name, policy);
    for (auto const& row : rows)
      cells = std::max(cells, presentation::display_width(value(row), policy));
    // A column that has to wrap on a terminal keeps the sink's usual 10-cell floor.
    return data_column<std::string>(std::string(name))
        .width(display::width::fit(std::min<std::size_t>(cells, 10), cells));
  };
  auto dispatch_column = [&](std::string_view name, std::string dispatch_key::* member) {
    return text_column(name, rows,
                       [member](auto const& entry) -> std::string_view { return entry.first.dispatch.*member; });
  };
  auto summary = [&](auto extra_values, auto... extra_columns) {
    auto table = make_data_table(
        "Kernel dispatch profile", presentation::data_table_options{.retain = presentation::retention::none},
#if UNI20_DEBUG_DAG
        data_column<std::size_t>("dispatch_id"),
#endif
        dispatch_column("path", &dispatch_key::path), dispatch_column("operation", &dispatch_key::operation),
        dispatch_column("backend", &dispatch_key::backend), data_column<std::size_t>("calls"), extra_columns...);
    state.output.attach(table, "dispatches");
#if UNI20_DEBUG_DAG
    std::size_t dispatch_id = 0;
#endif
    for (auto const& [row, count] : rows)
      std::apply(
          [&](auto const&... extra) {
            table.append(
#if UNI20_DEBUG_DAG
                ++dispatch_id,
#endif
                row.dispatch.path, row.dispatch.operation, row.dispatch.backend, count.calls, extra...);
          },
          extra_values(row));
    table.finish();
  };
  if (state.level == mode::counts) summary([](summary_row const&) { return std::tuple{}; });
#if UNI20_HAS_STACKTRACE
  else
  {
    auto caller_column =
        text_column("caller", rows, [](auto const& entry) -> std::string_view { return entry.first.caller; });
    if (state.level == mode::caller)
      summary([](summary_row const& row) { return std::tie(row.caller); }, caller_column);
    else
    {
      summary([](summary_row const& row) { return std::tie(row.caller, row.stack_id); }, caller_column,
              data_column<std::optional<std::size_t>>("stack_id"));
      struct frame_row
      {
          std::size_t stack_id, frame;
          std::string function, file;
          std::uint_least32_t line;
      };
      std::vector<frame_row> frames;
      for (auto const& [trace, stack] : state.stacks)
        for (std::size_t i = 0; i < trace.size(); ++i)
        {
          auto const& frame = resolve(trace[i]);
          auto const& signature = frame.function;
          frames.push_back({stack.id, i,
                            state.grouped_format == output_format::terminal
                                ? diagnostics::display_stacktrace_signature(signature)
                                : signature,
                            frame.file, frame.line});
        }
      auto table = make_data_table(
          "Kernel dispatch stacks", presentation::data_table_options{.retain = presentation::retention::none},
          data_column<std::size_t>("stack_id"), data_column<std::size_t>("frame"),
          text_column("function", frames, [](frame_row const& row) -> std::string_view { return row.function; }),
          text_column("file", frames, [](frame_row const& row) -> std::string_view { return row.file; }),
          data_column<std::uint_least32_t>("line"));
      state.output.attach(table, "stacks");
      for (auto const& row : frames)
        table.append(row.stack_id, row.frame, row.function, row.file, row.line);
      table.finish();
    }
  }
#endif
#if UNI20_DEBUG_DAG
  if (std::ranges::any_of(rows, [](auto const& entry) { return !entry.second.tasks.empty(); }))
  {
    auto tasks = make_data_table("Kernel dispatches by async task",
                                 presentation::data_table_options{.retain = presentation::retention::none},
                                 data_column<std::size_t>("dispatch_id"), data_column<std::size_t>("task_id"),
                                 data_column<std::size_t>("calls"));
    state.output.attach(tasks, "tasks");
    std::size_t dispatch_id = 0;
    for (auto const& [row, counts] : rows)
    {
      ++dispatch_id;
      for (auto const& [task_id, calls] : counts.tasks)
        tasks.append(dispatch_id, task_id, calls);
    }
    tasks.finish();
    auto values = make_data_table(
        "Async value dependencies", presentation::data_table_options{.retain = presentation::retention::none},
        data_column<std::size_t>("task_id"), data_column<std::string>("role"), data_column<std::uint64_t>("node_id"));
    state.output.attach(values, "task_values");
    for (auto const& [task_id, role, node_id] : state.task_values)
      values.append(task_id, role == TaskRegistryGraphRole::Reader ? "read" : "write", node_id);
    values.finish();
  }
#endif
#if UNI20_BACKEND_CUTENSOR
  auto const plans = cutensor::plan_cache_statistics();
  if (plans.hits || plans.misses)
  {
    auto table = make_data_table("cuTENSOR plan cache",
                                 presentation::data_table_options{.retain = presentation::retention::none},
                                 data_column<std::uint64_t>("hits"), data_column<std::uint64_t>("misses"),
                                 data_column<std::uint64_t>("creations"), data_column<std::uint64_t>("evictions"));
    state.output.attach(table, "cutensor_plan_cache");
    table.append(plans.hits, plans.misses, plans.creations, plans.evictions);
    table.finish();
  }
#endif
  state.output.finish();
}

void print_output_error(output_error const& error) noexcept
{
  for (auto const& failure : error.report().failures)
  {
    try
    {
      std::rethrow_exception(failure.exception);
    }
    catch (std::exception const& cause)
    {
      std::fprintf(stderr, "UNI20_DISPATCH_PROFILE could not write %s: %s\n", failure.name.c_str(), cause.what());
    }
    catch (...)
    {
      std::fprintf(stderr, "UNI20_DISPATCH_PROFILE could not write %s\n", failure.name.c_str());
    }
  }
}

void finish_profile() noexcept
{
  std::unique_ptr<collector> completed;
  {
    std::lock_guard lock(profile_mutex());
    completed.reset(std::exchange(active, nullptr));
  }
  finish_profile_observation();
  if (!completed) return;
  try
  {
    if (completed->log)
      completed->log->close();
    else
      write_report(*completed);
  }
  catch (output_error const& error)
  {
    print_output_error(error);
  }
  catch (std::exception const& error)
  {
    std::fprintf(stderr, "UNI20_DISPATCH_PROFILE could not write report: %s\n", error.what());
  }
}

bool start_profile(std::string_view requested)
{
  mode level;
  if (requested == "counts")
    level = mode::counts;
  else if (requested == "caller")
    level = mode::caller;
  else if (requested == "stack")
    level = mode::stack;
  else
    throw std::invalid_argument("expected off, counts, caller, or stack");

#if !UNI20_HAS_STACKTRACE
  if (level != mode::counts) throw std::invalid_argument("caller and stack require C++ stacktrace support");
#endif
  auto state = std::make_unique<collector>(level, output_session{});
  auto const destination = environment("UNI20_DISPATCH_PROFILE_OUTPUT");
  if (destination.empty())
  {
    static std::ios_base::Init streams;
    state->text_policy = presentation::terminal_policy(stderr);
    state->output.stream("stderr", std::shared_ptr<std::ostream>(&std::cerr, [](auto*) {}), output_format::terminal,
                         {.human_policy = state->text_policy});
  }
  else
  {
    auto const separator = destination.find(':');
    auto const format = destination.substr(0, separator);
    if (separator == destination.npos || separator + 1 == destination.size() ||
        (format != "terminal" && format != "named-json" && format != "jsonl"))
      throw std::invalid_argument("UNI20_DISPATCH_PROFILE_OUTPUT expects terminal:path, named-json:path or jsonl:path");
    std::string const path(destination.substr(separator + 1));
    if (format == "jsonl")
      state->log.emplace(path);
    else
    {
      state->grouped_format = format == "terminal" ? output_format::terminal : output_format::named_json;
      state->output.file(path, state->grouped_format);
    }
  }
  if (std::atexit(finish_profile) != 0) throw std::runtime_error("could not register the profile report");
  std::lock_guard lock(profile_mutex());
  active = state.release();
  return true;
}
#endif
} // namespace

bool profile_enabled() noexcept
{
  static bool const enabled = [] {
    auto const requested = environment("UNI20_DISPATCH_PROFILE");
    if (requested.empty() || requested == "off") return false;
#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS
    try
    {
      return start_profile(requested);
    }
    catch (output_error const& error)
    {
      print_output_error(error);
    }
    catch (std::exception const& error)
    {
      std::fprintf(stderr, "UNI20_DISPATCH_PROFILE: %s\n", error.what());
    }
#else
    std::fputs("UNI20_DISPATCH_PROFILE requires UNI20_ENABLE_DISPATCH_DIAGNOSTICS=ON\n", stderr);
#endif
    return false;
  }();
  return enabled;
}

#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS
void record_profile(event const& diagnostic, std::string_view dispatch_path) noexcept
{
  if (!profile_enabled()) return;
  try
  {
    std::lock_guard lock(profile_mutex());
    if (!active || (active->log && !active->log->is_open())) return;
    trace_type trace;
#if UNI20_HAS_STACKTRACE
    if (active->level != mode::counts) trace = std::stacktrace::current();
#endif
    if (active->log)
    {
      write_event(*active, diagnostic, dispatch_path, trace);
      return;
    }
    auto& count = active->samples[{{std::string(dispatch_path), diagnostic.operation,
                                    std::string(diagnostic.selected_backend().value_or("<none>"))},
                                   std::move(trace)}];
    ++count.calls;
#if UNI20_DEBUG_DAG
    if (diagnostic.task)
    {
      auto const& task = *diagnostic.task;
      ++count.tasks[task.task_id];
      for (auto node : task.read_node_ids)
        active->task_values.emplace(task.task_id, TaskRegistryGraphRole::Reader, node);
      for (auto node : task.write_node_ids)
        active->task_values.emplace(task.task_id, TaskRegistryGraphRole::Writer, node);
    }
#endif
  }
  catch (std::exception const& error)
  {
    std::fprintf(stderr, "UNI20_DISPATCH_PROFILE could not record dispatch: %s\n", error.what());
  }
}
#endif

} // namespace uni20::linalg::dispatch_diagnostics::detail
