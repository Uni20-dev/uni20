#pragma once

#include <uni20/common/stacktrace_frame.hpp>

#include <span>

namespace uni20::async::detail
{
/// \brief Select a task event's application frame, walking from the capture outwards.
inline diagnostics::stacktrace_frame const* select_task_frame(std::span<diagnostics::stacktrace_frame const> frames,
                                                              bool task_creation)
{
  bool skip_coroutine_factory = false;
  for (auto const& frame : frames)
  {
    auto const name = diagnostics::stacktrace_function_name(frame.function);
    bool const has_line = !frame.file.empty() && frame.line != 0;
    // A bare main symbol places the event somewhere in this process. Its caller is process startup.
    if (name == "main") return has_line ? &frame : nullptr;
    if (diagnostics::is_stacktrace_execution_boundary(name, frame.file)) break;

    bool const internal = diagnostics::is_stacktrace_runtime_frame(name, frame.file);
    bool const identifiable = !name.empty() || has_line;
    // The resume entry executes the task. Older frames belong to whoever ran it,
    // even if the scheduler's resume wrappers have all been inlined.
    if (diagnostics::is_stacktrace_coroutine_body(frame.function)) return !internal && identifiable ? &frame : nullptr;

    if (task_creation && (name == "get_return_object" || name.ends_with("::get_return_object")))
    {
      // With line information the next frame commonly identifies the coroutine definition.
      // Its caller is the creation site. A fully inlined promise supplies no such landmark.
      skip_coroutine_factory = true;
      continue;
    }
    if (skip_coroutine_factory)
    {
      skip_coroutine_factory = false;
      // Without line information the factory may have been inlined. Keep an enclosing
      // application symbol rather than skipping it in search of a more distant name.
      if (has_line || internal) continue;
    }
    if (internal || !identifiable) continue;
    return &frame;
  }
  return nullptr;
}
} // namespace uni20::async::detail
