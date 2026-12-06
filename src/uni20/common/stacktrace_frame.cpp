#include "stacktrace_frame.hpp"

namespace uni20::diagnostics
{
namespace
{
bool is_itanium_symbol(std::string_view signature) noexcept
{
  return signature.starts_with("_Z") || signature.starts_with("__Z");
}
} // namespace

// A demangled function can have a templated return type and parameters from
// completely different namespaces. Classify the callable itself.
std::string stacktrace_function_name(std::string_view signature)
{
  // Some unwinders return an unresolved Itanium symbol for constrained templates.
  if (is_itanium_symbol(signature)) return {};

  std::string name;
  std::size_t depth = 0;
  for (std::size_t i = 0; i < signature.size(); ++i)
  {
    char const c = signature[i];
    if (!depth && name.ends_with("operator") && signature.substr(i).starts_with("()"))
    {
      name += "()";
      ++i;
    }
    else if (!depth && c == '<' && (name.ends_with("operator") || name.ends_with("operator<")))
      name += c;
    else if (c == '<')
      ++depth;
    else if (depth != 0)
      depth -= (c == '>');
    else if (c == ' ')
      name.clear(); // Discard a return type.
    else if (signature.substr(i).starts_with("(anonymous namespace)"))
    {
      name += "(anonymous namespace)";
      i += std::string_view("(anonymous namespace)").size() - 1;
    }
    else if (signature.substr(i).starts_with("decltype(auto)"))
      i += std::string_view("decltype(auto)").size() - 1;
    else if (c == '(')
      break;
    else
      name += c;
  }
  return name;
}

bool is_stacktrace_coroutine_body(std::string_view signature) noexcept
{
  if (signature.contains(" [clone .actor]") || signature.contains(" [clone .resume]")) return true;
  if (!is_itanium_symbol(signature)) return false;
  // A compiler may attach further suffixes to the raw resume entry, e.g. .actor.cold or .resume.llvm.N.
  return signature.ends_with(".actor") || signature.contains(".actor.") || signature.ends_with(".resume") ||
         signature.contains(".resume.");
}

bool is_stacktrace_execution_boundary(std::string_view name, std::string_view file) noexcept
{
  // Stop at the actual resume/worker entry. Scheduling wrappers on the submission stack
  // can still lead outward to the application that submitted the work.
  if ((name.starts_with("std::") && name.ends_with("::coroutine_handle::resume")) ||
      (name == "resume" && file.contains("/include/c++/") &&
       (file.ends_with("/coroutine") || file.ends_with("/__coroutine/coroutine_handle.h"))) ||
      name == "uni20::async::TaskPromiseBase::resume_and_track" || name == "uni20::async::BasicTask::resume" ||
      name == "uni20::async::DebugScheduler::resume_task" || name == "uni20::async::DebugScheduler::run" ||
      name == "uni20::async::DebugScheduler::run_all" || name.starts_with("tbb::detail::r1::task_dispatcher::") ||
      name.starts_with("tbb::detail::r1::market::process"))
    return true;

  return name == "_start" || name == "__libc_start_main" || name == "__libc_start_main_impl" ||
         name == "__libc_start_call_main" || name == "_pthread_start" || name.starts_with("dyld4::start") ||
         (name == "start_thread" && (file.empty() || file.ends_with("/nptl/pthread_create.c"))) ||
         ((name == "thread_start" || name == "start_wqthread") &&
          (file.empty() || file.ends_with(".s") || file.ends_with(".S"))) ||
         (name == "start" && file.ends_with("/dyldMain.cpp")) || file.ends_with("/libc_start_call_main.h") ||
         file.ends_with("/csu/libc-start.c");
}

bool is_stacktrace_runtime_frame(std::string_view name, std::string_view file) noexcept
{
  // Installed user and Uni20 algorithm headers can also be under /usr/include.
  if (file.contains("/include/c++/") || file.contains("/oneapi/tbb/") || file.contains("/uni20/async/") ||
      file.contains("/uni20/common/stacktrace_frame.") || file.ends_with("/uni20/linalg/dispatch_profile.cpp") ||
      file.ends_with("/uni20/linalg/dispatch_diagnostics.cpp") ||
      file.ends_with("/uni20/linalg/dispatch_diagnostics.hpp"))
    return true;

  constexpr std::string_view anonymous_scope = "(anonymous namespace)::";
  if (name.starts_with(anonymous_scope)) name.remove_prefix(anonymous_scope.size());
  return name.starts_with("std::") || name.starts_with("__") || name.starts_with("tbb::") ||
         name.starts_with("oneapi::tbb::") || name.starts_with("uni20::async::") ||
         name.starts_with("uni20::TaskRegistry") || name.starts_with("TaskRegistryImpl::") ||
         name.starts_with("uni20::linalg::dispatch_diagnostics::") || name.starts_with("uni20::run_context::") ||
         is_stacktrace_execution_boundary(name, file);
}
} // namespace uni20::diagnostics
