#include <iostream>
#include <string_view>
#include <version>

#ifdef UNI20_FRAME_PROBE_WITH_TBB
#include <uni20/config.hpp>
#elif defined(__cpp_lib_stacktrace) && __cpp_lib_stacktrace >= 202011L
#define UNI20_HAS_STACKTRACE 1
#else
#define UNI20_HAS_STACKTRACE 0
#endif

#if UNI20_HAS_STACKTRACE
#include <stacktrace>
#elif (defined(__APPLE__) || defined(__linux__)) && __has_include(<dlfcn.h>)
#include <array>
#include <dlfcn.h>
#define UNI20_FRAME_PROBE_NATIVE 1
#endif

#if UNI20_HAS_STACKTRACE || defined(UNI20_FRAME_PROBE_NATIVE)
#include <cstddef>
#include <optional>
#ifdef UNI20_FRAME_PROBE_WITH_TBB
#include <oneapi/tbb/task_arena.h>
#include <oneapi/tbb/task_group.h>
#include <thread>
#endif

namespace frame_probe
{
#ifdef UNI20_FRAME_PROBE_NATIVE
using Backtrace = int (*)(void**, int);
#endif

[[gnu::noinline, gnu::visibility("default")]] std::optional<std::size_t> stacktrace_probe_marker()
{
  std::optional<std::size_t> marker;
  auto record_marker = [&](std::size_t index, std::string_view symbol) {
    if (!marker && symbol.find("stacktrace_probe_marker") != std::string_view::npos) marker = index;
  };

#if UNI20_HAS_STACKTRACE
  auto const trace = std::stacktrace::current();
  std::cout << "frames captured: " << trace.size() << "\nframe\tsymbol\tfile\tline\n";
  for (std::size_t i = 0; i < trace.size(); ++i)
  {
    auto const symbol = trace[i].description();
    auto const file = trace[i].source_file();
    std::cout << i << '\t' << (symbol.empty() ? "<unknown>" : symbol) << '\t' << (file.empty() ? "<unknown>" : file)
              << '\t' << trace[i].source_line() << '\n';
    record_marker(i, symbol);
  }
#else
  // Some libc configurations have dladdr but supply backtrace only in an optional library.
  auto backtrace = reinterpret_cast<Backtrace>(::dlsym(RTLD_DEFAULT, "backtrace"));
  if (!backtrace)
  {
    std::cout << "native backtrace unavailable at runtime\n";
    return marker;
  }

  constexpr int capacity = 256;
  std::array<void*, capacity> addresses;
  int const count = backtrace(addresses.data(), capacity);
  std::cout << "frames captured: " << count << (count == capacity ? " (capture limit reached)" : "")
            << "\nframe\tpc\tsymbol\timage\timage_base\tfile\tline\n";
  for (int i = 0; i < count; ++i)
  {
    Dl_info info{};
    void* pc = addresses[i];
    bool const resolved = ::dladdr(pc, &info) != 0;
    std::string_view const symbol = resolved && info.dli_sname ? info.dli_sname : "<unknown>";
    std::cout << i << '\t' << pc << '\t' << symbol << '\t'
              << (resolved && info.dli_fname ? info.dli_fname : "<unknown>") << '\t';
    if (resolved && info.dli_fbase)
      std::cout << info.dli_fbase;
    else
      std::cout << "<unknown>";
    std::cout << "\t<unknown>\t0\n";
    record_marker(i, symbol);
  }
#endif
  return marker;
}

[[gnu::noinline, gnu::visibility("default")]] void application_callsite(std::string_view context)
{
  std::cout << context << '\n';
  if (auto marker = stacktrace_probe_marker())
    std::cout << "named marker at frame " << *marker << '\n';
  else
    std::cout << "named marker unavailable\n";
}
} // namespace frame_probe
#endif

int main()
{
#if UNI20_HAS_STACKTRACE || defined(UNI20_FRAME_PROBE_NATIVE)
#if UNI20_HAS_STACKTRACE
  std::cout << "capture method: std::stacktrace\n";
#else
  std::cout << "std::stacktrace unavailable in this build. Using native backtrace and dladdr\n";
#endif
  frame_probe::application_callsite("application thread");
#ifdef UNI20_FRAME_PROBE_WITH_TBB
  auto const application = std::this_thread::get_id();
  oneapi::tbb::task_arena arena(1, 0);
  oneapi::tbb::task_group group;
  arena.enqueue(group.defer([application] {
    frame_probe::application_callsite(std::this_thread::get_id() == application ? "application thread in oneTBB"
                                                                                : "oneTBB worker thread");
  }));
  group.wait();
#endif
#else
  std::cout << "std::stacktrace and native stack capture unavailable in this build\n";
#endif
}
