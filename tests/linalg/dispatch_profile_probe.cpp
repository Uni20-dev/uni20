#include <uni20/linalg/dispatch.hpp>

#include <cstdio>
#include <memory>
#include <string_view>

namespace
{
using namespace uni20::linalg;

struct outer
{
    static constexpr std::string_view name = "outer";
};

struct leaf
{
    static constexpr std::string_view name = "leaf";
};

struct backend
{
    static constexpr std::string_view name = "probe";
};

[[maybe_unused]] consteval auto kernel_accepts_types(backend, leaf, int&) { return kernel_types_maybe; }
[[maybe_unused]] consteval auto kernel_accepts_types(backend, outer, int&) { return kernel_types_yes; }

KernelAttempt try_kernel(backend, leaf, int& value)
{
  if (value < 0) return KernelAttempt::unsupported_instance;
  ++value;
  return KernelAttempt::success;
}

KernelAttempt try_kernel(backend selector, outer, int& value)
{
  dispatch_kernel(selector, leaf{}, value);
  return KernelAttempt::success;
}
// A registered observer can own an object that uses Uni20 during destruction.
struct dispatch_on_release
{
    ~dispatch_on_release()
    {
      int value = 0;
      dispatch_kernel(backend{}, leaf{}, value);
    }
};
} // namespace

int main(int argc, char** argv)
{
  using namespace uni20::linalg;
  int value = 0;
  trace::get_formatting_options().set_errors_abort(false);
#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS
  int observations = 0;
#endif
  {
#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS
    dispatch_diagnostics::scoped_sink observer([&](dispatch_diagnostics::event const&) { ++observations; });
#endif
    dispatch_kernel(backend{}, outer{}, value);
  }
  dispatch_kernel(backend{}, outer{}, value);

  int invalid = -1;
  try
  {
    dispatch_kernel(backend{}, leaf{}, invalid);
    return 1;
  }
  catch (KernelDispatchError const&)
  {}

  if (argc == 2 && std::string_view(argv[1]) == "--observer-teardown")
  {
    dispatch_diagnostics::set_sink([keep = std::make_shared<dispatch_on_release>()](auto const&) {});
    dispatch_diagnostics::set_sink([keep = std::make_shared<dispatch_on_release>()](auto const&) {});
  }
  else if (argc == 2)
  {
    auto* scientific = std::fopen(argv[1], "wx");
    if (!scientific) return 1;
    std::fprintf(scientific, "%d\n", value);
    if (std::fclose(scientific)) return 1;
  }
  std::printf("%d\n", value);
#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS
  if (observations != 2) return 1;
#endif
  return 0;
}
