#include <uni20/common/performance_measurements.hpp>
#include <uni20/linalg/dispatch.hpp>
#include <uni20/linalg/ops/contract.hpp>
#include <uni20/tensor/tensor.hpp>

#include <array>
#include <csignal>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <memory>
#include <string_view>
#include <sys/resource.h>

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

struct labeled_leaf : leaf
{
    static inline std::string_view name;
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

// Leave room for one byte of the second record, then allow writes again
// before the next dispatch and normal shutdown.
int exercise_short_write(char const* path)
{
  int value = 0;
  dispatch_kernel(backend{}, leaf{}, value);
  rlimit original{};
  if (::getrlimit(RLIMIT_FSIZE, &original) != 0 || std::signal(SIGXFSZ, SIG_IGN) == SIG_ERR) return 1;
  auto limit = original;
  limit.rlim_cur = std::filesystem::file_size(path) + 1;
  if (::setrlimit(RLIMIT_FSIZE, &limit) != 0) return 1;
  dispatch_kernel(backend{}, leaf{}, value);
  if (::setrlimit(RLIMIT_FSIZE, &original) != 0) return 1;
  dispatch_kernel(backend{}, leaf{}, value);
  return value == 3 ? 0 : 1;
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

// Bind the public operation directly so that its enclosing frames include the
// real precision lowering and measurement wrappers before this application site.
[[gnu::noinline]] double evaluate_profile_contraction()
{
  using matrix = uni20::DenseMatrix<double>;
  matrix input(1, 1), output(1, 1);
  input[0, 0] = 2;
  std::array<std::pair<std::size_t, std::size_t>, 1> const axes{{{1, 0}}};
  auto operation = &contract<CpuReferenceBackend, matrix&, matrix, matrix, 1>;
  uni20::performance::NoMeasurements measurements;
  uni20::performance::measure_duration(measurements, 0,
                                       std::bind_front(operation, CpuReferenceBackend{}, std::ref(output), 1.,
                                                       std::cref(input), std::cref(input), axes, 0., std::nullopt));
  return output[0, 0];
}
} // namespace

int main(int argc, char** argv)
{
  using namespace uni20::linalg;
  if (argc == 3 && std::string_view(argv[1]) == "--short-write") return exercise_short_write(argv[2]);
  if (argc > 2 && std::string_view(argv[1]) == "--stack-labels")
  {
    int value = 0;
    for (int i = 2; i < argc; ++i)
    {
      labeled_leaf::name = argv[i];
      dispatch_kernel(backend{}, labeled_leaf{}, value);
    }
    return value == argc - 2 ? 0 : 1;
  }
  if (argc == 2 && std::string_view(argv[1]) == "--public-contraction")
  {
    if (evaluate_profile_contraction() != 4.) return 1;
    return 0;
  }
  int value = 0;
  tracer::get_formatting_options().set_errors_abort(false);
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
  else if (argc == 2 && std::string_view(argv[1]) == "--wait-after-dispatch")
  {
    // Repeated dispatches from one call site exercise first-use stack definitions.
    while (value < 34) dispatch_kernel(backend{}, leaf{}, value);
    std::puts("ready");
    std::fflush(stdout);
    std::getchar();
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
