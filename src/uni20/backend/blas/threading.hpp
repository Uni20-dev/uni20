#pragma once

#include <cstdint>
#include <uni20/config.hpp>
#include <utility>

#if UNI20_BACKEND_MKL
#include <oneapi/tbb/task_arena.h>
#endif

namespace uni20::blas
{
/// \brief Thread budget for a synchronous BLAS call.
/// \pre Set exclusive_arena only inside an explicitly entered oneTBB arena owned exclusively by the caller.
struct CallOptions
{
    bool exclusive_arena = false;
    /// Minimum matrix entries (level 2) or scalar products (level 3) for parallel execution.
    std::uint64_t parallel_threshold = 16 * 1024 * 1024;
};

namespace detail
{
#if UNI20_BACKEND_BLIS || UNI20_BACKEND_OPENBLAS
void initialize_blas_threads();
#endif
#if UNI20_BACKEND_OPENBLAS
/// \brief Return whether concurrent small SGEMM calls with both operands transposed can corrupt memory.
/// \details OpenBLAS 0.3.32 made an index table in its AVX-512 kernel static, so threads with
///          different output strides overwrite each other's table.
///          https://github.com/OpenMathLib/OpenBLAS/issues/6464
/// \todo Add the upper version bound when a release contains the fix. Version 0.3.34 is still affected.
bool sgemm_tt_has_race();
#endif
#if UNI20_BACKEND_MKL
int set_mkl_local_threads(int threads);
#endif

#if UNI20_BACKEND_BLIS || UNI20_BACKEND_MKL
int current_arena_thread_limit();
inline int call_threads(CallOptions options, blas_int m, blas_int n, blas_int k = 1)
{
  if (!options.exclusive_arena || m <= 0 || n <= 0 || k <= 0) return 1;
  // This is a scheduling estimate. Floating-point multiplication avoids integer overflow.
  double const work = static_cast<double>(m) * static_cast<double>(n) * static_cast<double>(k);
  return work >= static_cast<double>(options.parallel_threshold) ? current_arena_thread_limit() : 1;
}
#else
inline constexpr int call_threads(CallOptions, blas_int, blas_int, blas_int = 1) noexcept { return 1; }
#endif

template <typename Function, typename... Args>
decltype(auto) provider_call([[maybe_unused]] int threads, Function function, Args&&... args)
{
#if UNI20_BACKEND_MKL
  return oneapi::tbb::this_task_arena::isolate([&]() -> decltype(auto) {
    auto previous = set_mkl_local_threads(threads);
    struct Restore
    {
        int previous;
        ~Restore() { set_mkl_local_threads(previous); }
    } restore{previous};
    return function(std::forward<Args>(args)...);
  });
#else
#if UNI20_BACKEND_BLIS || UNI20_BACKEND_OPENBLAS
  initialize_blas_threads();
#endif
  return function(std::forward<Args>(args)...);
#endif
}

template <typename Function, typename... Args> decltype(auto) serial_provider_call(Function function, Args&&... args)
{
  return provider_call(1, function, std::forward<Args>(args)...);
}
} // namespace detail
} // namespace uni20::blas
