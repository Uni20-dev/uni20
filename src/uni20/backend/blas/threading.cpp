#include "threading.hpp"

#if UNI20_BACKEND_OPENBLAS
#include <uni20/backend/blas/openblas/backend_openblas.hpp>
#endif
#if UNI20_BACKEND_MKL
#include <mkl_service.h>
#endif

#if UNI20_BACKEND_BLIS || UNI20_BACKEND_MKL
#include <algorithm>
#include <oneapi/tbb/global_control.h>
#include <oneapi/tbb/task_arena.h>
#endif

namespace uni20::blas::detail
{
#if UNI20_BACKEND_OPENBLAS
void initialize_openblas_threads()
{
  [[maybe_unused]] static bool const configured = [] {
    openblas::set_num_threads(1);
    return true;
  }();
}

namespace
{
// Initialize before main. The function-local guard also covers numerical
// calls from another translation unit's dynamic initializer.
[[maybe_unused]] int const startup = (initialize_openblas_threads(), 0);
} // namespace
#endif

#if UNI20_BACKEND_BLIS || UNI20_BACKEND_MKL
int current_arena_thread_limit()
{
  namespace tbb = oneapi::tbb;
  if (tbb::this_task_arena::current_thread_index() == tbb::task_arena::not_initialized) return 1;
  auto const arena = static_cast<std::size_t>(tbb::this_task_arena::max_concurrency());
  auto const global = tbb::global_control::active_value(tbb::global_control::max_allowed_parallelism);
  return static_cast<int>(std::min(arena, global));
}
#endif

#if UNI20_BACKEND_MKL
int set_mkl_local_threads(int threads) { return mkl_set_num_threads_local(threads); }
#endif
} // namespace uni20::blas::detail
