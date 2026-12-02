#include "threading.hpp"

#if UNI20_BACKEND_OPENBLAS
#include <cstdlib>
#include <stdexcept>
#include <string_view>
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
namespace
{
bool configure_openblas()
{
  openblas::set_num_threads(1);
  if (openblas::parallel_mode() != openblas::ParallelMode::openmp) return true;
  auto const* env = std::getenv("OMP_NUM_THREADS");
  return env && std::string_view(env) == "1";
}

bool openblas_configured()
{
  static bool const configured = configure_openblas();
  return configured;
}

// Initialize before main when linked, including when the first use is LAPACK.
// Calling the same accessor below also handles cross-TU initialization order.
[[maybe_unused]] bool const startup = openblas_configured();
} // namespace

void initialize_openblas_threads()
{
  if (!openblas_configured()) throw std::runtime_error("OpenMP OpenBLAS requires OMP_NUM_THREADS=1 at process startup");
}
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
