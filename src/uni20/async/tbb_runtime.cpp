#include <oneapi/tbb/version.h>
#if defined(UNI20_TBB_PROFILE_CONTEXT)
#include "task_activation.hpp"
#include <oneapi/tbb/enumerable_thread_specific.h>
#endif
#if defined(UNI20_LINK_TBBMALLOC)
#include <oneapi/tbb/scalable_allocator.h>
#endif

#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>

namespace
{
#if defined(UNI20_TBB_PROFILE_CONTEXT)
uni20::async::detail::TaskActivation& tbb_activation() noexcept
{
  using Slot = uni20::async::detail::TaskActivation;
  // Profilers can observe work from static destructors. Keep this process-wide
  // storage valid until the runtime has finished executing every application thread.
  static auto* const slots =
      new oneapi::tbb::enumerable_thread_specific<Slot, oneapi::tbb::cache_aligned_allocator<Slot>,
                                                  oneapi::tbb::ets_suspend_aware>;
  // local() also attaches a new application thread to oneTBB. A scope opened
  // before the first parallel operation must find its original slot on return.
  return slots->local();
}
#endif

struct CheckTbbRuntime
{
    CheckTbbRuntime()
    {
#if defined(UNI20_TBB_PROFILE_CONTEXT)
      uni20::async::detail::scheduler_activation.store(tbb_activation, std::memory_order_release);
#endif
      int const loaded = TBB_runtime_interface_version();
      if (loaded < TBB_INTERFACE_VERSION)
      {
        Dl_info library{};
        // oneTBB returns a version string located inside the loaded runtime.
        bool const found = dladdr(TBB_runtime_version(), &library) != 0;
        std::fprintf(stderr, "Uni20 requires oneTBB interface %d or newer, but loaded interface %d from %s\n",
                     TBB_INTERFACE_VERSION, loaded, found ? library.dli_fname : "(unknown library)");
        std::abort();
      }
#if defined(UNI20_LINK_TBBMALLOC)
      // A strong reference keeps the matching allocator loaded even with --as-needed.
      scalable_free(nullptr);
#endif
    }
};

CheckTbbRuntime const check_tbb_runtime;
} // namespace
