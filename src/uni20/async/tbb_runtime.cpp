#include <oneapi/tbb/version.h>
#if defined(UNI20_LINK_TBBMALLOC)
#include <oneapi/tbb/scalable_allocator.h>
#endif

#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>

namespace
{
struct CheckTbbRuntime
{
    CheckTbbRuntime()
    {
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
