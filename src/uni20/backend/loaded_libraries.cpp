#include "loaded_libraries.hpp"

#include <dlfcn.h>
#include <fmt/format.h>
#include <uni20/config.hpp>
#include <utility>

// Strong references, including a call to BLAS_Version(), would retain
// otherwise unused providers even with --as-needed.
extern "C" char const* TBB_runtime_version() __attribute__((weak));

#if UNI20_BACKEND_BLAS
#include <uni20/backend/blas/reference/reference_blas.hpp>
extern "C" decltype(uni20::blas::detail::dgemm_) dgemm_ __attribute__((weak));
#if defined(UNI20_BLAS_VENDOR_OPENBLAS)
extern "C" char* openblas_get_config() __attribute__((weak));
#elif defined(UNI20_BLAS_VENDOR_MKL)
extern "C" void MKL_Get_Version_String(char*, int) __attribute__((weak));
#else
extern "C" char const* bli_info_get_version_str() __attribute__((weak));
#endif
#endif

#if UNI20_BACKEND_CUDA
#include <cuda_runtime_api.h>
#pragma weak cudaRuntimeGetVersion
#endif
#if UNI20_BACKEND_CUBLAS
#include <cublas_v2.h>
#pragma weak cublasGetProperty
#endif
#if UNI20_BACKEND_CUSOLVER
#include <cusolver_common.h>
#pragma weak cusolverGetProperty
#endif
#if UNI20_BACKEND_CUTENSOR
#include <cutensor.h>
#pragma weak cutensorGetVersion
#endif

namespace uni20::backend
{
namespace
{
std::string library_path(auto* address)
{
  static int const anchor = 0;
  Dl_info library{}, self{};
  if (!dladdr(reinterpret_cast<void const*>(address), &library) || !library.dli_fname) return "(unknown)";
  // A static provider lives in the image containing this collector.
  if (dladdr(&anchor, &self) && library.dli_fbase == self.dli_fbase) return "(static)";
  return library.dli_fname;
}

#if UNI20_BACKEND_CUBLAS || UNI20_BACKEND_CUSOLVER
std::string property_version(auto get_property)
{
  int major, minor, patch;
  if (get_property(MAJOR_VERSION, &major) || get_property(MINOR_VERSION, &minor) || get_property(PATCH_LEVEL, &patch))
    return {};
  return fmt::format("{}.{}.{}", major, minor, patch);
}
#endif
} // namespace

std::vector<presentation::loaded_library> loaded_libraries()
{
  std::vector<presentation::loaded_library> result;
  if (TBB_runtime_version)
  {
    auto const* version = TBB_runtime_version();
    result.push_back({"tbb", "oneTBB", library_path(version), version});
  }
#if UNI20_BACKEND_BLAS
  if (dgemm_)
  {
    auto path = library_path(dgemm_);
    std::string version;
#if defined(UNI20_BLAS_VENDOR_OPENBLAS)
    if (openblas_get_config) version = openblas_get_config();
#elif defined(UNI20_BLAS_VENDOR_MKL)
    if (MKL_Get_Version_String)
    {
      char buffer[198]{};
      MKL_Get_Version_String(buffer, sizeof(buffer));
      version = buffer;
    }
#else
    // A process can also have an unrelated BLIS alongside a generic BLAS.
    if (bli_info_get_version_str && library_path(bli_info_get_version_str) == path)
      version = bli_info_get_version_str();
#endif
    result.push_back({"blas", UNI20_BLAS_VENDOR, std::move(path), std::move(version)});
  }
#endif
#if UNI20_BACKEND_CUDA
  if (cudaRuntimeGetVersion)
  {
    std::string release;
#if CUDART_VERSION >= 12000
    // Earlier runtimes can initialize CUDA even for a version query.
    int version;
    if (cudaRuntimeGetVersion(&version) == cudaSuccess)
      release = fmt::format("{}.{}", version / 1000, version % 1000 / 10);
#endif
    result.push_back({"cudart", "CUDA runtime", library_path(cudaRuntimeGetVersion), std::move(release)});
  }
#endif
#if UNI20_BACKEND_CUBLAS
  if (cublasGetProperty)
    result.push_back({"cublas", "cuBLAS", library_path(cublasGetProperty), property_version(cublasGetProperty)});
#endif
#if UNI20_BACKEND_CUSOLVER
  if (cusolverGetProperty)
    result.push_back(
        {"cusolver", "cuSOLVER", library_path(cusolverGetProperty), property_version(cusolverGetProperty)});
#endif
#if UNI20_BACKEND_CUTENSOR
  if (cutensorGetVersion)
  {
    auto const version = cutensorGetVersion();
    result.push_back({"cutensor", "cuTENSOR", library_path(cutensorGetVersion),
                      fmt::format("{}.{}.{}", version / 10000, version / 100 % 100, version % 100)});
  }
#endif
  return result;
}
} // namespace uni20::backend
