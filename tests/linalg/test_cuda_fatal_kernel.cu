// The death tests exercise a real device assertion in release builds as well.
#undef NDEBUG
#include <cassert>
#include <cuda_runtime.h>
#include <uni20/common/debug_checks.hpp>

namespace
{
__global__ void assert_on_device(bool fail) { assert(!fail); }

__host__ __device__ constexpr int checked_extent(int n) noexcept
{
  DEBUG_PRECONDITION(n > 0, n);
  DEBUG_CHECK(n != 0);
  DEBUG_CHECK_EQUAL(n, 1);
  DEBUG_PRECONDITION_EQUAL(n, 1, n);
  return n;
}

static_assert(checked_extent(1) == 1);

__global__ void check_on_device(int n) { (void)checked_extent(n); }
} // namespace

cudaError_t launch_fatal_test_kernel(cudaStream_t stream, bool fail, unsigned threads)
{
  assert_on_device<<<1, threads, 0, stream>>>(fail);
  return cudaGetLastError();
}

cudaError_t launch_debug_precondition_test_kernel()
{
  check_on_device<<<1, 1>>>(0);
  return cudaGetLastError();
}
