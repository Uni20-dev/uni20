// The death tests exercise a real device assertion in release builds as well.
#undef NDEBUG
#include <cassert>
#include <cuda_runtime.h>

namespace
{
__global__ void assert_on_device(bool fail) { assert(!fail); }
} // namespace

cudaError_t launch_fatal_test_kernel(cudaStream_t stream, bool fail, unsigned threads)
{
  assert_on_device<<<1, threads, 0, stream>>>(fail);
  return cudaGetLastError();
}
