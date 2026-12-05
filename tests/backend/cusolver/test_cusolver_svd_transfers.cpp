#include <uni20/async/debug_cuda_scheduler.hpp>
#include <uni20/linalg/async/svd.hpp>

#include <gtest/gtest.h>

namespace
{
struct HostTransfers
{
    std::size_t download = 0;
    std::size_t upload = 0;

    void observe(std::size_t bytes, cudaMemcpyKind kind)
    {
      if (kind == cudaMemcpyDeviceToHost) download += bytes;
      if (kind == cudaMemcpyHostToDevice) upload += bytes;
    }
};
thread_local HostTransfers transfers;
} // namespace

extern "C"
{
  cudaError_t __real_cudaMemcpy(void*, void const*, std::size_t, cudaMemcpyKind);
  cudaError_t __wrap_cudaMemcpy(void* dst, void const* src, std::size_t bytes, cudaMemcpyKind kind)
  {
    transfers.observe(bytes, kind);
    return __real_cudaMemcpy(dst, src, bytes, kind);
  }
  cudaError_t __real_cudaMemcpyAsync(void*, void const*, std::size_t, cudaMemcpyKind, cudaStream_t);
  cudaError_t __wrap_cudaMemcpyAsync(void* dst, void const* src, std::size_t bytes, cudaMemcpyKind kind,
                                     cudaStream_t stream)
  {
    transfers.observe(bytes, kind);
    return __real_cudaMemcpyAsync(dst, src, bytes, kind, stream);
  }
}

TEST(CusolverSvdTransfers, OnlySolverStatusCrossesTheHostBoundary)
{
  using namespace uni20;
  int devices{};
  if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) GTEST_SKIP() << "CUDA device unavailable";
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  async::DebugCudaScheduler scheduler;
  async::ScopedScheduler scoped(&scheduler);
  for (bool wide : {false, true})
  {
    DenseMatrix<cdouble> input(wide ? 3 : 5, wide ? 5 : 3);
    input[0, 0] = cdouble(2, 3);
    auto const device = to_device(input, 0);
    transfers = {};
    auto left = linalg::svd_left(device);
    EXPECT_EQ(transfers.upload, 0u);
    EXPECT_LE(transfers.download, sizeof(int));
    transfers = {};
    auto right = linalg::svd_right(device);
    EXPECT_EQ(transfers.upload, 0u);
    EXPECT_LE(transfers.download, sizeof(int));

    async::Async<CudaMatrix<cdouble>> async_input = to_device(input, 0);
    transfers = {};
    auto async_left = linalg::svd_left(async_input);
    (void)async_left.left_singular_vectors.get_wait(scheduler);
    EXPECT_EQ(transfers.upload, 0u);
    EXPECT_LE(transfers.download, sizeof(int));
    transfers = {};
    auto async_right = linalg::svd_right(std::move(async_input));
    (void)async_right.right_singular_vectors_adjoint.get_wait(scheduler);
    EXPECT_EQ(transfers.upload, 0u);
    EXPECT_LE(transfers.download, sizeof(int));
  }
}
