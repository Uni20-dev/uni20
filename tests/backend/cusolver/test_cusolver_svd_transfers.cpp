#include <uni20/linalg/ops/svd.hpp>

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
  cudaError_t __real_cudaMemcpy2D(void*, std::size_t, void const*, std::size_t, std::size_t, std::size_t,
                                  cudaMemcpyKind);
  cudaError_t __wrap_cudaMemcpy2D(void* dst, std::size_t dst_pitch, void const* src, std::size_t src_pitch,
                                  std::size_t width, std::size_t height, cudaMemcpyKind kind)
  {
    transfers.observe(width * height, kind);
    return __real_cudaMemcpy2D(dst, dst_pitch, src, src_pitch, width, height, kind);
  }
  cudaError_t __real_cudaMemcpy2DAsync(void*, std::size_t, void const*, std::size_t, std::size_t, std::size_t,
                                       cudaMemcpyKind, cudaStream_t);
  cudaError_t __wrap_cudaMemcpy2DAsync(void* dst, std::size_t dst_pitch, void const* src, std::size_t src_pitch,
                                       std::size_t width, std::size_t height, cudaMemcpyKind kind, cudaStream_t stream)
  {
    transfers.observe(width * height, kind);
    return __real_cudaMemcpy2DAsync(dst, dst_pitch, src, src_pitch, width, height, kind, stream);
  }
}

TEST(CusolverSvdTransfers, OnlySolverStatusCrossesTheHostBoundary)
{
  using namespace uni20;
  int devices{};
  if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) GTEST_SKIP() << "CUDA device unavailable";
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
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
  }
}

TEST(CusolverSvdTransfers, OnlySolverStatusCrossesTheHostBoundaryWithJacobi)
{
  using namespace uni20;
  int devices{};
  if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) GTEST_SKIP() << "CUDA device unavailable";
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  auto const jacobi = linalg::SvdDriver::Jacobi;
  auto const reduced = linalg::SvdVectorExtent::Reduced;
  auto expect_status_only = [](auto const& call) {
    transfers = {};
    auto const result = call();
    EXPECT_EQ(transfers.upload, 0u);
    EXPECT_LE(transfers.download, sizeof(int));
  };
  for (bool wide : {false, true})
  {
    DenseMatrix<cdouble> input(wide ? 3 : 5, wide ? 5 : 3);
    input[0, 0] = cdouble(2, 3);
    auto const device = to_device(input, 0);
    expect_status_only([&] { return linalg::svd(device, {.driver = jacobi}); });
    expect_status_only([&] { return linalg::svd_left(device, reduced, jacobi); });
    expect_status_only([&] { return linalg::svd_right(device, reduced, jacobi); });
  }
}
