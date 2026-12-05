// This translation unit uses the public async-copy header independently of the work-matrix copy.
#include <uni20/linalg/async/copy.hpp>

#include <uni20/async/debug_cuda_scheduler.hpp>
#include <gtest/gtest.h>

namespace
{
using namespace uni20;

async::AsyncTask mark_progress(bool& ran)
{
  ran = true;
  co_return;
}

TEST(CudaAsyncPeerCopy, LayoutChangeSuspendsWhileDestinationStreamIsHeld)
{
  int count{};
  auto const status = cudaGetDeviceCount(&count);
  if (status == cudaErrorNoDevice || (status == cudaSuccess && count < 2)) GTEST_SKIP() << "requires two CUDA devices";
  ASSERT_EQ(status, cudaSuccess) << cudaGetErrorString(status);
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0, 1}, .streams_per_device = 1});
  auto& destination = runtime.device_resources(0);
  async::DebugCudaScheduler scheduler(destination.device());
  async::ScopedScheduler scoped(&scheduler);

  DenseMatrix<double> host(2, 3);
  for (index_type i = 0; i < 2; ++i)
    for (index_type j = 0; j < 3; ++j) host[i, j] = 1 + 10 * i + j;
  async::Async<CudaTensor<double, 2>> input = to_device(host, 1);
  using Output = CudaTensor<double, 2, RowMajor>;
  async::Async<Output> output = Output(destination, 2, 3);

  auto held = destination.streams().acquire();
  copy(output, input);
  auto result = output.read();
  bool ran = false;
  async::schedule(mark_progress(ran));
  scheduler.run_all(async::ExternalWaitPolicy::allow);
  EXPECT_TRUE(ran);
  EXPECT_FALSE(result.await_ready());
  EXPECT_GT(scheduler.external_waits(), 0U);

  held = {};
  auto const& device_result = result.get_wait(scheduler);
  EXPECT_EQ(device_result.storage().device().ordinal(), 0);
  auto values = to_host(device_result);
  for (index_type i = 0; i < 2; ++i)
    for (index_type j = 0; j < 3; ++j) EXPECT_EQ((values[i, j]), (host[i, j]));
}
} // namespace
