#include <uni20/async/debug_cuda_scheduler.hpp>
#include <uni20/backend/cuda/cuda_error.hpp>
#include <uni20/backend/cuda/task_awaiters.hpp>
#include <uni20/backend/cutensornet/execution.hpp>

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <string>
#include <thread>

namespace
{
using namespace uni20;

class CutensornetDeviceTest : public ::testing::Test {
  protected:
    void SetUp() override
    {
      int count = 0;
      auto const status = cudaGetDeviceCount(&count);
      if (status != cudaSuccess) GTEST_SKIP() << cudaGetErrorString(status);
      if (count == 0) GTEST_SKIP() << "No visible CUDA devices";
    }
};

TEST_F(CutensornetDeviceTest, DescriptorAndHandleReuseAcrossRuntimeInstallations)
{
  for (int installation = 0; installation < 2; ++installation)
  {
    auto runtime = cuda::initialize({.peer_access_policy = cuda::PeerAccessPolicy::disabled});
    auto& pool = cutensornet::handle_pool(runtime.device_resources(0));
    EXPECT_EQ(pool.size(), 0U);
    auto first = pool.acquire();
    auto second = pool.acquire();
    auto owner = [](cutensornetHandle_t) { return std::this_thread::get_id(); };
    auto const first_thread = first.get().invoke(owner);
    EXPECT_NE(first_thread, second.get().invoke(owner));
    EXPECT_EQ(pool.size(), 2U);
    auto version = first.get().version();
    EXPECT_GT(version, 0U);
    RecordProperty("cutensornet_version", std::to_string(version));
    auto current_device = [](cutensornetHandle_t) {
      int device = -1;
      cuda::check(cudaGetDevice(&device), "current cuTensorNet device");
      return device;
    };
    EXPECT_EQ(first.get().invoke(current_device), 0);
    if (runtime.has_device(1))
    {
      auto& other_pool = cutensornet::handle_pool(runtime.device_resources(1));
      EXPECT_EQ(other_pool.size(), 0U);
      auto other = other_pool.acquire();
      EXPECT_EQ(other.get().invoke(current_device), 1);
      EXPECT_NE(other.get().invoke(owner), first_thread);
    }
    EXPECT_EQ(first.get().tensor_storage_bytes(std::array<std::int64_t, 2>{2, 3}, CUDA_R_64F), 6U * sizeof(double));
    first.release();
    auto reused = pool.acquire();
    EXPECT_EQ(reused.get().invoke(owner), first_thread);
  }
}

TEST(CutensornetConfigTest, ZeroCapacityIsRejectedAtInitialization)
{
  EXPECT_THROW(static_cast<void>(cuda::initialize({.max_cutensornet_handles_per_device = 0})), std::invalid_argument);
}

TEST_F(CutensornetDeviceTest, CudaTaskSuspendsAtConfiguredMaximumAndResumesOnRelease)
{
  auto runtime = cuda::initialize({.device_ordinals = {0}, .max_cutensornet_handles_per_device = 1});
  auto& pool = cutensornet::handle_pool(runtime.device_resources(0));
  auto occupied = pool.acquire();
  async::DebugCudaScheduler scheduler(cuda::Device::get(0));
  std::size_t version = 0;
  auto task = [](cutensornet::HandlePool& handles, std::size_t& result) static -> async::CudaTask {
    auto lease = co_await cuda::acquire_resource(handles);
    result = lease.get().version();
  }(pool, version);
  scheduler.schedule(std::move(task), 0);
  scheduler.run();
  EXPECT_EQ(version, 0U);
  EXPECT_EQ(pool.size(), 1U);
  occupied.release();
  scheduler.run_all();
  EXPECT_GT(version, 0U);
  EXPECT_EQ(pool.idle_count(), 1U);
}
} // namespace
