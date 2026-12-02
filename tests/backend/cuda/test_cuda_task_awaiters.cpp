#include <uni20/async/cuda_task.hpp>
#include <uni20/async/debug_cuda_scheduler.hpp>
#include <uni20/backend/cuda/device.hpp>
#include <uni20/backend/cuda/resource_pool.hpp>
#include <uni20/backend/cuda/task_awaiters.hpp>

#include <cuda_runtime_api.h>
#include <gtest/gtest.h>

#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace
{

class CudaTaskAwaiterTest : public ::testing::Test {
  protected:
    void SetUp() override
    {
      cudaError_t const status = cudaGetDeviceCount(&device_count_);
      if (status != cudaSuccess)
      {
        GTEST_SKIP() << "CUDA device discovery failed: " << cudaGetErrorString(status);
      }
      if (device_count_ == 0) GTEST_SKIP() << "no CUDA devices are available";
    }

    int device_count_ = 0;
};

static_assert(uni20::async::CudaTaskAwaitable<
              decltype(uni20::cuda::acquire_resource(std::declval<uni20::cuda::ResourcePool<int>&>()))>);
static_assert(
    uni20::async::CudaTaskAwaitable<decltype(uni20::cuda::acquire_stream(std::declval<uni20::cuda::StreamPool&>()))>);

TEST_F(CudaTaskAwaiterTest, ResourceAcquisitionSuspendsUntilLeaseRelease)
{
  uni20::cuda::ResourcePool<int> pool(std::vector<int>{17});
  auto occupied = pool.acquire();
  uni20::async::DebugCudaScheduler scheduler(uni20::cuda::Device::get(0));
  int observed = 0;

  auto task = [](uni20::cuda::ResourcePool<int>& resource_pool, int& result) static -> uni20::async::CudaTask {
    auto lease = co_await uni20::cuda::acquire_resource(resource_pool);
    result = lease.get();
    co_return;
  }(pool, observed);

  scheduler.schedule(std::move(task), 0);
  scheduler.run();
  EXPECT_EQ(observed, 0);
  EXPECT_EQ(pool.idle_count(), 0);

  occupied.release();
  scheduler.run_all();
  EXPECT_EQ(observed, 17);
  EXPECT_EQ(pool.idle_count(), 1);
}

TEST_F(CudaTaskAwaiterTest, FailedCreationHandsCapacityToQueuedTasksInOrder)
{
  // Hold the only reservation until both tasks are suspended. The first two
  // construction attempts fail. The third must run on the resuming scheduler.
  int attempts = 0;
  std::thread::id created_on;
  uni20::cuda::ResourcePool<int> pool(1, [&] {
    if (++attempts <= 2) throw std::domain_error("creation failed");
    created_on = std::this_thread::get_id();
    return 17;
  });
  auto reserved = pool.try_reserve();
  ASSERT_TRUE(reserved);
  uni20::async::DebugCudaScheduler scheduler(uni20::cuda::Device::get(0));
  auto task = [](uni20::cuda::ResourcePool<int>& resources, int& result) static -> uni20::async::CudaTask {
    try
    {
      auto lease = co_await uni20::cuda::acquire_resource(resources);
      result = lease.get();
    }
    catch (std::domain_error const&)
    {
      result = -1;
    }
  };
  int first = 0, second = 0;
  scheduler.schedule(task(pool, first), 0);
  scheduler.run();
  scheduler.schedule(task(pool, second), 0);
  scheduler.run();
  EXPECT_EQ(scheduler.external_waits(), 2U);

  std::jthread([&] { EXPECT_THROW((void)std::move(*reserved).acquire(), std::domain_error); }).join();
  EXPECT_EQ(attempts, 1);
  scheduler.run(); // The oldest waiter retries and receives its own factory error.
  EXPECT_EQ(first, -1);
  EXPECT_EQ(second, 0);
  scheduler.run();
  EXPECT_EQ(second, 17);
  EXPECT_EQ(created_on, std::this_thread::get_id());
  EXPECT_EQ(pool.size(), 1U);
  EXPECT_EQ(pool.idle_count(), 1U);
  EXPECT_EQ(scheduler.external_waits(), 0U);
}

TEST_F(CudaTaskAwaiterTest, StreamAcquisitionSuspendsUntilStreamIsIdle)
{
  uni20::cuda::StreamPool pool({.device = 0, .stream_count = 1});
  auto occupied = pool.acquire();
  uni20::async::DebugCudaScheduler scheduler(uni20::cuda::Device::get(0));
  bool acquired = false;

  auto task = [](uni20::cuda::StreamPool& stream_pool, bool& result) static -> uni20::async::CudaTask {
    auto stream = co_await uni20::cuda::acquire_stream(stream_pool);
    result = static_cast<bool>(stream);
    co_return;
  }(pool, acquired);

  scheduler.schedule(std::move(task), 0);
  scheduler.run();
  EXPECT_FALSE(acquired);
  EXPECT_EQ(pool.idle_stream_count(), 0);

  occupied = {};
  pool.synchronize();
  scheduler.run_all();
  EXPECT_TRUE(acquired);
  pool.synchronize();
  EXPECT_EQ(pool.idle_stream_count(), 1);
}

} // namespace
