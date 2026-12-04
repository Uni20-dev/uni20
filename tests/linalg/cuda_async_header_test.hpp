#pragma once

#include <uni20/async/debug_cuda_scheduler.hpp>
#include <uni20/tensor/copy.hpp>

#include <gtest/gtest.h>

namespace uni20::test
{
class CudaAsyncHeader : public testing::Test {
  protected:
    void SetUp() override
    {
      int devices{};
      if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) GTEST_SKIP() << "requires CUDA";
    }

    template <class Tensor, class Submit> static auto run_with_held_stream(async::Async<Tensor>& output, Submit submit)
    {
      auto& resources = cuda::device_resources(0);
      async::DebugCudaScheduler scheduler(resources.device());
      async::ScopedScheduler scoped(&scheduler);
      auto held = resources.streams().acquire();
      submit();
      auto reader = output.read();
      scheduler.run_all(async::ExternalWaitPolicy::allow);
      EXPECT_FALSE(reader.await_ready());
      EXPECT_EQ(scheduler.external_waits(), 1U);
      held = {};
      return to_host(reader.get_wait(scheduler));
    }
};
} // namespace uni20::test
