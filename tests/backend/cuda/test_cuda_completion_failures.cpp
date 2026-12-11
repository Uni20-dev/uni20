#include <uni20/backend/cuda/buffer.hpp>
#include <uni20/backend/cuda/cuda_error.hpp>
#include <uni20/common/trace.hpp>

#include <gtest/gtest.h>

#include <future>
#include <utility>

namespace
{
enum class Fail
{
  none,
  create,
  record
};

struct Calls
{
    Fail fail = Fail::none;
    int allocations = 0;
    int frees = 0;
    int destroys = 0;
    int device_at_destroy = -1;
};
thread_local Calls calls;

class CudaEventPoolTest : public ::testing::Test {
  protected:
    void SetUp() override
    {
      calls = {};
      if (cudaGetDeviceCount(&devices_) != cudaSuccess || devices_ == 0) GTEST_SKIP() << "no CUDA device";
      tracer::get_formatting_options().set_errors_abort(false);
    }
    void TearDown() override { tracer::get_formatting_options().set_errors_abort(abort_); }

    bool abort_ = tracer::get_formatting_options().errors_abort();
    int devices_ = 0;
};
} // namespace

extern "C"
{
  cudaError_t __real_cudaEventCreateWithFlags(cudaEvent_t*, unsigned);
  cudaError_t __wrap_cudaEventCreateWithFlags(cudaEvent_t* event, unsigned flags)
  {
    if (calls.fail == Fail::create) return cudaErrorMemoryAllocation;
    return __real_cudaEventCreateWithFlags(event, flags);
  }
  cudaError_t __real_cudaEventRecord(cudaEvent_t, cudaStream_t);
  cudaError_t __wrap_cudaEventRecord(cudaEvent_t event, cudaStream_t stream)
  {
    if (calls.fail == Fail::record) return cudaErrorInvalidResourceHandle;
    return __real_cudaEventRecord(event, stream);
  }
  cudaError_t __real_cudaMallocAsync(void**, std::size_t, cudaStream_t);
  cudaError_t __wrap_cudaMallocAsync(void** pointer, std::size_t size, cudaStream_t stream)
  {
    ++calls.allocations;
    return __real_cudaMallocAsync(pointer, size, stream);
  }
  cudaError_t __real_cudaFreeAsync(void*, cudaStream_t);
  cudaError_t __wrap_cudaFreeAsync(void* pointer, cudaStream_t stream)
  {
    ++calls.frees;
    return __real_cudaFreeAsync(pointer, stream);
  }
  cudaError_t __real_cudaEventDestroy(cudaEvent_t);
  cudaError_t __wrap_cudaEventDestroy(cudaEvent_t event)
  {
    ++calls.destroys;
    (void)cudaGetDevice(&calls.device_at_destroy);
    return __real_cudaEventDestroy(event);
  }
}

TEST_F(CudaEventPoolTest, AllocationFailuresRespectTheSubmissionBoundary)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 1});
  auto& resources = runtime.device_resources(0);
  if (!resources.device().capabilities().memory_pools_supported) GTEST_SKIP() << "requires stream-ordered allocation";
  auto stream = resources.streams().acquire();

  calls.fail = Fail::create;
  EXPECT_THROW((uni20::cuda::CudaBuffer<int>(resources, 4, stream)), uni20::cuda::CudaRuntimeError);
  EXPECT_EQ(calls.allocations, 0);
  EXPECT_EQ(resources.live_allocation_count(), 0u);

  calls.fail = Fail::record;
  EXPECT_THROW((uni20::cuda::CudaBuffer<int>(resources, 4, stream)), uni20::cuda::CudaRuntimeError);
  EXPECT_EQ(calls.allocations, 1);
  EXPECT_EQ(calls.frees, 1);
  EXPECT_EQ(calls.destroys, 1);
  EXPECT_EQ(resources.live_allocation_count(), 0u);
  EXPECT_EQ(resources.idle_completion_event_count(), 0u);

  calls.fail = Fail::none;
  uni20::cuda::CudaBuffer<int> retry(resources, 4, stream);
  EXPECT_EQ(resources.live_allocation_count(), 1u);
}

TEST_F(CudaEventPoolTest, CrossThreadReturnAndOverflowUseTheOwningPool)
{
  if (devices_ < 2) GTEST_SKIP() << "requires two CUDA devices";
  auto runtime = uni20::cuda::initialize(
      {.device_ordinals = {0, 1}, .streams_per_device = 1, .max_idle_completion_events_per_device = 1});
  auto& owner = runtime.device_resources(1);
  auto& other = runtime.device_resources(0);
  auto producer = owner.streams().acquire();
  auto first = producer.record_completion();
  auto excess = producer.record_completion();
  auto returned = std::async(std::launch::async, [first = std::move(first), excess = std::move(excess)]() mutable {
    uni20::cuda::ScopedDevice current(0);
    first = {};
    EXPECT_EQ(calls.destroys, 0);
    excess = {};
    EXPECT_EQ(calls.destroys, 1);
    EXPECT_EQ(calls.device_at_destroy, 0);
  });
  returned.get();
  EXPECT_EQ(owner.idle_completion_event_count(), 1u);
  EXPECT_EQ(other.idle_completion_event_count(), 0u);
  auto unrelated = other.streams().acquire().record_completion();
  EXPECT_EQ(owner.idle_completion_event_count(), 1u);
  unrelated.synchronize();
}

TEST_F(CudaEventPoolTest, LastNativeTokenDestroysItsEventOnAnEnrolledDevice)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 1});
  auto native = uni20::cuda::Completion::record(0, nullptr);
  auto retained = native;
  native = {};
  EXPECT_EQ(calls.destroys, 0);
  retained = {};
  EXPECT_EQ(calls.destroys, 1);
  EXPECT_EQ(runtime.device_resources(0).idle_completion_event_count(), 0u);
}

TEST_F(CudaEventPoolTest, LastSurvivingTokenDestroysTheRetiredPool)
{
  uni20::cuda::Completion retained;
  {
    auto runtime = uni20::cuda::initialize(
        {.device_ordinals = {0}, .streams_per_device = 1, .max_idle_completion_events_per_device = 1});
    auto& resources = runtime.device_resources(0);
    auto stream = resources.streams().acquire();
    retained = stream.record_completion();
    auto idle = stream.record_completion();
    idle = {};
    EXPECT_EQ(resources.idle_completion_event_count(), 1u);
  }
  // The retired pool still owns its idle handle. A new runtime on the same ordinal has its own cache.
  EXPECT_EQ(calls.destroys, 0);
  auto next = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 1});
  retained.synchronize();
  retained = {};
  EXPECT_EQ(calls.destroys, 2);
  EXPECT_EQ(next.device_resources(0).idle_completion_event_count(), 0u);
}
