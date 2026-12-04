#include <uni20/backend/cuda/buffer.hpp>

#include "test_cuda_stream_gate.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <new>

namespace
{
struct PublicationFailure;
thread_local PublicationFailure* active_failure = nullptr;

// Fail the requested vector allocation, then open the device gate only when
// the release path actually starts its checked wait on this reader's stream.
struct PublicationFailure
{
    PublicationFailure(std::size_t bytes, uni20::cuda::Stream const& stream, uni20::test::CudaStreamGate& gate)
        : bytes(bytes), stream(stream.native_handle()), gate(gate)
    {
      active_failure = this;
    }
    ~PublicationFailure() { active_failure = nullptr; }

    std::size_t bytes;
    cudaStream_t stream;
    uni20::test::CudaStreamGate& gate;
    bool injected = false;
    int waits = 0;
};

class CudaReaderLedgerTest : public ::testing::Test {
  protected:
    void SetUp() override
    {
      int devices = 0;
      if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) GTEST_SKIP() << "requires a CUDA device";
    }
};
} // namespace

extern "C" void* __real__Znwm(std::size_t size);
extern "C" void* __wrap__Znwm(std::size_t size)
{
  if (active_failure && !active_failure->injected && size == active_failure->bytes)
  {
    active_failure->injected = true;
    throw std::bad_alloc{};
  }
  return __real__Znwm(size);
}

extern "C" cudaError_t __real_cudaStreamSynchronize(cudaStream_t stream);
extern "C" cudaError_t __wrap_cudaStreamSynchronize(cudaStream_t stream)
{
  if (active_failure && stream == active_failure->stream)
  {
    ++active_failure->waits;
    active_failure->gate.open();
  }
  return __real_cudaStreamSynchronize(stream);
}

TEST_F(CudaReaderLedgerTest, FirstSharedPublicationWaitsForReaderOnAllocationFailure)
{
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(0), .stream_count = 1});
  auto stream = resources.streams().acquire();
  uni20::cuda::CudaBuffer<int> buffer(resources, 4, stream);
  auto reader = buffer.read_synchronized_with(stream);
  uni20::test::CudaStreamGate gate;
  gate.close(stream.native_handle(), 0);
  auto work = stream.record_completion();
  uni20::cuda::AccessCompletion shared(stream);
  {
    PublicationFailure failure(sizeof(uni20::cuda::Completion), stream, gate);
    shared.release(reader);
    EXPECT_TRUE(failure.injected);
    EXPECT_EQ(failure.waits, 1);
    EXPECT_TRUE(work.ready());
  }
  gate.open();
  auto writer = buffer.write_synchronized_with(stream);
  EXPECT_NE(writer.data(), nullptr);
}

TEST_F(CudaReaderLedgerTest, FailedGrowthWaitsOnlyForNewReaderAndPreservesEarlierCompletions)
{
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(0), .stream_count = 3});
  auto early = resources.streams().acquire();
  auto late = resources.streams().acquire();
  auto consumer = resources.streams().acquire();
  uni20::cuda::CudaBuffer<int> buffer(resources, 4, early);
  auto first = buffer.read_synchronized_with(early);
  auto second = buffer.read_synchronized_with(early);
  auto third = buffer.read_synchronized_with(late);

  uni20::test::CudaStreamGate early_gate;
  early_gate.close(early.native_handle(), 0);
  uni20::cuda::AccessCompletion shared(early);
  shared.release(second);
  shared.release(first);

  uni20::test::CudaStreamGate late_gate;
  late_gate.close(late.native_handle(), 0);
  auto work = late.record_completion();
  {
    PublicationFailure failure(4 * sizeof(uni20::cuda::Completion), late, late_gate);
    third.release();
    EXPECT_TRUE(failure.injected);
    EXPECT_EQ(failure.waits, 1);
    EXPECT_TRUE(work.ready());
  }
  late_gate.open();

  auto writer = buffer.write_synchronized_with(consumer);
  auto ordered = consumer.record_completion();
  EXPECT_FALSE(ordered.ready());
  early_gate.open();
  ordered.synchronize();
  EXPECT_TRUE(ordered.ready());
}
