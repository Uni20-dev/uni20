#include <uni20/backend/cuda/buffer.hpp>
#include <uni20/backend/cuda/cuda_error.hpp>

#include "test_cuda_stream_gate.hpp"

#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <future>
#include <memory>
#include <stdexcept>
#include <thread>
#include <type_traits>

namespace
{

using namespace std::chrono_literals;

void CUDART_CB set_buffer_flag(void* raw_flag)
{
  static_cast<std::atomic<bool>*>(raw_flag)->store(true, std::memory_order_release);
}

bool wait_until_ready(uni20::cuda::Completion const& completion)
{
  auto const deadline = std::chrono::steady_clock::now() + 60s;
  while (!completion.ready() && std::chrono::steady_clock::now() < deadline)
  {
    std::this_thread::yield();
  }
  return completion.ready();
}

class CudaBufferTest : public ::testing::Test {
  protected:
    void SetUp() override
    {
      GTEST_FLAG_SET(death_test_style, "threadsafe");
      int device_count = 0;
      cudaError_t const status = cudaGetDeviceCount(&device_count);
      if (status != cudaSuccess)
      {
        GTEST_SKIP() << "CUDA device discovery failed: " << cudaGetErrorString(status);
      }
      if (device_count == 0)
      {
        GTEST_SKIP() << "no CUDA devices are available";
      }
    }
};

} // namespace

static_assert(!std::is_copy_constructible_v<uni20::cuda::CudaBuffer<>>);
static_assert(std::is_move_constructible_v<uni20::cuda::CudaBuffer<>>);
static_assert(!std::is_copy_constructible_v<uni20::cuda::PartitionedCudaBuffer<std::byte>>);
static_assert(std::is_move_constructible_v<uni20::cuda::PartitionedCudaBuffer<std::byte>>);
static_assert(std::is_move_assignable_v<uni20::cuda::PartitionedCudaBuffer<std::byte>>);
static_assert(!std::is_copy_constructible_v<uni20::cuda::ReadAccess<std::byte>>);
static_assert(std::is_move_constructible_v<uni20::cuda::ReadAccess<std::byte>>);
static_assert(std::is_move_assignable_v<uni20::cuda::ReadAccess<std::byte>>);
static_assert(!std::is_copy_constructible_v<uni20::cuda::WriteAccess<std::byte>>);
static_assert(std::is_move_constructible_v<uni20::cuda::WriteAccess<std::byte>>);
static_assert(std::is_move_assignable_v<uni20::cuda::WriteAccess<std::byte>>);
static_assert(!std::is_copy_constructible_v<uni20::cuda::AccessCompletion>);
static_assert(std::is_move_constructible_v<uni20::cuda::AccessCompletion>);
static_assert(!std::is_copy_constructible_v<uni20::cuda::BlockingReadAccess<std::byte>>);
static_assert(std::is_move_constructible_v<uni20::cuda::BlockingReadAccess<std::byte>>);
static_assert(!std::is_copy_constructible_v<uni20::cuda::BlockingWriteAccess<std::byte>>);
static_assert(std::is_move_constructible_v<uni20::cuda::BlockingWriteAccess<std::byte>>);
static_assert(!std::is_copy_constructible_v<uni20::cuda::OwningReadAccess<std::byte>>);
static_assert(std::is_move_constructible_v<uni20::cuda::OwningReadAccess<std::byte>>);
static_assert(!std::is_move_assignable_v<uni20::cuda::OwningReadAccess<std::byte>>);

TEST_F(CudaBufferTest, OwnsAndMovesDeviceAllocation)
{
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(0), .stream_count = 1});
  uni20::cuda::CudaBuffer<> source(resources, 4096);
  std::byte* address = nullptr;
  {
    auto stream = resources.streams().acquire();
    auto access = source.write_synchronized_with(stream);
    address = access.data();
  }
  resources.streams().synchronize();

  ASSERT_NE(address, nullptr);
  EXPECT_EQ(source.size(), 4096U);
  EXPECT_EQ(source.size_bytes(), 4096U);
  EXPECT_EQ(source.device(), resources.device());

  uni20::cuda::CudaBuffer<> destination(std::move(source));
  {
    auto stream = resources.streams().acquire();
    auto access = destination.write_synchronized_with(stream);
    EXPECT_EQ(access.data(), address);
  }
  EXPECT_EQ(destination.size_bytes(), 4096U);
  EXPECT_EQ(source.size(), 0U);
  EXPECT_TRUE(source.empty());
}

TEST_F(CudaBufferTest, DestructionQueuesStreamOrderedDeallocationWithoutWaiting)
{
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(0), .stream_count = 1});
  if (!resources.device().capabilities().memory_pools_supported)
  {
    GTEST_SKIP() << "device does not support stream-ordered allocation";
  }

  uni20::test::CudaStreamGate gate;
  auto buffer = std::make_unique<uni20::cuda::CudaBuffer<int>>(resources, 1);
  auto stream = resources.streams().acquire();
  {
    auto write = buffer->write_synchronized_with(stream);
    gate.close(stream.native_handle(), 0);
  }
  ASSERT_TRUE(gate.wait_entered());

  auto destruction = std::async(std::launch::async, [&buffer] { buffer.reset(); });
  auto const status = destruction.wait_for(60s);
  gate.open();

  EXPECT_EQ(status, std::future_status::ready);
  destruction.get();
  EXPECT_EQ(resources.live_allocation_count(), 0U);
  stream.synchronize();
}

TEST_F(CudaBufferTest, PartitionCreatesIndependentLedgersOverOneAllocation)
{
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(0), .stream_count = 2});
  std::array<uni20::cuda::CudaBufferRange, 2> const ranges{uni20::cuda::CudaBufferRange{.offset = 0, .size = 4},
                                                           uni20::cuda::CudaBufferRange{.offset = 4, .size = 4}};

  {
    uni20::cuda::PartitionedCudaBuffer<std::byte> partition(resources, 8, ranges);
    ASSERT_EQ(partition.buffer_count(), 2U);
    EXPECT_EQ(resources.live_allocation_count(), 1U);
    EXPECT_TRUE(partition.buffer(0).shares_allocation_with(partition.buffer(1)));
    EXPECT_EQ(partition.buffer(0).allocation_offset(), 0U);
    EXPECT_EQ(partition.buffer(1).allocation_offset(), 4U);

    auto first_stream = resources.streams().acquire();
    auto second_stream = resources.streams().acquire();
    auto first = partition.buffer(0).write_synchronized_with(first_stream);
    auto second = partition.buffer(1).write_synchronized_with(second_stream);
    ASSERT_NE(first.data(), nullptr);
    EXPECT_EQ(second.data(), first.data() + 4);
    uni20::cuda::check(cudaMemsetAsync(first.data(), 0x11, first.size_bytes(), first_stream.native_handle()),
                       "cudaMemsetAsync first partition", 0);
    uni20::cuda::check(cudaMemsetAsync(second.data(), 0x22, second.size_bytes(), second_stream.native_handle()),
                       "cudaMemsetAsync second partition", 0);
  }

  EXPECT_EQ(resources.live_allocation_count(), 0U);
}

TEST_F(CudaBufferTest, AggregatePartitionAccessPublishesToEveryChildLedger)
{
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(0), .stream_count = 2});
  std::array<uni20::cuda::CudaBufferRange, 2> const ranges{uni20::cuda::CudaBufferRange{.offset = 0, .size = 4},
                                                           uni20::cuda::CudaBufferRange{.offset = 4, .size = 4}};
  uni20::cuda::PartitionedCudaBuffer<std::byte> partition(resources, 8, ranges);

  {
    auto stream = resources.streams().acquire();
    auto access = partition.write_synchronized_with(stream);
    ASSERT_NE(access.data(), nullptr);
    EXPECT_EQ(access.size(), 8U);
    uni20::cuda::check(cudaMemsetAsync(access.data(), 0x5a, access.size(), stream.native_handle()),
                       "cudaMemsetAsync aggregate partition", 0);
  }

  for (std::size_t ordinal = 0; ordinal < partition.buffer_count(); ++ordinal)
  {
    auto access = partition.buffer(ordinal).blocking_read_access();
    std::array<std::byte, 4> host{};
    uni20::cuda::check(cudaMemcpy(host.data(), access.data(), host.size(), cudaMemcpyDeviceToHost),
                       "cudaMemcpy aggregate partition result", 0);
    for (auto const value : host)
      EXPECT_EQ(value, std::byte{0x5a});
  }
}

TEST_F(CudaBufferTest, MovingPartitionClearsSourceMetadata)
{
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(0), .stream_count = 2});
  std::array<uni20::cuda::CudaBufferRange, 2> const ranges{uni20::cuda::CudaBufferRange{.offset = 0, .size = 4},
                                                           uni20::cuda::CudaBufferRange{.offset = 4, .size = 4}};
  uni20::cuda::PartitionedCudaBuffer<std::byte> source(resources, 8, ranges);

  auto destination = std::move(source);

  EXPECT_EQ(source.size(), 0U);
  EXPECT_EQ(source.buffer_count(), 0U);
  EXPECT_EQ(destination.size(), 8U);
  EXPECT_EQ(destination.buffer_count(), 2U);
}

TEST_F(CudaBufferTest, RepeatedWriteWaitsForPreviousWriter)
{
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(0), .stream_count = 2});
  uni20::cuda::CudaBuffer<> buffer(resources, 4096);

  uni20::test::CudaStreamGate gate;
  {
    auto stream = resources.streams().acquire();
    auto producer = buffer.write_synchronized_with(stream);
    gate.close(stream.native_handle(), 0);
  }

  std::atomic<bool> consumer_completed = false;
  {
    auto stream = resources.streams().acquire();
    auto consumer = buffer.write_synchronized_with(stream);
    uni20::cuda::check(cudaMemsetAsync(consumer.data(), 0, consumer.size_bytes(), stream.native_handle()),
                       "cudaMemsetAsync dependent buffer", 0);
    uni20::cuda::check(cudaLaunchHostFunc(stream.native_handle(), set_buffer_flag, &consumer_completed),
                       "cudaLaunchHostFunc dependent buffer flag", 0);
  }

  bool const producer_entered = gate.wait_entered();
  if (!producer_entered)
  {
    gate.open();
  }
  ASSERT_TRUE(producer_entered);
  EXPECT_FALSE(consumer_completed.load(std::memory_order_acquire));

  gate.open();
  resources.streams().synchronize();
  EXPECT_TRUE(consumer_completed.load(std::memory_order_acquire));
}

TEST_F(CudaBufferTest, SharedAccessCompletionOrdersEveryParticipatingBuffer)
{
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(0), .stream_count = 3});
  uni20::cuda::CudaBuffer<> first_buffer(resources, 4096);
  uni20::cuda::CudaBuffer<> second_buffer(resources, 4096);

  uni20::test::CudaStreamGate gate;
  auto producer_stream = resources.streams().acquire();
  auto first_producer = first_buffer.write_synchronized_with(producer_stream);
  auto second_producer = second_buffer.write_synchronized_with(producer_stream);
  gate.close(producer_stream.native_handle(), 0);
  uni20::cuda::AccessCompletion completion(producer_stream);
  completion.release(first_producer);
  completion.release(second_producer);

  std::atomic<bool> first_completed = false;
  std::atomic<bool> second_completed = false;
  auto first_consumer_stream = resources.streams().acquire();
  auto second_consumer_stream = resources.streams().acquire();
  {
    auto first_consumer = first_buffer.write_synchronized_with(first_consumer_stream);
    auto second_consumer = second_buffer.write_synchronized_with(second_consumer_stream);
    uni20::cuda::check(cudaLaunchHostFunc(first_consumer_stream.native_handle(), set_buffer_flag, &first_completed),
                       "cudaLaunchHostFunc first shared-completion consumer", 0);
    uni20::cuda::check(cudaLaunchHostFunc(second_consumer_stream.native_handle(), set_buffer_flag, &second_completed),
                       "cudaLaunchHostFunc second shared-completion consumer", 0);
  }

  bool const producer_entered = gate.wait_entered();
  if (!producer_entered) gate.open();
  ASSERT_TRUE(producer_entered);
  EXPECT_FALSE(first_completed.load(std::memory_order_acquire));
  EXPECT_FALSE(second_completed.load(std::memory_order_acquire));

  gate.open();
  resources.streams().synchronize();
  EXPECT_TRUE(first_completed.load(std::memory_order_acquire));
  EXPECT_TRUE(second_completed.load(std::memory_order_acquire));
}

TEST_F(CudaBufferTest, IndependentBuffersDoNotAcquireAFalseDependency)
{
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(0), .stream_count = 2});
  uni20::cuda::CudaBuffer<> blocked_buffer(resources, 4096);
  uni20::cuda::CudaBuffer<> independent_buffer(resources, 4096);

  uni20::test::CudaStreamGate gate;
  {
    auto stream = resources.streams().acquire();
    auto blocked = blocked_buffer.write_synchronized_with(stream);
    gate.close(stream.native_handle(), 0);
  }

  uni20::cuda::Completion independent_completion;
  {
    auto stream = resources.streams().acquire();
    auto independent = independent_buffer.write_synchronized_with(stream);
    uni20::cuda::check(cudaMemsetAsync(independent.data(), 0, independent.size_bytes(), stream.native_handle()),
                       "cudaMemsetAsync independent buffer", 0);
    independent_completion = stream.record_completion();
  }

  bool const blocked_entered = gate.wait_entered();
  bool const independent_ready = blocked_entered && wait_until_ready(independent_completion);
  gate.open();

  ASSERT_TRUE(blocked_entered);
  EXPECT_TRUE(independent_ready);
  resources.streams().synchronize();
}

TEST_F(CudaBufferTest, ConcurrentReadersOverlapAndWriterWaitsForOutstandingReaders)
{
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(0), .stream_count = 3});
  uni20::cuda::CudaBuffer<> source(resources, 4096);
  uni20::cuda::CudaBuffer<> first_output(resources, 4096);
  uni20::cuda::CudaBuffer<> second_output(resources, 4096);

  uni20::test::CudaStreamGate gate;
  {
    auto stream = resources.streams().acquire();
    auto source_read = source.read_synchronized_with(stream);
    auto output_write = first_output.write_synchronized_with(stream);
    uni20::cuda::check(cudaMemcpyAsync(output_write.data(), source_read.data(), source_read.size_bytes(),
                                       cudaMemcpyDeviceToDevice, stream.native_handle()),
                       "cudaMemcpyAsync first concurrent reader", 0);
    gate.close(stream.native_handle(), 0);
  }

  uni20::cuda::Completion second_completion;
  {
    auto stream = resources.streams().acquire();
    auto source_read = source.read_synchronized_with(stream);
    auto output_write = second_output.write_synchronized_with(stream);
    uni20::cuda::check(cudaMemcpyAsync(output_write.data(), source_read.data(), source_read.size_bytes(),
                                       cudaMemcpyDeviceToDevice, stream.native_handle()),
                       "cudaMemcpyAsync second concurrent reader", 0);
    second_completion = stream.record_completion();
  }

  bool const first_entered = gate.wait_entered();
  bool const second_completed_independently = first_entered && wait_until_ready(second_completion);

  uni20::cuda::Completion writer_completion;
  {
    auto stream = resources.streams().acquire();
    auto writer = source.write_synchronized_with(stream);
    uni20::cuda::check(cudaMemsetAsync(writer.data(), 0, writer.size_bytes(), stream.native_handle()),
                       "cudaMemsetAsync after concurrent readers", 0);
    writer_completion = stream.record_completion();
  }

  if (!first_entered)
  {
    gate.open();
  }
  ASSERT_TRUE(first_entered);
  EXPECT_TRUE(second_completed_independently);
  EXPECT_FALSE(writer_completion.ready());

  gate.open();
  writer_completion.synchronize();
  EXPECT_TRUE(writer_completion.ready());
}

TEST_F(CudaBufferTest, ScopedAccessSynchronizesDuringStackUnwinding)
{
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(0), .stream_count = 1});
  uni20::cuda::CudaBuffer<> buffer(resources, 4096);

  EXPECT_THROW(
      {
        auto stream = resources.streams().acquire();
        auto access = buffer.write_synchronized_with(stream);
        uni20::cuda::check(cudaMemsetAsync(access.data(), 0, access.size_bytes(), stream.native_handle()),
                           "cudaMemsetAsync exception cleanup", 0);
        throw std::runtime_error("test submission failure");
      },
      std::runtime_error);

  resources.streams().synchronize();
  EXPECT_EQ(resources.streams().idle_stream_count(), 1U);
  {
    auto stream = resources.streams().acquire();
    auto access = buffer.write_synchronized_with(stream);
  }
  resources.streams().synchronize();
}

TEST_F(CudaBufferTest, BlockingAccessSupportsSynchronousHostTransfers)
{
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(0), .stream_count = 1});
  uni20::cuda::CudaBuffer<int> buffer(resources, 1);
  int const expected = 42;
  {
    auto write = buffer.blocking_write_access();
    uni20::cuda::ScopedDevice device(0);
    uni20::cuda::check(cudaMemcpy(write.data(), &expected, sizeof(expected), cudaMemcpyHostToDevice),
                       "cudaMemcpy blocking buffer write", 0);
  }

  int result = 0;
  {
    auto read = buffer.blocking_read_access();
    uni20::cuda::ScopedDevice device(0);
    uni20::cuda::check(cudaMemcpy(&result, read.data(), sizeof(result), cudaMemcpyDeviceToHost),
                       "cudaMemcpy blocking buffer read", 0);
  }

  EXPECT_EQ(result, expected);
}

TEST_F(CudaBufferTest, OwningBlockingReadAccessMovesWithItsAllocation)
{
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(0), .stream_count = 1});
  uni20::cuda::CudaBuffer<int> buffer(resources, 1);
  int const expected = 42;
  {
    auto write = buffer.blocking_write_access();
    uni20::cuda::ScopedDevice device(0);
    uni20::cuda::check(cudaMemcpy(write.data(), &expected, sizeof(expected), cudaMemcpyHostToDevice),
                       "cudaMemcpy owning buffer read setup", 0);
  }

  EXPECT_EQ(resources.live_allocation_count(), 1U);
  int result = 0;
  {
    auto access = std::move(buffer).into_blocking_read_access();
    auto moved_access = std::move(access);

    EXPECT_TRUE(buffer.empty());
    EXPECT_EQ(access.data(), nullptr);
    uni20::cuda::ScopedDevice device(0);
    uni20::cuda::check(cudaMemcpy(&result, moved_access.data(), sizeof(result), cudaMemcpyDeviceToHost),
                       "cudaMemcpy owning buffer read", 0);
    moved_access.release();
    EXPECT_EQ(moved_access.data(), nullptr);
    EXPECT_EQ(resources.live_allocation_count(), 0U);
  }

  EXPECT_EQ(result, expected);
  EXPECT_EQ(resources.live_allocation_count(), 0U);
}

TEST_F(CudaBufferTest, BlockingWritePublishesDefaultStreamCompletion)
{
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(0), .stream_count = 1});
  uni20::cuda::CudaBuffer<int> buffer(resources, 1);
  uni20::test::CudaStreamGate gate;

  {
    auto write = buffer.blocking_write_access();
    uni20::cuda::ScopedDevice device(0);
    gate.close(nullptr, 0);
    write.release_with_completion(uni20::cuda::Completion::record(0, nullptr));
  }

  std::atomic<bool> reader_completed = false;
  {
    auto stream = resources.streams().acquire();
    auto read = buffer.read_synchronized_with(stream);
    uni20::cuda::check(cudaLaunchHostFunc(stream.native_handle(), set_buffer_flag, &reader_completed),
                       "cudaLaunchHostFunc default-stream completion reader", 0);
  }

  bool const producer_entered = gate.wait_entered();
  if (!producer_entered)
  {
    gate.open();
  }
  ASSERT_TRUE(producer_entered);
  EXPECT_FALSE(reader_completed.load(std::memory_order_acquire));

  gate.open();
  resources.streams().synchronize();
  EXPECT_TRUE(reader_completed.load(std::memory_order_acquire));
}

TEST_F(CudaBufferTest, BlockingReadWaitsForPublishedWriterCompletion)
{
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(0), .stream_count = 1});
  uni20::cuda::CudaBuffer<int> buffer(resources, 1);
  int const initial = 0;
  {
    auto write = buffer.blocking_write_access();
    uni20::cuda::ScopedDevice device(0);
    uni20::cuda::check(cudaMemcpy(write.data(), &initial, sizeof(initial), cudaMemcpyHostToDevice),
                       "cudaMemcpy initialize delayed writer test", 0);
    // A pageable cudaMemcpy may return before its DMA lands, and uni20 streams
    // do not wait for the default stream, so finish the upload here.
    uni20::cuda::check(cudaDeviceSynchronize(), "cudaDeviceSynchronize delayed writer test", 0);
  }

  uni20::test::CudaStreamGate gate;
  {
    auto stream = resources.streams().acquire();
    auto writer = buffer.write_synchronized_with(stream);
    gate.close(stream.native_handle(), 0);
    uni20::cuda::check(cudaMemsetAsync(writer.data(), 0x2a, writer.size_bytes(), stream.native_handle()),
                       "cudaMemsetAsync delayed writer", 0);
  }

  auto release_gate = std::async(std::launch::async, [&gate] {
    bool const entered = gate.wait_entered();
    gate.open();
    return entered;
  });

  int result = 0;
  {
    auto read = buffer.blocking_read_access();
    uni20::cuda::ScopedDevice device(0);
    uni20::cuda::check(cudaMemcpy(&result, read.data(), sizeof(result), cudaMemcpyDeviceToHost),
                       "cudaMemcpy after delayed writer", 0);
  }

  EXPECT_TRUE(release_gate.get());
  EXPECT_EQ(result, 0x2a2a2a2a);
}

TEST_F(CudaBufferTest, BlockingWriteWaitsForPublishedReaderCompletion)
{
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(0), .stream_count = 1});
  uni20::cuda::CudaBuffer<int> buffer(resources, 1);
  uni20::cuda::CudaBuffer<int> copy(resources, 1);
  int const initial = 17;
  {
    auto write = buffer.blocking_write_access();
    uni20::cuda::ScopedDevice device(0);
    uni20::cuda::check(cudaMemcpy(write.data(), &initial, sizeof(initial), cudaMemcpyHostToDevice),
                       "cudaMemcpy initialize delayed reader test", 0);
    // A pageable cudaMemcpy may return before its DMA lands, and uni20 streams
    // do not wait for the default stream, so finish the upload here.
    uni20::cuda::check(cudaDeviceSynchronize(), "cudaDeviceSynchronize delayed reader test", 0);
  }

  uni20::test::CudaStreamGate gate;
  std::atomic<bool> reader_completed = false;
  {
    auto stream = resources.streams().acquire();
    auto reader = buffer.read_synchronized_with(stream);
    auto destination = copy.write_synchronized_with(stream);
    uni20::cuda::check(cudaMemcpyAsync(destination.data(), reader.data(), reader.size_bytes(), cudaMemcpyDeviceToDevice,
                                       stream.native_handle()),
                       "cudaMemcpyAsync delayed reader", 0);
    gate.close(stream.native_handle(), 0);
    uni20::cuda::check(cudaLaunchHostFunc(stream.native_handle(), set_buffer_flag, &reader_completed),
                       "cudaLaunchHostFunc delayed reader completion", 0);
  }

  auto release_gate = std::async(std::launch::async, [&gate] {
    bool const entered = gate.wait_entered();
    gate.open();
    return entered;
  });

  int const replacement = 42;
  {
    auto write = buffer.blocking_write_access();
    EXPECT_TRUE(reader_completed.load(std::memory_order_acquire));
    uni20::cuda::ScopedDevice device(0);
    uni20::cuda::check(cudaMemcpy(write.data(), &replacement, sizeof(replacement), cudaMemcpyHostToDevice),
                       "cudaMemcpy after delayed reader", 0);
  }

  EXPECT_TRUE(release_gate.get());
  int result = 0;
  {
    auto read = buffer.blocking_read_access();
    uni20::cuda::ScopedDevice device(0);
    uni20::cuda::check(cudaMemcpy(&result, read.data(), sizeof(result), cudaMemcpyDeviceToHost),
                       "cudaMemcpy verify delayed reader test", 0);
  }
  EXPECT_EQ(result, replacement);
}

TEST_F(CudaBufferTest, StreamAccessWhileBlockingWriterIsLiveFails)
{
  EXPECT_DEATH(
      {
        uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(0), .stream_count = 1});
        uni20::cuda::CudaBuffer<> buffer(resources, 4096);
        auto writer = buffer.blocking_write_access();
        auto stream = resources.streams().acquire();
        (void)buffer.read_synchronized_with(stream);
      },
      "cannot acquire CUDA read access while a write access is live");
}

TEST_F(CudaBufferTest, BlockingWriteWhileStreamReaderIsLiveFails)
{
  EXPECT_DEATH(
      {
        uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(0), .stream_count = 1});
        uni20::cuda::CudaBuffer<> buffer(resources, 4096);
        auto stream = resources.streams().acquire();
        auto reader = buffer.read_synchronized_with(stream);
        (void)buffer.blocking_write_access();
      },
      "cannot acquire blocking CUDA write access while another access is live");
}

TEST_F(CudaBufferTest, MultipleReadAccessesRemainValidUntilExplicitRelease)
{
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(0), .stream_count = 2});
  uni20::cuda::CudaBuffer<> buffer(resources, 4096);
  auto first_stream = resources.streams().acquire();
  auto second_stream = resources.streams().acquire();

  auto first = buffer.read_synchronized_with(first_stream);
  auto second = buffer.read_synchronized_with(second_stream);

  first.release();
  first.release();
  second.release();

  auto writer = buffer.write_synchronized_with(first_stream);
  writer.release();
  writer.release();
  resources.streams().synchronize();
}

TEST_F(CudaBufferTest, MovingAccessTransfersExactlyOneLiveToken)
{
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(0), .stream_count = 2});
  uni20::cuda::CudaBuffer<> buffer(resources, 4096);
  auto first_stream = resources.streams().acquire();
  auto second_stream = resources.streams().acquire();

  auto first = buffer.read_synchronized_with(first_stream);
  auto second = buffer.read_synchronized_with(second_stream);
  auto moved = std::move(first);
  first.release();

  moved = std::move(second);
  second.release();
  moved.release();

  auto writer = buffer.write_synchronized_with(first_stream);
  writer.release();
  resources.streams().synchronize();
}

TEST_F(CudaBufferTest, ReadAccessWhileWriterIsLiveFails)
{
  EXPECT_DEATH(
      {
        uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(0), .stream_count = 1});
        uni20::cuda::CudaBuffer<> buffer(resources, 4096);
        auto stream = resources.streams().acquire();
        auto writer = buffer.write_synchronized_with(stream);
        (void)buffer.read_synchronized_with(stream);
      },
      "cannot acquire CUDA read access while a write access is live");
}

TEST_F(CudaBufferTest, AccessSynchronizedWithEmptyStreamFails)
{
  EXPECT_DEATH(
      {
        uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(0), .stream_count = 1});
        uni20::cuda::CudaBuffer<> buffer(resources, 4096);
        (void)buffer.read_synchronized_with(uni20::cuda::Stream{});
      },
      "cannot synchronize CUDA buffer access with an empty stream");
}

TEST_F(CudaBufferTest, WriteAccessWhileReaderIsLiveFails)
{
  EXPECT_DEATH(
      {
        uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(0), .stream_count = 1});
        uni20::cuda::CudaBuffer<> buffer(resources, 4096);
        auto stream = resources.streams().acquire();
        auto reader = buffer.read_synchronized_with(stream);
        (void)buffer.write_synchronized_with(stream);
      },
      "cannot acquire CUDA write access while another access is live");
}

TEST_F(CudaBufferTest, WriteAccessWhileWriterIsLiveFails)
{
  EXPECT_DEATH(
      {
        uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(0), .stream_count = 1});
        uni20::cuda::CudaBuffer<> buffer(resources, 4096);
        auto stream = resources.streams().acquire();
        auto writer = buffer.write_synchronized_with(stream);
        (void)buffer.write_synchronized_with(stream);
      },
      "cannot acquire CUDA write access while another access is live");
}

TEST_F(CudaBufferTest, MovingBufferWhileAccessIsLiveFails)
{
  EXPECT_DEATH(
      {
        uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(0), .stream_count = 1});
        uni20::cuda::CudaBuffer<> buffer(resources, 4096);
        auto stream = resources.streams().acquire();
        auto reader = buffer.read_synchronized_with(stream);
        uni20::cuda::CudaBuffer<> moved(std::move(buffer));
      },
      "cannot move a CUDA buffer while access guards are live");
}

TEST_F(CudaBufferTest, DestroyingBufferWhileAccessIsLiveFails)
{
  EXPECT_DEATH(
      {
        uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(0), .stream_count = 1});
        auto buffer = std::make_unique<uni20::cuda::CudaBuffer<>>(resources, 4096);
        auto stream = resources.streams().acquire();
        auto reader = buffer->read_synchronized_with(stream);
        buffer.reset();
      },
      "cannot destroy or reset a CUDA buffer while access guards are live");
}

TEST_F(CudaBufferTest, SynchronizingBufferWhileAccessIsLiveFails)
{
  EXPECT_DEATH(
      {
        uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(0), .stream_count = 1});
        uni20::cuda::CudaBuffer<> buffer(resources, 4096);
        auto stream = resources.streams().acquire();
        auto reader = buffer.read_synchronized_with(stream);
        buffer.synchronize();
      },
      "cannot synchronize a CUDA buffer while access guards are live");
}

TEST_F(CudaBufferTest, ForeignDeviceStreamCarriesBufferCompletionsInBothDirections)
{
  int device_count = 0;
  ASSERT_EQ(cudaGetDeviceCount(&device_count), cudaSuccess);
  if (device_count < 2)
  {
    GTEST_SKIP() << "test requires at least two CUDA devices";
  }

  uni20::cuda::DeviceResources source_context({.device = uni20::cuda::Device::get(0), .stream_count = 1});
  uni20::cuda::DeviceResources foreign_context({.device = uni20::cuda::Device::get(1), .stream_count = 1});
  uni20::cuda::CudaBuffer<> buffer(source_context, 4096);
  auto source_stream = source_context.streams().acquire();
  auto foreign_stream = foreign_context.streams().acquire();

  uni20::test::CudaStreamGate gate;
  std::atomic<bool> foreign_read_completed = false;
  std::atomic<bool> successor_completed = false;

  auto producer = buffer.write_synchronized_with(source_stream);
  {
    uni20::cuda::ScopedDevice device(0);
    gate.close(source_stream.native_handle(), 0);
  }
  producer.release();

  auto foreign_reader = buffer.read_synchronized_with(foreign_stream);
  {
    uni20::cuda::ScopedDevice device(1);
    uni20::cuda::check(cudaLaunchHostFunc(foreign_stream.native_handle(), set_buffer_flag, &foreign_read_completed),
                       "cudaLaunchHostFunc cross-device reader flag", 1);
  }
  foreign_reader.release();

  auto successor = buffer.write_synchronized_with(source_stream);
  {
    uni20::cuda::ScopedDevice device(0);
    uni20::cuda::check(cudaLaunchHostFunc(source_stream.native_handle(), set_buffer_flag, &successor_completed),
                       "cudaLaunchHostFunc cross-device successor flag", 0);
  }
  successor.release();

  bool const producer_entered = gate.wait_entered();
  if (!producer_entered)
  {
    gate.open();
  }
  ASSERT_TRUE(producer_entered);
  EXPECT_FALSE(foreign_read_completed.load(std::memory_order_acquire));
  EXPECT_FALSE(successor_completed.load(std::memory_order_acquire));

  gate.open();
  source_stream.synchronize();
  foreign_stream.synchronize();
  EXPECT_TRUE(foreign_read_completed.load(std::memory_order_acquire));
  EXPECT_TRUE(successor_completed.load(std::memory_order_acquire));
}
