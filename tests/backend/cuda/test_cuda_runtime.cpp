#include <uni20/backend/cuda/buffer.hpp>
#include <uni20/backend/cuda/cuda_error.hpp>
#include <uni20/backend/cuda/cuda_error_presentation.hpp>
#include <uni20/backend/cuda/device.hpp>
#include <uni20/backend/cuda/runtime.hpp>
#include <uni20/backend/cuda/stream_allocation.hpp>
#include <uni20/common/presentation.hpp>
#include <uni20/common/trace.hpp>

#include "../../common/env_var_guard.hpp"
#include "test_cuda_driver_entry_point.hpp"
#include "test_cuda_peer_kernel.hpp"
#include "test_cuda_stream_gate.hpp"

#include <cudaTypedefs.h>
#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <future>
#include <optional>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <utility>

namespace
{

using namespace std::chrono_literals;

void CUDART_CB set_flag(void* raw_flag)
{
  static_cast<std::atomic<bool>*>(raw_flag)->store(true, std::memory_order_release);
}

class ScopedThrowErrors {
  public:
    ScopedThrowErrors() : previous_(tracer::get_formatting_options().errors_abort())
    {
      tracer::get_formatting_options().set_errors_abort(false);
    }

    ScopedThrowErrors(ScopedThrowErrors const&) = delete;
    ScopedThrowErrors& operator=(ScopedThrowErrors const&) = delete;

    ~ScopedThrowErrors() { tracer::get_formatting_options().set_errors_abort(previous_); }

  private:
    bool previous_;
};

class CudaDeviceTest : public ::testing::Test {
  protected:
    void SetUp() override
    {
      cudaError_t const status = cudaGetDeviceCount(&device_count_);
      if (status != cudaSuccess)
      {
        GTEST_SKIP() << "CUDA device discovery failed: " << cudaGetErrorString(status);
      }
      if (device_count_ == 0)
      {
        GTEST_SKIP() << "no CUDA devices are available";
      }
    }

    int device_count_ = 0;
};

} // namespace

static_assert(std::is_copy_constructible_v<uni20::cuda::Stream>);
static_assert(std::is_move_constructible_v<uni20::cuda::Stream>);
static_assert(std::is_copy_constructible_v<uni20::cuda::Completion>);
static_assert(std::is_trivially_copyable_v<uni20::cuda::Device>);
static_assert(sizeof(uni20::cuda::Device) == sizeof(int));
static_assert(!std::is_copy_constructible_v<uni20::cuda::Runtime>);
static_assert(!std::is_move_constructible_v<uni20::cuda::Runtime>);

TEST(CudaRuntimeErrorTest, PreservesStructuredRuntimeStatus)
{
  ScopedThrowErrors throw_errors;
  try
  {
    uni20::cuda::check(cudaErrorInvalidValue, "test CUDA operation", 1);
    FAIL() << "expected CudaRuntimeError";
  }
  catch (uni20::cuda::CudaRuntimeError const& error)
  {
    EXPECT_EQ(error.status(), cudaErrorInvalidValue);
    EXPECT_EQ(error.operation(), "test CUDA operation");
    EXPECT_EQ(error.device(), 1);
    EXPECT_FALSE(error.error_name().empty());
    EXPECT_FALSE(error.reason().empty());
    EXPECT_TRUE(error.source_location().has_value());
  }
}

TEST(CudaRuntimeErrorTest, RendersThroughPresentationLayer)
{
  uni20::cuda::CudaRuntimeError error(cudaErrorInvalidValue, "test CUDA operation", 1);
  auto policy = uni20::presentation::plain_policy();
  policy.glyphs = uni20::presentation::glyph_set::ascii;
  auto const rendered = uni20::presentation::render_plain(uni20::cuda::diagnostic_report(error), policy);

  EXPECT_NE(rendered.find("[FAIL] CUDA operation 'test CUDA operation' failed"), std::string::npos) << rendered;
  EXPECT_NE(rendered.find("Status"), std::string::npos) << rendered;
  EXPECT_NE(rendered.find("cudaErrorInvalidValue"), std::string::npos) << rendered;
  EXPECT_NE(rendered.find("Device"), std::string::npos) << rendered;
}

TEST_F(CudaDeviceTest, ScopedDeviceRestoresPreviousDevice)
{
  if (device_count_ < 2)
  {
    GTEST_SKIP() << "the device-restoration test requires two CUDA devices";
  }

  uni20::cuda::check(cudaSetDevice(0), "cudaSetDevice test setup", 0);
  {
    uni20::cuda::ScopedDevice guard(1);
    int current_device = -1;
    uni20::cuda::check(cudaGetDevice(&current_device), "cudaGetDevice test", 1);
    EXPECT_EQ(current_device, 1);
  }

  int restored_device = -1;
  uni20::cuda::check(cudaGetDevice(&restored_device), "cudaGetDevice restored test", 0);
  EXPECT_EQ(restored_device, 0);
}

TEST(CudaRuntimeConfigTest, RejectsMalformedPoolRetention)
{
  uni20::test::EnvVarGuard env("UNI20_CUDA_POOL_RETAINED_BYTES");
  for (auto const* value : {"", " 1", "1 ", "-1", "+1", "0x10", "2MiB", "18446744073709551616"})
  {
    SCOPED_TRACE(value);
    env.set(value);
    EXPECT_THROW((void)uni20::cuda::initialize(), std::invalid_argument);
    EXPECT_FALSE(uni20::cuda::is_initialized());
  }
}

namespace
{
std::uint64_t pool_bytes(cudaMemPool_t pool, cudaMemPoolAttr attribute)
{
  std::uint64_t bytes{};
  uni20::cuda::check(cudaMemPoolGetAttribute(pool, attribute, &bytes), "cudaMemPoolGetAttribute", 0);
  return bytes;
}

struct RestoreThreshold
{
    cudaMemPool_t pool;
    std::uint64_t bytes;
    ~RestoreThreshold()
    {
      EXPECT_EQ(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &bytes), cudaSuccess);
    }
};
} // namespace

TEST_F(CudaDeviceTest, RuntimeTrimsIdleWorkspaceAtShutdown)
{
  if (!uni20::cuda::Device::get(0).capabilities().memory_pools_supported)
    GTEST_SKIP() << "requires a stream-ordered memory pool";

  cudaMemPool_t pool{};
  ASSERT_EQ(cudaDeviceGetDefaultMemPool(&pool, 0), cudaSuccess);
  RestoreThreshold restore{pool, pool_bytes(pool, cudaMemPoolAttrReleaseThreshold)};
  std::uint64_t zero{};
  ASSERT_EQ(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &zero), cudaSuccess);
  ASSERT_EQ(cudaMemPoolTrimTo(pool, 0), cudaSuccess);
  auto const initial = pool_bytes(pool, cudaMemPoolAttrReservedMemCurrent);
  {
    auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .pool_retained_bytes = 256 * 1024 * 1024});
    auto stream = runtime.device_resources(0).streams().acquire();
    constexpr std::size_t workspace_bytes = 64 * 1024 * 1024;
    {
      uni20::cuda::StreamAllocation<std::byte> workspace(stream, workspace_bytes, true);
    }
    // Observe the free while the raised threshold still retains the workspace.
    stream.synchronize();
    EXPECT_GE(pool_bytes(pool, cudaMemPoolAttrReservedMemCurrent), workspace_bytes);
  }
  EXPECT_EQ(pool_bytes(pool, cudaMemPoolAttrReleaseThreshold), 0u);
  EXPECT_LE(pool_bytes(pool, cudaMemPoolAttrReservedMemCurrent), initial);
}

TEST_F(CudaDeviceTest, RuntimeRaisesAndRestoresDefaultPoolThreshold)
{
  if (!uni20::cuda::Device::get(0).capabilities().memory_pools_supported)
    GTEST_SKIP() << "requires a stream-ordered memory pool";

  cudaMemPool_t pool{};
  ASSERT_EQ(cudaDeviceGetDefaultMemPool(&pool, 0), cudaSuccess);
  RestoreThreshold restore{pool, pool_bytes(pool, cudaMemPoolAttrReleaseThreshold)};

  // Start above zero so both a reset to zero and a leaked threshold are visible.
  std::uint64_t initial = 1024;
  ASSERT_EQ(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &initial), cudaSuccess);
  auto const check = [&](std::optional<std::size_t> configured, std::uint64_t expected) {
    {
      auto runtime = uni20::cuda::initialize({.device_ordinals = {0},
                                              .peer_access_policy = uni20::cuda::PeerAccessPolicy::disabled,
                                              .pool_retained_bytes = configured});
      EXPECT_EQ(pool_bytes(pool, cudaMemPoolAttrReleaseThreshold), expected);
    }
    EXPECT_EQ(pool_bytes(pool, cudaMemPoolAttrReleaseThreshold), initial);
  };

  constexpr std::size_t default_bytes = 256 * 1024 * 1024;
  uni20::test::EnvVarGuard env("UNI20_CUDA_POOL_RETAINED_BYTES");
  env.unset();
  check(std::nullopt, default_bytes);
  check(512, initial);
  env.set("4097");
  check(std::nullopt, 4097);
  check(0, initial);
  check(default_bytes, default_bytes);
  env.set("0");
  check(std::nullopt, initial);
  env.set("invalid");
  check(8192, 8192);
}

TEST_F(CudaDeviceTest, ContractionPackBudgetPrefersProgramThenEnvironment)
{
  uni20::test::EnvVarGuard env("UNI20_CUDA_CONTRACTION_PACK_BYTES");
  auto budget = [](std::optional<std::size_t> configured = {}) {
    auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .contraction_pack_bytes = configured});
    return runtime.device_resources(0).contraction_pack_bytes();
  };
  env.unset();
  EXPECT_EQ(budget(), 512u * 1024 * 1024);
  env.set("4097");
  EXPECT_EQ(budget(), 4097u);
  EXPECT_EQ(budget(0), 0u);
  env.set("0");
  EXPECT_EQ(budget(), 0u);
  env.set("12MB");
  EXPECT_THROW(budget(), std::invalid_argument);
  EXPECT_EQ(budget(7), 7u);
}

TEST_F(CudaDeviceTest, ScopedRuntimeInstallsCanonicalDeviceResources)
{
  ASSERT_FALSE(uni20::cuda::is_initialized());
  {
    auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .default_device = 0, .streams_per_device = 3});

    ASSERT_TRUE(uni20::cuda::is_initialized());
    EXPECT_EQ(&uni20::cuda::runtime(), &runtime);
    EXPECT_TRUE(runtime.has_device(0));
    EXPECT_FALSE(runtime.has_device(device_count_));
    EXPECT_EQ(runtime.default_device(), 0);

    auto& resources = runtime.device_resources(0);
    EXPECT_EQ(&uni20::cuda::device_resources(0), &resources);
    EXPECT_EQ(&uni20::cuda::device_resources(), &resources);
    EXPECT_EQ(resources.device().ordinal(), 0);
    EXPECT_EQ(resources.streams().size(), 3);
    EXPECT_EQ(resources.live_allocation_count(), 0);

    {
      uni20::cuda::CudaBuffer<double> buffer(4);
      EXPECT_EQ(&buffer.resources(), &resources);
      EXPECT_EQ(resources.live_allocation_count(), 1);
    }
    EXPECT_EQ(resources.live_allocation_count(), 0);
  }
  EXPECT_FALSE(uni20::cuda::is_initialized());
}

namespace
{
[[nodiscard]] cudaMemAccessFlags pool_access(int owner, int accessor)
{
  cudaMemPool_t pool = nullptr;
  uni20::cuda::check(cudaDeviceGetMemPool(&pool, owner), "cudaDeviceGetMemPool", owner);
  cudaMemLocation location{.type = cudaMemLocationTypeDevice, .id = accessor};
  cudaMemAccessFlags flags = cudaMemAccessFlagsProtNone;
  uni20::cuda::check(cudaMemPoolGetAccess(&flags, pool, &location), "cudaMemPoolGetAccess", owner);
  return flags;
}

// Probes device-level peer access without changing it.
[[nodiscard]] bool device_peer_access_enabled(int accessor, int owner)
{
  uni20::cuda::ScopedDevice guard(accessor);
  cudaError_t const status = cudaDeviceEnablePeerAccess(owner, 0);
  (void)cudaGetLastError();
  if (status == cudaSuccess)
  {
    uni20::cuda::check(cudaDeviceDisablePeerAccess(owner), "cudaDeviceDisablePeerAccess", accessor);
    return false;
  }
  return status == cudaErrorPeerAccessAlreadyEnabled;
}

[[nodiscard]] bool can_access_peer(int accessor, int owner)
{
  int can_access = 0;
  uni20::cuda::check(cudaDeviceCanAccessPeer(&can_access, accessor, owner), "cudaDeviceCanAccessPeer", accessor);
  return can_access != 0;
}
} // namespace

TEST_F(CudaDeviceTest, RuntimeGrantsPeerAccessForCapablePairsAndRevokesItAtShutdown)
{
  if (device_count_ < 2) GTEST_SKIP() << "requires two CUDA devices";
  bool const pools = uni20::cuda::Device::get(0).capabilities().memory_pools_supported &&
                     uni20::cuda::Device::get(1).capabilities().memory_pools_supported;
  std::array<std::array<int, 2>, 2> const pairs{{{0, 1}, {1, 0}}};
  for (auto const [accessor, owner] : pairs)
  {
    ASSERT_FALSE(device_peer_access_enabled(accessor, owner));
    if (pools)
    {
      ASSERT_NE(pool_access(owner, accessor), cudaMemAccessFlagsProtReadWrite);
    }
  }

  {
    auto runtime = uni20::cuda::initialize({.device_ordinals = {0, 1}, .streams_per_device = 1});
    EXPECT_TRUE(runtime.peer_access(0, 0));
    for (auto const [accessor, owner] : pairs)
    {
      bool const capable = can_access_peer(accessor, owner);
      EXPECT_EQ(runtime.peer_access(accessor, owner), capable);
      EXPECT_EQ(device_peer_access_enabled(accessor, owner), capable);
      if (pools)
      {
        EXPECT_EQ(pool_access(owner, accessor) == cudaMemAccessFlagsProtReadWrite, capable);
      }
    }
  }

  for (auto const [accessor, owner] : pairs)
  {
    EXPECT_FALSE(device_peer_access_enabled(accessor, owner));
    if (pools)
    {
      EXPECT_NE(pool_access(owner, accessor), cudaMemAccessFlagsProtReadWrite);
    }
  }
}

TEST_F(CudaDeviceTest, RequiredPeerAccessGrantsEveryCapablePair)
{
  if (device_count_ < 2) GTEST_SKIP() << "requires two CUDA devices";
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0, 1},
                                          .streams_per_device = 1,
                                          .peer_access_policy = uni20::cuda::PeerAccessPolicy::required});
  EXPECT_EQ(runtime.peer_access(0, 1), can_access_peer(0, 1));
  EXPECT_EQ(runtime.peer_access(1, 0), can_access_peer(1, 0));
  EXPECT_EQ(device_peer_access_enabled(1, 0), can_access_peer(1, 0));
}

TEST_F(CudaDeviceTest, RuntimePeerAccessCanBeDisabled)
{
  if (device_count_ < 2) GTEST_SKIP() << "requires two CUDA devices";
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0, 1},
                                          .streams_per_device = 1,
                                          .peer_access_policy = uni20::cuda::PeerAccessPolicy::disabled});
  EXPECT_FALSE(runtime.peer_access(0, 1));
  EXPECT_FALSE(runtime.peer_access(1, 0));
  EXPECT_FALSE(device_peer_access_enabled(1, 0));
  if (uni20::cuda::Device::get(0).capabilities().memory_pools_supported)
  {
    EXPECT_NE(pool_access(0, 1), cudaMemAccessFlagsProtReadWrite);
  }
}

// CudaBuffer allocations come from the stream-ordered pool, which cudaDeviceEnablePeerAccess
// alone does not open: without the pool grant this kernel faults with an illegal address.
TEST_F(CudaDeviceTest, KernelReadsPeerDeviceBufferAfterRuntimeGrant)
{
  if (device_count_ < 2) GTEST_SKIP() << "requires two CUDA devices";
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0, 1}, .streams_per_device = 1});
  if (!runtime.peer_access(1, 0)) GTEST_SKIP() << "devices 0 and 1 do not support peer access";

  std::array<double, 1000> input{};
  for (std::size_t index = 0; index < input.size(); ++index)
    input[index] = 0.5 * static_cast<double>(index);
  uni20::cuda::CudaBuffer<double> source(runtime.device_resources(0), input.size());
  uni20::cuda::CudaBuffer<double> destination(runtime.device_resources(1), input.size());
  {
    auto write = source.blocking_write_access();
    uni20::cuda::ScopedDevice guard(0);
    uni20::cuda::check(cudaMemcpy(write.data(), input.data(), sizeof(input), cudaMemcpyHostToDevice),
                       "cudaMemcpy peer source upload", 0);
    // A pageable cudaMemcpy may return before its DMA lands, and device 1's
    // default stream does not wait for device 0's, so finish the upload here.
    uni20::cuda::check(cudaDeviceSynchronize(), "cudaDeviceSynchronize peer source upload", 0);
  }

  {
    auto read = source.blocking_read_access();
    auto write = destination.blocking_write_access();
    uni20::cuda::ScopedDevice guard(1);
    uni20::cuda::check(uni20_test_launch_copy_doubles(write.data(), read.data(), input.size(), nullptr),
                       "peer read kernel launch", 1);
    uni20::cuda::check(cudaDeviceSynchronize(), "peer read kernel", 1);
  }

  std::array<double, 1000> output{};
  {
    auto read = destination.blocking_read_access();
    uni20::cuda::ScopedDevice guard(1);
    uni20::cuda::check(cudaMemcpy(output.data(), read.data(), sizeof(output), cudaMemcpyDeviceToHost),
                       "cudaMemcpy peer result download", 1);
  }
  EXPECT_EQ(output, input);
}

TEST_F(CudaDeviceTest, ScopedRuntimeMayBeInstalledAgainAfterShutdown)
{
  {
    auto first = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 1});
    EXPECT_EQ(&uni20::cuda::runtime(), &first);
  }
  {
    auto second = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 2});
    EXPECT_EQ(&uni20::cuda::runtime(), &second);
    EXPECT_EQ(uni20::cuda::device_resources().streams().size(), 2);
  }
}

TEST_F(CudaDeviceTest, RejectsASecondConcurrentRuntimeInstallation)
{
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_DEATH(
      {
        auto first = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 1});
        auto second = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 1});
      },
      "CUDA runtime is already installed");
}

TEST_F(CudaDeviceTest, RejectsShutdownWhileExternalBuffersRemainAlive)
{
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_DEATH(
      {
        auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 1});
        auto* leaked_buffer = new uni20::cuda::CudaBuffer<double>(4);
        (void)leaked_buffer;
      },
      "allocations still borrow");
}

TEST_F(CudaDeviceTest, DiscoversAndCachesCapabilities)
{
  EXPECT_EQ(uni20::cuda::Device::count(), device_count_);

  auto const devices = uni20::cuda::Device::enumerate();
  ASSERT_EQ(devices.size(), static_cast<std::size_t>(device_count_));
  for (std::size_t ordinal = 0; ordinal < devices.size(); ++ordinal)
  {
    EXPECT_EQ(devices[ordinal].ordinal(), static_cast<int>(ordinal));
    auto const& capabilities = devices[ordinal].capabilities();
    EXPECT_FALSE(capabilities.name.empty());
    EXPECT_GT(capabilities.total_global_memory, 0U);
    EXPECT_GT(capabilities.compute_capability_major, 0);
    EXPECT_GT(capabilities.multiprocessor_count, 0);
    EXPECT_GT(capabilities.warp_size, 0);
    EXPECT_GT(capabilities.max_threads_per_block, 0);
    EXPECT_GT(capabilities.max_threads_per_multiprocessor, 0);
  }

  auto const device = uni20::cuda::Device::get(0);
  auto const same_device = uni20::cuda::Device::get(0);
  EXPECT_EQ(device, same_device);
  EXPECT_EQ(&device.capabilities(), &same_device.capabilities());
}

TEST_F(CudaDeviceTest, DiscoveryDoesNotChangeCurrentDevice)
{
  int const selected_device = device_count_ > 1 ? 1 : 0;
  uni20::cuda::ScopedDevice selected(selected_device);

  auto const discovered = uni20::cuda::Device::get(0);
  EXPECT_EQ(discovered.ordinal(), 0);

  int current_device = -1;
  uni20::cuda::check(cudaGetDevice(&current_device), "cudaGetDevice after discovery", selected_device);
  EXPECT_EQ(current_device, selected_device);
}

TEST_F(CudaDeviceTest, CurrentReturnsSelectedDevice)
{
  int const selected_device = device_count_ > 1 ? 1 : 0;
  uni20::cuda::ScopedDevice selected(selected_device);
  EXPECT_EQ(uni20::cuda::Device::current().ordinal(), selected_device);
}

TEST_F(CudaDeviceTest, InvalidOrdinalRaisesStructuredError)
{
  ScopedThrowErrors throw_errors;
  try
  {
    (void)uni20::cuda::Device::get(device_count_);
    FAIL() << "expected CudaRuntimeError";
  }
  catch (uni20::cuda::CudaRuntimeError const& error)
  {
    EXPECT_EQ(error.status(), cudaErrorInvalidDevice);
    EXPECT_EQ(error.operation(), "cudaGetDeviceProperties");
    EXPECT_EQ(error.device(), device_count_);
  }
}

TEST_F(CudaDeviceTest, StreamReturnsToPoolAtScopeExit)
{
  uni20::cuda::StreamPool pool({.device = 0, .stream_count = 1});
  {
    auto stream = pool.try_acquire();
    ASSERT_TRUE(stream.has_value());
    EXPECT_EQ(pool.idle_stream_count(), 0);
    EXPECT_EQ(pool.leased_stream_count(), 1);
  }

  pool.synchronize();
  EXPECT_EQ(pool.idle_stream_count(), 1);
  EXPECT_EQ(pool.leased_stream_count(), 0);
}

TEST_F(CudaDeviceTest, SubmittedStreamReturnsOnlyAfterActualCompletion)
{
  uni20::cuda::StreamPool pool({.device = 0, .stream_count = 1});
  auto stream = pool.try_acquire();
  ASSERT_TRUE(stream.has_value());

  uni20::test::CudaStreamGate gate;
  gate.close(stream->native_handle(), 0);
  auto completion = stream->record_completion();
  stream.reset();

  EXPECT_TRUE(gate.wait_entered());
  EXPECT_FALSE(pool.try_acquire().has_value());
  EXPECT_EQ(pool.pending_stream_count(), 1);
  EXPECT_FALSE(completion.ready());

  gate.open();
  pool.synchronize();

  EXPECT_TRUE(completion.ready());
  EXPECT_EQ(pool.pending_stream_count(), 0);
  EXPECT_EQ(pool.idle_stream_count(), 1);
  auto next = pool.try_acquire();
  ASSERT_TRUE(next.has_value());
  next.reset();
  pool.synchronize();
}

TEST_F(CudaDeviceTest, BlockingAcquireWaitsForActuallyIdleStream)
{
  uni20::cuda::StreamPool pool({.device = 0, .stream_count = 1});
  auto producer = pool.acquire();

  uni20::test::CudaStreamGate gate;
  gate.close(producer.native_handle(), 0);
  auto completion = producer.record_completion();
  producer = {};

  std::atomic<bool> acquired = false;
  std::jthread waiter([&] {
    auto stream = pool.acquire();
    acquired.store(true, std::memory_order_release);
  });

  EXPECT_TRUE(gate.wait_entered());
  EXPECT_FALSE(acquired.load(std::memory_order_acquire));

  gate.open();
  waiter.join();
  EXPECT_TRUE(acquired.load(std::memory_order_acquire));
  EXPECT_TRUE(completion.ready());
}

TEST_F(CudaDeviceTest, DependenciesUseCompletionsAcrossIndependentStreams)
{
  uni20::cuda::StreamPool pool({.device = 0, .stream_count = 2});
  auto producer = pool.try_acquire();
  auto consumer = pool.try_acquire();
  ASSERT_TRUE(producer.has_value());
  ASSERT_TRUE(consumer.has_value());

  uni20::test::CudaStreamGate producer_gate;
  producer_gate.close(producer->native_handle(), 0);
  auto producer_completion = producer->record_completion();
  producer.reset();

  std::atomic<bool> consumer_completed = false;
  consumer->wait_on(producer_completion);
  uni20::cuda::check(cudaLaunchHostFunc(consumer->native_handle(), set_flag, &consumer_completed),
                     "cudaLaunchHostFunc consumer flag", 0);
  auto consumer_completion = consumer->record_completion();
  consumer.reset();

  EXPECT_TRUE(producer_gate.wait_entered());
  EXPECT_FALSE(consumer_completed.load(std::memory_order_acquire));
  EXPECT_EQ(pool.pending_stream_count(), 2);

  producer_gate.open();
  consumer_completion.synchronize();
  pool.synchronize();

  EXPECT_TRUE(consumer_completed.load(std::memory_order_acquire));
  EXPECT_TRUE(producer_completion.ready());
  EXPECT_TRUE(consumer_completion.ready());
  EXPECT_EQ(pool.idle_stream_count(), 2);
}

TEST_F(CudaDeviceTest, RerecordingAnEventPreservesAnEnqueuedWait)
{
  std::atomic<bool> consumer_completed = false;
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 3});
  auto& resources = runtime.device_resources(0);
  auto& pool = resources.streams();
  auto producer = pool.acquire();
  auto consumer = pool.acquire();
  auto independent = pool.acquire();

  uni20::test::CudaStreamGate producer_gate;
  producer_gate.close(producer.native_handle(), 0);

  {
    auto completion = producer.record_completion();
    EXPECT_EQ(completion.device(), producer.device());
    consumer.wait_on(completion);
  }

  uni20::cuda::check(cudaLaunchHostFunc(consumer.native_handle(), set_flag, &consumer_completed),
                     "cudaLaunchHostFunc consumer flag", 0);
  ASSERT_EQ(resources.idle_completion_event_count(), 1u);
  auto replacement = independent.record_completion();
  EXPECT_EQ(resources.idle_completion_event_count(), 0u);
  replacement.synchronize();
  EXPECT_EQ(cudaStreamQuery(consumer.native_handle()), cudaErrorNotReady);
  EXPECT_FALSE(consumer_completed.load(std::memory_order_acquire));

  // In the other direction the original wait can finish while the latest recording is still gated.
  replacement = {};
  uni20::test::CudaStreamGate replacement_gate;
  replacement_gate.close(independent.native_handle(), 0);
  replacement = independent.record_completion();
  producer_gate.open();
  consumer.synchronize();
  EXPECT_TRUE(consumer_completed.load(std::memory_order_acquire));
  EXPECT_FALSE(replacement.ready());
  replacement_gate.open();
}

TEST_F(CudaDeviceTest, EachConsumerWaitsForTheSameRecording)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 3});
  auto& pool = runtime.device_resources(0).streams();
  auto producer = pool.acquire();
  auto first = pool.acquire();
  auto second = pool.acquire();

  uni20::test::CudaStreamGate gate;
  gate.close(producer.native_handle(), 0);
  auto completion = producer.record_completion();
  ASSERT_TRUE(gate.wait_entered());
  ASSERT_EQ(cudaStreamQuery(first.native_handle()), cudaSuccess);
  ASSERT_EQ(cudaStreamQuery(second.native_handle()), cudaSuccess);
  first.wait_on(completion);
  second.wait_on(completion);
  EXPECT_EQ(cudaStreamQuery(first.native_handle()), cudaErrorNotReady);
  EXPECT_EQ(cudaStreamQuery(second.native_handle()), cudaErrorNotReady);
  gate.open();
  first.synchronize();
  second.synchronize();
}

TEST_F(CudaDeviceTest, RecycledEventAfterConsumerReacquisitionIsANewDependency)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 2});
  auto& resources = runtime.device_resources(0);
  auto& pool = resources.streams();
  auto producer = pool.acquire();
  auto consumer = pool.acquire();
  auto const handle = consumer.native_handle();
  {
    auto first = producer.record_completion();
    auto alias = consumer;
    alias.wait_on(first);
    consumer.wait_on(first);
    consumer.synchronize();
  }
  ASSERT_EQ(resources.idle_completion_event_count(), 1u);
  std::move(consumer).release_after_host_wait();
  auto next = pool.acquire();
  ASSERT_EQ(next.native_handle(), handle);

  uni20::test::CudaStreamGate gate;
  gate.close(producer.native_handle(), 0);
  auto second = producer.record_completion();
  ASSERT_EQ(resources.idle_completion_event_count(), 0u);
  ASSERT_TRUE(gate.wait_entered());
  ASSERT_EQ(cudaStreamQuery(next.native_handle()), cudaSuccess);
  next.wait_on(second);
  EXPECT_EQ(cudaStreamQuery(next.native_handle()), cudaErrorNotReady);
  gate.open();
  next.synchronize();
}

TEST_F(CudaDeviceTest, CompletionSupportsCrossDeviceWait)
{
  if (device_count_ < 2)
  {
    GTEST_SKIP() << "the cross-device wait test requires two CUDA devices";
  }

  uni20::cuda::StreamPool producer_pool({.device = 0, .stream_count = 1});
  uni20::cuda::StreamPool consumer_pool({.device = 1, .stream_count = 1});
  auto producer = producer_pool.acquire();
  auto consumer = consumer_pool.acquire();
  auto completion = producer.record_completion();

  EXPECT_EQ(completion.device(), 0);
  consumer.wait_on(completion);
  consumer.synchronize();
  EXPECT_TRUE(completion.ready());
}

TEST_F(CudaDeviceTest, LastReferenceReturnsEventAndOnlyIdleRetentionIsBounded)
{
  auto runtime = uni20::cuda::initialize(
      {.device_ordinals = {0}, .streams_per_device = 1, .max_idle_completion_events_per_device = 1});
  auto& resources = runtime.device_resources(0);
  auto stream = resources.streams().acquire();
  uni20::test::CudaStreamGate gate;
  gate.close(stream.native_handle(), 0);
  auto first = stream.record_completion();
  auto copy = first;
  first = {};
  EXPECT_EQ(resources.idle_completion_event_count(), 0u);
  auto second = stream.record_completion();
  EXPECT_FALSE(second.ready());
  copy = {};
  EXPECT_EQ(resources.idle_completion_event_count(), 1u);
  second = {};
  EXPECT_EQ(resources.idle_completion_event_count(), 1u);
  // The native default stream leaves the cached event available to the leased stream.
  auto native = uni20::cuda::Completion::record(0, nullptr);
  EXPECT_EQ(resources.idle_completion_event_count(), 1u);
  gate.open();
  native.synchronize();
}

TEST_F(CudaDeviceTest, PerThreadReservationRejectsRecordingOnAnotherThread)
{
  uni20::cuda::ScopedDevice device(0);
  auto check_handoff = [](cudaStream_t producer) {
    auto pending = uni20::cuda::PreparedCompletion::for_native_stream(0, producer);
    auto same_thread = uni20::cuda::PreparedCompletion::for_native_stream(0, producer);
    uni20::test::CudaStreamGate gate;
    gate.close(cudaStreamPerThread, 0);
    auto reference = std::move(same_thread).record();
    ASSERT_TRUE(gate.wait_entered());
    EXPECT_FALSE(reference.ready());

    auto handoff = std::async(std::launch::async, [pending = std::move(pending)]() mutable {
      uni20::cuda::ScopedDevice device(0);
      auto token = std::move(pending).record();
      uni20::cuda::check(cudaStreamSynchronize(cudaStreamPerThread), "drain recording thread's stream", 0);
      EXPECT_FALSE(token.ready()) << "published the recording thread's stream tail while the producer was blocked";
    });
    EXPECT_THROW(handoff.get(), std::logic_error);
    EXPECT_FALSE(reference.ready());
    gate.open();
    reference.synchronize();
  };
  check_handoff(cudaStreamPerThread);
#if defined(CUDA_API_PER_THREAD_DEFAULT_STREAM)
  check_handoff(nullptr);
#endif
}

TEST_F(CudaDeviceTest, ExplicitStreamReservationsCanBeRecordedOnAnotherThread)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 1});
  auto stream = runtime.device_resources(0).streams().acquire();
  auto native = uni20::cuda::PreparedCompletion::for_native_stream(0, stream.native_handle());
  auto leased = stream.prepare_completion();
  uni20::test::CudaStreamGate gate;
  gate.close(stream.native_handle(), 0);
  auto handoff = std::async(std::launch::async, [native = std::move(native), leased = std::move(leased)]() mutable {
    return std::pair{std::move(native).record(), std::move(leased).record()};
  });
  auto [native_tail, leased_tail] = handoff.get();
  EXPECT_FALSE(native_tail.ready());
  EXPECT_FALSE(leased_tail.ready());
  gate.open();
  native_tail.synchronize();
  leased_tail.synchronize();
}

TEST_F(CudaDeviceTest, NativeRecordingWithNoCurrentContextUsesAOneShotEvent)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 1});
  auto& resources = runtime.device_resources(0);
  auto stream = resources.streams().acquire();
  auto get_current = uni20::test::cuda_driver_entry_point<PFN_cuCtxGetCurrent_v4000>("cuCtxGetCurrent");

  std::async(std::launch::async, [get_current, native = stream.native_handle()] {
    CUcontext current{};
    ASSERT_EQ(get_current(&current), CUDA_SUCCESS);
    ASSERT_EQ(current, nullptr);
    uni20::cuda::Completion::record(0, native).synchronize();
  }).get();
  EXPECT_EQ(resources.idle_completion_event_count(), 0u);

  stream.record_completion().synchronize();
  EXPECT_EQ(resources.idle_completion_event_count(), 1u);
}

TEST_F(CudaDeviceTest, DrainedLeaseReturnsAtOnceAndBusyOrSharedLeasesTakeTheOrdinaryPath)
{
  uni20::cuda::StreamPool pool({.device = 0, .stream_count = 1});
  {
    auto stream = pool.acquire();
    stream.record_completion().synchronize();
    std::move(stream).release_after_host_wait();
  }
  EXPECT_EQ(pool.idle_stream_count(), 1u);
  EXPECT_EQ(pool.pending_stream_count(), 0u);

  uni20::test::CudaStreamGate gate;
  {
    auto stream = pool.acquire();
    uni20::cuda::ScopedDevice device(0);
    gate.close(stream.native_handle(), 0);
    bool const entered = gate.wait_entered();
    if (!entered) gate.open();
    ASSERT_TRUE(entered);
    std::move(stream).release_after_host_wait();
  }
  EXPECT_EQ(pool.pending_stream_count(), 1u);
  gate.open();
  pool.synchronize();
  EXPECT_EQ(pool.idle_stream_count(), 1u);

  {
    auto stream = pool.acquire();
    auto shared = stream;
    std::move(stream).release_after_host_wait();
    EXPECT_EQ(pool.leased_stream_count(), 1u);
  }
  pool.synchronize();
  EXPECT_EQ(pool.idle_stream_count(), 1u);
}
