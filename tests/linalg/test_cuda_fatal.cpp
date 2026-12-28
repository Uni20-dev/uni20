#include "../backend/cuda/test_cuda_stream_gate.hpp"
#include <uni20/async/debug_cuda_scheduler.hpp>
#include <uni20/backend/cuda/cuda_error.hpp>
#include <uni20/linalg/async/reductions.hpp>
#include <uni20/tensor/copy.hpp>
#if UNI20_BACKEND_CUBLAS
#include <uni20/backend/cublas/cublas_error.hpp>
#include <uni20/backend/cublas/execution.hpp>
#endif
#if UNI20_BACKEND_CUSOLVER
#include <uni20/backend/cusolver/cusolver_error.hpp>
#include <uni20/backend/cusolver/execution.hpp>
#endif

#if UNI20_BACKEND_CUTENSORNET
#include <uni20/backend/cutensornet/execution.hpp>
#endif

#include <gtest/gtest.h>

#include <array>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <future>
#include <latch>
#include <memory>
#include <unistd.h>
#include <utility>

cudaError_t launch_fatal_test_kernel(cudaStream_t, bool, unsigned);
cudaError_t launch_debug_precondition_test_kernel();

namespace
{
using namespace uni20;
namespace cuda = uni20::cuda;

// Only the subprocess running the flagged operation changes these. All other
// tests in the executable pass straight through to the CUDA runtime.
thread_local bool fault_at_sync = false;
thread_local test::CudaStreamGate* open_on_query = nullptr;
thread_local cudaStream_t fault_after_completed_query = nullptr;
thread_local unsigned event_queries = 0;

void report_hook(cuda::FatalError const& error) noexcept
{
  static unsigned calls = 0;
  if (++calls != 1 || error.status != cudaErrorAssert || error.device != 0 || error.location.line() == 0)
    std::_Exit(12);
  std::fputs("fatal hook completed\n", stderr);
}

class CudaFatalTest : public testing::Test {
  protected:
    void SetUp() override
    {
      GTEST_FLAG_SET(death_test_style, "threadsafe");
      int count = 0;
      if (cudaGetDeviceCount(&count) != cudaSuccess || !count) GTEST_SKIP() << "CUDA device unavailable";
    }
};

void arm_child()
{
  alarm(60); // A missing callback must fail the test even if the acquisition hangs.
  tracer::get_formatting_options().set_errors_abort(false);
  cuda::set_fatal_error_hook(report_hook);
}

void enqueue_gated_assertion(test::CudaStreamGate& gate, cudaStream_t stream)
{
  // Lazy module loading can synchronize the device. Load before closing the
  // gate so the assertion cannot surface until after launch status is checked.
  cuda::check(launch_fatal_test_kernel(stream, false, 1), "warm assertion kernel", 0);
  gate.close(stream, 0);
  cuda::check(launch_fatal_test_kernel(stream, true, 1), "enqueue gated assertion", 0);
}

template <class Pool> void fault_while_waiting(Pool& pool, cuda::Stream const& stream, auto& lease)
{
  test::CudaStreamGate gate;
  enqueue_gated_assertion(gate, stream.native_handle());
  lease = {};
  open_on_query = &gate;
  (void)pool.acquire();
}
} // namespace

extern "C" cudaError_t __real_cudaStreamSynchronize(cudaStream_t stream);
extern "C" cudaError_t __wrap_cudaStreamSynchronize(cudaStream_t stream)
{
  if (std::exchange(fault_at_sync, false))
  {
    uni20::test::CudaStreamGate gate;
    enqueue_gated_assertion(gate, stream);
  }
  return __real_cudaStreamSynchronize(stream);
}

extern "C" cudaError_t __real_cudaEventQuery(cudaEvent_t event);
extern "C" cudaError_t __wrap_cudaEventQuery(cudaEvent_t event)
{
  ++event_queries;
  auto const status = __real_cudaEventQuery(event);
  if (status == cudaSuccess && fault_after_completed_query)
  {
    uni20::test::CudaStreamGate gate;
    enqueue_gated_assertion(gate, std::exchange(fault_after_completed_query, nullptr));
  }
  if (status == cudaErrorNotReady && open_on_query) std::exchange(open_on_query, nullptr)->open();
  return status;
}

namespace
{
TEST_F(CudaFatalTest, ReportsDeviceAssertionBeforeCallingHookAndAborting)
{
  auto child = [] {
    arm_child();
    auto runtime = cuda::initialize({.device_ordinals = {0}});
    auto stream = runtime.device_resources(0).streams().acquire();
    fault_at_sync = true;
    stream.synchronize();
  };
  EXPECT_EXIT(child(), testing::KilledBySignal(SIGABRT),
              "Fatal CUDA error cudaErrorAssert \\(710\\), device 0, observed by cudaStreamSynchronize at "
              ".*runtime.cpp:[0-9]+.*Aborting.\nfatal hook completed");
}

TEST_F(CudaFatalTest, DebugPreconditionReportsExpressionAndDeviceAssertion)
{
  auto child = [] {
    arm_child();
    cuda::check(cudaSetDevice(0), "select device for debug assertion", 0);
    cuda::check(launch_debug_precondition_test_kernel(), "launch debug assertion", 0);
    cuda::check(cudaDeviceSynchronize(), "wait for debug assertion", 0);
  };
  EXPECT_EXIT(child(), testing::KilledBySignal(SIGABRT),
              "DEBUG_PRECONDITION\\(n > 0, n\\).*cudaErrorAssert .*device 0.*fatal hook completed");
}

TEST_F(CudaFatalTest, ConcurrentCleanupFinishesWhileTheFirstObserverRunsTheHook)
{
  auto child = [] {
    arm_child();
    auto runtime = cuda::initialize({.device_ordinals = {0}, .streams_per_device = 2});
    auto& resources = runtime.device_resources(0);
    auto stream = resources.streams().acquire();
    auto fault = resources.streams().acquire();
    auto buffer = std::make_unique<cuda::CudaBuffer<int>>(resources, 1, stream);
    auto write = buffer->write_synchronized_with(stream);
    auto event = stream.record_completion();
    static std::latch reported(1), cleaned(1);
    cuda::set_fatal_error_hook([](cuda::FatalError const& error) noexcept {
      reported.count_down();
      cleaned.wait();
      report_hook(error);
    });
    auto other = std::async(std::launch::async, [&] {
      reported.wait();
      write.release();
      event = {};
      buffer.reset();
      stream = {};
      cleaned.count_down();
      cuda::check(cudaErrorAssert, "concurrent observer", 0);
    });
    fault_at_sync = true;
    fault.synchronize();
  };
  EXPECT_EXIT(child(), testing::KilledBySignal(SIGABRT),
              "cudaErrorAssert .*observed by cudaStreamSynchronize.*Aborting.\nfatal hook completed");
}

TEST_F(CudaFatalTest, PooledSumReportsOriginalErrorWithLiveWorkspaceGuard)
{
  auto child = [] {
    arm_child();
    auto runtime = cuda::initialize({.device_ordinals = {0}});
    async::DebugCudaScheduler scheduler;
    async::ScopedScheduler installed(&scheduler);
    Tensor<double, 1> host(4096);
    host[0] = 3;
    async::Async<CudaTensor<double, 1>> input(to_device(host, 0));
    if (sum_host(input).get_wait(scheduler) != 3) std::_Exit(11);
    fault_at_sync = true;
    (void)sum_host(input).get_wait(scheduler);
  };
  EXPECT_EXIT(child(), testing::KilledBySignal(SIGABRT),
              "cudaErrorAssert \\(710\\), device 0, observed by synchronize CUDA reference reduction at "
              ".*reductions.hpp:[0-9]+.*Aborting.\nfatal hook completed");
}

TEST_F(CudaFatalTest, BlockedStreamAcquisitionObservesFaultAfterFirstPendingQuery)
{
  auto child = [] {
    arm_child();
    cuda::StreamPool pool({.device = 0, .stream_count = 1});
    auto lease = pool.acquire();
    fault_while_waiting(pool, lease, lease);
  };
  EXPECT_EXIT(child(), testing::KilledBySignal(SIGABRT),
              "cudaErrorAssert \\(710\\), device 0, observed by cudaEventQuery.*Aborting.\nfatal hook completed");
}

TEST_F(CudaFatalTest, ContendedAcquisitionDetectsWorkSubmittedAfterTheSnapshot)
{
  auto child = [] {
    arm_child();
    cuda::StreamPool pool({.device = 0, .stream_count = 1});
    auto lease = pool.acquire();
    if (event_queries != 0) std::_Exit(17);
    fault_after_completed_query = lease.native_handle();
    (void)pool.acquire();
  };
  EXPECT_EXIT(child(), testing::KilledBySignal(SIGABRT),
              "cudaErrorAssert .*device 0, observed by cudaEventQuery.*Aborting.\nfatal hook completed");
}

#if UNI20_BACKEND_CUBLAS || UNI20_BACKEND_CUSOLVER
// Let the assertion complete before checking the provider result so the first
// Uni20 check sees the failed context regardless of host/device scheduling.
void fail_device_in_abort_mode()
{
  alarm(60);
  if (!tracer::get_formatting_options().errors_abort()) std::_Exit(19);
  cuda::set_fatal_error_hook(report_hook);
  if (cudaSetDevice(0) != cudaSuccess) std::_Exit(20);
  auto const launch = launch_fatal_test_kernel(nullptr, true, 1);
  if (launch != cudaSuccess && launch != cudaErrorAssert) std::_Exit(21);
  if (cudaStreamSynchronize(nullptr) != cudaErrorAssert) std::_Exit(22);
  (void)cudaGetLastError();
}

template <class Pool> void fault_while_waiting_for_handle()
{
  arm_child();
  cuda::StreamPool streams({.device = 0, .stream_count = 2});
  Pool pool(streams, 1);
  auto lease = pool.acquire();
  fault_while_waiting(pool, lease.stream(), lease);
}
#endif

#if UNI20_BACKEND_CUBLAS
TEST_F(CudaFatalTest, CublasFailureReportsDeviceAssertionInDefaultAbortMode)
{
  auto child = [] {
    fail_device_in_abort_mode();
    cublasHandle_t handle{};
    cublas::check(cublasCreate(&handle), "cublasCreate", 0);
  };
  EXPECT_EXIT(child(), testing::KilledBySignal(SIGABRT),
              "cudaErrorAssert \\(710\\), device 0, observed by cublasCreate at "
              ".*test_cuda_fatal.cpp:[0-9]+.*Aborting.\nfatal hook completed");
}

TEST_F(CudaFatalTest, BlockedCublasHandleObservesFaultWithSpareStream)
{
  EXPECT_EXIT(fault_while_waiting_for_handle<cublas::ExecutionPool>(), testing::KilledBySignal(SIGABRT),
              "cudaErrorAssert \\(710\\), device 0, observed by cudaEventQuery.*Aborting.\nfatal hook completed");
}
#endif

#if UNI20_BACKEND_CUSOLVER
TEST_F(CudaFatalTest, CusolverFailureReportsDeviceAssertionInDefaultAbortMode)
{
  auto child = [] {
    fail_device_in_abort_mode();
    cusolverDnHandle_t handle{};
    cusolver::check(cusolverDnCreate(&handle), "cusolverDnCreate", 0);
  };
  EXPECT_EXIT(child(), testing::KilledBySignal(SIGABRT),
              "cudaErrorAssert \\(710\\), device 0, observed by cusolverDnCreate at "
              ".*test_cuda_fatal.cpp:[0-9]+.*Aborting.\nfatal hook completed");
}

TEST_F(CudaFatalTest, BlockedCusolverHandleObservesFaultWithSpareStream)
{
  EXPECT_EXIT(fault_while_waiting_for_handle<cusolver::ExecutionPool>(), testing::KilledBySignal(SIGABRT),
              "cudaErrorAssert \\(710\\), device 0, observed by cudaEventQuery.*Aborting.\nfatal hook completed");
}
#endif

#if UNI20_BACKEND_CUTENSORNET
TEST_F(CudaFatalTest, BlockedCutensornetHandleObservesDeviceFault)
{
  auto child = [] {
    // Creating the first cuTensorNet handle can JIT-compile with a cold CUDA cache.
    alarm(120);
    auto runtime = cuda::initialize({.device_ordinals = {0}, .max_cutensornet_handles_per_device = 1});
    auto& resources = runtime.device_resources(0);
    auto& pool = cutensornet::handle_pool(resources);
    auto held = pool.acquire();
    auto stream = resources.streams().acquire();
    arm_child();
    fault_while_waiting(pool, stream, stream);
  };
  EXPECT_EXIT(child(), testing::KilledBySignal(SIGABRT),
              "cudaErrorAssert .*device 0, observed by cudaEventQuery.*Aborting.\nfatal hook completed");
}
#endif

TEST_F(CudaFatalTest, RecoverableErrorsAllowSubsequentWork)
{
  auto child = [] {
    tracer::get_formatting_options().set_errors_abort(false);
    cuda::set_fatal_error_hook([](cuda::FatalError const&) noexcept { std::_Exit(13); });
    auto rejected = launch_fatal_test_kernel(nullptr, false, 0);
    if (rejected != cudaErrorInvalidConfiguration && rejected != cudaErrorInvalidValue) std::_Exit(14);
    std::size_t free, total;
    cuda::check(cudaMemGetInfo(&free, &total), "query device capacity", 0);
    void* data = nullptr;
    auto oom = cudaMalloc(&data, total + 1);
    if (oom != cudaErrorMemoryAllocation) std::_Exit(18);
    (void)cudaGetLastError();
    for (auto status : std::array{rejected, oom, cudaErrorInvalidValue})
    {
      try
      {
        cuda::check(status, "recoverable operation", 0);
        std::_Exit(15);
      }
      catch (cuda::CudaRuntimeError const& error)
      {
        if (error.status() != status) std::_Exit(16);
      }
    }
#if UNI20_BACKEND_CUBLAS
    try
    {
      cublas::check(CUBLAS_STATUS_ALLOC_FAILED, "recoverable cuBLAS failure", 0);
      std::_Exit(23);
    }
    catch (cublas::CublasError const& error)
    {
      if (error.status() != CUBLAS_STATUS_ALLOC_FAILED) std::_Exit(24);
    }
#endif
#if UNI20_BACKEND_CUSOLVER
    try
    {
      cusolver::check(CUSOLVER_STATUS_INTERNAL_ERROR, "recoverable cuSOLVER failure", 0);
      std::_Exit(25);
    }
    catch (cusolver::CusolverError const& error)
    {
      if (error.status() != CUSOLVER_STATUS_INTERNAL_ERROR) std::_Exit(26);
    }
#endif
    cuda::check(launch_fatal_test_kernel(nullptr, false, 1), "healthy launch", 0);
    cuda::check(cudaStreamSynchronize(nullptr), "healthy stream", 0);
    std::_Exit(0);
  };
  EXPECT_EXIT(child(), testing::ExitedWithCode(0), "");
}
} // namespace
