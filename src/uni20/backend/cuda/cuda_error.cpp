#include <uni20/backend/cuda/cuda_error.hpp>

#include <uni20/backend/cuda/cuda_error_presentation.hpp>
#include <uni20/common/trace.hpp>

#include <fmt/core.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <utility>

namespace uni20::cuda
{

namespace
{

std::atomic<FatalError const*> first_error{nullptr};
std::atomic<FatalErrorHook> fatal_hook{nullptr};

// Names are static so reporting a failed context needs no further CUDA call.
char const* fatal_error_name(cudaError_t status) noexcept
{
  switch (status)
  {
    case cudaErrorAssert:
      return "cudaErrorAssert";
    case cudaErrorIllegalAddress:
      return "cudaErrorIllegalAddress";
    case cudaErrorLaunchFailure:
      return "cudaErrorLaunchFailure";
    case cudaErrorECCUncorrectable:
      return "cudaErrorECCUncorrectable";
    case cudaErrorLaunchTimeout:
      return "cudaErrorLaunchTimeout";
    case cudaErrorHardwareStackError:
      return "cudaErrorHardwareStackError";
    case cudaErrorIllegalInstruction:
      return "cudaErrorIllegalInstruction";
    case cudaErrorMisalignedAddress:
      return "cudaErrorMisalignedAddress";
    case cudaErrorInvalidAddressSpace:
      return "cudaErrorInvalidAddressSpace";
    case cudaErrorInvalidPc:
      return "cudaErrorInvalidPc";
#if CUDART_VERSION >= 12080
    case cudaErrorTensorMemoryLeak:
      return "cudaErrorTensorMemoryLeak";
#endif
    case cudaErrorContained:
      return "cudaErrorContained";
    case cudaErrorExternalDevice:
      return "cudaErrorExternalDevice";
    case cudaErrorMpsClientTerminated:
      return "cudaErrorMpsClientTerminated";
    default:
      return nullptr;
  }
}

std::string make_message(cudaError_t status, std::string const& operation, std::optional<int> device)
{
  char const* const name = cudaGetErrorName(status);
  char const* const reason = cudaGetErrorString(status);
  if (device.has_value())
  {
    return fmt::format("CUDA operation '{}' failed on device {}: {} ({})", operation, *device,
                       reason == nullptr ? "unknown CUDA error" : reason, name == nullptr ? "unknown" : name);
  }
  return fmt::format("CUDA operation '{}' failed: {} ({})", operation,
                     reason == nullptr ? "unknown CUDA error" : reason, name == nullptr ? "unknown" : name);
}

} // namespace

void set_fatal_error_hook(FatalErrorHook hook) noexcept { fatal_hook.store(hook); }

void detail::report_if_fatal(cudaError_t status, std::string_view operation, std::optional<int> device,
                             std::source_location where) noexcept
{
  auto const* name = fatal_error_name(status);
  if (!name) return;

  // The winner's stack frame lives until abort. Concurrent observers leave the
  // report and the host hook to its owner, even if they observe another status.
  FatalError const error{status, operation, device, where};
  FatalError const* first = nullptr;
  if (!first_error.compare_exchange_strong(first, &error))
  {
    for (;;)
      first_error.wait(first);
  }
  std::fprintf(stderr, "Fatal CUDA error %s (%d), device %d, observed by %.*s at %s:%u. Aborting.\n", name,
               static_cast<int>(status), device.value_or(-1), static_cast<int>(operation.size()),
               operation.empty() ? "" : operation.data(), where.file_name(), where.line());
  std::fflush(stderr);
  if (auto hook = fatal_hook.load()) hook(error);
  std::abort();
}

bool detail::fatal_error_latched(int device) noexcept
{
  auto const* error = first_error.load(std::memory_order_acquire);
  return error && (!error->device || *error->device == device);
}

void detail::hold_for_fatal_report(int device) noexcept
{
  if (fatal_error_latched(device))
    for (;;)
      first_error.wait(first_error.load());
}

void detail::check_provider_context(std::string_view operation, int device, std::source_location where) noexcept
{
  hold_for_fatal_report(device);
  int current = -1;
  auto status = cudaGetDevice(&current);
  if (status == cudaSuccess)
  {
    if (current != device) return;
    // A provider can consume the thread's last error and return only its own status.
    // Query a stream on the bound device without waiting for outstanding work.
    status = cudaStreamQuery(cudaStreamPerThread);
  }
  report_if_fatal(status, operation, device, where);
}

void detail::check_cleanup(cudaError_t status, char const* operation, int device, std::source_location where) noexcept
{
  if (status == cudaSuccess) return;
  hold_for_fatal_report(device);
  report_if_fatal(status, operation, device, where);
  PANIC("CUDA cleanup operation failed", operation, device, cudaGetErrorName(status), cudaGetErrorString(status));
}

CudaRuntimeError::CudaRuntimeError(cudaError_t status, std::string operation, std::optional<int> device)
    : diagnostic_error(make_message(status, operation, device)), status_(status), operation_(std::move(operation)),
      error_name_(cudaGetErrorName(status) == nullptr ? "unknown" : cudaGetErrorName(status)),
      reason_(cudaGetErrorString(status) == nullptr ? "unknown CUDA error" : cudaGetErrorString(status)),
      device_(device)
{}

[[noreturn]] void raise_runtime_error(cudaError_t status, std::string_view operation, std::optional<int> device,
                                      std::source_location where)
{
  detail::report_if_fatal(status, operation, device, where);
  tracer::raise(CudaRuntimeError(status, std::string(operation), device), where);
}

void check(cudaError_t status, std::string_view operation, std::optional<int> device, std::source_location where)
{
  if (status != cudaSuccess)
  {
    raise_runtime_error(status, operation, device, where);
  }
}

} // namespace uni20::cuda
