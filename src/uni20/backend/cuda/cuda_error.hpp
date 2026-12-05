#pragma once

/**
 * \file cuda_error.hpp
 * \ingroup backend_cuda
 * \brief Structured CUDA runtime failures and checked-call helpers.
 */

#include <cuda_runtime_api.h>

#include <uni20/common/diagnostic_error.hpp>

#include <optional>
#include <source_location>
#include <string>
#include <string_view>

namespace uni20::cuda
{

/// \brief The first observation of a process-fatal CUDA runtime status.
/// \details The observing call can surface an error from earlier asynchronous work.
struct FatalError
{
    cudaError_t status;
    std::string_view operation;
    std::optional<int> device;
    std::source_location location;
};

/// \brief Host-only callback run once after the diagnostic and before abort.
/// \details The callback must return without calling CUDA or waiting for CUDA work.
using FatalErrorHook = void (*)(FatalError const&) noexcept;

/// \brief Replace the process-wide fatal error hook. Pass nullptr to clear it.
void set_fatal_error_hook(FatalErrorHook hook) noexcept;

namespace detail
{
/// Check an error before an exception, cleanup fallback, or provider decline can mask it.
void report_if_fatal(cudaError_t status, std::string_view operation, std::optional<int> device,
                     std::source_location where = std::source_location::current()) noexcept;
/// Check the provider's current CUDA context before reporting a failed provider call.
void check_provider_context(std::string_view operation, int device,
                            std::source_location where = std::source_location::current()) noexcept;
/// True during the report and hook for the failed device (all devices if unknown).
[[nodiscard]] bool fatal_error_latched(int device) noexcept;
// Keep storage referenced by pending CUDA work alive during a terminal report.
void hold_for_fatal_report(int device) noexcept;
/// Check a runtime operation that cannot throw during cleanup.
void check_cleanup(cudaError_t status, char const* operation, int device,
                   std::source_location where = std::source_location::current()) noexcept;
} // namespace detail

/// \brief Exception carrying a failed CUDA runtime operation and status.
class CudaRuntimeError : public uni20::diagnostic_error {
  public:
    /// \brief Construct a CUDA runtime error with optional device context.
    CudaRuntimeError(cudaError_t status, std::string operation, std::optional<int> device = std::nullopt);

    /// \brief Return the CUDA runtime status code.
    [[nodiscard]] cudaError_t status() const noexcept { return status_; }

    /// \brief Return the CUDA runtime operation that failed.
    [[nodiscard]] std::string const& operation() const noexcept { return operation_; }

    /// \brief Return the CUDA symbolic error name.
    [[nodiscard]] std::string const& error_name() const noexcept { return error_name_; }

    /// \brief Return the CUDA runtime error description.
    [[nodiscard]] std::string const& reason() const noexcept { return reason_; }

    /// \brief Return the associated CUDA device ordinal, when known.
    [[nodiscard]] std::optional<int> device() const noexcept { return device_; }

  private:
    cudaError_t status_;
    std::string operation_;
    std::string error_name_;
    std::string reason_;
    std::optional<int> device_;
};

/// \brief Raise a structured CUDA runtime failure through Uni20's error boundary.
[[noreturn]] void raise_runtime_error(cudaError_t status, std::string_view operation,
                                      std::optional<int> device = std::nullopt,
                                      std::source_location where = std::source_location::current());

/// \brief Raise when a CUDA runtime operation did not return `cudaSuccess`.
void check(cudaError_t status, std::string_view operation, std::optional<int> device = std::nullopt,
           std::source_location where = std::source_location::current());

} // namespace uni20::cuda
