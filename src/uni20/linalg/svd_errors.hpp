#pragma once

/**
 * \file svd_errors.hpp
 * \ingroup linalg
 * \brief Errors raised by the exact dense singular value decompositions.
 */

#include <uni20/common/presentation.hpp>
#include <uni20/linalg/dispatch_error.hpp>
#include <uni20/linalg/dispatch_error_presentation.hpp>
#include <uni20/linalg/operation_tags.hpp>

#include <fmt/core.h>
#include <string>

namespace uni20::linalg
{

/// \brief Dispatch failure of an SVD call that requested a non-`Default` driver.
/// \details It carries the requested driver and names it in `what()` and in the report. It does not say why the
///          backends declined: the backend attempts carry each backend's own result, which need not concern the
///          driver. A kernel that declines a call because of its driver returns `unsupported_instance`. The
///          operation name, failure category and backend attempts are those of the failed walk. The report that
///          names the driver is produced by the `diagnostic_report` overload chosen for the static type
///          `SvdDriverDispatchError` (the abort path and a `catch` of that type); `what()` names the driver through
///          any base reference.
class SvdDriverDispatchError : public KernelDispatchError {
  public:
    /// \brief Add the requested driver to the failure of a backend walk.
    /// \param driver Requested SVD driver.
    /// \param cause Failure of the backend walk, whose operation, failure category and attempts are kept.
    SvdDriverDispatchError(SvdDriver driver, KernelDispatchError const& cause)
        : KernelDispatchError(cause.operation(), cause.failure(), cause.backend_attempts()), driver_(driver),
          message_("kernel dispatch failed for operation '" + cause.operation() + "' with SVD driver '" +
                   std::string(svd_driver_name(driver)) +
                   "': " + std::string(detail::kernel_dispatch_failure_name(cause.failure())))
    {}

    /// \brief Return the requested SVD driver.
    [[nodiscard]] SvdDriver driver() const noexcept { return driver_; }

    /// \brief Return the message naming the driver and the operation.
    [[nodiscard]] char const* what() const noexcept override { return message_.c_str(); }

  private:
    SvdDriver driver_;
    std::string message_;
};

/// \brief Build the presentation report of a failed SVD dispatch, naming the requested driver.
inline presentation::report_builder diagnostic_report(SvdDriverDispatchError const& error)
{
  return detail::kernel_dispatch_error_report(error, fmt::format("Kernel dispatch failed for '{}' with SVD driver '{}'",
                                                                 error.operation(), svd_driver_name(error.driver())));
}

} // namespace uni20::linalg
