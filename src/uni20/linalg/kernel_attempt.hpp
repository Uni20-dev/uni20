#pragma once

/**
 * \file kernel_attempt.hpp
 * \ingroup linalg
 * \brief Allocation-free runtime results for kernel backend attempts.
 */

#include <string_view>

namespace uni20::linalg
{

/// \brief Result of one runtime kernel backend attempt.
/// \details Every value other than `success` is a clean decline: a later
///          backend can still run the operation, if it could have run it
///          before. The backend left the inputs and the values that the
///          operation reads unchanged and committed no result. It may have
///          prepared an output, for example by constructing, resizing or
///          replacing it; a later backend may reuse or replace that. Terminal
///          execution failures are reported through the operation's ordinary
///          error or exception mechanism instead.
///          Dispatch success means the operation was handled. An operation may
///          return a recoverable numerical failure in a separate output, such
///          as SolveInfo, while returning `success` here to prevent fallback.
enum class KernelAttempt
{
  success,
  unsupported_instance,
  unsupported_shape,
  unsupported_layout,
  unsupported_accessor,
  unsupported_transform,
  incompatible_devices,
  unavailable,
  insufficient_resources,
  scratch_limit_exceeded,
  api_version_too_old,
  failed_correctness_probe,
  requires_synchronous_dispatch,
  unsupported_alignment
};

/// \brief Return whether a backend performed the operation.
constexpr bool kernel_attempt_succeeded(KernelAttempt attempt) noexcept { return attempt == KernelAttempt::success; }

/// \brief Return a stable human-readable kernel-attempt result name.
constexpr std::string_view kernel_attempt_name(KernelAttempt attempt) noexcept
{
  switch (attempt)
  {
    case KernelAttempt::success:
      return "success";
    case KernelAttempt::unsupported_instance:
      return "unsupported runtime instance";
    case KernelAttempt::unsupported_shape:
      return "unsupported shape";
    case KernelAttempt::unsupported_layout:
      return "unsupported layout";
    case KernelAttempt::unsupported_alignment:
      return "insufficient operand alignment";
    case KernelAttempt::unsupported_accessor:
      return "unsupported accessor";
    case KernelAttempt::unsupported_transform:
      return "unsupported transform";
    case KernelAttempt::incompatible_devices:
      return "incompatible devices";
    case KernelAttempt::unavailable:
      return "unavailable";
    case KernelAttempt::insufficient_resources:
      return "insufficient resources";
    case KernelAttempt::scratch_limit_exceeded:
      return "per-call scratch limit exceeded";
    case KernelAttempt::api_version_too_old:
      return "provider API version too old";
    case KernelAttempt::requires_synchronous_dispatch:
      return "requires synchronous dispatch";
    case KernelAttempt::failed_correctness_probe:
      return "provider routine failed correctness probe";
  }
  return "unknown kernel attempt";
}

} // namespace uni20::linalg
