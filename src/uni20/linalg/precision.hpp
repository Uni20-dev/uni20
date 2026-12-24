#pragma once

#include <uni20/core/runtime_precision.hpp>
#include <uni20/linalg/dispatch.hpp>

#include <optional>

namespace uni20::linalg::detail
{
/// \brief Validate the result precision, lower it to a scalar-specific kernel signature and dispatch,
///        returning a dispatch failure instead of raising it.
/// \details Fixed scalar types encode precision in their type; runtime scalar
///          kernels receive the concrete operation precision explicitly.
///          An invalid precision still raises before any backend is tried.
/// \return No value when a backend performed the operation, otherwise the error `dispatch_at_precision` raises.
template <class S, class Selector, class Operation, class... Args>
  requires((has_runtime_precision_v<S> &&
            requires(Selector&& selector, Operation const& op, Precision p, Args&&... args) {
              dispatch_kernel_or_error(std::forward<Selector>(selector), op, std::forward<Args>(args)..., p);
            }) ||
           (!has_runtime_precision_v<S> &&
            requires(Selector&& selector, Operation const& op, Args&&... args) {
              dispatch_kernel_or_error(std::forward<Selector>(selector), op, std::forward<Args>(args)...);
            }))
[[nodiscard]] std::optional<KernelDispatchError>
dispatch_at_precision_or_error(Selector&& selector, Operation const& operation, Precision p, Args&&... args)
{
  require_precision<S>(p);
  if constexpr (has_runtime_precision_v<S>)
    return dispatch_kernel_or_error(std::forward<Selector>(selector), operation, std::forward<Args>(args)..., p);
  else
    return dispatch_kernel_or_error(std::forward<Selector>(selector), operation, std::forward<Args>(args)...);
}

/// \brief Dispatch like `dispatch_at_precision_or_error`, raising a dispatch failure.
template <class S, class Selector, class Operation, class... Args>
  requires((has_runtime_precision_v<S> &&
            requires(Selector&& selector, Operation const& op, Precision p, Args&&... args) {
              dispatch_kernel(std::forward<Selector>(selector), op, std::forward<Args>(args)..., p);
            }) ||
           (!has_runtime_precision_v<S> &&
            requires(Selector&& selector, Operation const& op, Args&&... args) {
              dispatch_kernel(std::forward<Selector>(selector), op, std::forward<Args>(args)...);
            }))
void dispatch_at_precision(Selector&& selector, Operation const& operation, Precision p, Args&&... args)
{
  if (auto error = dispatch_at_precision_or_error<S>(std::forward<Selector>(selector), operation, p,
                                                     std::forward<Args>(args)...))
    tracer::raise(std::move(*error));
}
} // namespace uni20::linalg::detail
