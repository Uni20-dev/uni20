#pragma once

/**
 * \file dispatch.hpp
 * \ingroup linalg
 * \brief Operation-tag backend dispatch over tensor-view operands.
 */

#include <uni20/common/trace.hpp>
#include <uni20/linalg/backend_selector.hpp>
#include <uni20/linalg/dispatch_diagnostics.hpp>
#if UNI20_DEBUG_DAG && UNI20_ENABLE_DISPATCH_DIAGNOSTICS
#include <uni20/async/task_registry.hpp>
#endif
#include <uni20/linalg/dispatch_error.hpp>
#include <uni20/linalg/dispatch_error_presentation.hpp>

#include <array>
#include <concepts>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace uni20::linalg
{

/// \brief Set to true for a backend/operation pair that can run only under synchronous dispatch.
template <class Backend, class Op> inline constexpr bool kernel_requires_synchronous_dispatch = false;

namespace detail
{
template <class T> using kernel_type_probe_arg_t = std::remove_reference_t<T>&;

template <class T> struct is_kernel_acceptance : std::false_type
{};

template <KernelTypeAcceptance Acceptance> struct is_kernel_acceptance<KernelAcceptance<Acceptance>> : std::true_type
{};

template <class Backend, class Op, class... Args> consteval bool backend_has_try_kernel()
{
  return requires {
    {
      try_kernel(std::declval<Backend const&>(), std::declval<Op const&>(),
                 std::declval<kernel_type_probe_arg_t<Args>>()...)
    } -> std::same_as<KernelAttempt>;
  };
}

/// \brief Query one backend's type-level acceptance.
/// \details Argument values are not inspected. Their deduced types are queried
///          through unevaluated lvalue expressions so narrowly constrained
///          backend gates can be detected safely. Runtime dispatch invokes
///          candidates with the same stable lvalue arguments.
template <class Backend, class Op, class... Args> consteval KernelTypeAcceptance backend_type_acceptance()
{
  using backend_type = std::remove_cvref_t<Backend>;
  using op_type = std::remove_cvref_t<Op>;
  if constexpr (requires {
                  kernel_accepts_types(std::declval<backend_type const&>(), std::declval<op_type const&>(),
                                       std::declval<kernel_type_probe_arg_t<Args>>()...);
                })
  {
    using result_type = std::remove_cvref_t<decltype(kernel_accepts_types(
        std::declval<backend_type const&>(), std::declval<op_type const&>(),
        std::declval<kernel_type_probe_arg_t<Args>>()...))>;
    if constexpr (!is_kernel_acceptance<result_type>::value)
    {
      static_assert(is_kernel_acceptance<result_type>::value,
                    "kernel_accepts_types must return kernel_types_no, kernel_types_maybe, or kernel_types_yes");
      return KernelTypeAcceptance::no;
    }
    else
    {
      constexpr auto acceptance = result_type::value;
      if constexpr (acceptance == KernelTypeAcceptance::no)
      {
        return KernelTypeAcceptance::no;
      }
      else
      {
        static_assert(backend_has_try_kernel<backend_type, op_type, Args...>(),
                      "kernel_accepts_types accepted these types, but try_kernel is not available");
        return acceptance;
      }
    }
  }
  return KernelTypeAcceptance::no;
}
} // namespace detail

namespace detail
{
template <class BackendSelector>
using normalized_backend_selector_t =
    std::remove_cvref_t<decltype(normalize_backend_selector(std::declval<BackendSelector>()))>;

template <class Backend, class BackendList> struct PrependBackend;

template <class Backend, class... Backends> struct PrependBackend<Backend, backend_list<Backends...>>
{
    using type = backend_list<Backend, Backends...>;
};

template <class BackendList, class Op, class... Args> struct KernelTypeCandidates;

template <class Op, class... Args> struct KernelTypeCandidates<backend_list<>, Op, Args...>
{
    using type = backend_list<>;
};

template <class Backend, class... Backends, class Op, class... Args>
struct KernelTypeCandidates<backend_list<Backend, Backends...>, Op, Args...>
{
  private:
    using tail = typename KernelTypeCandidates<backend_list<Backends...>, Op, Args...>::type;

  public:
    using type = std::conditional_t<backend_type_acceptance<Backend, Op, Args...>() == KernelTypeAcceptance::no, tail,
                                    typename PrependBackend<Backend, tail>::type>;
};

template <class Op, class... Args, class Backend> constexpr auto candidate_backend_tuple(Backend&& backend)
{
  using backend_type = std::remove_cvref_t<Backend>;
  if constexpr (backend_type_acceptance<backend_type, Op, Args...>() == KernelTypeAcceptance::no)
  {
    return std::tuple<>{};
  }
  else
  {
    return std::tuple<backend_type>{std::forward<Backend>(backend)};
  }
}

template <class Tuple, std::size_t... Index>
constexpr auto backend_list_from_tuple(Tuple&& tuple, std::index_sequence<Index...>)
{
  using tuple_type = std::remove_cvref_t<Tuple>;
  return backend_list<std::tuple_element_t<Index, tuple_type>...>{std::get<Index>(std::forward<Tuple>(tuple))...};
}

template <class Op, class... Args, class... Backends>
consteval KernelTypeAcceptance probe_backend_list_types(std::type_identity<backend_list<Backends...>>)
{
  constexpr bool any_yes = ((backend_type_acceptance<Backends, Op, Args...>() == KernelTypeAcceptance::yes) || ...);
  if constexpr (any_yes)
  {
    return KernelTypeAcceptance::yes;
  }

  constexpr bool any_maybe = ((backend_type_acceptance<Backends, Op, Args...>() == KernelTypeAcceptance::maybe) || ...);
  if constexpr (any_maybe)
  {
    return KernelTypeAcceptance::maybe;
  }

  return KernelTypeAcceptance::no;
}
} // namespace detail

/// \brief Ordered backend-list type whose entries accept the operation argument types.
/// \details Backends with `yes` or `maybe` type acceptance are retained. A
///          missing `kernel_accepts_types` customization is a hard `no` and is
///          omitted. Runtime values and backend state are not inspected.
template <class BackendSelector, class Op, class... Args>
using kernel_type_candidates_t =
    typename detail::KernelTypeCandidates<detail::normalized_backend_selector_t<BackendSelector>,
                                          std::remove_cvref_t<Op>, Args...>::type;

/// \brief Filter a backend selector to candidates accepting the call's argument types.
/// \details The result type is determined entirely at compile time. Retained
///          backend values preserve their original order and state so callers
///          such as conformance tests can exercise each candidate independently.
template <class BackendSelector, class Op, class... Args>
constexpr auto kernel_type_candidates(BackendSelector&& selector, Op const&, Args&&...)
{
  using op_type = std::remove_cvref_t<Op>;
  auto backends = normalize_backend_selector(std::forward<BackendSelector>(selector));
  auto candidates = std::apply(
      []<class... Backends>(Backends&&... backend) {
        return std::tuple_cat(detail::candidate_backend_tuple<op_type, Args...>(std::forward<Backends>(backend))...);
      },
      std::move(backends.entries));
  auto result = detail::backend_list_from_tuple(std::move(candidates),
                                                std::make_index_sequence<std::tuple_size_v<decltype(candidates)>>{});
  static_assert(std::same_as<decltype(result), kernel_type_candidates_t<BackendSelector, Op, Args...>>);
  return result;
}

/// \brief Probe whether a backend selector type can dispatch operation argument types.
/// \details Returns `yes` if any backend accepts all runtime instances, `maybe`
///          if at least one backend may accept an instance, and `no` otherwise.
///          A single backend type is normalized to a one-entry backend list.
template <class BackendSelector, class Op, class... Args> consteval KernelTypeAcceptance probe_dispatch_kernel_types()
{
  using backends_type = detail::normalized_backend_selector_t<BackendSelector>;
  static_assert(is_backend_list_v<backends_type>, "backend selectors must normalize to backend_list");
  return detail::probe_backend_list_types<std::remove_cvref_t<Op>, Args...>(std::type_identity<backends_type>{});
}

/// \brief Probe whether a backend selector can dispatch an operation for the argument types.
/// \details This value-oriented convenience overload delegates to
///          `probe_dispatch_kernel_types`; argument values and backend state are
///          not inspected.
template <class BackendSelector, class Op, class... Args>
constexpr KernelTypeAcceptance probe_dispatch_kernel(BackendSelector&&, Op const&, Args&&...)
{
  return probe_dispatch_kernel_types<BackendSelector, Op, Args...>();
}

namespace detail
{
template <class BackendList, class Op, class... Args>
concept KernelDispatchTypesAccepted =
    probe_backend_list_types<std::remove_cvref_t<Op>, Args...>(std::type_identity<BackendList>{}) !=
    KernelTypeAcceptance::no;

template <class Entity>
concept NamedKernelDispatchEntity = requires {
  { std::remove_cvref_t<Entity>::name } -> std::convertible_to<std::string_view>;
};

template <class... Backends, class Op, class... Args>
std::vector<KernelBackendAttempt>
make_kernel_backend_attempts(backend_list<Backends...> const&,
                             std::span<std::optional<KernelAttempt> const> runtime_results,
                             std::vector<KernelOperandTransfer> transfers, Op const&, Args&&...)
{
  static_assert(NamedKernelDispatchEntity<Op>, "kernel operation tags must define a static name");
  static_assert((NamedKernelDispatchEntity<Backends> && ...), "kernel backends must define a static name");
  CHECK(runtime_results.empty() || runtime_results.size() == sizeof...(Backends));

  std::vector<KernelBackendAttempt> attempts;
  attempts.reserve(sizeof...(Backends));
  std::size_t index = 0;
  auto append_attempt = [&]<class Backend>() {
    constexpr auto acceptance = backend_type_acceptance<Backend, Op, Args...>();
    auto const result = runtime_results.empty() ? std::nullopt : runtime_results[index];
    attempts.push_back(KernelBackendAttempt{
        .backend = std::string(std::remove_cvref_t<Backend>::name),
        .type_acceptance = acceptance,
        .runtime_result = result,
        .api_version_requirement = result == KernelAttempt::api_version_too_old
                                       ? kernel_api_version_requirement<Backend, Op>
                                       : std::string_view{},
    });
    if (result == KernelAttempt::success) attempts.back().operand_transfers = std::move(transfers);
    ++index;
  };
  (append_attempt.template operator()<Backends>(), ...);
  return attempts;
}

template <class... Backends, class Op, class... Args>
dispatch_diagnostics::event
make_kernel_dispatch_diagnostic(backend_list<Backends...> const& backends,
                                std::span<std::optional<KernelAttempt> const> runtime_results,
                                std::vector<KernelOperandTransfer> transfers, Op const& op, Args&&... args)
{
  return dispatch_diagnostics::event{
      .operation = std::string(std::remove_cvref_t<Op>::name),
      .backend_attempts = make_kernel_backend_attempts(backends, runtime_results, std::move(transfers), op, args...),
#if UNI20_DEBUG_DAG && UNI20_ENABLE_DISPATCH_DIAGNOSTICS
      .task = TaskRegistry::current_operation_origin(),
#endif
  };
}

template <KernelDispatchFailure Failure, class... Backends, class Op, class... Args>
KernelDispatchError make_kernel_dispatch_error(backend_list<Backends...> const& backends,
                                               std::span<std::optional<KernelAttempt> const> runtime_results,
                                               Op const& op, Args&&... args)
{
  auto diagnostic = make_kernel_dispatch_diagnostic(backends, runtime_results, {}, op, args...);
  return KernelDispatchError(std::move(diagnostic.operation), Failure, std::move(diagnostic.backend_attempts));
}

// Repair kernels may overload this call to describe the operand copies they actually perform.
template <class Backend, class Op, class... Args>
KernelAttempt try_kernel_with_transfers(Backend const& backend, Op const& op, std::vector<KernelOperandTransfer>*,
                                        Args&... args)
{
  return try_kernel(backend, op, args...);
}

template <std::size_t Index, class... Backends, class Op, class RecordAttempt, class... Args>
bool try_dispatch_kernel_at(backend_list<Backends...> const& backends, Op const& op, RecordAttempt& record_attempt,
                            std::vector<KernelOperandTransfer>* transfers, Args&&... args)
{
  if constexpr (Index == sizeof...(Backends))
  {
    return false;
  }
  else
  {
    using backend_type = std::tuple_element_t<Index, std::tuple<Backends...>>;
    constexpr auto acceptance = backend_type_acceptance<backend_type, Op, Args...>();

    if constexpr (acceptance == KernelTypeAcceptance::yes)
    {
      KernelAttempt const attempt =
          try_kernel_with_transfers(std::get<Index>(backends.entries), op, transfers, args...);
      record_attempt(Index, attempt);
      CHECK(kernel_attempt_succeeded(attempt));
      return true;
    }
    else if constexpr (acceptance == KernelTypeAcceptance::maybe)
    {
      KernelAttempt const attempt =
          try_kernel_with_transfers(std::get<Index>(backends.entries), op, transfers, args...);
      record_attempt(Index, attempt);
      if (kernel_attempt_succeeded(attempt))
      {
        return true;
      }
    }

    return try_dispatch_kernel_at<Index + 1>(backends, op, record_attempt, transfers, args...);
  }
}

template <bool diagnostics_enabled, class... Backends, class Op, class... Args>
[[nodiscard]] std::optional<KernelDispatchError>
dispatch_recorded_backend_list(backend_list<Backends...> const& backends, Op const& op, Args&&... args)
{
  std::array<std::optional<KernelAttempt>, sizeof...(Backends)> runtime_results{};
  auto record_attempt = [&](std::size_t index, KernelAttempt attempt) { runtime_results[index] = attempt; };
  std::vector<KernelOperandTransfer> transfers;
  bool const succeeded =
      try_dispatch_kernel_at<0>(backends, op, record_attempt, diagnostics_enabled ? &transfers : nullptr, args...);
  auto const results = std::span<std::optional<KernelAttempt> const>(runtime_results);

  if (succeeded)
  {
    if constexpr (diagnostics_enabled)
    {
      auto diagnostic = make_kernel_dispatch_diagnostic(backends, results, std::move(transfers), op, args...);
      dispatch_diagnostics::detail::emit(diagnostic, dispatch_diagnostics::detail::current_path());
    }
    return std::nullopt;
  }

  if constexpr (diagnostics_enabled)
  {
    auto diagnostic = make_kernel_dispatch_diagnostic(backends, results, {}, op, args...);
    dispatch_diagnostics::detail::emit(diagnostic, dispatch_diagnostics::detail::current_path());
    return KernelDispatchError(std::move(diagnostic.operation), KernelDispatchFailure::all_candidates_declined,
                               std::move(diagnostic.backend_attempts));
  }
  else
    return make_kernel_dispatch_error<KernelDispatchFailure::all_candidates_declined>(backends, results, op, args...);
}

/// \brief Walk a backend list and return the dispatch failure instead of raising it.
/// \details Makes the same attempts and emits the same diagnostics as `dispatch_backend_list`. A caller
///          may refine the returned error before raising it.
/// \return No value when a backend performed the operation, otherwise the error `dispatch_backend_list` raises.
template <class... Backends, class Op, class... Args>
[[nodiscard]] std::optional<KernelDispatchError>
dispatch_backend_list_or_error(backend_list<Backends...> const& backends, Op const& op, Args&&... args)
{
#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS
  if (dispatch_diagnostics::enabled())
  {
    auto const path = dispatch_diagnostics::detail::nested_path(op.name);
    dispatch_diagnostics::detail::scoped_path const scope(path);
    return dispatch_recorded_backend_list<true>(backends, op, std::forward<Args>(args)...);
  }
#endif
  // A guaranteed fallback ends the walk. Only a diagnostic sink needs earlier declines.
  if constexpr (((backend_type_acceptance<Backends, Op, Args...>() == KernelTypeAcceptance::yes) || ...))
  {
    auto ignore_attempt = [](std::size_t, KernelAttempt) {};
    try_dispatch_kernel_at<0>(backends, op, ignore_attempt, nullptr, std::forward<Args>(args)...);
    return std::nullopt;
  }
  else
    return dispatch_recorded_backend_list<false>(backends, op, std::forward<Args>(args)...);
}

template <class... Backends, class Op, class... Args>
void dispatch_backend_list(backend_list<Backends...> const& backends, Op const& op, Args&&... args)
{
  if (auto error = dispatch_backend_list_or_error(backends, op, std::forward<Args>(args)...))
    tracer::raise(std::move(*error));
}

/// \brief Normalize a selector and dispatch, returning the failure instead of raising it.
/// \details Makes the same attempts and emits the same diagnostics as `dispatch_kernel`.
/// \return No value when a backend performed the operation, otherwise the error `dispatch_kernel` raises.
template <class BackendSelector, class Op, class... Args>
  requires KernelDispatchTypesAccepted<normalized_backend_selector_t<BackendSelector>, Op, Args...>
[[nodiscard]] std::optional<KernelDispatchError> dispatch_kernel_or_error(BackendSelector&& selector, Op op,
                                                                          Args&&... args)
{
  auto backends = normalize_backend_selector(std::forward<BackendSelector>(selector));
  return dispatch_backend_list_or_error(backends, op, std::forward<Args>(args)...);
}
} // namespace detail

/// \brief Normalize a selector and try each eligible backend until one performs the operation.
/// \details A backend returning a decline result must leave a later backend able
///          to run the operation, if it could have run it before: every input
///          and every value that the operation reads is unchanged, and no
///          result is committed. It may otherwise prepare an output before it
///          declines; later backends receive and may reuse or replace that
///          prepared output.
///          Fixed tensor operands are normalized mdspec descriptors;
///          selected backends perform execution-domain acquisition and mdspan
///          lowering.
/// \post On `false`, inputs and values that the operation reads are unchanged;
///       outputs remain valid but may contain provisional backend preparation.
template <class BackendSelector, class Op, class... Args>
  requires detail::KernelDispatchTypesAccepted<detail::normalized_backend_selector_t<BackendSelector>, Op, Args...>
bool try_dispatch_kernel(BackendSelector&& selector, Op op, Args&&... args)
{
  auto backends = normalize_backend_selector(std::forward<BackendSelector>(selector));
#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS
  if (dispatch_diagnostics::enabled())
  {
    auto const path = dispatch_diagnostics::detail::nested_path(op.name);
    dispatch_diagnostics::detail::scoped_path const scope(path);
    constexpr auto backend_count = std::tuple_size_v<decltype(backends.entries)>;
    std::array<std::optional<KernelAttempt>, backend_count> runtime_results{};
    auto record_attempt = [&](std::size_t index, KernelAttempt attempt) { runtime_results[index] = attempt; };
    std::vector<KernelOperandTransfer> transfers;
    bool const succeeded = detail::try_dispatch_kernel_at<0>(backends, op, record_attempt, &transfers, args...);
    auto diagnostic = detail::make_kernel_dispatch_diagnostic(
        backends, std::span<std::optional<KernelAttempt> const>(runtime_results), std::move(transfers), op, args...);
    dispatch_diagnostics::detail::emit(diagnostic, dispatch_diagnostics::detail::current_path());
    return succeeded;
  }
#endif

  auto ignore_attempt = [](std::size_t, KernelAttempt) {};
  return detail::try_dispatch_kernel_at<0>(backends, op, ignore_attempt, nullptr, args...);
}

/// \brief Normalize a selector and dispatch or report that every eligible backend declined.
/// \details Each runtime decline follows the same rule as for
///          `try_dispatch_kernel`: a later backend can still run the operation.
///          Tensor operands remain tensor views until a selected backend lowers
///          them.
template <class BackendSelector, class Op, class... Args>
  requires detail::KernelDispatchTypesAccepted<detail::normalized_backend_selector_t<BackendSelector>, Op, Args...>
void dispatch_kernel(BackendSelector&& selector, Op op, Args&&... args)
{
  auto backends = normalize_backend_selector(std::forward<BackendSelector>(selector));
  detail::dispatch_backend_list(backends, op, std::forward<Args>(args)...);
}

/// \brief Dynamically dispatch an operation, raising even type-level rejection at runtime.
/// \details This boundary is intended for Python bindings and runtime-erased interfaces that must remain callable
///          when the configured backend list has no implementation for the concrete argument types.
template <class BackendSelector, class Op, class... Args>
void dynamic_dispatch_kernel(BackendSelector&& selector, Op op, Args&&... args)
{
  using backends_type = detail::normalized_backend_selector_t<BackendSelector>;
  auto backends = normalize_backend_selector(std::forward<BackendSelector>(selector));
  if constexpr (!detail::KernelDispatchTypesAccepted<backends_type, Op, Args...>)
  {
#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS
    if (dispatch_diagnostics::enabled())
    {
      auto const path = dispatch_diagnostics::detail::nested_path(op.name);
      auto diagnostic = detail::make_kernel_dispatch_diagnostic(
          backends, std::span<std::optional<KernelAttempt> const>{}, {}, op, args...);
      dispatch_diagnostics::detail::emit(diagnostic, path);
      tracer::raise(KernelDispatchError(std::move(diagnostic.operation), KernelDispatchFailure::no_eligible_backend,
                                        std::move(diagnostic.backend_attempts)));
    }
#endif
    tracer::raise(detail::make_kernel_dispatch_error<KernelDispatchFailure::no_eligible_backend>(
        backends, std::span<std::optional<KernelAttempt> const>{}, op, args...));
  }
  else
  {
    detail::dispatch_backend_list(backends, op, std::forward<Args>(args)...);
  }
}

} // namespace uni20::linalg
