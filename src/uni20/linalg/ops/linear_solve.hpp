#pragma once

/**
 * \file linear_solve.hpp
 * \ingroup linalg
 * \brief Destructive-workspace and value-producing dense general solves.
 */

#include <uni20/config.hpp>
#if UNI20_BACKEND_CUSOLVER
#include <uni20/linalg/backends/cusolver/linear_solve.hpp>
#endif
#include <uni20/common/trace.hpp>
#include <uni20/core/scalar_concepts.hpp>
#include <uni20/linalg/backends/cpu/linear_solve.hpp>
#include <uni20/linalg/backends/lapack/linear_solve.hpp>
#include <uni20/linalg/dispatch.hpp>
#include <uni20/linalg/operation_tags.hpp>
#include <uni20/linalg/precision.hpp>
#include <uni20/linalg/solve_info.hpp>
#include <uni20/tensor/concepts.hpp>
#include <uni20/tensor/copy.hpp>
#include <uni20/tensor/precision.hpp>
#include <uni20/tensor/tensor.hpp>
#if UNI20_HAS_MPLAPACK_FLOAT80
#include <uni20/linalg/backends/lapack/linear_solve_binary80.hpp>
#endif

#include <concepts>
#include <type_traits>
#include <utility>

namespace uni20::linalg
{
namespace detail
{
template <class CoefficientTensor, class RhsTensor>
concept CompatibleLinearSolveTensors =
    uni20::MutableRankedTensorView<CoefficientTensor, 2> && uni20::MutableRankedTensorView<RhsTensor, 2> &&
    uni20::RealOrComplex<uni20::tensor_element_t<CoefficientTensor>> &&
    std::same_as<uni20::tensor_element_t<CoefficientTensor>, uni20::tensor_element_t<RhsTensor>>;

template <uni20::RankedTensorView<2> CoefficientTensor, uni20::RankedTensorView<2> RhsTensor>
void require_linear_solve_shape(CoefficientTensor const& coefficients, RhsTensor const& right_hand_sides)
{
  ERROR_IF(coefficients.extent(0) != coefficients.extent(1), "solve requires a square coefficient matrix");
  ERROR_IF(coefficients.extent(0) != right_hand_sides.extent(0),
           "solve coefficient and right-hand-side row counts do not agree");
}

inline void require_solve_success(SolveInfo const& info)
{
  ERROR_IF(info.status == SolveStatus::singular, "found a singular matrix in solve");
  ERROR_IF(info.status == SolveStatus::nonfinite_input, "nonfinite input in solve");
  ERROR_IF(!info.succeeded(), "nonfinite result or rejected pivot in solve");
}
} // namespace detail

/// \brief Solve in place at an explicit operation precision, independent of workspace defaults.
/// \details Owning workspaces of runtime-precision scalars are converted to p before the
///          backend runs, and remain at p whatever the outcome. The exception is a workspace
///          whose finite values would not stay finite at p: it is left as it was, and the status
///          reports the failure. A workspace that is a view must already have precision p,
///          because a view cannot change the precision of its tensor.
///          For fixed scalar types, p must exactly match their native precision.
/// \throws std::invalid_argument If a workspace is a view of a tensor at another precision.
template <KernelBackendSelector BackendSelector, class A, class B>
  requires detail::CompatibleLinearSolveTensors<A, B>
[[nodiscard]] SolveInfo solve_inplace_with_info(BackendSelector&& selector, A&& a, B&& b, Precision p,
                                                SolveOptions<make_real_t<tensor_element_t<A>>> const& options = {})
{
  require_precision<tensor_element_t<A>>(p);
  (void)p.bit_count();
  uni20::detail::require_tensor_precision(a, p, "coefficients");
  uni20::detail::require_tensor_precision(b, p, "right-hand side");
  detail::require_linear_solve_shape(a, b);
  detail::require_solve_options(options);
  auto ad = mdspec_of(a);
  auto bd = mdspec_of(b);
  SolveInfo info;
  uni20::detail::declare_output_precision(a, p, uni20::OutputValues::Workspace);
  uni20::detail::declare_output_precision(b, p, uni20::OutputValues::Workspace);
  detail::dispatch_at_precision<tensor_element_t<A>>(std::forward<BackendSelector>(selector), linear_solve_op{}, p, ad,
                                                     bd, info, options);
  return info;
}

/// \brief Solve in destructive workspaces and return numerical diagnostics.
/// \details The solution is valid only on success. On numerical failure either
///          workspace may be modified; no fallback backend is attempted.
///          Unsupported backends decline without modifying workspaces or diagnostics.
///          Zero-order systems and `N x 0` RHS matrices are successful no-ops,
///          without inspecting matrix values. Shape and option errors remain terminal.
/// \pre The two workspaces do not overlap.
/// \param selector Backend or ordered backend list used to select the solve implementation.
/// \param coefficients Square `N x N` coefficient workspace, overwritten with backend-dependent elimination data.
/// \param right_hand_sides `N x R` RHS workspace, overwritten with the solution on success.
/// \param options Pivot policy in the coefficient scalar's real precision;
///                the zero default rejects exact zero pivots only.
/// \return Numerical status and, for singular or small-pivot failure, the zero-based elimination column.
///         Success provides no residual bound or conditioning guarantee.
template <KernelBackendSelector BackendSelector, class CoefficientTensor, class RhsTensor>
  requires detail::CompatibleLinearSolveTensors<CoefficientTensor, RhsTensor>
[[nodiscard]] SolveInfo solve_inplace_with_info(
    BackendSelector&& selector, CoefficientTensor&& coefficients, RhsTensor&& right_hand_sides,
    SolveOptions<uni20::make_real_t<uni20::tensor_element_t<CoefficientTensor>>> const& options = {})
{
  return solve_inplace_with_info(std::forward<BackendSelector>(selector), std::forward<CoefficientTensor>(coefficients),
                                 std::forward<RhsTensor>(right_hand_sides),
                                 common_default_precision(coefficients, right_hand_sides), options);
}

/// \brief Return numerical solve diagnostics using storage-selected backends.
/// \details Uses the same shape, nonoverlap, mutation and failure contract as
///          the explicit-selector overload. The default pivot tolerance is zero.
/// \return Numerical diagnostics as defined by SolveInfo; success does not certify accuracy.
template <class CoefficientTensor, class RhsTensor>
  requires detail::CompatibleLinearSolveTensors<CoefficientTensor, RhsTensor>
[[nodiscard]] SolveInfo solve_inplace_with_info(
    CoefficientTensor&& coefficients, RhsTensor&& right_hand_sides,
    SolveOptions<uni20::make_real_t<uni20::tensor_element_t<CoefficientTensor>>> const& options = {})
{
  auto selector = select_backend(linear_solve_op{}, coefficients, right_hand_sides);
  return solve_inplace_with_info(selector, std::forward<CoefficientTensor>(coefficients),
                                 std::forward<RhsTensor>(right_hand_sides), options);
}

/// \brief Solve a general system in destructive coefficient and RHS workspaces.
/// \details On return, `right_hand_sides` contains the solution. The
///          coefficient workspace is overwritten with backend factorization
///          data. Any numerical failure is a terminal error. An
///          `N x 0` right-hand side is a vacuous no-op that preserves both
///          workspaces without testing coefficient singularity.
/// \pre The two workspaces do not overlap.
template <KernelBackendSelector BackendSelector, class CoefficientTensor, class RhsTensor>
  requires detail::CompatibleLinearSolveTensors<CoefficientTensor, RhsTensor>
void solve_inplace(BackendSelector&& selector, CoefficientTensor&& coefficients, RhsTensor&& right_hand_sides,
                   std::optional<Precision> requested = {})
{
  auto const info =
      solve_inplace_with_info(std::forward<BackendSelector>(selector), std::forward<CoefficientTensor>(coefficients),
                              std::forward<RhsTensor>(right_hand_sides),
                              requested ? *requested : common_default_precision(coefficients, right_hand_sides));
  detail::require_solve_success(info);
}

/// \brief Solve a general system in destructive workspaces using storage policy.
template <class CoefficientTensor, class RhsTensor>
  requires detail::CompatibleLinearSolveTensors<CoefficientTensor, RhsTensor>
void solve_inplace(CoefficientTensor&& coefficients, RhsTensor&& right_hand_sides, std::optional<Precision> p = {})
{
  detail::require_linear_solve_shape(coefficients, right_hand_sides);
  auto selector = select_backend(linear_solve_op{}, coefficients, right_hand_sides);
  solve_inplace(selector, std::forward<CoefficientTensor>(coefficients), std::forward<RhsTensor>(right_hand_sides), p);
}

/// \brief Preserve inputs and return the dense solution through an explicit selector.
/// \details Coefficients and right-hand sides are materialized into owning
///          column-major work matrices in their original storage domains before destructive dispatch.
template <KernelBackendSelector BackendSelector, uni20::RankedTensorView<2> CoefficientTensor,
          uni20::RankedTensorView<2> RhsTensor>
  requires uni20::RealOrComplex<uni20::tensor_element_t<CoefficientTensor>> &&
           std::same_as<uni20::tensor_element_t<CoefficientTensor>, uni20::tensor_element_t<RhsTensor>>
[[nodiscard]] auto solve(BackendSelector&& selector, CoefficientTensor const& coefficients,
                         RhsTensor const& right_hand_sides, std::optional<Precision> requested = {})
{
  auto p = requested ? *requested : common_default_precision(coefficients, right_hand_sides);
  require_precision<tensor_element_t<CoefficientTensor>>(p);
  detail::require_linear_solve_shape(coefficients, right_hand_sides);
  auto coefficient_work = uni20::make_tensor<uni20::ColumnMajor>(coefficients);
  auto solution = uni20::make_tensor<uni20::ColumnMajor>(right_hand_sides);
  solve_inplace(std::forward<BackendSelector>(selector), coefficient_work, solution, p);
  return solution;
}

/// \brief Preserve inputs and return an owning column-major solution on the RHS device or host.
template <uni20::RankedTensorView<2> CoefficientTensor, uni20::RankedTensorView<2> RhsTensor>
  requires uni20::RealOrComplex<uni20::tensor_element_t<CoefficientTensor>> &&
           std::same_as<uni20::tensor_element_t<CoefficientTensor>, uni20::tensor_element_t<RhsTensor>>
[[nodiscard]] auto solve(CoefficientTensor const& coefficients, RhsTensor const& right_hand_sides,
                         std::optional<Precision> requested = {})
{
  using work_type = decltype(uni20::make_tensor<uni20::ColumnMajor>(right_hand_sides));
  auto selector = select_backend_for<work_type, work_type>(linear_solve_op{});
  return solve(selector, coefficients, right_hand_sides, requested);
}

/// \brief Solve at explicit precision using storage-selected backends.
template <class A, class B>
  requires detail::CompatibleLinearSolveTensors<A, B>
[[nodiscard]] SolveInfo solve_inplace_with_info(A&& a, B&& b, Precision p,
                                                SolveOptions<make_real_t<tensor_element_t<A>>> const& options = {})
{
  auto selector = select_backend(linear_solve_op{}, a, b);
  return solve_inplace_with_info(selector, std::forward<A>(a), std::forward<B>(b), p, options);
}

} // namespace uni20::linalg
