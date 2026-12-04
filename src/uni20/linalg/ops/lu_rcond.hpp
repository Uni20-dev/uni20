#pragma once

#include <uni20/linalg/backends/lapack/lu_rcond.hpp>
#include <uni20/linalg/detail/condition_probe.hpp>
#include <uni20/linalg/ops/lu.hpp>
#include <uni20/linalg/ops/matrix_norm.hpp>
#include <uni20/tensor/allocate_like.hpp>

namespace uni20::linalg
{
/// \brief Reciprocal condition estimate, present only on numerical success.
/// \details Estimates 1/(norm(A)*norm(inv(A))) in the stated norm, at factor
///          precision. It is not an error bound. Zero may indicate underflow
///          or an unusably ill-conditioned matrix; it is a successful estimate.
template <Real R> struct LuConditionResult
{
    SolveInfo info = {};
    MatrixNorm norm = MatrixNorm::One;
    std::optional<R> estimate = {};
};

/// \brief Estimate conditioning using an explicitly supplied original matrix norm.
/// \details Preserves factors on every outcome. The supplied norm must describe
///          A after conversion to factor precision, using mathematical complex
///          magnitudes. The estimator uses ordinary and adjoint LU solves. An overflowing probe yields a successful
///          zero estimate. A nonfinite original norm reports nonfinite_result.
///          Empty factors have reciprocal condition one.
template <KernelBackendSelector Backend, RealOrComplex S, class Storage>
[[nodiscard]] auto lu_rcond_with_info(Backend&& backend, LuFactorization<S, Storage> const& factor, MatrixNorm norm,
                                      make_real_t<S> const& original_norm)
{
  using R = make_real_t<S>;
  using condition_detail::Probe;
  (void)condition_detail::norm_code(norm);
  ERROR_IF(original_norm < 0, "original matrix norm must be nonnegative");
  auto p = factor.precision();
  auto n = factor.order();
  auto zero = scalar_at_precision<R>(0, p), one = scalar_at_precision<R>(1, p);
  LuConditionResult<R> result{.norm = norm};
  if (!n)
  {
    result.estimate = one;
    return result;
  }
  R anorm = scalar_at_precision<R>(original_norm, p);
  if (!uni20::isfinite(anorm))
  {
    result.info.status = SolveStatus::nonfinite_result;
    return result;
  }
  if (anorm == 0)
  {
    result.estimate = zero;
    return result;
  }

  // Estimate ||scale * inv(A)||_1 (or its adjoint for the infinity norm).
  // This common scale also keeps probes representable for uniformly tiny or large A.
  R scale = math::sqrt(anorm);
  auto x = make_tensor_like(uninitialized, factor.packed(), p, n, 1);
  auto solve = [&](bool dual) {
    auto info =
        detail::apply_lu_solve(lu_solve_op{.adjoint = dual != (norm == MatrixNorm::Infinity)}, backend, factor, x);
    // Successful factorization and the finite original norm establish finite inputs.
    // An overflowing probe gives an unbounded inverse-norm estimate at this precision.
    if (info.status == SolveStatus::nonfinite_result)
      result.estimate = zero;
    else
      result.info = info;
    return info.succeeded();
  };
  auto probe_norm = [&] { return matrix_norm_host(x, MatrixNorm::One); };
  condition_detail::set_probe(x, Probe::uniform, scale, 0);
  if (!solve(false)) return result;
  R estimate = probe_norm();
  if (n > 1)
  {
    // Higham's coordinate search. A non-improving estimate or a repeated
    // maximizing coordinate ends the search before the final alternating probe.
    std::size_t last = n;
    for (int iter = 0; iter < 4; ++iter)
    {
      condition_detail::set_probe(x, Probe::phase, scale, 0);
      if (!solve(true)) return result;
      auto j = condition_detail::max_entry(x);
      if (j == last) break;
      last = j;
      condition_detail::set_probe(x, Probe::basis, scale, j);
      if (!solve(false)) return result;
      R next = probe_norm();
      if (next <= estimate) break;
      estimate = std::move(next);
    }
    condition_detail::set_probe(x, Probe::alternating, scale, 0);
    if (!solve(false)) return result;
    // The alternating probe's unscaled 1-norm is 3*n/2.
    R alt =
        (probe_norm() / scalar_at_precision<R>(n, p)) * (scalar_at_precision<R>(2, p) / scalar_at_precision<R>(3, p));
    if (alt > estimate) estimate = std::move(alt);
  }
  if (estimate > zero)
  {
    // A positive infinite inverse norm gives a successful zero reciprocal.
    R reciprocal = (scale / anorm) / estimate;
    if (uni20::isfinite(reciprocal))
      result.estimate = std::move(reciprocal);
    else
      result.info.status = SolveStatus::nonfinite_result;
  }
  else
    result.info.status = SolveStatus::nonfinite_result;
  return result;
}

/// \brief Estimate conditioning from retained original norms; missing capture is an ordinary error.
template <KernelBackendSelector Backend, RealOrComplex S, class Storage>
[[nodiscard]] auto lu_rcond_with_info(Backend&& backend, LuFactorization<S, Storage> const& factor,
                                      MatrixNorm norm = MatrixNorm::One)
{
  (void)condition_detail::norm_code(norm);
  ERROR_IF(!factor.norms(), "LU norms were not retained; supply the original norm explicitly");
  return lu_rcond_with_info(std::forward<Backend>(backend), factor, norm,
                            norm == MatrixNorm::One ? factor.norms()->one : factor.norms()->infinity);
}

/// \brief Estimate with default dispatch and an explicit original norm.
template <RealOrComplex S, class Storage>
[[nodiscard]] auto lu_rcond_with_info(LuFactorization<S, Storage> const& factor, MatrixNorm norm,
                                      make_real_t<S> const& original_norm)
{
  return lu_rcond_with_info(select_backend_for<Tensor<S, 2, Storage, ColumnMajor>>(lu_solve_op{}), factor, norm,
                            original_norm);
}

/// \brief Estimate with default dispatch and the norms retained during factorization.
template <RealOrComplex S, class Storage>
[[nodiscard]] auto lu_rcond_with_info(LuFactorization<S, Storage> const& factor, MatrixNorm norm = MatrixNorm::One)
{
  return lu_rcond_with_info(select_backend_for<Tensor<S, 2, Storage, ColumnMajor>>(lu_solve_op{}), factor, norm);
}

/// \brief Return the reciprocal condition estimate; numerical failure uses the terminal error policy.
template <class... Args>
  requires requires(Args&&... args) { lu_rcond_with_info(std::forward<Args>(args)...); }
[[nodiscard]] auto lu_rcond(Args&&... args)
{
  auto result = lu_rcond_with_info(std::forward<Args>(args)...);
  detail::require_lu_success(result.info);
  return std::move(*result.estimate);
}
} // namespace uni20::linalg
