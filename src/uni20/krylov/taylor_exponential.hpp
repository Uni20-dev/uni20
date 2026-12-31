/**
 * \file taylor_exponential.hpp
 * \brief Matrix-free Taylor action for validation-oriented exponential actions.
 */

#pragma once

#include <uni20/core/assume_exact.hpp>
#include <uni20/krylov/matrix_free.hpp>

#include <algorithm>
#include <cmath>
#include <concepts>
#include <limits>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace uni20::krylov
{

/// \brief Parameters for conservative Taylor scaling exponential actions.
/// \tparam Scalar Real scalar type used for tolerances and norm bounds.
template <uni20::Real Scalar> struct TaylorExponentialParams
{
    /// \brief Absolute tolerance for truncation plus estimated roundoff.
    ///        Zero budgets 100 epsilon for truncation and adds the roundoff
    ///        estimate to the reported target.
    Scalar tolerance = Scalar{};
    /// \brief Target upper bound for `||h A||` in one scaled Taylor step.
    Scalar step_norm_limit = Scalar{1} / Scalar{2};
    /// \brief Maximum Taylor degree allowed within one scaled step.
    int max_taylor_degree = 200;
    /// \brief Maximum number of scaled Taylor steps allowed.
    int max_scaling_steps = 100000;
    /// \brief Throw if a term or state norm becomes nonfinite or an error budget is exceeded.
    ///        When false, a nonfinite iterate gives an infinite error estimate.
    bool throw_on_nonconvergence = true;
    /// \brief Optional diagnostic retention level.
    KrylovDiagnosticsLevel diagnostics = KrylovDiagnosticsLevel::None;
};

/// \brief Diagnostic state for Taylor exponential actions.
/// \tparam Scalar Real scalar type used by diagnostics.
template <uni20::Real Scalar> struct TaylorExponentialDiagnostics
{
    int matvec_count = 0;
    int scaling_steps = 0;
    int max_degree_used = 0;
    int final_step_degree = 0;
    Scalar tolerance = Scalar{};
    Scalar operator_norm_bound = Scalar{};
    Scalar step_norm_bound = Scalar{};
    Scalar estimated_error = Scalar{};
    Scalar final_tail_bound = Scalar{};
    Scalar final_term_norm = Scalar{};
    bool converged = true;
};

/// \brief Result for validation-oriented Taylor exponential actions.
/// \tparam Scalar Vector-space scalar type.
/// \tparam Vector Opaque vector type.
template <uni20::RealOrComplex Scalar, typename Vector> struct TaylorExponentialResult
{
    Vector action;
    uni20::make_real_t<Scalar> estimated_error = uni20::make_real_t<Scalar>{};
    int matvec_count = 0;
    int scaling_steps = 0;
    int max_degree_used = 0;
    bool converged = true;
    std::optional<TaylorExponentialDiagnostics<uni20::make_real_t<Scalar>>> diagnostics;
};

namespace detail
{

template <uni20::Real R> R taylor_infinity(Precision precision)
{
  if constexpr (has_runtime_precision_v<R>)
    return R("inf", precision);
  else
    return uni20::numeric_limits<R>::infinity();
}

template <uni20::Real Scalar>
void validate_taylor_exponential_params(Scalar operator_norm_bound, TaylorExponentialParams<Scalar> const& params)
{
  if (!uni20::isfinite(operator_norm_bound) || operator_norm_bound < Scalar{})
  {
    throw std::invalid_argument("Taylor exponential requires a finite non-negative operator norm bound");
  }
  if (params.tolerance < Scalar{} || !uni20::isfinite(params.tolerance))
  {
    throw std::invalid_argument("Taylor exponential requires a finite non-negative tolerance");
  }
  if (params.step_norm_limit <= Scalar{} || !uni20::isfinite(params.step_norm_limit))
  {
    throw std::invalid_argument("Taylor exponential requires a positive finite step norm limit");
  }
  if (params.max_taylor_degree <= 0)
  {
    throw std::invalid_argument("Taylor exponential requires a positive maximum Taylor degree");
  }
  if (params.max_scaling_steps <= 0)
  {
    throw std::invalid_argument("Taylor exponential requires a positive maximum scaling step count");
  }
}

template <uni20::Real Scalar> int taylor_scaling_steps(Scalar scaled_operator_norm, Scalar step_limit, int max_steps)
{
  Scalar const ratio = scaled_operator_norm / step_limit;
  if (ratio <= 1) return 1;
  Scalar const steps = uni20::math::ceil(ratio);
  // The first unrepresentable positive int is an exact power of two.
  // Comparing against INT_MAX in float could round the limit up to it.
  if (steps >= uni20::math::ldexp(Scalar{1}, numeric_limits<int>::digits()))
    throw std::overflow_error("Taylor exponential scaling step count exceeds int range");
  int count;
#if UNI20_HAS_MPREAL
  if constexpr (has_runtime_precision_v<Scalar>)
    count = static_cast<int>(mpfr_get_si(steps.native_handle(), MPFR_RNDN));
  else
#endif
    count = static_cast<int>(steps);
  if (count > max_steps) throw std::runtime_error("Taylor exponential requires more scaling steps than allowed");
  return count;
}

template <uni20::Real Scalar> Scalar taylor_tail_bound(Scalar term_norm, Scalar step_norm_bound, int degree)
{
  if (term_norm == Scalar{} || step_norm_bound == Scalar{})
  {
    return scalar_at_precision<Scalar>(0, precision_of(step_norm_bound));
  }

  Scalar const ratio = step_norm_bound / static_cast<Scalar>(degree + 1);
  if (ratio >= Scalar{1})
  {
    return taylor_infinity<Scalar>(precision_of(step_norm_bound));
  }
  return term_norm * ratio / (Scalar{1} - ratio);
}

template <uni20::Real Scalar>
Scalar amplified_tail_bound(Scalar local_tail_bound, Scalar step_norm_bound, int remaining_steps)
{
  if (local_tail_bound == Scalar{} || remaining_steps <= 0)
  {
    return local_tail_bound;
  }

  Scalar const exponent = static_cast<Scalar>(remaining_steps) * step_norm_bound;
  Scalar const amplification = uni20::math::exp(exponent);
  if (!uni20::isfinite(amplification))
  {
    // The amplification factor alone can overflow while its product fits.
    return uni20::math::exp(uni20::math::log(local_tail_bound) + exponent);
  }
  return local_tail_bound * amplification;
}

template <uni20::RealOrComplex Scalar, typename Vector>
void attach_taylor_exponential_diagnostics(TaylorExponentialResult<Scalar, Vector>& result,
                                           TaylorExponentialDiagnostics<uni20::make_real_t<Scalar>> const& diagnostics,
                                           KrylovDiagnosticsLevel level)
{
  if (level == KrylovDiagnosticsLevel::None)
  {
    return;
  }
  result.diagnostics = diagnostics;
}

} // namespace detail

/// \brief Compute `exp(t A) v` using conservative scaled Taylor series.
///
/// \details This validation-oriented action is algorithmically independent of
///          the Lanczos/Arnoldi projected exponential paths. The caller supplies
///          a finite upper bound for `||A||`; the routine chooses a number of
///          scaled steps so that each Taylor series sees
///          `||h A|| <= step_norm_limit`, then truncates using a geometric tail
///          bound. Each step budgets its tail after amplification by the
///          remaining steps. The final estimate adds one epsilon per step
///          times the largest state norm as a roundoff allowance. This
///          heuristic can miss roundoff amplified along a growing eigenvector
///          when the state has little overlap with it. It cannot bound
///          cancellation or errors in user-supplied operations.
///          It is intentionally slower and more conservative than the
///          Krylov projected action, and it is not used as an automatic
///          fallback.
/// \tparam Scalar Real or complex vector-field scalar type.
/// \tparam TimeScalar Real time for real vector spaces; real or complex time
///         for complex vector spaces.
/// \tparam Vector Opaque vector type.
/// \tparam Ops Matrix-free operation provider.
/// \param ops Matrix-free operation object.
/// \param initial Initial vector.
/// \param time Exponential coefficient.
/// \param operator_norm_bound Finite upper bound for `||A||`.
/// \param params Taylor action parameters.
/// \param precision Working precision for times, norm bounds, tolerances and diagnostics.
///                  Supply vectors and operations at this precision.
/// \return Approximation to `exp(t A) initial` and diagnostics.
template <uni20::RealOrComplex Scalar, typename TimeScalar, typename Vector,
          KrylovMatrixFreeOperator<Vector, Scalar> Ops>
  requires(std::constructible_from<uni20::make_real_t<Scalar>, TimeScalar> ||
           (uni20::Complex<Scalar> && std::constructible_from<Scalar, TimeScalar>))
TaylorExponentialResult<Scalar, Vector>
taylor_exponential_action(Ops& ops, Vector const& initial, TimeScalar time,
                          uni20::make_real_t<Scalar> operator_norm_bound,
                          TaylorExponentialParams<uni20::make_real_t<Scalar>> const& params = {},
                          Precision precision = native_precision<Scalar>())
{
  using Real = uni20::make_real_t<Scalar>;

  require_precision<Scalar>(precision);
  (void)precision.bit_count();
  auto const zero = scalar_at_precision<Real>(0, precision);
  auto const one = scalar_at_precision<Scalar>(1, precision);
  auto const epsilon = uni20::numeric_limits<Real>::epsilon(precision);
  auto const infinity = detail::taylor_infinity<Real>(precision);
  auto const bound = scalar_at_precision<Real>(operator_norm_bound, precision);
  auto const requested = scalar_at_precision<Real>(assume_exact(params.tolerance), precision);
  auto const limit = scalar_at_precision<Real>(assume_exact(params.step_norm_limit), precision);
  detail::validate_taylor_exponential_params(bound, params);
  if (!uni20::isfinite(requested) || !uni20::isfinite(limit) || limit <= 0)
    throw std::invalid_argument("Taylor bounds must be representable at working precision");
  validate_matrix_free_dimensions(ops, initial, "Taylor exponential");

  Scalar const time_scalar = scalar_at_precision<Scalar>(time, precision);
  Real const time_abs = static_cast<Real>(uni20::math::abs(time_scalar));
  if (!uni20::isfinite(time_abs))
  {
    throw std::invalid_argument("Taylor exponential requires a finite time coefficient");
  }

  Real const tolerance = requested == 0 ? Real{100} * epsilon : requested;
  Real const scaled_operator_norm = time_abs * bound;
  if (!uni20::isfinite(scaled_operator_norm))
  {
    throw std::overflow_error("Taylor exponential scaled operator norm overflowed");
  }
  int const scaling_steps = detail::taylor_scaling_steps(scaled_operator_norm, limit, params.max_scaling_steps);
  Real const step_norm_bound = scaled_operator_norm / static_cast<Real>(scaling_steps);
  // Leave headroom for rounding in an explicit absolute error budget.
  Real const truncation_budget = requested == 0 ? tolerance : tolerance / Real{2};
  Real const step_tolerance = truncation_budget / static_cast<Real>(scaling_steps);
  Scalar const step_time = time_scalar / Scalar{static_cast<Real>(scaling_steps)};

  Vector state = ops.allocate_like(initial);
  ops.copy(state, initial);

  TaylorExponentialDiagnostics<Real> diagnostics;
  diagnostics.estimated_error = zero;
  diagnostics.final_tail_bound = zero;
  diagnostics.final_term_norm = zero;
  diagnostics.scaling_steps = scaling_steps;
  diagnostics.tolerance = tolerance;
  diagnostics.operator_norm_bound = bound;
  diagnostics.step_norm_bound = step_norm_bound;

  auto norm = [&](Vector const& v) {
    if constexpr (KrylovNorm<Ops, Vector, Scalar>)
      return scalar_at_precision<Real>(static_cast<Real>(ops.norm(v)), precision);
    else
    {
      // Let the action apply its nonconvergence policy if the rescaled norm still fails.
      auto length = detail::inner_product_norm<Scalar>(ops, v, ops.inner_product(v, v));
      return length ? scalar_at_precision<Real>(*length, precision) : infinity;
    }
  };
  Real peak_norm = time_abs == Real{} || bound == Real{} ? zero : norm(state);
  if (!uni20::isfinite(peak_norm)) throw std::invalid_argument("Taylor exponential requires a finite initial norm");
  if (peak_norm == Real{})
  {
    TaylorExponentialResult<Scalar, Vector> result{.action = std::move(state),
                                                   .estimated_error = zero,
                                                   .matvec_count = 0,
                                                   .scaling_steps = scaling_steps,
                                                   .max_degree_used = 0,
                                                   .converged = true,
                                                   .diagnostics = std::nullopt};
    detail::attach_taylor_exponential_diagnostics(result, diagnostics, params.diagnostics);
    return result;
  }

  Vector step_result = ops.allocate_like(initial);
  Vector term = ops.allocate_like(initial);
  Vector scratch = ops.allocate_like(initial);

  Real estimated_error = zero;
  int matvec_count = 0;
  int max_degree_used = 0;

  for (int step = 0; step < scaling_steps; ++step)
  {
    ops.copy(step_result, state);
    ops.copy(term, state);

    int const remaining_steps = scaling_steps - step - 1;
    bool step_converged = false;
    Real final_tail_bound = infinity;
    Real final_term_norm = infinity;
    int degree_used = 0;

    for (int degree = 1; degree <= params.max_taylor_degree; ++degree)
    {
      ops.matvec(scratch, term);
      ++matvec_count;
      ops.scal(scratch, step_time / static_cast<Real>(degree));
      ops.copy(term, scratch);
      ops.axpy(step_result, one, term);

      degree_used = degree;
      final_term_norm = norm(term);
      if (!uni20::isfinite(final_term_norm))
      {
        final_tail_bound = infinity;
        break;
      }
      final_tail_bound = detail::taylor_tail_bound(final_term_norm, step_norm_bound, degree);
      // Each step gets an equal share of the final error budget.
      if (final_tail_bound <= step_tolerance &&
          detail::amplified_tail_bound(final_tail_bound, step_norm_bound, remaining_steps) <= step_tolerance)
      {
        step_converged = true;
        break;
      }
    }

    max_degree_used = std::max(max_degree_used, degree_used);
    diagnostics.final_step_degree = degree_used;
    diagnostics.final_tail_bound = final_tail_bound;
    diagnostics.final_term_norm = final_term_norm;
    estimated_error += detail::amplified_tail_bound(final_tail_bound, step_norm_bound, remaining_steps);

    ops.copy(state, step_result);
    if (!step_converged)
    {
      estimated_error = infinity;
      break;
    }
    Real const state_norm = norm(state);
    if (!uni20::isfinite(state_norm))
    {
      estimated_error = infinity;
      break;
    }
    peak_norm = std::max(peak_norm, state_norm);
  }

  Real const roundoff = epsilon * static_cast<Real>(scaling_steps) * peak_norm;
  if (requested == 0) diagnostics.tolerance += roundoff;
  estimated_error += roundoff;
  bool const converged = uni20::isfinite(estimated_error) && estimated_error <= diagnostics.tolerance;
  if (!converged && params.throw_on_nonconvergence)
    throw std::runtime_error("Taylor exponential did not satisfy the requested tolerance");

  diagnostics.matvec_count = matvec_count;
  diagnostics.max_degree_used = max_degree_used;
  diagnostics.estimated_error = estimated_error;
  diagnostics.converged = converged;

  TaylorExponentialResult<Scalar, Vector> result{.action = std::move(state),
                                                 .estimated_error = estimated_error,
                                                 .matvec_count = matvec_count,
                                                 .scaling_steps = scaling_steps,
                                                 .max_degree_used = max_degree_used,
                                                 .converged = converged,
                                                 .diagnostics = std::nullopt};
  detail::attach_taylor_exponential_diagnostics(result, diagnostics, params.diagnostics);
  return result;
}

} // namespace uni20::krylov
