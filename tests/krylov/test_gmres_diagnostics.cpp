#include "krylov_precision.hpp"
#include <uni20/krylov/dense_host_vector.hpp>
#include <uni20/krylov/gmres.hpp>

#include <gtest/gtest.h>

namespace
{
using namespace uni20;
using namespace uni20::krylov;
using V = DenseHostVector<double>;
using E = GmresOperatorEstimate<double>;

UNI20_PRECISION_TEST_FOR(GmresDiagnostics, OperatorInformationProducesIndependentErrorDiagnostics, KrylovCases::All)
{
  using C = TypeParam;
  using S = typename C::scalar_type;
  using V = DenseHostVector<S>;
  using E = GmresOperatorEstimate<typename C::real_type>;
  DenseHostVectorOps<S> ops(2, {C::scalar(4), C::scalar(0), C::scalar(0), C::scalar(2)});
  V x{{C::scalar(0), C::scalar(C::real(1) / C::real(4), C::real(0))}}, b{{C::scalar(0), C::scalar(1)}};
  auto info = gmres_with_info<S>(ops, ops, x, b,
                                 {.max_iterations = 0,
                                  .operator_estimates = {.norm = E{C::real(4), GmresEstimateKind::upper_bound},
                                                         .inverse_norm = E{C::real(1) / C::real(2)}}},
                                 C::precision());
  EXPECT_EQ(info.status, GmresStatus::iteration_limit);
  EXPECT_EQ(info.operator_applications, 1);
  ASSERT_TRUE(info.errors);
  EXPECT_EQ(info.residual->solution_norm, C::real(1) / C::real(4));
  EXPECT_EQ(info.errors->normwise_backward_error, C::real(1) / C::real(4));
  EXPECT_EQ(info.errors->absolute_solution_error, C::real(1) / C::real(4)); // Exact error: x* = (0, 0.5).
  EXPECT_EQ(info.errors->relative_solution_error, C::real(1)); // Worst-case kappa*r/b, not the actual error 0.5.
  EXPECT_EQ(info.errors->operator_estimates.norm->kind, GmresEstimateKind::upper_bound);
  EXPECT_EQ(info.errors->operator_estimates.inverse_norm->kind, GmresEstimateKind::estimate);
}

UNI20_PRECISION_TEST_FOR(GmresDiagnostics, OnlyAvailableQuantitiesAreReported, KrylovCases::All)
{
  using C = TypeParam;
  using S = typename C::scalar_type;
  using V = DenseHostVector<S>;
  using E = GmresOperatorEstimate<typename C::real_type>;
  DenseHostVectorOps<S> ops(1, {C::scalar(2)});
  V x{{C::scalar(0)}}, b{{C::scalar(1)}};
  auto info = gmres_with_info<S>(ops, ops, x, b, {.max_iterations = 0}, C::precision());
  EXPECT_FALSE(info.errors);
  info = gmres_with_info<S>(
      ops, ops, x, b, {.max_iterations = 0, .operator_estimates = {.condition_number = E{C::real(1)}}}, C::precision());
  ASSERT_TRUE(info.errors);
  EXPECT_FALSE(info.errors->normwise_backward_error);
  EXPECT_FALSE(info.errors->absolute_solution_error);
  EXPECT_EQ(info.errors->relative_solution_error, C::real(1));
  info = gmres_with_info<S>(ops, ops, x, b,
                            {.max_iterations = 0, .operator_estimates = {.inverse_norm = E{C::real(1) / C::real(2)}}},
                            C::precision());
  EXPECT_EQ(info.errors->absolute_solution_error, C::real(1) / C::real(2));
  EXPECT_FALSE(info.errors->relative_solution_error);
  b.values = {C::scalar(0)};
  info = gmres_with_info<S>(ops, ops, x, b,
                            {.operator_estimates = {.norm = E{C::real(2)}, .inverse_norm = E{C::real(1) / C::real(2)}}},
                            C::precision());
  ASSERT_TRUE(info.succeeded());
  EXPECT_EQ(info.errors->normwise_backward_error, C::real(0));
  EXPECT_EQ(info.errors->absolute_solution_error, C::real(0));
  EXPECT_FALSE(info.errors->relative_solution_error);
}

UNI20_PRECISION_TEST_FOR(GmresDiagnostics, ExplicitConditionEstimateTakesPrecedence, KrylovCases::All)
{
  using C = TypeParam;
  using S = typename C::scalar_type;
  using V = DenseHostVector<S>;
  using E = GmresOperatorEstimate<typename C::real_type>;
  DenseHostVectorOps<S> ops(1, {C::scalar(2)});
  V x{{C::scalar(0)}}, b{{C::scalar(1)}};
  auto info = gmres_with_info<S>(
      ops, ops, x, b,
      {.max_iterations = 0,
       .operator_estimates = {.norm = E{C::real(4)}, .inverse_norm = E{C::real(1)}, .condition_number = E{C::real(1)}}},
      C::precision());
  EXPECT_EQ(info.errors->relative_solution_error, C::real(1));
  EXPECT_EQ(info.errors->absolute_solution_error, C::real(1));
}

UNI20_PRECISION_TEST_FOR(GmresDiagnostics, DiagnosticScaleAvoidsPrematureOverflowAndUnderflow, KrylovCases::All)
{
  using C = TypeParam;
  using S = typename C::scalar_type;
  using V = DenseHostVector<S>;
  auto const big = large_scale<C>();
  auto const small = C::real(1) / big;
  S const hi = C::scalar(big, C::real(0)), lo = C::scalar(small, C::real(0));
  using E = GmresOperatorEstimate<typename C::real_type>;
  DenseHostVectorOps<S> ops(2, {hi, C::scalar(0), C::scalar(0), C::scalar(1)});
  V x{{C::scalar(1), C::scalar(0)}}, b{{hi, lo}};
  auto info = gmres_with_info<S>(ops, ops, x, b,
                                 {.relative_tolerance = C::real(0),
                                  .max_iterations = 0,
                                  .operator_estimates = {.norm = E{big}, .inverse_norm = E{C::real(1)}}},
                                 C::precision());
  ASSERT_TRUE(info.errors);
  expect_error_at_most(*info.errors->relative_solution_error / small, C::real(1), C::real(8) * C::epsilon());
  EXPECT_EQ(info.errors->absolute_solution_error, small);

  // The iterate lies in the small-singular-value direction, so A*x is finite
  // even though the diagnostic denominator ||A||*||x|| overflows.
  DenseHostVectorOps<S> large(2, {hi, C::scalar(0), C::scalar(0), C::scalar(1)});
  x.values = {C::scalar(0), hi};
  b.values = {C::scalar(0), C::scalar(0)};
  info = gmres_with_info<S>(large, large, x, b, {.max_iterations = 0, .operator_estimates = {.norm = E{big}}},
                            C::precision());
  expect_error_at_most(*info.errors->normwise_backward_error / small, C::real(1), C::real(8) * C::epsilon());
  DenseHostVectorOps<S> ill_conditioned(2, {hi, C::scalar(0), C::scalar(0), lo});
  x.values = {C::scalar(1), C::scalar(0)};
  b.values = {hi, C::scalar(1)};
  info = gmres_with_info<S>(ill_conditioned, ill_conditioned, x, b,
                            {.relative_tolerance = C::real(0),
                             .max_iterations = 0,
                             .operator_estimates = {.norm = E{big}, .inverse_norm = E{big}}},
                            C::precision());
  expect_error_at_most(*info.errors->relative_solution_error / big, C::real(1), C::real(8) * C::epsilon());
}

UNI20_PRECISION_TEST_FOR(GmresDiagnostics, OverflowingErrorEstimateDoesNotInvalidateSolve, KrylovCases::All)
{
  using C = TypeParam;
  using S = typename C::scalar_type;
  using V = DenseHostVector<S>;
  using R = typename C::real_type;
  R const big = [] {
#if UNI20_HAS_MPREAL
    if constexpr (C::runtime)
      return ldexp(C::real(1), mpfr_get_emax() - 1);
    else
#endif
      return numeric_limits<R>::max();
  }();
  using E = GmresOperatorEstimate<typename C::real_type>;
  DenseHostVectorOps<S> ops(1, {C::scalar(1)});
  V x{{C::scalar(0)}}, b{{C::scalar(2)}};
  auto info = gmres_with_info<S>(ops, ops, x, b, {.max_iterations = 0, .operator_estimates = {.inverse_norm = E{big}}},
                                 C::precision());
  EXPECT_EQ(info.status, GmresStatus::iteration_limit);
  EXPECT_TRUE(math::isinf(*info.errors->absolute_solution_error));
  EXPECT_EQ(info.residual->norm, C::real(2));
}

TEST(GmresDiagnostics, InvalidEstimatesFailBeforeOperatorApplication)
{
  DenseHostVectorOps<double> ops(1, {2});
  V x{{0.5}}, b{{1}};
  for (auto properties :
       {GmresOperatorEstimates<double>{.norm = E{-1}}, GmresOperatorEstimates<double>{.inverse_norm = E{0}},
        GmresOperatorEstimates<double>{.condition_number = E{0.5}},
        GmresOperatorEstimates<double>{.norm = E{numeric_limits<double>::infinity()}}})
    EXPECT_THROW(gmres_with_info<double>(ops, ops, x, b, {.operator_estimates = properties}), std::invalid_argument);
  EXPECT_EQ(ops.matvec_count(), 0);
}

#if UNI20_HAS_MPREAL
TEST(GmresDiagnostics, ConvertingAKnownUpperBoundDoesNotRoundItDown)
{
  auto p = Precision::bits(80);
  mpreal value("3/2", Precision::bits(256));
  value += ldexp(mpreal(1, value.precision()), -100);
  EXPECT_LT(value.at(p), value);
  auto properties = gmres_detail::operator_estimates_at_precision(
      GmresOperatorEstimates<mpreal>{.norm = GmresOperatorEstimate<mpreal>{value, GmresEstimateKind::upper_bound}}, p);
  EXPECT_GE(properties.norm->value, value);
  EXPECT_EQ(properties.norm->value.precision(), p);
}
#endif
} // namespace
