#include "krylov_precision.hpp"
#include <uni20/krylov/dense_host_vector.hpp>
#include <uni20/krylov/gmres.hpp>

#include <gtest/gtest.h>

namespace
{
using namespace uni20;
using namespace uni20::krylov;
using V = DenseHostVector<double>;

UNI20_PRECISION_TEST_FOR(Gmres, SolvesZeroLeadingRotationWithoutHanging, KrylovCases::All)
{
  using C = TypeParam;
  using S = typename C::scalar_type;
  using V = DenseHostVector<S>;
  DenseHostVectorOps<S> ops(2, {C::scalar(0), C::scalar(-1), C::scalar(1), C::scalar(0)});
  V x{{C::scalar(0), C::scalar(0)}}, b{{C::scalar(1), C::scalar(0)}};
  auto info = gmres_with_info<S>(ops, ops, x, b,
                                 {.relative_tolerance = C::real(32) * C::epsilon(), .restart = 2, .max_iterations = 4},
                                 C::precision());
  ASSERT_TRUE(info.succeeded());
  EXPECT_EQ(info.iterations, 2);
  expect_error_at_most(x.values[0], C::scalar(0), C::real(16) * C::epsilon());
  expect_error_at_most(x.values[1], C::scalar(-1), C::real(16) * C::epsilon());
  EXPECT_LE(info.residual->norm, C::real(32) * C::epsilon());
}

UNI20_PRECISION_TEST_FOR(Gmres, AlreadySolvedGuessNeedsNoArnoldiSteps, KrylovCases::All)
{
  using C = TypeParam;
  using S = typename C::scalar_type;
  using V = DenseHostVector<S>;
  DenseHostVectorOps<S> ops(2, {C::scalar(2), C::scalar(0), C::scalar(0), C::scalar(4)});
  V x{{C::scalar(C::real(1) / C::real(2), C::real(0)), C::scalar(C::real(1) / C::real(4), C::real(0))}},
      b{{C::scalar(1), C::scalar(1)}};
  auto info = gmres_with_info<S>(ops, ops, x, b, {.relative_tolerance = C::real(32) * C::epsilon()}, C::precision());
  ASSERT_TRUE(info.succeeded());
  EXPECT_EQ(info.iterations, 0);
  EXPECT_EQ(info.cycles, 0);
  EXPECT_EQ(info.operator_applications, 1);
  EXPECT_TRUE(x.values == (std::vector<S>{C::scalar(C::real(1) / C::real(2), C::real(0)),
                                          C::scalar(C::real(1) / C::real(4), C::real(0))}));
}

UNI20_PRECISION_TEST_FOR(Gmres, PreservesInitialGuessAtZeroIterationBudget, KrylovCases::All)
{
  using C = TypeParam;
  using S = typename C::scalar_type;
  using V = DenseHostVector<S>;
  DenseHostVectorOps<S> ops(2, {C::scalar(2), C::scalar(0), C::scalar(0), C::scalar(4)});
  V x{{C::scalar(C::real(2) / C::real(5), C::real(0)), C::scalar(C::real(1) / C::real(4), C::real(0))}},
      b{{C::scalar(1), C::scalar(1)}};
  auto info = gmres_with_info<S>(
      ops, ops, x, b, {.relative_tolerance = C::real(32) * C::epsilon(), .max_iterations = 0}, C::precision());
  EXPECT_EQ(info.status, GmresStatus::iteration_limit);
  EXPECT_EQ(info.iterations, 0);
  EXPECT_TRUE(x.values == (std::vector<S>{C::scalar(C::real(2) / C::real(5), C::real(0)),
                                          C::scalar(C::real(1) / C::real(4), C::real(0))}));
  ASSERT_TRUE(info.residual);
  expect_error_at_most(info.residual->norm, C::real(1) / C::real(5), C::real(8) * C::epsilon());
}

UNI20_PRECISION_TEST_FOR(Gmres, RestartsAndCountsArnoldiStepsExactly, KrylovCases::All)
{
  using C = TypeParam;
  using S = typename C::scalar_type;
  using V = DenseHostVector<S>;
  DenseHostVectorOps<S> ops(2, {C::scalar(4), C::scalar(1), C::scalar(0), C::scalar(2)});
  V x{{C::scalar(0), C::scalar(0)}}, b{{C::scalar(1), C::scalar(1)}};
  auto info = gmres_with_info<S>(
      ops, ops, x, b,
      {.relative_tolerance = C::real(32) * C::epsilon(), .restart = 1, .max_iterations = 2 * C::digits()},
      C::precision());
  ASSERT_TRUE(info.succeeded());
  EXPECT_GT(info.cycles, 1);
  EXPECT_EQ(info.cycles, info.iterations);
  EXPECT_EQ(info.operator_applications, 1 + 2 * info.iterations);
  expect_error_at_most(x.values[0], C::scalar(C::real(1) / C::real(8), C::real(0)), C::real(64) * C::epsilon());
  expect_error_at_most(x.values[1], C::scalar(C::real(1) / C::real(2), C::real(0)), C::real(64) * C::epsilon());
  auto const residual = math::sqrt(math::abs_squared(C::scalar(1) - C::scalar(4) * x.values[0] - x.values[1]) +
                                   math::abs_squared(C::scalar(1) - C::scalar(2) * x.values[1]));
  expect_error_at_most(info.residual->norm, residual, C::real(8) * C::epsilon());

  x.values = {C::scalar(0), C::scalar(0)};
  auto limited = gmres_with_info<S>(
      ops, ops, x, b, {.relative_tolerance = C::real(32) * C::epsilon(), .restart = 2, .max_iterations = 1},
      C::precision());
  EXPECT_EQ(limited.status, GmresStatus::iteration_limit);
  EXPECT_EQ(limited.iterations, 1);
}

UNI20_PRECISION_TEST_FOR(Gmres, HappyBreakdownAndZeroRhs, KrylovCases::All)
{
  using C = TypeParam;
  using S = typename C::scalar_type;
  using V = DenseHostVector<S>;
  DenseHostVectorOps<S> ops(2, {C::scalar(1), C::scalar(0), C::scalar(0), C::scalar(1)});
  V x{{C::scalar(0), C::scalar(0)}}, b{{C::scalar(1), C::scalar(2)}};
  auto info = gmres_with_info<S>(ops, ops, x, b, {.relative_tolerance = C::real(32) * C::epsilon()}, C::precision());
  ASSERT_TRUE(info.succeeded());
  EXPECT_EQ(info.iterations, 1);
  expect_error_at_most(x.values[0], C::scalar(1), C::real(16) * C::epsilon());
  expect_error_at_most(x.values[1], C::scalar(2), C::real(16) * C::epsilon());

  b.values = {C::scalar(0), C::scalar(0)};
  info = gmres_with_info<S>(ops, ops, x, b,
                            {.relative_tolerance = C::real(0), .absolute_tolerance = C::real(32) * C::epsilon()},
                            C::precision());
  ASSERT_TRUE(info.succeeded());
  EXPECT_LE(info.residual->norm, C::real(32) * C::epsilon());
  x.values = {C::scalar(0), C::scalar(0)};
  info = gmres_with_info<S>(ops, ops, x, b, {.relative_tolerance = C::real(0)}, C::precision());
  EXPECT_TRUE(info.succeeded());
  EXPECT_EQ(info.iterations, 0);
}

UNI20_PRECISION_TEST_FOR(Gmres, SingularOperatorReturnsBreakdown, KrylovCases::All)
{
  using C = TypeParam;
  using S = typename C::scalar_type;
  using V = DenseHostVector<S>;
  DenseHostVectorOps<S> ops(2, {C::scalar(0), C::scalar(0), C::scalar(0), C::scalar(0)});
  V x{{C::scalar(0), C::scalar(0)}}, b{{C::scalar(1), C::scalar(2)}};
  auto info = gmres_with_info<S>(
      ops, ops, x, b, {.relative_tolerance = C::real(32) * C::epsilon(), .max_iterations = 5}, C::precision());
  EXPECT_EQ(info.status, GmresStatus::breakdown);
  EXPECT_EQ(info.iterations, 1);
  EXPECT_TRUE(x.values == (std::vector<S>{C::scalar(0), C::scalar(0)}));
  ASSERT_TRUE(info.residual);
  expect_error_at_most(info.residual->norm, math::sqrt(C::real(5)), C::real(8) * C::epsilon());
}

UNI20_PRECISION_TEST_FOR(Gmres, FixedRightPreconditionerUsesOriginalResidual, KrylovCases::All)
{
  using C = TypeParam;
  using S = typename C::scalar_type;
  using V = DenseHostVector<S>;
  DenseHostVectorOps<S> ops(2, {C::scalar(2), C::scalar(0), C::scalar(0), C::scalar(8)});
  struct InverseDiagonal
  {
      void apply(V& out, V const& in) { out.values = {in.values[0] / C::real(2), in.values[1] / C::real(8)}; }
  } preconditioner;
  V x{{C::scalar(0), C::scalar(0)}}, b{{C::scalar(1), C::scalar(2)}};
  auto info = gmres_with_info<S>(ops, ops, preconditioner, x, b, {.relative_tolerance = C::real(32) * C::epsilon()},
                                 C::precision());
  ASSERT_TRUE(info.succeeded());
  EXPECT_EQ(info.iterations, 1);
  EXPECT_EQ(info.preconditioner_applications, 2);
  expect_error_at_most(x.values[0], C::scalar(C::real(1) / C::real(2), C::real(0)), C::real(16) * C::epsilon());
  expect_error_at_most(x.values[1], C::scalar(C::real(1) / C::real(4), C::real(0)), C::real(16) * C::epsilon());
}

UNI20_PRECISION_TEST_FOR(Gmres, FailedCandidateKeepsLastDiagnosedIterate, KrylovCases::All)
{
  using C = TypeParam;
  using S = typename C::scalar_type;
  using V = DenseHostVector<S>;
  DenseHostVectorOps<S> ops(2, {C::scalar(2), C::scalar(0), C::scalar(0), C::scalar(3)});
  struct FailingOperator
  {
      DenseHostVectorOps<S>& ops;
      int calls = 0;
      void matvec(V& out, V const& in)
      {
        if (++calls == 3)
          out.values = {C::scalar(quiet_nan<C>(), C::real(0)), C::scalar(0)};
        else
          ops.matvec(out, in);
      }
  } op{ops};
  V x{{C::scalar(C::real(1) / C::real(4), C::real(0)), C::scalar(0)}}, b{{C::scalar(1), C::scalar(1)}};
  auto info = gmres_with_info<S>(ops, op, x, b, {.relative_tolerance = C::real(32) * C::epsilon(), .restart = 1},
                                 C::precision());
  EXPECT_EQ(info.status, GmresStatus::nonfinite_result);
  EXPECT_EQ(info.operator_applications, 3);
  EXPECT_TRUE(x.values == (std::vector<S>{C::scalar(C::real(1) / C::real(4), C::real(0)), C::scalar(0)}));
  ASSERT_TRUE(info.residual);
  expect_error_at_most(info.residual->norm, math::sqrt(C::real(5) / C::real(4)), C::real(8) * C::epsilon());
}

UNI20_PRECISION_TEST_FOR(Gmres, RejectsNegativeSelfProduct, KrylovCases::All)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using S = typename C::scalar_type;
  using V = DenseHostVector<S>;
  struct Ops : DenseHostVectorOps<S>
  {
      using DenseHostVectorOps<S>::DenseHostVectorOps;
      R norm(V const&) = delete;
      S inner_product(V const& x, V const& y)
      {
        return uni20::conj(x.values[0]) * y.values[0] - uni20::conj(x.values[1]) * y.values[1];
      }
  };
  Ops ops(2, {C::scalar(1), C::scalar(0), C::scalar(0), C::scalar(1)});
  V x{{C::scalar(0), C::scalar(0)}}, b{{C::scalar(0), C::scalar(1)}};
  EXPECT_THROW(gmres_with_info<S>(ops, ops, x, b, {}, C::precision()), std::invalid_argument);
  EXPECT_EQ(ops.matvec_count(), 0);
}

TEST(Gmres, NaNInnerProductDoesNotMasqueradeAsZeroNorm)
{
  struct Ops
  {
      std::size_t problem_dimension() { return 1; }
      std::size_t vector_dimension(V const& v) { return v.values.size(); }
      V allocate_like(V const&) { return V{{0}}; }
      void copy(V& out, V const& in) { out = in; }
      void set_zero(V& x) { x.values[0] = 0; }
      void scal(V& x, double a) { x.values[0] *= a; }
      void axpy(V& y, double a, V const& x) { y.values[0] += a * x.values[0]; }
      double inner_product(V const&, V const&) { return numeric_limits<double>::quiet_NaN(); }
      void matvec(V& out, V const& in) { out = in; }
  } ops;
  V x{{0}}, b{{1}};
  auto info = gmres_with_info<double>(ops, ops, x, b, {.relative_tolerance = 1e-12});
  EXPECT_EQ(info.status, GmresStatus::nonfinite_input);
  EXPECT_FALSE(info.residual);
  EXPECT_EQ(info.operator_applications, 0);
}

TEST(Gmres, RejectsInvalidParametersBeforeMutation)
{
  DenseHostVectorOps<double> ops(2, {1, 0, 0, 1});
  V x{{3, 4}}, b{{1, 2}};
  EXPECT_THROW(gmres_with_info<double>(ops, ops, x, b, {.relative_tolerance = -1}), std::invalid_argument);
  EXPECT_THROW(gmres_with_info<double>(ops, ops, x, b, {.relative_tolerance = 1e-12, .restart = 0}),
               std::invalid_argument);
  EXPECT_THROW(gmres_with_info<double>(ops, ops, x, b, {.relative_tolerance = 1e-12}, Precision::bits(24)),
               std::invalid_argument);
  EXPECT_EQ(x.values, (std::vector<double>{3, 4}));
}

UNI20_PRECISION_TEST_FOR(Gmres, SubnormalResidualDoesNotOverflowNormalization, KrylovCases::Fixed)
{
  using C = TypeParam;
  using S = typename C::scalar_type;
  using V = DenseHostVector<S>;
  DenseHostVectorOps<S> ops(1, {C::scalar(1)});
  V x{{C::scalar(0)}}, b{{C::scalar(numeric_limits<typename C::real_type>::denorm_min(), C::real(0))}};
  auto info = gmres_with_info<S>(ops, ops, x, b, {.relative_tolerance = C::real(0)}, C::precision());
  ASSERT_TRUE(info.succeeded());
  EXPECT_TRUE(x.values == b.values);
}

UNI20_PRECISION_TEST_FOR(Gmres, ComplexRotationAvoidsSquaringLargeComponents, KrylovCases::Complex)
{
  using C = TypeParam;
  using S = typename C::scalar_type;
  auto const scale = large_scale<C>();
  S f(C::real(0), C::real(3) * scale), g(C::real(4) * scale, C::real(0));
  auto rotation = gmres_detail::rotation(f, g, C::precision());
  ASSERT_TRUE(uni20::isfinite(rotation.r));
  expect_error_at_most(rotation.c, C::real(3) / C::real(5), C::real(8) * C::epsilon());
  expect_error_at_most(rotation.s.imag(), C::real(4) / C::real(5), C::real(8) * C::epsilon());
  gmres_detail::rotate(rotation, f, g);
  EXPECT_TRUE(math::abs(g) / (C::real(5) * scale) <= C::real(8) * C::epsilon());
  expect_error_at_most(f.imag() / (C::real(5) * scale), C::real(1), C::real(8) * C::epsilon());
}

UNI20_PRECISION_TEST_FOR(Gmres, ZeroToleranceDoesNotAcceptAnUnderflowedResidualRatio, KrylovCases::All)
{
  using C = TypeParam;
  using S = typename C::scalar_type;
  using V = DenseHostVector<S>;
  auto const big = large_scale<C>();
  auto const small = C::real(1) / big;
  S const hi = C::scalar(big, C::real(0)), lo = C::scalar(small, C::real(0));
  DenseHostVectorOps<S> ops(2, {hi, C::scalar(0), C::scalar(0), C::scalar(1)});
  V x{{C::scalar(1), C::scalar(0)}}, b{{hi, lo}};
  auto info =
      gmres_with_info<S>(ops, ops, x, b, {.relative_tolerance = C::real(0), .max_iterations = 0}, C::precision());
  EXPECT_EQ(info.status, GmresStatus::iteration_limit);
  ASSERT_TRUE(info.residual);
  EXPECT_EQ(info.residual->norm, small);
}
} // namespace
