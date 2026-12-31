#include "krylov_precision.hpp"
#include <uni20/krylov/dense_host_vector.hpp>
#include <uni20/krylov/gmres_refinement.hpp>

#include <gtest/gtest.h>

namespace
{
using namespace uni20;
using namespace uni20::krylov;
using V = DenseHostVector<double>;
using IV = DenseHostVector<float>;

template <class Source>
concept CanBindDenseSpace = requires(DenseHostVectorAlgebra<double>& ops, Source&& source) {
  krylov_space<double>(ops, std::forward<Source>(source));
  krylov_space<double>(ops, std::forward<Source>(source), native_precision<double>());
};
static_assert(CanBindDenseSpace<V&> && CanBindDenseSpace<V const&>);
static_assert(!CanBindDenseSpace<V> && !CanBindDenseSpace<V const>);
static_assert(!CanBindDenseSpace<std::vector<double>>);
static_assert(CanBindDenseSpace<std::span<double const>>);
static_assert(CanBindDenseSpace<std::span<double, 2>>);

UNI20_PRECISION_TEST_FOR(GmresRefinement, RetainsTemporaryPrototypeViewsAndAllocatesOwningVectors, KrylovCases::All)
{
  using C = TypeParam;
  using S = typename C::scalar_type;
  using V = DenseHostVector<S>;
  DenseHostVectorOps<S> ops(2, {C::scalar(2), C::scalar(0), C::scalar(0), C::scalar(4)});
  V x{{C::scalar(0), C::scalar(0)}}, b{{C::scalar(1), C::scalar(1)}};
  auto space = [&] {
    auto view = std::span<S const>(x.values);
    return krylov_space<S>(ops, view, C::precision());
  }();
  static_assert(std::same_as<typename decltype(space)::prototype_type, std::span<S const>>);
  static_assert(std::same_as<typename decltype(space)::vector_type, V>);
  EXPECT_EQ(space.prototype.data(), x.values.data());
  EXPECT_EQ(ops.allocation_count(), 0);
  auto scratch = space.ops.allocate_like(space.prototype);
  EXPECT_EQ(scratch.values.size(), x.values.size());
  EXPECT_NE(scratch.values.data(), x.values.data());
  IdentityPreconditioner preconditioner{ops};
  DenseHostVectorTransfer transfer;
  GmresRefinementContext context{space,
                                 krylov_space<S>(ops, std::span<S const>(x.values), C::precision()),
                                 krylov_space<S>(ops, std::as_const(b), C::precision()),
                                 ops,
                                 ops,
                                 preconditioner,
                                 transfer};
  auto info = gmres_refine_with_info(context, x, b, {.max_corrections = 20});
  ASSERT_TRUE(info.succeeded());
  expect_error_at_most(x.values[0], C::scalar(C::real(1) / C::real(2), C::real(0)), C::real(8) * C::epsilon());
  expect_error_at_most(x.values[1], C::scalar(C::real(1) / C::real(4), C::real(0)), C::real(8) * C::epsilon());
}

UNI20_PRECISION_TEST_FOR(GmresRefinement, FloatCorrectionsRecoverWorkingAccuracy, KrylovCases::All)
{
  using C = TypeParam;
  using S = typename C::scalar_type;
  using V = DenseHostVector<S>;
  using F = typename uni20::test::TestScalar<float, C::is_complex>::type;
  using IV = DenseHostVector<F>;
  DenseHostVectorOps<S> ops(2, {C::scalar(3), C::scalar(1), C::scalar(1), C::scalar(2)});
  DenseHostVectorOps<F> inner_ops(2, {F{3}, F{1}, F{1}, F{2}});
  V x{{C::scalar(0), C::scalar(0)}}, b{{C::scalar(1), C::scalar(0)}};
  IV inner{{F{}, F{}}};
  IdentityPreconditioner preconditioner{inner_ops};
  DenseHostVectorTransfer transfer;
  GmresRefinementContext context{.working = krylov_space<S>(ops, x, C::precision()),
                                 .inner = krylov_space<F>(inner_ops, inner),
                                 .residual = krylov_space<S>(ops, b, C::precision()),
                                 .inner_operator = inner_ops,
                                 .residual_operator = ops,
                                 .preconditioner = preconditioner,
                                 .transfer = transfer};
  auto info = gmres_refine_with_info(context, x, b, {.max_corrections = 20});
  ASSERT_TRUE(info.succeeded());
  if constexpr (C::digits() > 24)
  {
    EXPECT_GT(info.corrections, 1);
  }
  expect_error_at_most(x.values[0], C::scalar(C::real(2) / C::real(5), C::real(0)), C::real(8) * C::epsilon());
  expect_error_at_most(x.values[1], C::scalar(C::real(-1) / C::real(5), C::real(0)), C::real(8) * C::epsilon());
  EXPECT_LE(info.residual->norm, C::epsilon());
}

UNI20_PRECISION_TEST_FOR(GmresRefinement, NormalizesBeforeNarrowingTinyResidual, KrylovCases::Refined)
{
  using C = TypeParam;
  using S = typename C::scalar_type;
  using V = DenseHostVector<S>;
  using F = typename uni20::test::TestScalar<float, C::is_complex>::type;
  using IV = DenseHostVector<F>;
  auto const tiny = C::power_of_two(-200);
  DenseHostVectorOps<S> ops(2, {C::scalar(1), C::scalar(0), C::scalar(0), C::scalar(1)});
  DenseHostVectorOps<F> inner_ops(2, {F{1}, F{0}, F{0}, F{1}});
  V x{{C::scalar(0), C::scalar(0)}}, b{{C::scalar(tiny, C::real(0)), C::scalar(tiny * C::real(2), C::real(0))}};
  IV inner{{F{}, F{}}};
  IdentityPreconditioner preconditioner{inner_ops};
  DenseHostVectorTransfer transfer;
  GmresRefinementContext context{.working = krylov_space<S>(ops, x, C::precision()),
                                 .inner = krylov_space<F>(inner_ops, inner),
                                 .residual = krylov_space<S>(ops, b, C::precision()),
                                 .inner_operator = inner_ops,
                                 .residual_operator = ops,
                                 .preconditioner = preconditioner,
                                 .transfer = transfer};
  auto info = gmres_refine_with_info(context, x, b, {.max_corrections = 20});
  ASSERT_TRUE(info.succeeded());
  for (std::size_t i = 0; i < b.values.size(); ++i)
    expect_error_at_most(x.values[i], b.values[i], C::real(8) * C::epsilon() * math::abs(b.values[i]));
  EXPECT_GT(info.corrections, 0);
}

UNI20_PRECISION_TEST_FOR(GmresRefinement, InitialGuessAndInnerFailureAreDistinct, KrylovCases::All)
{
  using C = TypeParam;
  using S = typename C::scalar_type;
  using V = DenseHostVector<S>;
  using F = typename uni20::test::TestScalar<float, C::is_complex>::type;
  using IV = DenseHostVector<F>;
  DenseHostVectorOps<S> ops(2, {C::scalar(2), C::scalar(0), C::scalar(0), C::scalar(4)});
  DenseHostVectorOps<F> inner_ops(2, {F{2}, F{0}, F{0}, F{4}});
  V x{{C::scalar(C::real(1) / C::real(2), C::real(0)), C::scalar(C::real(1) / C::real(4), C::real(0))}},
      b{{C::scalar(1), C::scalar(1)}};
  IV inner{{F{}, F{}}};
  IdentityPreconditioner preconditioner{inner_ops};
  DenseHostVectorTransfer transfer;
  GmresRefinementContext context{.working = krylov_space<S>(ops, x, C::precision()),
                                 .inner = krylov_space<F>(inner_ops, inner),
                                 .residual = krylov_space<S>(ops, b, C::precision()),
                                 .inner_operator = inner_ops,
                                 .residual_operator = ops,
                                 .preconditioner = preconditioner,
                                 .transfer = transfer};
  auto info = gmres_refine_with_info(context, x, b, {.max_corrections = 20});
  EXPECT_TRUE(info.succeeded());
  EXPECT_EQ(info.corrections, 0);
  EXPECT_FALSE(info.last_inner);
  x.values = {C::scalar(C::real(2) / C::real(5), C::real(0)), C::scalar(C::real(1) / C::real(4), C::real(0))};
  info = gmres_refine_with_info(context, x, b, {.inner = {.max_iterations = 0}});
  EXPECT_EQ(info.status, GmresRefinementStatus::inner_failed);
  ASSERT_TRUE(info.last_inner);
  EXPECT_EQ(info.last_inner->status, GmresStatus::iteration_limit);
  EXPECT_TRUE(x.values == (std::vector<S>{C::scalar(C::real(2) / C::real(5), C::real(0)),
                                          C::scalar(C::real(1) / C::real(4), C::real(0))}));
  expect_error_at_most(info.residual->norm, C::real(1) / C::real(5), C::real(8) * C::epsilon());
}

UNI20_PRECISION_TEST_FOR(GmresRefinement, ResidualFailureDoesNotPublishCandidate, KrylovCases::All)
{
  using C = TypeParam;
  using S = typename C::scalar_type;
  using V = DenseHostVector<S>;
  using F = typename uni20::test::TestScalar<float, C::is_complex>::type;
  using IV = DenseHostVector<F>;
  DenseHostVectorOps<S> ops(2, {C::scalar(2), C::scalar(0), C::scalar(0), C::scalar(4)});
  DenseHostVectorOps<F> inner_ops(2, {F{2}, F{0}, F{0}, F{4}});
  struct FailingOperator
  {
      DenseHostVectorOps<S>& ops;
      int calls = 0;
      void matvec(V& out, V const& in)
      {
        if (++calls == 2)
          out.values = {C::scalar(quiet_nan<C>(), C::real(0)), C::scalar(0)};
        else
          ops.matvec(out, in);
      }
  } residual_op{ops};
  V x{{C::scalar(C::real(2) / C::real(5), C::real(0)), C::scalar(C::real(1) / C::real(4), C::real(0))}},
      b{{C::scalar(1), C::scalar(1)}};
  IV inner{{F{}, F{}}};
  IdentityPreconditioner preconditioner{inner_ops};
  DenseHostVectorTransfer transfer;
  GmresRefinementContext context{.working = krylov_space<S>(ops, x, C::precision()),
                                 .inner = krylov_space<F>(inner_ops, inner),
                                 .residual = krylov_space<S>(ops, b, C::precision()),
                                 .inner_operator = inner_ops,
                                 .residual_operator = residual_op,
                                 .preconditioner = preconditioner,
                                 .transfer = transfer};
  auto info = gmres_refine_with_info(
      context, x, b,
      {.operator_estimates = {.norm = GmresOperatorEstimate<typename C::real_type>{C::real(4)},
                              .inverse_norm = GmresOperatorEstimate<typename C::real_type>{C::real(1) / C::real(2)}}});
  EXPECT_EQ(info.status, GmresRefinementStatus::nonfinite_result);
  ASSERT_TRUE(info.last_inner->succeeded());
  EXPECT_TRUE(x.values == (std::vector<S>{C::scalar(C::real(2) / C::real(5), C::real(0)),
                                          C::scalar(C::real(1) / C::real(4), C::real(0))}));
  expect_error_at_most(info.residual->norm, C::real(1) / C::real(5), C::real(8) * C::epsilon());
  ASSERT_TRUE(info.errors);
  expect_error_at_most(*info.errors->absolute_solution_error, C::real(1) / C::real(10), C::real(8) * C::epsilon());
  expect_error_at_most(info.residual->solution_norm, math::sqrt(C::real(89)) / C::real(20), C::real(8) * C::epsilon());
}

TEST(GmresRefinement, InvalidInnerOptionsFailBeforeAnAlreadySolvedGuess)
{
  DenseHostVectorOps<double> ops(1, {2});
  V x{{0.5}}, b{{1}};
  IdentityPreconditioner preconditioner{ops};
  DenseHostVectorTransfer transfer;
  auto space = krylov_space<double>(ops, x);
  GmresRefinementContext context{space, space, space, ops, ops, preconditioner, transfer};
  EXPECT_THROW(gmres_refine_with_info(context, x, b, {.inner = {.restart = 0}}), std::invalid_argument);
  EXPECT_THROW(gmres_refine_with_info(context, x, b, {.inner = {.relative_tolerance = -1}}), std::invalid_argument);
  EXPECT_THROW(
      gmres_refine_with_info(
          context, x, b, {.inner = {.operator_estimates = {.condition_number = GmresOperatorEstimate<double>{0.5}}}}),
      std::invalid_argument);
  EXPECT_EQ(ops.matvec_count(), 0);
  EXPECT_EQ(x.values[0], 0.5);
}

UNI20_PRECISION_TEST_FOR(GmresRefinement, OuterLimitRetainsItsOwnResidualAndLastIterate, KrylovCases::Refined)
{
  using C = TypeParam;
  using S = typename C::scalar_type;
  using V = DenseHostVector<S>;
  using F = typename uni20::test::TestScalar<float, C::is_complex>::type;
  using IV = DenseHostVector<F>;
  DenseHostVectorOps<S> ops(2, {C::scalar(3), C::scalar(1), C::scalar(1), C::scalar(2)});
  DenseHostVectorOps<F> inner_ops(2, {F{3}, F{1}, F{1}, F{2}});
  V x{{C::scalar(0), C::scalar(0)}}, b{{C::scalar(1), C::scalar(0)}};
  IV inner{{F{}, F{}}};
  IdentityPreconditioner preconditioner{inner_ops};
  DenseHostVectorTransfer transfer;
  GmresRefinementContext context{.working = krylov_space<S>(ops, x, C::precision()),
                                 .inner = krylov_space<F>(inner_ops, inner),
                                 .residual = krylov_space<S>(ops, b, C::precision()),
                                 .inner_operator = inner_ops,
                                 .residual_operator = ops,
                                 .preconditioner = preconditioner,
                                 .transfer = transfer};
  auto info = gmres_refine_with_info(context, x, b, {.max_corrections = 0});
  EXPECT_EQ(info.status, GmresRefinementStatus::iteration_limit);
  EXPECT_FALSE(info.last_inner);
  EXPECT_EQ(info.residual->norm, 1);
  EXPECT_TRUE(x.values == (std::vector<S>{C::scalar(0), C::scalar(0)}));
  info = gmres_refine_with_info(context, x, b, {.max_corrections = 1});
  EXPECT_EQ(info.status, GmresRefinementStatus::iteration_limit);
  ASSERT_TRUE(info.last_inner);
  EXPECT_TRUE(info.last_inner->succeeded());
  EXPECT_GT(info.residual->norm, C::epsilon());
  // One correction only. Compare against the float inner precision.
  auto const inner_epsilon = C::power_of_two(1 - numeric_limits<float>::digits());
  EXPECT_LT(info.residual->norm, C::real(8) * inner_epsilon);
  expect_error_at_most(x.values[0], C::scalar(C::real(2) / C::real(5), C::real(0)), C::real(2) * inner_epsilon);
}

#if UNI20_HAS_MPREAL
TEST(GmresRefinement, RuntimeSpacesUseIndependentPrecisions)
{
  using M = DenseHostVector<mpreal>;
  auto pw = Precision::bits(128), pi = Precision::bits(40), pr = Precision::bits(256);
  auto matrix = [](Precision p) { return std::vector<mpreal>{mpreal(3, p), mpreal(1, p), mpreal(1, p), mpreal(2, p)}; };
  DenseHostVectorOps<mpreal> wops(2, matrix(pw)), iops(2, matrix(pi)), rops(2, matrix(pr));
  M x{{mpreal(0, pw), mpreal(0, pw)}}, inner{{mpreal(0, pi), mpreal(0, pi)}}, b{{mpreal(1, pr), mpreal(0, pr)}};
  IdentityPreconditioner preconditioner{iops};
  DenseHostVectorTransfer transfer;
  GmresRefinementContext context{.working = krylov_space<mpreal>(wops, x, pw),
                                 .inner = krylov_space<mpreal>(iops, inner, pi),
                                 .residual = krylov_space<mpreal>(rops, b, pr),
                                 .inner_operator = iops,
                                 .residual_operator = rops,
                                 .preconditioner = preconditioner,
                                 .transfer = transfer};
  auto info =
      gmres_refine_with_info(context, x, b,
                             {.operator_estimates = {.norm = GmresOperatorEstimate<mpreal>{mpreal(4)},
                                                     .inverse_norm = GmresOperatorEstimate<mpreal>{mpreal(1)}}});
  ASSERT_TRUE(info.succeeded());
  EXPECT_EQ(x.values[0].precision(), pw);
  EXPECT_EQ(info.last_inner->residual->norm.precision(), pi);
  EXPECT_EQ(info.residual->norm.precision(), pr);
  ASSERT_TRUE(info.errors);
  EXPECT_EQ(info.errors->normwise_backward_error->precision(), pr);
  EXPECT_EQ(info.errors->absolute_solution_error->precision(), pr);
  EXPECT_EQ(info.errors->relative_solution_error->precision(), pr);
  EXPECT_TRUE(abs(x.values[0] - mpreal("2/5", pw)) <= numeric_limits<mpreal>::epsilon(pw));
}
#endif
} // namespace
