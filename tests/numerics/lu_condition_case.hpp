#pragma once

#include <array>
#include <gtest/gtest.h>
#include <uni20/linalg/ops/lu_rcond.hpp>

namespace uni20::test
{
// Row swaps, complex phases and unequal row/column norms distinguish adjoint
// solves from ordinary solves. d changes the conditioning of the same family.
template <class S, class Backend, class Place> void compare_condition_to_gecon(Backend backend, Place place)
{
  using namespace linalg;
  using R = make_real_t<S>;
  S phase = S{1};
  if constexpr (Complex<S>) phase = S{0, 1};
  for (R d : {R{2}, R{3}, R(1) / R(65536)})
  {
    DenseMatrix<S> a(3, 3);
    a[0, 1] = d * phase;
    a[0, 2] = S{4};
    a[1, 2] = S{5} * phase;
    a[2, 0] = S{1};
    a[2, 1] = S{2} * phase;
    auto host = lu_factor(LapackBackend{}, a);
    auto factor = lu_factor(backend, place(a));
    for (auto norm : {MatrixNorm::One, MatrixNorm::Infinity})
    {
      auto ad = mdspec_of(host.packed());
      R anorm = norm == MatrixNorm::One ? host.norms()->one : host.norms()->infinity;
      SolveInfo info;
      R reference{};
      dispatch_kernel(LapackBackend{}, lu_rcond_op{norm}, reference, ad, anorm, info);
      ASSERT_TRUE(info.succeeded());
      auto trial = lu_rcond_with_info(backend, factor, norm);
      ASSERT_TRUE(trial.estimate);
      // GECON estimates through the triangular factors and may visit different
      // coordinate probes. For this real matrix the exact reciprocal is 2/27.
      if (Real<S> && d == R{2} && norm == MatrixNorm::One)
      {
        auto exact = R(2) / R(27);
        for (R estimate : {reference, *trial.estimate})
        {
          EXPECT_GE(estimate, exact * (1 - R(8) * numeric_limits<R>::epsilon()));
          EXPECT_LE(estimate, R(1.5) * exact * (1 + R(8) * numeric_limits<R>::epsilon()));
        }
      }
      else
        EXPECT_NEAR(*trial.estimate, reference, R(64) * numeric_limits<R>::epsilon() * reference);
    }
    DenseMatrix<S> rhs(3, 2), expected(3, 2);
    for (int j = 0; j < 2; ++j)
      for (int i = 0; i < 3; ++i)
        expected[i, j] = S(i + 1) + S(j + 2) * phase;
    for (int j = 0; j < 2; ++j)
      for (int i = 0; i < 3; ++i)
        for (int k = 0; k < 3; ++k)
          rhs[i, j] += uni20::conj(a[k, i]) * expected[k, j];
    auto x = place(rhs);
    ASSERT_TRUE(linalg::detail::apply_lu_solve(lu_solve_op{.adjoint = true}, backend, factor, x).succeeded());
    auto actual = [&] {
      if constexpr (std::same_as<tensor_storage_policy_t<decltype(x)>, HostStorage>)
        return x;
      else
        return to_host(x);
    }();
    for (int j = 0; j < 2; ++j)
      for (int i = 0; i < 3; ++i)
        EXPECT_LE(math::abs(actual[i, j] - expected[i, j]), R(8) * numeric_limits<R>::epsilon() / d);
  }
}
template <class Backend, class Place> void check_condition_probe_overflow(Backend backend, Place place)
{
  using namespace linalg;
  DenseMatrix<double> a(2, 2);
  a[0, 0] = 1.;
  a[1, 1] = 1e-310;
  auto factor = lu_factor(backend, place(a));
  for (auto norm : {MatrixNorm::One, MatrixNorm::Infinity})
  {
    auto result = lu_rcond_with_info(backend, factor, norm);
    ASSERT_TRUE(result.info.succeeded());
    ASSERT_TRUE(result.estimate);
    EXPECT_EQ(*result.estimate, 0.);
    EXPECT_EQ(lu_rcond(backend, factor, norm), 0.);
    for (double bad : {numeric_limits<double>::infinity(), numeric_limits<double>::quiet_NaN()})
    {
      auto invalid = lu_rcond_with_info(backend, factor, norm, bad);
      EXPECT_EQ(invalid.info.status, SolveStatus::nonfinite_result);
      EXPECT_FALSE(invalid.estimate);
    }
  }
  for (auto [small, large, expected] : {std::array{1e-200, 1e300, 0.}, std::array{1e-160, 1e160, 1e-320}})
  {
    a[0, 0] = small;
    a[1, 1] = large;
    auto scaled = lu_factor(backend, place(a));
    for (auto norm : {MatrixNorm::One, MatrixNorm::Infinity})
    {
      auto result = lu_rcond_with_info(backend, scaled, norm);
      ASSERT_TRUE(result.info.succeeded());
      ASSERT_TRUE(result.estimate);
      EXPECT_DOUBLE_EQ(*result.estimate, expected);
    }
  }
  a[1, 1] = numeric_limits<double>::quiet_NaN();
  EXPECT_EQ(lu_factor_with_info(backend, place(a)).info.status, SolveStatus::nonfinite_input);
}
} // namespace uni20::test
