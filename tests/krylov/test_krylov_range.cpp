#include "krylov_precision.hpp"
#include <uni20/krylov/dense_host_vector.hpp>
#include <uni20/krylov/gmres.hpp>
#include <uni20/krylov/krylov_exponential.hpp>
#include <uni20/krylov/nonsymmetric_arnoldi.hpp>
#include <uni20/krylov/symmetric_lanczos.hpp>
#include <uni20/krylov/taylor_exponential.hpp>

#include <array>

namespace
{
using namespace uni20::krylov;

template <class S> struct DotOnly : DenseHostVectorOps<S>
{
    using DenseHostVectorOps<S>::DenseHostVectorOps;
    uni20::make_real_t<S> norm(DenseHostVector<S> const&) = delete;
};

UNI20_PRECISION_TEST_FOR(KrylovRange, StartDirectionSurvivesNormalization, KrylovCases::Projected)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using S = typename C::scalar_type;
  using L = uni20::numeric_limits<R>;
  DenseHostVectorOps<S> identity(2, {1, 0, 0, 1});
  SymmetricEigenParams<R> params;
  params.krylov_dimension = 2;
  auto const tol = R{128} * C::epsilon();

  auto check_pair = [&](R value, auto const& vector) {
    expect_error_at_most(value, R{3}, tol);
    expect_error_at_most(uni20::math::abs(vector.values[0]), R{}, tol);
    expect_error_at_most(uni20::math::abs(vector.values[1]), R{1}, tol);
  };
  auto check_scales = [&](auto& ops) {
    for (R scale : {L::denorm_min(), L::min() / R{2}, L::min(), uni20::math::sqrt(L::min()),
                    uni20::math::sqrt(L::max()), L::max() / R{2}})
    {
      SCOPED_TRACE(uni20::math::ilogb(scale));
      DenseHostVector<S> v{{S(scale), S(scale)}};
      auto standard = symmetric_lanczos_standard<S>(ops, v, params);
      ASSERT_EQ(standard.status, 0);
      check_pair(standard.eigenvalues.at(0), standard.eigenvectors.at(0));
      auto restarted = symmetric_lanczos_restarted_standard<S>(ops, v, params);
      ASSERT_EQ(restarted.status, 0);
      check_pair(restarted.eigenvalues.at(0), restarted.eigenvectors.at(0));
      auto generalized = symmetric_lanczos_restarted_generalized_transformed<S>(ops, identity, v, params, {});
      ASSERT_EQ(generalized.status, 0);
      check_pair(generalized.eigenvalues.at(0), generalized.eigenvectors.at(0));
      auto arnoldi = [&] {
        if constexpr (C::is_complex)
          return complex_nonsymmetric_arnoldi_standard<R>(ops, v, {});
        else
          return real_nonsymmetric_arnoldi_standard<R>(ops, v, {});
      }();
      ASSERT_EQ(arnoldi.status, NonsymmetricStatus::Converged);
      check_pair(arnoldi.eigenvalues.at(0).real(), arnoldi.right_eigenvectors.at(0));
      // A coordinate vector makes even the smallest subnormal result exact at time zero.
      DenseHostVector<S> coordinate{{S{}, S(scale)}};
      auto action = hermitian_krylov_exponential_action<S>(ops, coordinate, R{});
      expect_error_at_most(uni20::math::abs(action.action.values[1]) / scale, R{1}, tol);
      expect_error_at_most(uni20::math::abs(action.action.values[0]), R{}, R{});
    }
  };
  DenseHostVectorOps<S> ops(2, {1, 0, 0, 3});
  DotOnly<S> dot(2, {1, 0, 0, 3});
  check_scales(ops);
  check_scales(dot);
}

UNI20_PRECISION_TEST_FOR(KrylovRange, SubnormalExpansionDirection, KrylovCases::Projected)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using S = typename C::scalar_type;
  R const tiny = uni20::numeric_limits<R>::denorm_min();
  DenseHostVectorOps<S> ops(2, {0, S(tiny), S(tiny), 3});
  DenseHostVector<S> start{{S{1}, S{}}};
  auto const tol = R{64} * C::epsilon();
  auto arnoldi = arnoldi_factorize<S>(ops, start, 2);
  ASSERT_EQ(arnoldi.basis.size(), 2u);
  expect_error_at_most(arnoldi.basis[1].values[1], S{1}, tol);
  expect_error_at_most(S(arnoldi.hessenberg[1, 1]), S{3}, tol);

  SymmetricEigenParams<R> params;
  params.krylov_dimension = 2;
  params.early_convergence_check = false;
  auto result = symmetric_lanczos_restarted_standard<S>(ops, start, params);
  ASSERT_EQ(result.status, 0);
  expect_error_at_most(result.eigenvalues.at(0), R{3}, tol);
  expect_error_at_most(uni20::math::abs(result.eigenvectors.at(0).values[1]), R{1}, tol);
}

UNI20_PRECISION_TEST_FOR(KrylovRange, MetricProductOutsideRange, KrylovCases::FixedLanczos)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using S = typename C::scalar_type;
  R const big = large_scale<C>();
  for (R b : {big, R{1} / big})
  {
    DenseHostVectorOps<S> ops(2, {1, 0, 0, 3}), metric(2, {S(b), 0, 0, S(b)});
    // With sqrt(b) the square leaves the range. With b the metric
    // norm itself can also leave the range, requiring a Euclidean retry.
    R const root = uni20::math::sqrt(b);
    for (R x : {root, b})
    {
      DenseHostVector<S> v{{S{}, S(x)}};
      auto result = symmetric_lanczos_restarted_generalized_transformed<S>(ops, metric, v, {}, {});
      ASSERT_EQ(result.status, 0);
      expect_error_at_most(result.eigenvalues.at(0), R{3}, R{64} * C::epsilon());
      expect_error_at_most(uni20::math::abs(result.eigenvectors.at(0).values[1]) * root, R{1}, R{64} * C::epsilon());
    }
  }
}

UNI20_PRECISION_TEST_FOR(KrylovRange, OppositeSignsInMetricSquare, KrylovCases::FixedLanczos)
{
  using C = TypeParam;
  using S = typename C::scalar_type;
  using R = typename C::real_type;
  // OP = s B^-1 diag(1,3). The first residual has metric products
  // -s^2/42 and 15s^2/42. Both overflow, with opposite signs.
  R const s = large_scale<C>();
  DenseHostVectorOps<S> op(2, {S(R{2} * s / R{3}), S(-s), S(-s / R{3}), S(R{2} * s)});
  DenseHostVectorOps<S> b(2, {2, 1, 1, 2});
  DenseHostVector<S> start{{5, -1}};
  auto result = symmetric_lanczos_restarted_generalized_transformed<S>(op, b, start, {}, {});
  ASSERT_EQ(result.status, 0);
  expect_error_at_most(result.eigenvalues.at(0) / s, (R{4} + uni20::math::sqrt(R{7})) / R{3}, R{64} * C::epsilon());
}

UNI20_PRECISION_TEST_FOR(KrylovRange, RejectsNegativeMetricResidual, KrylovCases::Lanczos)
{
  using C = TypeParam;
  using S = typename C::scalar_type;
  using R = typename C::real_type;
  using V = DenseHostVector<S>;
  // B OP is symmetric, but OP maps the positive start onto a negative direction.
  V const start{{C::scalar(1), C::scalar(0)}};
  DenseHostVectorOps<S> op(2, {C::scalar(0), C::scalar(1), C::scalar(-1), C::scalar(0)});
  DotOnly<S> dot(2, {C::scalar(0), C::scalar(1), C::scalar(-1), C::scalar(0)});
  for (R scale : {C::real(1) / C::real(1000000), C::real(1), C::real(1000000)})
  {
    S const b = C::scalar(scale, C::real(0));
    DenseHostVectorOps<S> metric(2, {b, C::scalar(0), C::scalar(0), -b});
    struct Fused
    {
        S b;
        S metric_inner_product(V const& x, V const& y)
        {
          return b * (uni20::math::conj(x.values[0]) * y.values[0] - uni20::math::conj(x.values[1]) * y.values[1]);
        }
    } fused{b};
    auto check = [&](auto& action, auto& product) {
      EXPECT_THROW(symmetric_lanczos_restarted_generalized_transformed<S>(action, metric, product, start, {}, {},
                                                                          C::precision()),
                   std::invalid_argument);
    };
    check(op, metric);
    check(dot, metric);
    check(op, fused);
  }
}

UNI20_PRECISION_TEST_FOR(KrylovRange, DenseRankOneMetricAllowsRoundoff, KrylovCases::Lanczos)
{
  using C = TypeParam;
  using S = typename C::scalar_type;
  using R = typename C::real_type;
  using V = DenseHostVector<S>;
  using Ops = DenseHostVectorOps<S>;
  // B = u u*, u = (1,3). For x = (3+2 eps,-1), Bx rounds to
  // (2 eps,8 eps), so the computed square is negative even though
  // the true value is 4 eps^2. Scaling B by powers of two preserves it.
  V const v{{C::scalar(C::real(3) + C::real(2) * C::epsilon(), C::real(0)), C::scalar(-1)}};
  for (R scale : {C::power_of_two(-20), C::real(1), C::power_of_two(20)})
  {
    S const b = C::scalar(scale, C::real(0));
    Ops op(2, {b, C::scalar(3) * b, C::scalar(3) * b, C::scalar(9) * b});
    detail::SymmetricBMetricOps<S, V, Ops, Ops, Ops> metric(op, op, op);
    ASSERT_LT(uni20::math::real(metric.inner_product(v, v)), C::real(0));
    expect_equal(norm_or_inner_product<S>(metric, v), C::real(0));
    // A rounded negative square supplies no positive norm for GMRES.
    EXPECT_FALSE(gmres_detail::norm<S>(metric, v, C::precision()));
  }
}

TEST(KrylovRange, RoundedRankOneMetricWithNearlyNullImage)
{
  using V = DenseHostVector<double>;
  using Ops = DenseHostVectorOps<double>;
  // Store the rounded outer product and its null direction verbatim.
  Ops b(2, {0x1.0000301f8dac1p+1, -0x1.0455c61d55067p+1, -0x1.0455c61d55067p+1, 0x1.08be256474f4dp+1});
  V const v{{-0x1.0b41c624460a5p-5, -0x1.06ceafa0c0253p-5}};
  detail::SymmetricBMetricOps<double, V, Ops, Ops, Ops> metric(b, b, b);
  expect_equal(norm_or_inner_product<double>(metric, v), 0.0);
}

UNI20_PRECISION_TEST_FOR(KrylovRange, MetricImageCanPointBackIntoTheKernel, KrylovCases::Lanczos)
{
  using C = TypeParam;
  using S = typename C::scalar_type;
  using R = typename C::real_type;
  using V = DenseHostVector<S>;
  using Ops = DenseHostVectorOps<S>;
  // B is the rounded outer product of (1+d, -1+d). Choose d^2 between
  // epsilon/6 and epsilon/4, so the d^2 terms disappear from B. With
  // separate products Bx rounds to (-epsilon, -epsilon), almost parallel
  // to x. The first normalized product then misses the scale of B.
  constexpr int exponent = C::digits() - 1;
  R const d = C::real(exponent % 2 ? 5 : 7) * C::power_of_two(-exponent / 2 - 4);
  S const a = C::scalar(1);
  S const delta = C::scalar(d, C::real(0));
  R const scale = C::real(3) / C::real(2);
  V const v{{(a - delta) * scale, (a + delta) * scale}};
  Ops b(2, {a + delta + delta, -a, -a, a - delta - delta});
  detail::SymmetricBMetricOps<S, V, Ops, Ops, Ops> metric(b, b, b);
  ASSERT_LT(uni20::math::real(metric.inner_product(v, v)), C::real(0));
  expect_equal(norm_or_inner_product<S>(metric, v), C::real(0));
}

UNI20_PRECISION_TEST_FOR(KrylovRange, RoundedMetricSquareCanBeNegative, KrylovCases::Fixed)
{
  using C = TypeParam;
  using S = typename C::scalar_type;
  using R = typename C::real_type;
  using Ops = DenseHostVectorOps<S>;
  using V = DenseHostVector<S>;
  using L = uni20::numeric_limits<R>;
  // For x = h (-1,1,1), the terms in x* B x are (-12,7,7) h^2 / 16.
  // Near h^2 = denorm_min they round to (-1,0,0) in units of denorm_min.
  R const d = R{71} / R{16};
  Ops b(3, {S(R{29} / R{4}), 4, 4, 4, S(d), 0, 4, 0, S(d)});
  detail::SymmetricBMetricOps<S, V, Ops, Ops, Ops> metric(b, b, b);
  R const h = uni20::math::sqrt(L::denorm_min());
  // The second case encounters the cancellation on the first scaled copy.
  for (R x : {h, h * uni20::math::sqrt(L::min())})
  {
    V v{{S(-x), S(x), S(x)}};
    R const expected = x * uni20::math::sqrt(R{1} / R{8});
    R const tolerance = R{64} * C::epsilon() * x + L::denorm_min();
    expect_error_at_most(norm_or_inner_product<S>(metric, v), expected, tolerance);

    // An exact initial solution isolates the GMRES input norm from iteration.
    Ops identity(3, {1, 0, 0, 0, 1, 0, 0, 0, 1});
    V solution = v;
    auto info = gmres_with_info<S>(metric, identity, solution, v, {}, C::precision());
    ASSERT_TRUE(info.succeeded());
    ASSERT_TRUE(info.residual);
    expect_error_at_most(info.residual->rhs_norm, expected, tolerance);
    metric.normalize_start(v, C::precision());
    expect_error_at_most(norm_or_inner_product<S>(metric, v), R{1}, R{64} * C::epsilon());
  }
}

UNI20_PRECISION_TEST_FOR(KrylovRange, FiniteElementMassAndStiffness, KrylovCases::FixedLanczos)
{
  using C = TypeParam;
  using S = typename C::scalar_type;
  using R = typename C::real_type;
  using V = DenseHostVector<S>;
  using T = SymmetricSpectralTransform;
  constexpr std::size_t n = 8;
  // Dirichlet stiffness u K with K = tridiag(-1,2,-1) and mass M = I - K/6.
  // The leading minors of 6M give its inverse without solving at extreme scales.
  std::array<R, n + 1> minor{1, 4};
  for (std::size_t i = 2; i <= n; ++i)
    minor[i] = R{4} * minor[i - 1] - minor[i - 2];
  std::vector<S> mass(n * n), direct(n * n), inverse(n * n);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = i; j < n; ++j)
    {
      R const delta = i == j ? R{1} : R{};
      R const sign = (i + j) % 2 ? R{-1} : R{1};
      R const m_inv = R{6} * sign * minor[i] * minor[n - 1 - j] / minor[n];
      R const k_inv = static_cast<R>((i + 1) * (n - j)) / static_cast<R>(n + 1);
      mass[i * n + j] = mass[j * n + i] = S((R{4} * delta + (j == i + 1 ? R{1} : R{})) / R{6});
      direct[i * n + j] = direct[j * n + i] = S(R{6} * (m_inv - delta));
      inverse[i * n + j] = inverse[j * n + i] = S(k_inv - delta / R{6});
    }
  DenseHostVectorOps<S> b(n, mass);
  struct Metric
  {
      S metric_inner_product(V const& x, V const& y)
      {
        S sum{};
        for (std::size_t i = 0; i < y.values.size(); ++i)
        {
          S row = (R{2} / R{3}) * y.values[i];
          if (i > 0) row += y.values[i - 1] / R{6};
          if (i + 1 < y.values.size()) row += y.values[i + 1] / R{6};
          sum += uni20::conj(x.values[i]) * row;
        }
        return sum;
      }
  } metric;
  V start{std::vector<S>(n)};
  start.values[0] = S{1};
  R const cosine = uni20::math::cos(uni20::pi<R> / static_cast<R>(n + 1));
  // Four exponent bits of headroom keep both OP and its inverse representable.
  R const small = R{4} * uni20::numeric_limits<R>::min();
  for (R u : {small, R{1} / large_scale<C>(), uni20::math::sqrt(small), R{1}, R{1} / uni20::math::sqrt(small),
              large_scale<C>(), R{1} / small})
  {
    SCOPED_TRACE(uni20::math::ilogb(u));
    for (T transform : {T::GeneralizedInverse, T::ShiftInvert})
    {
      bool const inverted = transform == T::ShiftInvert;
      auto matrix = inverted ? inverse : direct;
      R const scale = inverted ? R{1} / u : u;
      for (auto& a : matrix)
        a *= scale;
      DenseHostVectorOps<S> op(n, matrix);
      for (auto selection : {SpectrumPart::LargestAlgebraic, SpectrumPart::SmallestAlgebraic})
      {
        SCOPED_TRACE(inverted ? "shift-invert" : "direct");
        SCOPED_TRACE(selection == SpectrumPart::LargestAlgebraic ? "largest" : "smallest");
        auto result = symmetric_lanczos_restarted_generalized_transformed<S>(
            op, b, metric, start, {.spectrum = selection}, {.transform = transform});
        ASSERT_EQ(result.status, 0);
        // The common sine modes have cosines +/- cos(pi/(n+1)) at the two ends.
        bool const smallest = (selection == SpectrumPart::SmallestAlgebraic) != inverted;
        R const c = smallest ? cosine : -cosine;
        R const expected = R{6} * (R{1} - c) / (R{2} + c);
        expect_error_at_most(result.eigenvalues.at(0) / u, expected, R{256} * C::epsilon() * expected);
        auto const& v = result.eigenvectors.at(0);
        expect_error_at_most(metric.metric_inner_product(v, v), S{1}, R{128} * C::epsilon());
      }
    }
  }
  EXPECT_EQ(b.matvec_count(), 0);
}

UNI20_PRECISION_TEST_FOR(KrylovRange, RejectsUnrepresentableNorm, KrylovCases::Projected)
{
  using C = TypeParam;
  using S = typename C::scalar_type;
  using R = typename C::real_type;
  DenseHostVectorOps<S> ops(2, {1, 0, 0, 3});
  DotOnly<S> dot(2, {1, 0, 0, 3});
  auto reject = [&](auto& op, R x) {
    DenseHostVector<S> v{{S(x), S(x)}};
    EXPECT_THROW(symmetric_lanczos_standard<S>(op, v, {}), std::invalid_argument);
    EXPECT_THROW(symmetric_lanczos_restarted_standard<S>(op, v, {}), std::invalid_argument);
    EXPECT_THROW(symmetric_lanczos_restarted_generalized_transformed<S>(op, ops, v, {}, {}), std::invalid_argument);
    EXPECT_THROW(arnoldi_factorize<S>(op, v, 2), std::invalid_argument);
    EXPECT_THROW(hermitian_krylov_exponential_action<S>(op, v, R{1}), std::invalid_argument);
  };
  reject(ops, uni20::numeric_limits<R>::max());
  reject(ops, quiet_nan<C>());
  reject(dot, uni20::numeric_limits<R>::max());
  reject(dot, quiet_nan<C>());
}

UNI20_PRECISION_TEST_FOR(KrylovRange, ProjectedNonfiniteResultsRespectThrowOption, KrylovCases::Projected)
{
  using C = TypeParam;
  using S = typename C::scalar_type;
  using R = typename C::real_type;
  auto check = [&](auto& op, DenseHostVector<S> const& initial, R time, bool finite_action, int dimension = 1) {
    for (bool hermitian : {true, false})
    {
      KrylovExponentialParams<R> options{.krylov_dimension = dimension, .diagnostics = KrylovDiagnosticsLevel::Summary};
      auto action = [&] {
        return hermitian ? hermitian_krylov_exponential_action<S>(op, initial, time, options)
                         : nonsymmetric_krylov_exponential_action<S>(op, initial, time, options);
      };
      EXPECT_THROW(action(), std::runtime_error);
      options.throw_on_nonconvergence = false;
      auto result = action();
      EXPECT_FALSE(result.converged);
      if (dimension == 1)
      {
        EXPECT_EQ(result.happy_breakdown, !finite_action);
      }
      EXPECT_TRUE(uni20::math::isinf(result.error_estimate));
      ASSERT_TRUE(result.diagnostics);
      EXPECT_FALSE(result.diagnostics->converged);
      EXPECT_TRUE(uni20::math::isinf(result.diagnostics->error_estimate));
      EXPECT_EQ(uni20::isfinite(result.action.values[0]), finite_action);
    }
  };

  // exp(a) overflows even though the one-dimensional projection has zero residual.
  R const a = uni20::math::log(uni20::numeric_limits<R>::max()) + R{10};
  for (R scale : {R{1} / R{1000000}, R{1}, R{1000000}})
  {
    DenseHostVectorOps<S> op(1, {S(scale)});
    DotOnly<S> dot(1, {S(scale)});
    check(op, {{S{1}}}, a / scale, false);
    check(dot, {{S{1}}}, a / scale, false);
  }

  // T = [0]. The action fits, but both the phi_1(0) and endpoint estimates
  // contain the product of the initial norm and the residual norm.
  R const big = large_scale<C>();
  DenseHostVectorOps<S> op(2, {0, S(big), S(big), 0});
  DotOnly<S> dot(2, {0, S(big), S(big), 0});
  check(op, {{S(big), S{0}}}, R{1}, true);
  check(dot, {{S(big), S{0}}}, R{1}, true);

  // For v = (x,x), the coefficients are sqrt(2) x times cosh(1) and
  // sinh(1). Both fit, but their first component sums to e x > max.
  S const x = S((uni20::numeric_limits<R>::max() / R{8}) * R{3});
  DenseHostVectorOps<S> diagonal(2, {1, 0, 0, -1});
  DotOnly<S> diagonal_dot(2, {1, 0, 0, -1});
  check(diagonal, {{x, x}}, R{1}, false, 2);
  check(diagonal_dot, {{x, x}}, R{1}, false, 2);
}

UNI20_PRECISION_TEST_FOR(KrylovRange, ProjectedZeroActionsStayFinite, KrylovCases::Projected)
{
  using S = typename TypeParam::scalar_type;
  using R = typename TypeParam::real_type;
  DenseHostVectorOps<S> op(1, {S{1}});
  DenseHostVector<S> zero{{S{0}}};
  for (auto const& result : {hermitian_krylov_exponential_action<S>(op, zero, R{1}),
                             nonsymmetric_krylov_exponential_action<S>(op, zero, R{1})})
  {
    EXPECT_TRUE(result.converged);
    EXPECT_EQ(result.matvec_count, 0);
    expect_equal(result.error_estimate, R{0});
    expect_equal(result.action.values[0], S{0});
  }
}

UNI20_PRECISION_TEST_FOR(KrylovRange, TaylorNonfiniteIteratesRespectThrowOption, KrylovCases::All)
{
  using C = TypeParam;
  using S = typename C::scalar_type;
  using R = typename C::real_type;
  auto const one = C::real(1);
  auto const nan = C::scalar(quiet_nan<C>(), C::real(0));
  auto check = [&](S entry, R bound, R start, TaylorExponentialParams<R> params = {}) {
    DenseHostVector<S> initial{{C::scalar(start, C::real(0))}};
    auto run = [&](auto& op) {
      auto options = params;
      auto action = [&] { return taylor_exponential_action<S>(op, initial, one, bound, options, C::precision()); };
      EXPECT_THROW(action(), std::runtime_error);
      options.throw_on_nonconvergence = false;
      options.diagnostics = KrylovDiagnosticsLevel::Summary;
      auto result = action();
      EXPECT_FALSE(result.converged);
      EXPECT_TRUE(uni20::math::isinf(result.estimated_error));
      C::expect_precision(result.estimated_error);
      ASSERT_TRUE(result.diagnostics);
      EXPECT_FALSE(result.diagnostics->converged);
      EXPECT_TRUE(uni20::math::isinf(result.diagnostics->estimated_error));
      if (!uni20::isfinite(entry * initial.values[0]))
      {
        EXPECT_EQ(result.matvec_count, 1);
        EXPECT_FALSE(uni20::isfinite(result.diagnostics->final_term_norm));
      }
      if (uni20::isfinite(entry))
      {
        DenseHostVector<S> invalid{{nan}};
        EXPECT_THROW(taylor_exponential_action<S>(op, invalid, one, bound, options, C::precision()),
                     std::invalid_argument);
      }
    };
    DenseHostVectorOps<S> ops(1, {entry});
    DotOnly<S> dot(1, {entry});
    run(ops);
    run(dot);
  };

  check(nan, one, one);
  if constexpr (std::same_as<R, float> || std::same_as<R, double>)
  {
    // The scaled series overflows as the state grows with default step and tolerance settings.
    int const a = std::same_as<R, float> ? 100 : 720;
    check(C::scalar(a), C::real(a), one);
  }
  else
  {
    // Even for MPFR the first product overflows, while the initial squared norm fits.
    R const a = large_scale<C>();
    check(C::scalar(a, C::real(0)), a, uni20::math::sqrt(a), {.step_norm_limit = a});
  }
}

UNI20_PRECISION_TEST_FOR(KrylovRange, MetricNormFitsWhenEuclideanNormOverflows, KrylovCases::FixedLanczos)
{
  using C = TypeParam;
  using S = typename C::scalar_type;
  using R = typename C::real_type;
  using L = uni20::numeric_limits<R>;
  R const b = L::min() / R{16};
  R const x = (L::max() / R{4}) * R{3};
  DenseHostVectorOps<S> op(2, {1, 0, 0, 3}), metric(2, {S(b), 0, 0, S(b)});
  DenseHostVector<S> start{{S(x), S(x)}};
  auto result = symmetric_lanczos_restarted_generalized_transformed<S>(op, metric, start, {}, {});
  ASSERT_EQ(result.status, 0);
  expect_error_at_most(result.eigenvalues.at(0), R{3}, R{64} * C::epsilon());
  expect_error_at_most(uni20::math::abs(result.eigenvectors.at(0).values[1]) * uni20::math::sqrt(b), R{1},
                       R{64} * C::epsilon());
}

UNI20_PRECISION_TEST_FOR(KrylovRange, SingularMetricRetainsLastFiniteSquare, KrylovCases::Fixed)
{
  using S = typename TypeParam::scalar_type;
  using R = typename TypeParam::real_type;
  using Ops = DenseHostVectorOps<S>;
  using V = DenseHostVector<S>;
  Ops op(2, {1, 0, 0, 1}), b(2, {1, 0, 0, 0});
  detail::SymmetricBMetricOps<S, V, Ops, Ops, Ops> metric(op, b, b);
  // The second scaling overflows the null component. In the nonzero
  // case only the first retry recovers a representable squared norm.
  for (R x : {R{}, uni20::numeric_limits<R>::min() / R{2}})
  {
    V v{{S(x), S{8}}};
    expect_equal(norm_or_inner_product<S>(metric, v), x);
  }
}

UNI20_PRECISION_TEST_FOR(KrylovRange, ShiftInvertWithSingularMassMatrix, KrylovCases::FixedLanczos)
{
  using C = TypeParam;
  using S = typename C::scalar_type;
  using R = typename C::real_type;
  for (std::size_t n : {2u, 6u})
    for (R u : {R{1}, R{1} / R{10}, R{1} / R{100}, R{1} / R{1000}})
    {
      // Each block has A = k*u*[2 1; 1 2], B = diag(1,0). At shift
      // zero, A^-1 B has a single nonzero eigenvalue 2/(3*k*u).
      std::vector<S> inverse(n * n), mass(n * n);
      for (std::size_t j = 0; j < n; j += 2)
      {
        R const k = static_cast<R>(j / 2 + 1);
        R const a = R{1} / (R{3} * k * u);
        inverse[j * n + j] = S(R{2} * a);
        inverse[(j + 1) * n + j] = S(-a);
        mass[j * n + j] = S{1};
      }
      DenseHostVectorOps<S> op(n, inverse), b(n, mass);
      for (R scale : {R{1}, R{8}})
      {
        DenseHostVector<S> start{std::vector<S>(n, S(scale))};
        auto result = symmetric_lanczos_restarted_generalized_transformed<S>(
            op, b, start, {}, {.transform = SymmetricSpectralTransform::ShiftInvert, .sigma = R{}});
        ASSERT_EQ(result.status, 0);
        expect_error_at_most(result.eigenvalues.at(0) / u, R{3} / R{2}, R{128} * C::epsilon());
      }
    }
}

UNI20_PRECISION_TEST_FOR(KrylovRange, EuclideanRetryDoesNotRequireNormHook, KrylovCases::FixedLanczos)
{
  using C = TypeParam;
  using S = typename C::scalar_type;
  using R = typename C::real_type;
  // The Euclidean norm is normal but the metric norm rounds to zero.
  R const small = uni20::numeric_limits<R>::min();
  R b = uni20::math::sqrt(small), h = R{16} * small;
  if constexpr (std::same_as<R, double>)
  {
    b = 1e-160;
    h = 1e-305;
  }
  DenseHostVector<S> start{{S(h * (R{3} / R{10})), S(h * (R{7} / R{10})), S(h * (R{11} / R{10}))}};
  std::vector<S> matrix{2, 1, 0, 1, 3, 1, 0, 1, 5};
  DenseHostVectorOps<S> op(3, matrix), metric(3, {S(b), 0, 0, 0, S(b), 0, 0, 0, S(b)});
  DotOnly<S> dot(3, matrix);
  R const expected = symmetric_tridiagonal_eigenvalues<R>({2, 3, 5}, {1, 1}).back();
  auto check = [&](auto& ops) {
    auto result = symmetric_lanczos_restarted_generalized_transformed<S>(ops, metric, start, {}, {});
    ASSERT_EQ(result.status, 0);
    expect_error_at_most(result.eigenvalues.at(0), expected, R{128} * C::epsilon());
  };
  check(op);
  check(dot);
}

UNI20_PRECISION_TEST_FOR(KrylovRange, SubnormalSquaresDoNotCorruptTheBasis, KrylovCases::FixedLanczos)
{
  using C = TypeParam;
  using S = typename C::scalar_type;
  using R = typename C::real_type;
  // The square has few significant bits while its root is normal.
  // Use the reported binary32 and binary64 starts and metrics.
  R x, b;
  if constexpr (std::same_as<R, float>)
  {
    x = 3e-23f;
    b = 1e-43f;
  }
  else if constexpr (std::same_as<R, double>)
  {
    x = 1.6e-162;
    b = 1e-320;
  }
  else
  {
    R const tiny = uni20::numeric_limits<R>::denorm_min();
    x = uni20::math::sqrt(tiny) * R{3} / R{4};
    b = R{71} * tiny;
  }
  R const expected = symmetric_tridiagonal_eigenvalues<R>({2, 3, 5}, {1, 1}).back();
  std::vector<S> matrix{2, 1, 0, 1, 3, 1, 0, 1, 5};
  DotOnly<S> dot(3, matrix);
  DenseHostVector<S> tiny_start{{S(x), S(x), S(x)}};
  auto standard = symmetric_lanczos_restarted_standard<S>(dot, tiny_start, {});
  ASSERT_EQ(standard.status, 0);
  expect_error_at_most(standard.eigenvalues.at(0), expected, R{128} * C::epsilon());

  DenseHostVectorOps<S> op(3, matrix), metric(3, {S(b), 0, 0, 0, S(b), 0, 0, 0, S(b)});
  DenseHostVector<S> start{{1, 1, 1}};
  auto generalized = symmetric_lanczos_restarted_generalized_transformed<S>(op, metric, start, {}, {});
  ASSERT_EQ(generalized.status, 0);
  expect_error_at_most(generalized.eigenvalues.at(0), expected, R{128} * C::epsilon());
}

UNI20_PRECISION_TEST_FOR(KrylovRange, SmallOperatorDoesNotCauseFalseBreakdown, KrylovCases::FixedLanczos)
{
  using C = TypeParam;
  using S = typename C::scalar_type;
  using R = typename C::real_type;
  R const expected = symmetric_tridiagonal_eigenvalues<R>({2, 3, 5}, {1, 1}).back();
  DenseHostVectorOps<S> identity(3, {1, 0, 0, 0, 1, 0, 0, 0, 1});
  DenseHostVector<S> start{{1, 1, 1}};
  auto check = [&](R scale) {
    // The first Rayleigh quotient is 14/3 times scale. Its residual is
    // nonzero even when the squared metric norm rounds to zero.
    S const a(scale);
    DenseHostVectorOps<S> op(3, {S{2} * a, a, 0, a, S{3} * a, a, 0, a, S{5} * a});
    auto result = symmetric_lanczos_restarted_generalized_transformed<S>(op, identity, start, {}, {});
    ASSERT_EQ(result.status, 0);
    EXPECT_GT(result.matvec_count, 1);
    expect_error_at_most(result.eigenvalues.at(0) / scale, expected, R{128} * C::epsilon());
  };
  if constexpr (std::same_as<R, float>)
    check(1e-23f);
  else if constexpr (std::same_as<R, double>)
  {
    check(1e-161);
    check(1e-162);
  }
  else
  {
    R const root = uni20::math::sqrt(uni20::numeric_limits<R>::denorm_min());
    check(R{4} * root);
    check(root / R{4});
  }
}

UNI20_PRECISION_TEST_FOR(KrylovRange, GmresRejectsNaNWithEitherNormInterface, KrylovCases::All)
{
  using C = TypeParam;
  using S = typename C::scalar_type;
  DenseHostVector<S> x{{C::scalar(0)}}, rhs{{C::scalar(quiet_nan<C>(), C::real(0))}};
  auto reject = [&](auto& op) {
    auto info = gmres_with_info<S>(op, op, x, rhs, {.relative_tolerance = C::epsilon()}, C::precision());
    EXPECT_EQ(info.status, GmresStatus::nonfinite_input);
    EXPECT_EQ(info.operator_applications, 0);
  };
  DenseHostVectorOps<S> ops(1, {C::scalar(1)});
  DotOnly<S> dot(1, {C::scalar(1)});
  reject(ops);
  reject(dot);
}

UNI20_PRECISION_TEST_FOR(KrylovRange, GmresMeasuresTinyRightHandSideWithoutNormHook, KrylovCases::Fixed)
{
  using S = typename TypeParam::scalar_type;
  using R = typename TypeParam::real_type;
  DotOnly<S> op(1, {S{1}});
  DenseHostVector<S> x{{S{}}}, b{{S(uni20::numeric_limits<R>::min())}};
  auto info = gmres_with_info<S>(op, op, x, b, {.relative_tolerance = R{}}, TypeParam::precision());
  ASSERT_TRUE(info.succeeded());
  expect_equal(x.values[0], b.values[0]);
}

UNI20_PRECISION_TEST_FOR(KrylovRange, MappedPairKeepsOperatorResidual, KrylovCases::FixedLanczos)
{
  using C = TypeParam;
  using S = typename C::scalar_type;
  using R = typename C::real_type;
  using T = SymmetricSpectralTransform;
  auto const eps = C::epsilon();
  // The small, nonzero coupling stops the projection after one step.
  DenseHostVectorOps<S> op(2, {9, S(eps), S(eps), 1});
  DenseHostVector<S> start{{S{1}, S{}}};
  for (auto kind : {T::Buckling, T::Cayley})
    for (R sign : {R{-1}, R{1}})
    {
      R const sigma = sign * (uni20::numeric_limits<R>::max() / R{4});
      auto result = symmetric_lanczos_restarted_transformed<S>(op, start, {}, {.transform = kind, .sigma = sigma});
      ASSERT_EQ(result.status, 0);
      R const ratio = kind == T::Buckling ? R{9} / R{8} : R{10} / R{8};
      expect_error_at_most(result.eigenvalues.at(0) / sigma, ratio, R{4} * eps);
      expect_equal(result.residual_bounds.at(0), eps);
      expect_equal(uni20::math::abs(result.eigenvectors.at(0).values[0]), R{1});
    }
}

UNI20_PRECISION_TEST_FOR(KrylovRange, TransformedEigenvalues, KrylovCases::FixedReal)
{
  using R = typename TypeParam::real_type;
  using T = SymmetricSpectralTransform;
  R const largest = uni20::numeric_limits<R>::max();
  for (R sign : {R{-1}, R{1}})
  {
    R const sigma = sign * (largest / R{4});
    for (auto kind : {T::Buckling, T::Cayley})
    {
      SymmetricSpectralTransformOptions<R> options{.transform = kind, .sigma = sigma};
      R const mapped = map_symmetric_transformed_eigenvalue(R{9}, options);
      R const ratio = kind == T::Buckling ? R{9} / R{8} : R{10} / R{8};
      expect_error_at_most(mapped / sigma, ratio, R{4} * TypeParam::epsilon());
      options.sigma = sign * largest;
      EXPECT_THROW(map_symmetric_transformed_eigenvalue(R{2}, options), std::overflow_error);
    }
    SymmetricSpectralTransformOptions<R> inverse{.transform = T::ShiftInvert, .sigma = sigma};
    EXPECT_THROW(map_symmetric_transformed_eigenvalue(uni20::numeric_limits<R>::denorm_min(), inverse),
                 std::overflow_error);
    // 1/theta overflows, but the shift cancels part of it.
    R const theta = -sign * uni20::numeric_limits<R>::min() / R{4};
    R const scaled = map_symmetric_transformed_eigenvalue(theta, inverse) / largest;
    expect_error_at_most(scaled, -sign * R{3} / R{4}, R{4} * TypeParam::epsilon());
  }
}

UNI20_PRECISION_TEST_FOR(KrylovRange, QrSimilarityAtRangeLimits, KrylovCases::FixedReal)
{
  using R = typename TypeParam::real_type;
  using L = uni20::numeric_limits<R>;
  R const big = L::max() / R{4};
  auto diagonal = apply_symmetric_qr_shifts<R>({L::denorm_min(), big}, {R{}}, {big});
  expect_equal(diagonal.diagonal[0], L::denorm_min());
  expect_equal(diagonal.diagonal[1], big);
  for (R a : {L::max() * (R{5} / R{8}), L::min()})
  {
    // Diagonal entries sum past max, and a negative shift overflows a - shift.
    for (R shift : {R{}, -a})
    {
      auto r = apply_symmetric_qr_shifts<R>({a, a}, {a / R{8}}, {shift});
      R const c = r.transform[0, 0], s = r.transform[1, 0];
      auto const tol = R{32} * TypeParam::epsilon();
      expect_error_at_most(c * c + s * s, R{1}, tol);
      expect_error_at_most(s / c, shift == R{} ? R{1} / R{8} : R{1} / R{16}, tol);
      expect_error_at_most(r.diagonal[0] / a, R{1} + c * s / R{4}, tol);
      expect_error_at_most(r.diagonal[1] / a, R{1} - c * s / R{4}, tol);
      expect_error_at_most(r.subdiagonal[0] / a, (c * c - s * s) / R{8}, tol);
    }
  }
}

UNI20_PRECISION_TEST_FOR(KrylovRange, DeparturePreservesUnitFloor, KrylovCases::Fixed)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using S = typename C::scalar_type;
  uni20::DenseMatrix<S> h(2, 2);
  R const root_two = uni20::math::sqrt(R{2});
  for (R entry : {uni20::numeric_limits<R>::max(), uni20::math::sqrt(uni20::numeric_limits<R>::min()), R{1} / R{4}})
  {
    h[0, 1] = S(entry);
    R const departure = projected_departure_from_normality(h);
    R const factor = entry < R{1} ? entry * entry : R{1};
    expect_error_at_most(departure / factor, root_two, R{16} * C::epsilon());
  }
}
} // namespace
