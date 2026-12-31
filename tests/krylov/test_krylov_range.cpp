#include "krylov_precision.hpp"
#include <uni20/krylov/dense_host_vector.hpp>
#include <uni20/krylov/krylov_exponential.hpp>
#include <uni20/krylov/nonsymmetric_arnoldi.hpp>
#include <uni20/krylov/symmetric_lanczos.hpp>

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
  DenseHostVectorOps<S> ops(2, {1, 0, 0, 3}), identity(2, {1, 0, 0, 1});
  SymmetricEigenParams<R> params;
  params.krylov_dimension = 2;
  auto const tol = R{128} * C::epsilon();

  auto check_pair = [&](R value, auto const& vector) {
    expect_error_at_most(value, R{3}, tol);
    expect_error_at_most(uni20::math::abs(vector.values[0]), R{}, tol);
    expect_error_at_most(uni20::math::abs(vector.values[1]), R{1}, tol);
  };
  for (R scale : {L::denorm_min(), L::min() / R{2}, L::min(), uni20::math::sqrt(L::min()), uni20::math::sqrt(L::max()),
                  L::max() / R{2}})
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

UNI20_PRECISION_TEST_FOR(KrylovRange, MetricProductOutsideRange, KrylovCases::Projected)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using S = typename C::scalar_type;
  R const big = large_scale<C>();
  for (R b : {big, R{1} / big})
  {
    DenseHostVectorOps<S> ops(2, {1, 0, 0, 3}), metric(2, {S(b), 0, 0, S(b)});
    // The Euclidean squared norm fits, whereas x* B x does not.
    R const x = uni20::math::sqrt(b);
    DenseHostVector<S> v{{S{}, S(x)}};
    auto result = symmetric_lanczos_restarted_generalized_transformed<S>(ops, metric, v, {}, {});
    ASSERT_EQ(result.status, 0);
    expect_error_at_most(result.eigenvalues.at(0), R{3}, R{64} * C::epsilon());
    expect_error_at_most(uni20::math::abs(result.eigenvectors.at(0).values[1]) * x, R{1}, R{64} * C::epsilon());
  }
}

UNI20_PRECISION_TEST_FOR(KrylovRange, RejectsUnrepresentableNorm, KrylovCases::Projected)
{
  using C = TypeParam;
  using S = typename C::scalar_type;
  using R = typename C::real_type;
  DenseHostVectorOps<S> ops(2, {1, 0, 0, 3});
  DotOnly<S> dot(2, {1, 0, 0, 3});
  R const big = large_scale<C>();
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
  reject(dot, big);
  reject(dot, quiet_nan<C>());
  DenseHostVector<S> tiny{{S(R{1} / big), S{}}};
  EXPECT_THROW(symmetric_lanczos_restarted_standard<S>(dot, tiny, {}), std::invalid_argument);
  DenseHostVector<S> unit{{S{}, S{1}}};
  auto ok = symmetric_lanczos_restarted_generalized_transformed<S>(dot, ops, unit, {}, {});
  ASSERT_EQ(ok.status, 0);
  expect_error_at_most(ok.eigenvalues.at(0), R{3}, R{64} * C::epsilon());
}

UNI20_PRECISION_TEST_FOR(KrylovRange, MappedPairKeepsOperatorResidual, KrylovCases::Projected)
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
