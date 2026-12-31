#include "precision_registry.hpp"
#include <uni20/backend/lapack/lapack_error.hpp>
#include <uni20/linalg/ops/lq.hpp>
#include <uni20/linalg/ops/nonsymmetric_eigen.hpp>
#include <uni20/linalg/ops/qr.hpp>
#include <uni20/linalg/ops/randomized_nystrom.hpp>
#include <uni20/linalg/ops/randomized_svd.hpp>
#include <uni20/linalg/ops/self_adjoint_eigh.hpp>
#include <uni20/linalg/ops/svd.hpp>

namespace uni20::test
{
template <class C, class A, class L, class R> void check_factor_product(A const& a, L const& l, R const& r)
{
  for (index_type i = 0; i < a.extent(0); ++i)
    for (index_type j = 0; j < a.extent(1); ++j)
    {
      auto sum = C::scalar(0);
      for (index_type k = 0; k < l.extent(1); ++k)
        sum += l[i, k] * r[k, j];
      expect_error_at_most(sum, typename C::scalar_type(a[i, j]), C::real(128) * C::epsilon());
    }
}
template <class C, class Q> void check_orthogonal(Q const& q, bool rows)
{
  index_type n = q.extent(rows ? 0 : 1), k = q.extent(rows ? 1 : 0);
  for (index_type i = 0; i < n; ++i)
    for (index_type j = 0; j < n; ++j)
    {
      auto sum = C::scalar(0);
      for (index_type t = 0; t < k; ++t)
        sum += rows ? q[i, t] * uni20::conj(q[j, t]) : uni20::conj(q[t, i]) * q[t, j];
      expect_error_at_most(sum, C::scalar(i == j), C::real(64) * C::epsilon());
    }
}
UNI20_PRECISION_TEST(NumericalLinalg, RandomizedRangeFactors)
{
  using C = TypeParam;
  using R = typename C::real_type;
  auto tall = C::matrix(5, 2);
  tall[0, 0] = C::real(1);
  tall[3, 0] = C::real(2);
  tall[1, 1] = C::real(3);
  tall[3, 1] = C::real(-1);
  auto q = linalg::orthonormal_basis(linalg::LapackBackend{}, tall);
  check_orthogonal<C>(q, false);
  // Every input column must lie in the span of Q, regardless of Householder signs.
  for (index_type j = 0; j < 2; ++j)
    for (index_type i = 0; i < 5; ++i)
    {
      auto projection = C::real(0);
      for (index_type c = 0; c < 2; ++c)
      {
        auto dot = C::real(0);
        for (index_type k = 0; k < 5; ++k)
          dot += q[k, c] * tall[k, j];
        projection += q[i, c] * dot;
      }
      expect_error_at_most(projection, R(tall[i, j]), 64 * C::epsilon());
    }
  C::expect_precision(q[0, 0]);

  // Three nonzero eigenvalues in seven dimensions. A three-column sketch can recover
  // the range exactly, so only arithmetic error remains in the leading two modes.
  auto a = C::matrix(7, 7);
  R const expected[] = {C::real(4) + 512 * C::epsilon(), C::real(2)};
  for (index_type i = 0; i < 2; ++i)
    for (index_type j = 0; j < 2; ++j)
    {
      a[i, j] = expected[0] / 2;
      a[i + 2, j + 2] = i == j ? expected[1] / 2 : -expected[1] / 2;
    }
  a[4, 4] = C::real(1) / 4;
  linalg::RandomizedRangeOptions options{.rank = 2, .oversampling = 1, .power_iterations = 1};
  auto [u, svals, vh, svinfo] = linalg::randomized_truncated_svd(a, options, random::root(18));
  auto [evals, v, nyinfo] = linalg::randomized_nystrom(a, options, random::root(24));
  EXPECT_EQ(svinfo.sketch_width, 3);
  EXPECT_EQ(nyinfo.sketch_width, 3);
  check_orthogonal<C>(u, false);
  check_orthogonal<C>(vh, true);
  check_orthogonal<C>(v, false);
  auto const tol = 128 * C::epsilon();
  for (index_type j = 0; j < 2; ++j)
  {
    C::expect_precision(svals[j]);
    C::expect_precision(evals[j]);
    expect_error_at_most(R(svals[j]), expected[j], tol);
    expect_error_at_most(R(evals[j]), expected[j], tol);
    for (index_type i = 0; i < 7; ++i)
    {
      auto av = C::real(0), au = C::real(0);
      for (index_type k = 0; k < 7; ++k)
      {
        av += a[i, k] * v[k, j];
        au += a[i, k] * vh[j, k];
      }
      expect_error_at_most(av, R(evals[j] * v[i, j]), tol);
      expect_error_at_most(au, R(svals[j] * u[i, j]), tol);
    }
  }
}

UNI20_PRECISION_TEST(NumericalLinalg, DecompositionFactors)
{
  using C = TypeParam;
  for (auto shape : {std::pair{4, 2}, std::pair{2, 4}, std::pair{3, 3}})
  {
    auto a = C::matrix(shape.first, shape.second);
    for (index_type j = 0; j < a.extent(1); ++j)
      for (index_type i = 0; i < a.extent(0); ++i)
        a[i, j] = C::scalar(static_cast<int>(i == j ? 3 : i + j + 1), static_cast<int>(i - j));
    a[0, 0] += C::scalar(C::gap(), C::real(0));
    auto [q, r] = linalg::qr(linalg::LapackBackend{}, a, C::precision());
    check_factor_product<C>(a, q, r);
    check_orthogonal<C>(q, false);
    auto [l, q2] = linalg::lq(linalg::LapackBackend{}, a);
    check_factor_product<C>(a, l, q2);
    check_orthogonal<C>(q2, true);
    auto [u, s, vh] = linalg::svd(linalg::LapackBackend{}, a, C::precision());
    check_orthogonal<C>(u, false);
    check_orthogonal<C>(vh, true);
    auto us = u;
    for (index_type j = 0; j < us.extent(1); ++j)
      for (index_type i = 0; i < us.extent(0); ++i)
        us[i, j] *= s[j];
    check_factor_product<C>(a, us, vh);
    for (index_type j = 1; j < s.extent(0); ++j)
      EXPECT_GE(s[j - 1], s[j]);
    C::expect_precision(q[0, 0]);
    C::expect_precision(r[0, 0]);
    C::expect_precision(l[0, 0]);
    C::expect_precision(q2[0, 0]);
    C::expect_precision(u[0, 0]);
    C::expect_precision(s[0]);
    C::expect_precision(vh[0, 0]);
    EXPECT_EQ(precision_of(q), C::precision());
    EXPECT_EQ(precision_of(s), C::precision());
  }
}
UNI20_PRECISION_TEST(NumericalLinalg, NonfiniteEigenInput)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using Z = uni20::complex<R>;
  struct RestoreErrorMode
  {
      bool previous = tracer::get_formatting_options().errors_abort();
      ~RestoreErrorMode() { tracer::get_formatting_options().set_errors_abort(previous); }
  } const restore;
  tracer::get_formatting_options().set_errors_abort(false);
  auto const zero = C::real(0);
  R const inf = C::real(1) / zero, nan = zero / zero;
  for (bool vectors : {false, true})
    for (R const& bad : {inf, nan})
    {
      auto work = C::matrix(2, 2);
      work[0, 0] = C::scalar(1);
      work[1, 1] = C::scalar(2);
      if constexpr (C::is_complex)
        work[1, 0] = C::scalar(zero, bad);
      else
        work[1, 0] = bad;
      std::vector<Z> values(2);
      DenseMatrix<Z> right(2, 2, C::precision());
      try
      {
        linalg::nonsymmetric_eigen(linalg::LapackBackend{}, work, std::span(values), right, vectors, C::precision());
        ADD_FAILURE() << "geev accepted a nonfinite input";
      }
      catch (lapack::LapackError const& error)
      {
        EXPECT_EQ(error.routine(), "geev");
        EXPECT_EQ(error.info(), -4);
        EXPECT_EQ(error.reason(), "input matrix contains a nonfinite value");
      }
    }
}

UNI20_PRECISION_TEST(NumericalLinalg, DecompositionSpectrum)
{
  using C = TypeParam;
  using S = typename C::scalar_type;
  using Z = uni20::complex<typename C::real_type>;
  auto a = C::matrix(2, 2);
  a[0, 0] = C::scalar(2);
  a[1, 1] = C::scalar(2);
  a[0, 1] = C::scalar(1, 1);
  a[1, 0] = uni20::conj(a[0, 1]);
  auto [w, v] = linalg::eigh(linalg::LapackBackend{}, a, C::precision());
  check_orthogonal<C>(v, false);
  for (index_type j = 0; j < 2; ++j)
    for (index_type i = 0; i < 2; ++i)
      expect_error_at_most(S(a[i, 0] * v[0, j] + a[i, 1] * v[1, j]), S(v[i, j] * w[j]), C::real(64) * C::epsilon());
  auto work = a;
  std::vector<Z> ev(2);
  DenseMatrix<Z> vectors(2, 2, C::precision());
  linalg::nonsymmetric_eigen(linalg::LapackBackend{}, work, std::span(ev), vectors, true, C::precision());
  for (index_type j = 0; j < 2; ++j)
    for (index_type i = 0; i < 2; ++i)
      expect_error_at_most(Z(a[i, 0]) * vectors[0, j] + Z(a[i, 1]) * vectors[1, j], vectors[i, j] * ev[j],
                           C::real(64) * C::epsilon());
  C::expect_precision(w[0]);
  C::expect_precision(v[0, 0]);
  C::expect_precision(ev[0]);
  EXPECT_EQ(precision_of(vectors), C::precision());
  auto diagonal = C::matrix(2, 2);
  diagonal[0, 0] = C::scalar(1);
  diagonal[1, 1] = C::scalar(C::real(1) + C::gap(), C::real(0));
  auto spectrum = linalg::eigh(diagonal);
  EXPECT_EQ(spectrum.eigenvalues[1], C::real(1) + C::gap());
  auto singular = linalg::singular_values(diagonal);
  EXPECT_EQ(singular[0], C::real(1) + C::gap());
}
UNI20_PRECISION_TEST(NumericalLinalg, DecompositionAccuracyImprovesWithPrecision)
{
#if UNI20_HAS_MPREAL
  using C = TypeParam;
  auto a = C::matrix(2, 2);
  a[0, 0] = C::scalar(2);
  a[0, 1] = a[1, 0] = a[1, 1] = C::scalar(1);
  auto [w, v] = linalg::eigh(a);
  auto s = linalg::singular_values(a);
  auto [q, r] = linalg::qr(a);
  auto oracle = Precision::bits(512);
  auto root = uni20::sqrt(mpreal(5, oracle));
  auto expected = (3 + root) / 2;
  auto check = [&](auto actual, mpreal const& reference) {
    auto error = abs(widen(actual) - reference);
    auto lower = Precision::bits(C::digits() <= 24    ? 12
                                 : C::digits() <= 53  ? 24
                                 : C::digits() <= 64  ? 53
                                 : C::digits() <= 113 ? 64
                                                      : 113);
    auto previous = abs(reference.at(lower).at(oracle) - reference);
    EXPECT_LT(error, previous / 8);
    EXPECT_LE(error, widen(C::epsilon()) * 8);
  };
  check(w[1], expected);
  check(s[0], expected);
  check(math::abs(r[0, 0]), root);
#endif
}
} // namespace uni20::test
