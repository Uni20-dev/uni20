#include "geev_conjugate_pair.hpp"

#include <algorithm>
#include <gtest/gtest.h>
#include <string>
#include <uni20/config.hpp>
#include <uni20/linalg/async/lq.hpp>
#include <uni20/linalg/async/qr.hpp>
#include <uni20/linalg/async/self_adjoint_eigh.hpp>
#include <uni20/linalg/async/svd.hpp>
#include <uni20/linalg/async/truncated_svd.hpp>
#include <uni20/linalg/ops/nonsymmetric_eigen.hpp>
#include <uni20/linalg/ops/truncated_svd.hpp>
#include <uni20/linalg/svd_errors.hpp>

using namespace uni20;
using namespace uni20::linalg;

TEST(DecompositionPrecision, FixedPrecisionRejectedBeforeConsumptionOrResize)
{
  DenseMatrix<double> a(2, 2), q(1, 1), r(1, 1);
  a[0, 0] = 2;
  a[1, 1] = 3;
  auto pointer = a.data();
  auto wrong = Precision::bits(100);
  EXPECT_THROW((void)qr(std::move(a), wrong), std::invalid_argument);
  EXPECT_THROW((void)lq(std::move(a), wrong), std::invalid_argument);
  EXPECT_THROW((void)svd(std::move(a), wrong), std::invalid_argument);
  EXPECT_THROW((void)eigh(std::move(a), wrong), std::invalid_argument);
  EXPECT_THROW(qr_factorization(q, r, a, wrong), std::invalid_argument);
  EXPECT_EQ(a.data(), pointer);
  EXPECT_EQ(q.extent(0), 1);
  EXPECT_EQ(r.extent(0), 1);
}

TEST(DecompositionPrecision, AsyncPreservingPrecisionFailureLeavesInputReadable)
{
  async::DebugScheduler scheduler;
  async::ScopedScheduler scope(&scheduler);
  DenseMatrix<double> matrix(2, 2);
  matrix[0, 0] = 3;
  matrix[1, 1] = 2;
  auto pointer = matrix.data();
  async::Async<DenseMatrix<double>> input(std::move(matrix));

  // Validation belongs to the task, so scheduling succeeds and reads report it.
  auto [left, values, right] = svd(input, Precision::bits(100));
  EXPECT_THROW((void)left.get_wait(scheduler), std::invalid_argument);
  EXPECT_THROW((void)values.get_wait(scheduler), std::invalid_argument);
  EXPECT_THROW((void)right.get_wait(scheduler), std::invalid_argument);
  auto const& preserved = input.get_wait(scheduler);
  EXPECT_EQ(preserved.data(), pointer);
  EXPECT_DOUBLE_EQ((preserved[0, 0]), 3);
  EXPECT_DOUBLE_EQ((preserved[1, 1]), 2);
}

TEST(DecompositionPrecision, AsyncConsumingPrecisionFailureReachesInputAndEveryResult)
{
  async::DebugScheduler scheduler;
  async::ScopedScheduler scope(&scheduler);
  async::Async<DenseMatrix<double>> input(DenseMatrix<double>(2, 2));

  auto [left, values, right] = svd(std::move(input), Precision::bits(100));
  EXPECT_THROW((void)left.get_wait(scheduler), std::invalid_argument);
  EXPECT_THROW((void)values.get_wait(scheduler), std::invalid_argument);
  EXPECT_THROW((void)right.get_wait(scheduler), std::invalid_argument);
  EXPECT_THROW((void)input.get_wait(scheduler), std::invalid_argument);
}

#if UNI20_HAS_MPLAPACK_MPREAL
#include <uni20/async/tbb_scheduler.hpp>
#include <uni20/tensor/conjugate.hpp>
#include <uni20/tensor/reshape.hpp>
namespace
{
class ErrorModeGuard {
  public:
    ErrorModeGuard() : previous_(tracer::get_formatting_options().errors_abort())
    {
      tracer::get_formatting_options().set_errors_abort(false);
    }

    ~ErrorModeGuard() { tracer::get_formatting_options().set_errors_abort(previous_); }

  private:
    bool previous_;
};

template <class Call> void expect_refused_driver(Call&& call, std::string const& operation = "svd")
{
  try
  {
    call();
    FAIL() << "a refused SVD driver ran";
  }
  catch (SvdDriverDispatchError const& e)
  {
    EXPECT_EQ(e.driver(), SvdDriver::DivideAndConquer);
    EXPECT_EQ(e.operation(), operation);
    EXPECT_EQ(e.failure(), KernelDispatchFailure::all_candidates_declined);
    EXPECT_TRUE(std::ranges::any_of(e.backend_attempts(), [](auto const& attempt) {
      return attempt.runtime_result == KernelAttempt::unsupported_instance;
    }));
    EXPECT_EQ(std::string_view(e.what()), "kernel dispatch failed for operation '" + operation +
                                              "' with SVD driver 'DivideAndConquer': all runtime candidates declined");
    auto const report = diagnostic_report(e);
    ASSERT_EQ(report.statuses().size(), 1u);
    EXPECT_EQ(report.statuses()[0].second,
              "Kernel dispatch failed for '" + operation + "' with SVD driver 'DivideAndConquer'");
  }
}

template <class S> class MpfrDecomposition : public testing::Test {};
using Scalars = testing::Types<mpreal, complex<mpreal>>;
TYPED_TEST_SUITE(MpfrDecomposition, Scalars);

template <class S> auto sample(Precision p)
{
  DenseMatrix<S> a(3, 2, p);
  a[0, 0] = S(2, p);
  a[1, 0] = S(1, p);
  a[1, 1] = S(2, p);
  a[2, 1] = S(3, p);
  if constexpr (Complex<S>) a[0, 1] = S(mpreal(0, p), mpreal(1, p));
  return a;
}
template <class T> void check_precision(T const& tensor, Precision p)
{
  EXPECT_EQ(precision_of(tensor), p);
  for (auto const& v : tensor.storage())
    EXPECT_EQ(precision_of(v), p);
}

TYPED_TEST(MpfrDecomposition, ExactAndMissingDefaultsNeedExplicitPrecision)
{
  using S = TypeParam;
  auto exact = Precision::exact(), p = Precision::bits(192);
  auto a = sample<S>(exact);
  EXPECT_THROW((void)qr(a), std::logic_error);
  EXPECT_THROW((void)lq(a), std::logic_error);
  EXPECT_THROW((void)svd(a), std::logic_error);
  EXPECT_THROW((void)singular_values(a), std::logic_error);
  auto q = qr(a, p);
  check_precision(q.q, p);
  check_precision(q.r, p);
  auto l = lq(a, p);
  check_precision(l.l, p);
  check_precision(l.q, p);
  auto s = svd(a, p);
  check_precision(s.singular_values, p);
  EXPECT_EQ(precision_of(a), exact);
  DenseMatrix<S> missing(uninitialized, 2, 2);
  for (auto& value : missing.storage())
    value = S{0};
  missing[0, 0] = S{1};
  missing[1, 1] = S{2};
  EXPECT_THROW((void)eigh(missing), std::logic_error);
  auto eig = eigh(missing, p);
  check_precision(eig.eigenvalues, p);
  check_precision(eig.eigenvectors, p);
}

TYPED_TEST(MpfrDecomposition, ConsumingSvdAndEighPreserveStorageAndPrecision)
{
  using S = TypeParam;
  auto p = Precision::bits(320), target = Precision::bits(256);
  auto a = sample<S>(p);
  auto pointer = a.data();
  auto factors = svd(std::move(a), target);
  EXPECT_EQ(factors.left_singular_vectors.storage().data(), pointer);
  check_precision(factors.singular_values, target);
  EXPECT_EQ(precision_of(factors.left_singular_vectors), target);
  auto left = svd_left(sample<S>(p), target);
  check_precision(left.singular_values, target);
  auto right = svd_right(sample<S>(p), target);
  check_precision(right.singular_values, target);
  auto values = singular_values(sample<S>(p), target);
  check_precision(values, target);
  RowMajorTensor<S, 2> hermitian(2, 2, p);
  hermitian[0, 0] = S(2, p);
  hermitian[1, 1] = S(3, p);
  if constexpr (Complex<S>)
    hermitian[0, 1] = S(mpreal(1, p), mpreal(1, p));
  else
    hermitian[0, 1] = S(1, p);
  hermitian[1, 0] = uni20::conj(hermitian[0, 1]);
  auto original = hermitian;
  auto hptr = hermitian.data();
  auto [w, v] = eigh(std::move(hermitian), target);
  EXPECT_EQ(v.storage().data(), hptr);
  EXPECT_EQ(precision_of(v), target);
  check_precision(w, target);
  for (index_type j = 0; j < 2; ++j)
    for (index_type i = 0; i < 2; ++i)
    {
      auto residual = original[i, 0].at(target) * v[0, j] + original[i, 1].at(target) * v[1, j] - v[i, j] * w[j];
      EXPECT_LT(math::abs(residual), math::ldexp(mpreal(1, target), -240));
    }
}

TYPED_TEST(MpfrDecomposition, ConsumedSvdReconstructsTallWideAndFullFactors)
{
  using S = TypeParam;
  auto p = Precision::bits(192);
  for (auto shape : {std::pair{3, 2}, std::pair{2, 3}})
    for (auto left : {SvdVectorExtent::Reduced, SvdVectorExtent::Full})
      for (auto right : {SvdVectorExtent::Reduced, SvdVectorExtent::Full})
      {
        DenseMatrix<S> a(shape.first, shape.second, p);
        for (index_type j = 0; j < a.extent(1); ++j)
          for (index_type i = 0; i < a.extent(0); ++i)
          {
            a[i, j] = S(i == j ? 4 : i + j + 1, p);
            if constexpr (Complex<S>) a[i, j].imag(mpreal(i - j, p));
          }
        auto original = a;
        auto [u, w, vh] = svd(std::move(a), p, SvdOptions{.left = left, .right = right});
        for (index_type j = 0; j < original.extent(1); ++j)
          for (index_type i = 0; i < original.extent(0); ++i)
          {
            auto sum = S(0, p);
            for (index_type k = 0; k < w.extent(0); ++k)
              sum += u[i, k] * w[k] * vh[k, j];
            EXPECT_LT(math::abs(sum - original[i, j]), math::ldexp(mpreal(1, p), -175));
          }
      }
}

TYPED_TEST(MpfrDecomposition, SelectedTriangleAndEmptyFullFactors)
{
  using S = TypeParam;
  auto p = Precision::bits(192);
  DenseMatrix<S> a(uninitialized, 2, 2, p);
  a[0, 0] = S(2, p);
  a[0, 1] = S(1, p);
  a[1, 1] = S(2, p);
  // The lower triangle is unset and must never be numerically read.
  auto [w, v] = eigh(a);
  EXPECT_LT(abs(w[0] - 1), math::ldexp(mpreal(1, p), -180));
  EXPECT_LT(abs(w[1] - 3), math::ldexp(mpreal(1, p), -180));
  for (auto shape : {std::pair{0, 3}, std::pair{3, 0}})
  {
    DenseMatrix<S> empty(shape.first, shape.second, p);
    auto [u, s, vh] = svd(empty, p, SvdOptions{.left = SvdVectorExtent::Full, .right = SvdVectorExtent::Full});
    check_precision(u, p);
    check_precision(s, p);
    check_precision(vh, p);
    for (index_type j = 0; j < u.extent(1); ++j)
      for (index_type i = 0; i < u.extent(0); ++i)
        EXPECT_EQ((u[i, j]), S(i == j ? 1 : 0));
    for (index_type j = 0; j < vh.extent(1); ++j)
      for (index_type i = 0; i < vh.extent(0); ++i)
        EXPECT_EQ((vh[i, j]), S(i == j ? 1 : 0));
    auto qr_result = qr(empty);
    auto lq_result = lq(empty);
    EXPECT_EQ(precision_of(qr_result.q), p);
    EXPECT_EQ(precision_of(lq_result.q), p);
  }
}

TYPED_TEST(MpfrDecomposition, AsyncSelectsPrecisionAfterPublication)
{
  using S = TypeParam;
  using Matrix = DenseMatrix<S>;
  async::TbbScheduler scheduler{4};
  async::ScopedScheduler scope(&scheduler);
  struct Results
  {
      decltype(qr(std::declval<async::Async<Matrix> const&>())) qr_result;
      decltype(lq(std::declval<async::Async<Matrix> const&>())) lq_result;
      decltype(svd(std::declval<async::Async<Matrix> const&>())) svd_result;
      decltype(eigh(std::declval<async::Async<Matrix> const&>())) eig_result;
  };
  std::vector<Results> results;
  for (int bits : {128, 192, 256, 320})
  {
    auto p = Precision::bits(bits);
    async::Async<Matrix> a;
    results.push_back({qr(a), lq(a, p), svd(a, p), eigh(a)});
    scheduler.schedule([](async::WriteBuffer<Matrix> out, Precision p) static -> async::AsyncTask {
      Matrix x(2, 2, p);
      x[0, 0] = S(2, p);
      x[1, 1] = S(3, p);
      x[0, 1] = x[1, 0] = S(1, p);
      co_await out = std::move(x);
    }(a.write(), p));
  }
  int bits = 128;
  for (auto& result : results)
  {
    auto p = Precision::bits(bits);
    bits += 64;
    check_precision(result.qr_result.q.get_wait(), p);
    check_precision(result.qr_result.r.get_wait(), p);
    check_precision(result.lq_result.l.get_wait(), p);
    check_precision(result.lq_result.q.get_wait(), p);
    check_precision(result.svd_result.singular_values.get_wait(), p);
    check_precision(result.eig_result.eigenvalues.get_wait(), p);
  }
  async::Async<Matrix> a(sample<S>(Precision::bits(128)));
  auto consuming = svd(std::move(a), Precision::bits(256));
  EXPECT_THROW((void)consuming.singular_values.get_wait(), std::invalid_argument);
  auto p = Precision::bits(192);
  auto cq = qr(async::Async<Matrix>(sample<S>(p)), p);
  auto cl = lq(async::Async<Matrix>(sample<S>(p)), p);
  auto sl = svd_left(async::Async<Matrix>(sample<S>(p)), p);
  auto sr = svd_right(async::Async<Matrix>(sample<S>(p)), p);
  auto sv = singular_values(async::Async<Matrix>(sample<S>(p)), p);
  Matrix h(2, 2, p);
  h[0, 0] = S(2, p);
  h[1, 1] = S(1, p);
  auto ce = eigh(async::Async<Matrix>(std::move(h)), p);
  check_precision(cq.q.get_wait(), p);
  check_precision(cl.q.get_wait(), p);
  check_precision(sl.singular_values.get_wait(), p);
  check_precision(sr.singular_values.get_wait(), p);
  check_precision(sv.get_wait(), p);
  check_precision(ce.eigenvalues.get_wait(), p);
}

TYPED_TEST(MpfrDecomposition, ViewOutputsNeedTheOperationPrecisionAndProviderContextIsRestored)
{
  using S = TypeParam;
  auto p = Precision::bits(192), old = Precision::bits(80);
  auto a = sample<S>(p);
  auto conjugated = uni20::conj(a);
  auto [q, r] = qr(conjugated, p);
  for (index_type j = 0; j < a.extent(1); ++j)
    for (index_type i = 0; i < a.extent(0); ++i)
    {
      auto sum = S(0, p);
      for (index_type k = 0; k < r.extent(0); ++k)
        sum += q[i, k] * r[k, j];
      EXPECT_LT(math::abs(sum - uni20::conj(a[i, j])), math::ldexp(mpreal(1, p), -180));
    }
  // A view cannot change the precision of its tensor, so view outputs of tensors at another
  // precision are rejected before anything is written.
  DenseMatrix<S> low_q(3, 2, old), low_r(2, 2, old);
  auto low_q_view = reshape_view(low_q, 3, 2), low_r_view = reshape_view(low_r, 2, 2);
  EXPECT_THROW(qr_factorization(low_q_view, low_r_view, a, p), std::invalid_argument);
  EXPECT_EQ(precision_of(low_q), old);
  EXPECT_EQ((low_q[0, 0]), S(0, old));
  DenseMatrix<S> q_owner(3, 2, p), r_owner(2, 2, p);
  auto q_view = reshape_view(q_owner, 3, 2), r_view = reshape_view(r_owner, 2, 2);
  auto before_precision = mpfr_get_default_prec();
  auto before_rounding = mpfr_get_default_rounding_mode();
  struct Restore
  {
      mpfr_prec_t precision;
      mpfr_rnd_t rounding;
      ~Restore()
      {
        mpfr_set_default_prec(precision);
        mpfr_set_default_rounding_mode(rounding);
      }
  } restore{before_precision, before_rounding};
  mpfr_set_default_prec(73);
  mpfr_set_default_rounding_mode(MPFR_RNDD);
  qr_factorization(q_view, r_view, a, p);
  EXPECT_EQ(precision_of(q_owner), p);
  EXPECT_EQ(precision_of(r_owner), p);
  EXPECT_EQ((q_owner[0, 0].precision()), p);
  (void)lq(a, p);
  (void)svd(a, p);
  DenseMatrix<S> h(2, 2, p);
  h[0, 0] = S(2, p);
  h[0, 1] = h[1, 0] = h[1, 1] = S(1, p);
  Tensor<mpreal, 1> w;
  self_adjoint_eigh(w, h, p);
  EXPECT_EQ(precision_of(w), p);
  EXPECT_EQ(mpfr_get_default_prec(), 73);
  EXPECT_EQ(mpfr_get_default_rounding_mode(), MPFR_RNDD);
}

// Two results of one decomposition hold the same values, at precision p. The factors may be
// tensors or asynchronous tensors.
template <class Result> void expect_same_result(Result const& result, Result const& expected, Precision p)
{
  auto const same = [&](auto const& x, auto const& y) {
    auto const& actual = [&]() -> decltype(auto) {
      if constexpr (requires { x.get_wait(); })
        return x.get_wait();
      else
        return (x);
    }();
    auto const& wanted = [&]() -> decltype(auto) {
      if constexpr (requires { y.get_wait(); })
        return y.get_wait();
      else
        return (y);
    }();
    check_precision(actual, p);
    ASSERT_EQ(actual.storage().size(), wanted.storage().size());
    auto next = wanted.storage().begin();
    for (auto const& value : actual.storage())
      EXPECT_EQ(value, *next++);
  };
  if constexpr (requires { result.r; })
  {
    same(result.q, expected.q);
    same(result.r, expected.r);
  }
  else if constexpr (requires { result.l; })
  {
    same(result.l, expected.l);
    same(result.q, expected.q);
  }
  else if constexpr (requires { result.eigenvalues; })
  {
    same(result.eigenvalues, expected.eigenvalues);
    same(result.eigenvectors, expected.eigenvectors);
  }
  else if constexpr (requires { result.singular_values; })
  {
    same(result.singular_values, expected.singular_values);
    if constexpr (requires { result.left_singular_vectors; })
      same(result.left_singular_vectors, expected.left_singular_vectors);
    if constexpr (requires { result.right_singular_vectors_adjoint; })
      same(result.right_singular_vectors_adjoint, expected.right_singular_vectors_adjoint);
  }
  else
    same(result, expected);
}

// Rounding first must give the same answer as supplying a lower precision.
// A higher precision is rejected and preserving calls leave the input alone.
TYPED_TEST(MpfrDecomposition, AnExplicitPrecisionCanOnlyRoundTheInput)
{
  using S = TypeParam;
  using Matrix = DenseMatrix<S>;
  async::TbbScheduler scheduler{4};
  async::ScopedScheduler scope(&scheduler);
  auto const symmetric = [](Precision precision) {
    Matrix h(2, 2, precision);
    h[0, 0] = S(2, precision);
    h[1, 1] = S(1, precision) / S(3, precision);
    h[0, 1] = h[1, 0] = S(1, precision) / S(7, precision);
    return h;
  };
  auto const thirds = [](Precision precision) {
    auto a = sample<S>(precision);
    for (auto& value : a.storage())
      value /= S(3, precision); // Not representable, so a conversion rounds.
    return a;
  };
  SvdTruncationPolicy<mpreal> policy{.maximum_retained_extent = 1};

  for (auto [from, to] :
       {std::pair{Precision::bits(256), Precision::bits(128)}, std::pair{Precision::bits(128), Precision::bits(256)}})
  {
    SCOPED_TRACE(from.bit_count());
    auto const a = thirds(from);
    auto const h = symmetric(from);
    if (from.bit_count() < to.bit_count())
    {
      EXPECT_THROW((void)qr(a, to), std::invalid_argument);
      EXPECT_THROW((void)lq(a, to), std::invalid_argument);
      EXPECT_THROW((void)svd(a, to), std::invalid_argument);
      EXPECT_THROW((void)singular_values(a, to), std::invalid_argument);
      EXPECT_THROW((void)eigh(h, to), std::invalid_argument);
      EXPECT_THROW((void)truncated_svd(a, to, policy), std::invalid_argument);
      EXPECT_THROW((void)svd(thirds(from), to), std::invalid_argument);
      check_precision(a, from);
      continue;
    }
    auto const a_to = at_precision(a, to);
    auto const h_to = at_precision(h, to);

    // Preserving calls.
    expect_same_result(qr(a, to), qr(a_to), to);
    expect_same_result(lq(a, to), lq(a_to), to);
    expect_same_result(svd(a, to), svd(a_to), to);
    expect_same_result(singular_values(a, to), singular_values(a_to), to);
    expect_same_result(svd_left(a, to), svd_left(a_to), to);
    expect_same_result(svd_right(a, to), svd_right(a_to), to);
    expect_same_result(eigh(h, to), eigh(h_to), to);
    expect_same_result(truncated_svd(a, to, policy), truncated_svd(a_to, policy), to);
    check_precision(a, from);
    check_precision(h, from);

    // Consuming calls, where the input is the workspace.
    expect_same_result(qr(thirds(from), to), qr(at_precision(a, to)), to);
    expect_same_result(lq(thirds(from), to), lq(at_precision(a, to)), to);
    expect_same_result(svd(thirds(from), to), svd(at_precision(a, to)), to);
    expect_same_result(singular_values(thirds(from), to), singular_values(at_precision(a, to)), to);
    expect_same_result(svd_left(thirds(from), to), svd_left(at_precision(a, to)), to);
    expect_same_result(svd_right(thirds(from), to), svd_right(at_precision(a, to)), to);
    expect_same_result(eigh(symmetric(from), to), eigh(at_precision(h, to)), to);

    // Consuming calls, where the input cannot serve as the workspace.
    expect_same_result(qr(make_tensor<RowMajor>(a), to), qr(make_tensor<RowMajor>(a_to)), to);
    expect_same_result(lq(make_tensor<RowMajor>(a), to), lq(make_tensor<RowMajor>(a_to)), to);
    expect_same_result(svd(make_tensor<RowMajor>(a), to), svd(make_tensor<RowMajor>(a_to)), to);
    expect_same_result(eigh(make_tensor<RowMajor>(h), to), eigh(make_tensor<RowMajor>(h_to)), to);

    // Asynchronous calls, preserving and consuming.
    async::Async<Matrix> input(thirds(from)), input_to(at_precision(a, to));
    async::Async<Matrix> hermitian(symmetric(from)), hermitian_to(at_precision(h, to));
    expect_same_result(qr(input, to), qr(input_to), to);
    expect_same_result(lq(input, to), lq(input_to), to);
    expect_same_result(svd(input, to), svd(input_to), to);
    expect_same_result(eigh(hermitian, to), eigh(hermitian_to), to);
    check_precision(input.get_wait(), from);
    expect_same_result(qr(async::Async<Matrix>(thirds(from)), to), qr(async::Async<Matrix>(at_precision(a, to))), to);
    expect_same_result(lq(async::Async<Matrix>(thirds(from)), to), lq(async::Async<Matrix>(at_precision(a, to))), to);
    expect_same_result(svd(async::Async<Matrix>(thirds(from)), to), svd(async::Async<Matrix>(at_precision(a, to))), to);
    expect_same_result(eigh(async::Async<Matrix>(symmetric(from)), to), eigh(async::Async<Matrix>(at_precision(h, to))),
                       to);
  }
}

TYPED_TEST(MpfrDecomposition, TruncationRetainsPrecisionAndReportsDiscardedWeight)
{
  using S = TypeParam;
  auto p = Precision::bits(192);
  DenseMatrix<S> a(2, 2, Precision::exact());
  a[0, 0] = S{3};
  a[1, 1] = S{1};
  SvdTruncationPolicy<mpreal> policy{.maximum_retained_extent = 1};
  auto [u, s, vh, info] = truncated_svd(a, p, policy);
  check_precision(u, p);
  check_precision(s, p);
  check_precision(vh, p);
  EXPECT_EQ(info.retained_rank, 1);
  EXPECT_LT(abs(info.original_squared_norm - 10), math::ldexp(mpreal(1, p), -180));
  EXPECT_LT(abs(info.discarded_weight - mpreal("0.1", p)), math::ldexp(mpreal(1, p), -180));
  async::DebugScheduler scheduler;
  async::ScopedScheduler scope(&scheduler);
  auto result = truncated_svd(async::Async<DenseMatrix<S>>(std::move(a)), p, policy);
  check_precision(result.singular_values.get_wait(scheduler), p);
  EXPECT_EQ(result.truncation.get_wait(scheduler).retained_rank, 1);
}

TYPED_TEST(MpfrDecomposition, TruncationThresholdsUseTheSpectrumPrecision)
{
  auto const p = Precision::bits(256);
  DenseMatrix<TypeParam> a(3, 3, p);
  a[0, 0] = TypeParam{16};
  a[1, 1] = TypeParam{9};
  a[2, 2] = TypeParam{1};
  auto check_rank = [&](SvdTruncationPolicy<mpreal> policy, std::size_t expected) {
    auto const result = truncated_svd(a, policy);
    EXPECT_EQ(result.truncation.retained_rank, expected);
    EXPECT_EQ(precision_of(result.truncation.discarded_weight), p);
  };
  for (int bits : {53, 320})
  {
    SCOPED_TRACE(bits);
    auto const q = Precision::bits(bits);
    // Squared weights are 256, 81 and 1 out of 338. The square-root gaps are 1 and 2.
    EXPECT_NO_THROW(check_rank({.normalized_squared_singular_value_cutoff = mpreal(1, q) / 8}, 2));
    EXPECT_NO_THROW(check_rank({.maximum_discarded_weight = mpreal(1, q) / 4}, 1));
    EXPECT_NO_THROW(check_rank(
        {.maximum_retained_extent = 1, .clusters = {.relative_tolerance = mpreal(1, q) / 16, .gap_window = 1}}, 2));
  }
  // At 256 bits this threshold rounds to 9, so equality includes the second value.
  auto const high = Precision::bits(320);
  check_rank({.singular_value_cutoff = mpreal(9, high) + math::ldexp(mpreal(1, high), -300)}, 2);
}

TYPED_TEST(MpfrDecomposition, RefusedDriverIsNamed)
{
  ErrorModeGuard const throwing;
  auto const p = Precision::bits(192);
  auto const m = sample<TypeParam>(p);
  auto const dc = SvdDriver::DivideAndConquer;
  expect_refused_driver([&] { (void)svd(m, p, {.driver = dc}); });
  expect_refused_driver([&] {
    auto copy = m;
    (void)svd(std::move(copy), p, {.driver = dc});
  });
  expect_refused_driver([&] { (void)truncated_svd(m, p, {}, {.driver = dc}); });
  expect_refused_driver([&] { (void)svd(m, std::array{0}, std::array{1}, {.driver = dc}); });
  auto const reduced = SvdVectorExtent::Reduced;
  expect_refused_driver([&] { (void)svd_left(m, reduced, dc); }, "svd_left");
  expect_refused_driver([&] { (void)svd_right(m, reduced, dc); }, "svd_right");
  expect_refused_driver([&] { (void)svd_left(m, p, reduced, dc); }, "svd_left");
  expect_refused_driver([&] { (void)svd_right(m, p, reduced, dc); }, "svd_right");
  expect_refused_driver(
      [&] {
        auto copy = m;
        (void)svd_left(std::move(copy), reduced, dc);
      },
      "svd_left");
  expect_refused_driver(
      [&] {
        auto copy = m;
        (void)svd_right(std::move(copy), reduced, dc);
      },
      "svd_right");
}

TYPED_TEST(MpfrDecomposition, RefusedDriverIsNamedForEmptyInput)
{
  ErrorModeGuard const throwing;
  auto const p = Precision::bits(192);
  DenseMatrix<TypeParam> const m(0, 2, p);
  auto const dc = SvdDriver::DivideAndConquer;
  expect_refused_driver([&] { (void)svd(m, p, {.driver = dc}); });
  for (auto extent : {SvdVectorExtent::Reduced, SvdVectorExtent::Full})
  {
    expect_refused_driver([&] { (void)svd_left(m, p, extent, dc); }, "svd_left");
    expect_refused_driver([&] { (void)svd_right(m, p, extent, dc); }, "svd_right");
    expect_refused_driver([&] { (void)svd_left(DenseMatrix<TypeParam>(0, 2, p), p, extent, dc); }, "svd_left");
    expect_refused_driver([&] { (void)svd_right(DenseMatrix<TypeParam>(0, 2, p), p, extent, dc); }, "svd_right");
  }
}

TYPED_TEST(MpfrDecomposition, AsyncRefusedDriverIsNamed)
{
  ErrorModeGuard const throwing;
  async::DebugScheduler scheduler;
  async::ScopedScheduler scope(&scheduler);
  auto const p = Precision::bits(192);
  auto const m = sample<TypeParam>(p);
  using Matrix = std::remove_cvref_t<decltype(m)>;
  auto const dc = SvdDriver::DivideAndConquer;
  auto expect_refused_output = [&](auto const& output, std::string const& operation = "svd") {
    expect_refused_driver([&] { (void)output.get_wait(scheduler); }, operation);
  };
  async::Async<Matrix> input(m);
  expect_refused_output(svd(input, p, {.driver = dc}).singular_values);
  expect_refused_output(svd(async::Async<Matrix>(m), p, {.driver = dc}).left_singular_vectors);
  expect_refused_output(truncated_svd(input, p, {}, {.driver = dc}).singular_values);
  expect_refused_output(truncated_svd(async::Async<Matrix>(m), p, {}, {.driver = dc}).truncation);
  auto const reduced = SvdVectorExtent::Reduced;
  expect_refused_output(svd_left(input, reduced, dc).singular_values, "svd_left");
  expect_refused_output(svd_left(async::Async<Matrix>(m), reduced, dc).left_singular_vectors, "svd_left");
  expect_refused_output(svd_right(input, reduced, dc).right_singular_vectors_adjoint, "svd_right");
  expect_refused_output(svd_right(async::Async<Matrix>(m), reduced, dc).singular_values, "svd_right");
  expect_refused_output(svd_left(LapackBackend{}, input, p, reduced, dc).left_singular_vectors, "svd_left");
  expect_refused_output(svd_right(LapackBackend{}, input, p, reduced, dc).singular_values, "svd_right");
}

TEST(MpfrDecompositions, TruncationAcceptsExactLeadingValues)
{
  auto const p = Precision::bits(256);
  auto const low = Precision::bits(53);
  SvdTruncationPolicy<mpreal> const policy{.maximum_discarded_weight = mpreal(1, low) / 4,
                                           .clusters = {.relative_tolerance = mpreal(1, low) / 16, .gap_window = 1}};
  mpreal const exact[] = {mpreal{16}, mpreal{9}, mpreal{1}};
  mpreal const mixed[] = {mpreal{16}, mpreal(9, p), mpreal(1, p)};
  EXPECT_EQ(select_svd_truncation<mpreal>(exact, policy).retained_rank, 2u);
  EXPECT_EQ(select_svd_truncation<mpreal>(mixed, policy).retained_rank, 2u);
}

TEST(MpfrDecompositions, ClusterWidthUsesSpectrumPrecision)
{
  auto const one = mpreal(1, Precision::bits(192));
  auto const eps = uni20::numeric_limits<mpreal>::epsilon(one);
  // The default width is eps^(3/8), which is 2^-71.6 at 192 bits.
  mpreal const scale = math::ldexp(one, 119);
  mpreal const values[] = {one, one - scale * eps, one - 8 * scale * eps, one / 2, one / 1024};
  for (double window : {0., 1.})
  {
    auto const info =
        select_svd_truncation<mpreal>(values, {.maximum_retained_extent = 1, .clusters = {.gap_window = window}});
    EXPECT_EQ(info.retained_rank, 2u);
    EXPECT_EQ(info.cluster_adjustment, 1);
  }
}

TEST(MpfrDecompositions, UnpacksConjugateColumnsWhenImaginaryPartsRoundToZero)
{
  for (int bits : {128, 256})
  {
    SCOPED_TRACE(bits);
    uni20::test::expect_geev_conjugate_columns(mpreal(1, Precision::bits(bits)));
  }
}

TEST(MpfrDecompositions, GeneralRealEigenvectorsUnpackConjugatePairs)
{
  auto p = Precision::bits(192);
  DenseMatrix<mpreal> a(2, 2, p);
  a[0, 1] = mpreal(-1, p);
  a[1, 0] = mpreal(1, p);
  auto original = a;
  std::vector<complex<mpreal>> w(2);
  DenseMatrix<complex<mpreal>> v(2, 2, p);
  nonsymmetric_eigen(a, std::span(w), v, true);
  EXPECT_EQ(w[0].real(), 0);
  EXPECT_EQ(w[0].imag(), 1);
  EXPECT_EQ(w[1], uni20::conj(w[0]));
  for (index_type j = 0; j < 2; ++j)
    for (index_type i = 0; i < 2; ++i)
      EXPECT_LT(math::abs(original[i, 0] * v[0, j] + original[i, 1] * v[1, j] - v[i, j] * w[j]),
                math::ldexp(mpreal(1, p), -180));
  auto dummy = sample<complex<mpreal>>(p);
  auto saved = dummy;
  a = original;
  nonsymmetric_eigen(a, std::span(w), dummy, false);
  EXPECT_EQ((dummy[0, 0]), (saved[0, 0]));
}
} // namespace
#endif
