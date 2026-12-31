#include <array>
#include <string_view>
#include <utility>
#include <gtest/gtest.h>
#include <uni20/async/async.hpp>
#include <uni20/async/tbb_scheduler.hpp>
#include <uni20/core/math.hpp>
#include <uni20/linalg/async/linear_solve.hpp>
#include <uni20/linalg/async/matrix_product.hpp>
#include <uni20/linalg/ops/linear_solve.hpp>
#include <uni20/linalg/ops/matrix_product.hpp>
#include <uni20/tensor/async.hpp>

using namespace uni20;

static_assert(linalg::AsyncOperationScalar<int, mpreal>);
static_assert(linalg::AsyncOperationScalar<decimal_literal, complex<mpreal>>);
static_assert(!linalg::AsyncOperationScalar<Precision, mpreal>);
static_assert(!linalg::AsyncOperationScalar<Precision, complex<mpreal>>);
static_assert(!linalg::AsyncOperationScalar<uninitialized_t, mpreal>);
static_assert(!linalg::AsyncOperationScalar<double, mpreal>);

namespace
{
struct DecliningBackend
{
    static constexpr std::string_view name = "declining_test_backend";
};

template <class Op, class... Args> consteval auto kernel_accepts_types(DecliningBackend, Op const&, Args&...)
{
  return linalg::kernel_types_maybe;
}

template <class Op, class... Args> linalg::KernelAttempt try_kernel(DecliningBackend, Op const&, Args&...)
{
  return linalg::KernelAttempt::unsupported_instance;
}

// Probe declarations, not function bodies, for each public synchronous GEMM form.
template <class S, class Alpha, class Beta>
constexpr auto gemm_coefficient_forms = std::array{requires(DenseMatrix<S> & out, DenseMatrix<S> const& a, Alpha alpha,
                                                            Beta beta){linalg::gemm(out, alpha, a, a, beta);
} // namespace
, requires(DenseMatrix<S>& out, DenseMatrix<S> const& a, Alpha alpha, Beta beta) {
  linalg::gemm(linalg::BlasBackend{}, out, alpha, a, a, beta);
}, requires(DenseMatrix<S>& out, DenseMatrix<S> const& a, Alpha alpha, Beta beta, Precision p) {
  linalg::gemm(out, alpha, a, a, beta, p);
}, requires(DenseMatrix<S>& out, DenseMatrix<S> const& a, Alpha alpha, Beta beta, Precision p) {
  linalg::gemm(linalg::BlasBackend{}, out, alpha, a, a, beta, p);
}
}
;

template <class S> consteval bool gemm_coefficients_are_numeric()
{
  constexpr std::array accepted{true, true, true, true};
  constexpr std::array rejected{false, false, false, false};
  return gemm_coefficient_forms<S, S, S> == accepted && gemm_coefficient_forms<S, int, int> == accepted &&
         gemm_coefficient_forms<S, decimal_literal, exact_rational> == accepted &&
         gemm_coefficient_forms<S, exact_rational, decimal_literal> == accepted &&
         gemm_coefficient_forms<S, Precision, int> == rejected &&
         gemm_coefficient_forms<S, int, Precision> == rejected &&
         gemm_coefficient_forms<S, uninitialized_t, int> == rejected &&
         gemm_coefficient_forms<S, int, uninitialized_t> == rejected &&
         gemm_coefficient_forms<S, double, int> == rejected && gemm_coefficient_forms<S, int, double> == rejected;
}
static_assert(gemm_coefficients_are_numeric<mpreal>());
static_assert(gemm_coefficients_are_numeric<complex<mpreal>>());
} // namespace

TEST(MpfrLinalg, ProductAndSolveUseTensorDefaults)
{
  auto p = Precision::bits(256);
  DenseMatrix<mpreal> a(2, 2, p), x(2, 1, p), b;
  a[0, 0] = mpreal(0, p);
  a[1, 0] = mpreal(2, p);
  a[0, 1] = mpreal(1, p);
  a[1, 1] = mpreal(3, p);
  x[0, 0] = mpreal(1, p);
  x[1, 0] = mpreal(2, p);
  linalg::assign_product(b, a, x);
  EXPECT_EQ(b.default_precision(), p);
  EXPECT_EQ((b[0, 0]), 2);
  EXPECT_EQ((b[1, 0]), 8);
  auto solution = linalg::solve(a, b);
  EXPECT_EQ(solution.default_precision(), p);
  EXPECT_EQ((solution[0, 0]), 1);
  EXPECT_EQ((solution[1, 0]), 2);
  EXPECT_EQ((a[0, 0]), 0); // Preserving solve.
}

TEST(MpfrLinalg, ExplicitPrecisionRoundsDifferingDefaults)
{
  auto p = Precision::bits(256), q = Precision::bits(80);
  DenseMatrix<mpreal> a(1, 1, p), b(1, 1, q), out;
  a[0, 0] = mpreal(2, p);
  b[0, 0] = mpreal(6, q);
  EXPECT_THROW(linalg::assign_product(out, a, b), std::invalid_argument);
  EXPECT_THROW((void)linalg::solve(a, b), std::invalid_argument);
  EXPECT_THROW(linalg::assign_product(out, a, b, p), std::invalid_argument);
  EXPECT_THROW((void)linalg::solve(a, b, p), std::invalid_argument);
  EXPECT_THROW((void)linalg::solve_inplace_with_info(a, b, Precision::bits(160)), std::invalid_argument);
  EXPECT_EQ(a.default_precision(), p);
  EXPECT_EQ(b.default_precision(), q);
  EXPECT_EQ((b[0, 0]), 6);
  linalg::assign_product(out, a, b, q);
  EXPECT_EQ((out[0, 0]), 12);
  auto result = linalg::solve(a, b, q);
  EXPECT_EQ((result[0, 0]), 3);
  EXPECT_EQ(result.default_precision(), q);
  auto info = linalg::solve_inplace_with_info(a, b, q);
  EXPECT_TRUE(info.succeeded());
  EXPECT_EQ(b.default_precision(), q);
}

TEST(MpfrLinalg, PreservingSolveSelectsFromHostWorkspaces)
{
  auto check = []<class S>() {
    auto p = Precision::bits(128);
    // Generated operands select CPU reference when no concrete storage participates.
    auto a = full(S{2}, 1, 1), b = full(S{6}, 1, 1);
    auto result = linalg::solve(a, b, p);
    EXPECT_EQ((result[0, 0]), S{3});
    EXPECT_EQ(result.default_precision(), p);
    // An explicitly chosen unsupported backend must not be silently replaced.
    EXPECT_DEATH({ (void)linalg::solve(DecliningBackend{}, a, b, p); }, "declining_test_backend");
    EXPECT_TRUE((a[0, 0].is_exact()));
    EXPECT_TRUE((b[0, 0].is_exact()));
  };
  check.operator()<mpreal>();
  check.operator()<complex<mpreal>>();
}

TEST(MpfrLinalg, InferredSolveRecordsFinitePrecisionOnExactDefaults)
{
  auto check = []<class S>() {
    auto p = Precision::bits(128), exact = Precision::exact();
    for (bool exact_rhs : {false, true})
    {
      DenseMatrix<S> a(1, 1, exact_rhs ? p : exact), b(1, 1, exact_rhs ? exact : p);
      a[0, 0] = S{2};
      b[0, 0] = S{6};
      auto result = linalg::solve(a, b);
      EXPECT_EQ((result[0, 0]), S{3});
      EXPECT_EQ(result.default_precision(), p);
      auto info = linalg::solve_inplace_with_info(a, b);
      ASSERT_TRUE(info.succeeded());
      EXPECT_EQ(a.default_precision(), p);
      EXPECT_EQ(b.default_precision(), p);
      EXPECT_EQ((b[0, 0].precision()), p);
    }
  };
  check.operator()<mpreal>();
  check.operator()<complex<mpreal>>();
}

TEST(MpfrLinalg, ExplicitSolveGivesEvenEmptyWorkspacesTheOperationPrecision)
{
  auto check = []<class S>() {
    auto p = Precision::bits(256), q = Precision::bits(320);
    for (auto shape : {std::pair{0, 3}, std::pair{2, 0}})
    {
      auto [n, nrhs] = shape;
      DenseMatrix<S> a(uninitialized, n, n, q), b(uninitialized, n, nrhs, q);
      // The copying form leaves its inputs alone.
      auto result = linalg::solve(a, b, p);
      EXPECT_EQ(result.extent(0), n);
      EXPECT_EQ(result.extent(1), nrhs);
      EXPECT_EQ(result.default_precision(), p);
      EXPECT_EQ(a.default_precision(), q);
      EXPECT_EQ(b.default_precision(), q);
      // The in-place form takes its workspaces to the operation precision, whatever their shape.
      // Unset coefficients make accidental numerical reads observable.
      auto info = linalg::solve_inplace_with_info(a, b, p);
      EXPECT_TRUE(info.succeeded());
      EXPECT_EQ(a.default_precision(), p);
      EXPECT_EQ(b.default_precision(), p);
      for (auto const& value : a.storage())
        EXPECT_FALSE(value.initialized());
    }
  };
  check.operator()<mpreal>();
  check.operator()<complex<mpreal>>();
}

TEST(MpfrLinalg, ExplicitSolveUsesPrecisionWithoutWorkspaceDefaults)
{
  auto p = Precision::bits(128);
  DenseMatrix<mpreal> a(uninitialized, 1, 1), b(uninitialized, 1, 1);
  a[0, 0] = mpreal{2};
  b[0, 0] = mpreal{6};
  auto result = linalg::solve(a, b, p);
  EXPECT_EQ((result[0, 0]), 3);
  EXPECT_EQ(result.default_precision(), p);
  EXPECT_FALSE(a.default_precision_if_set());
  EXPECT_FALSE(b.default_precision_if_set());
  auto av = reshape_view(a, 1, 1), bv = reshape_view(b, 1, 1);
  auto info = linalg::solve_inplace_with_info(av, bv, p);
  ASSERT_TRUE(info.succeeded());
  EXPECT_EQ((b[0, 0]), 3);
  EXPECT_EQ((b[0, 0].precision()), p);
  EXPECT_FALSE(a.default_precision_if_set());
  EXPECT_FALSE(b.default_precision_if_set());
}

TEST(MpfrLinalg, FailedExplicitSolveLeavesWorkspacesAtTheOperationPrecisionAndStrictFailurePolicy)
{
  auto p = Precision::bits(80), q = Precision::bits(256);
  DenseMatrix<mpreal> a(1, 1, q), b(1, 1, q);
  b[0, 0] = mpreal{1};
  auto info = linalg::solve_inplace_with_info(a, b, p);
  EXPECT_EQ(info.status, linalg::SolveStatus::singular);
  // The workspaces were converted before the backend ran, so label and entries still agree.
  EXPECT_EQ(a.default_precision(), p);
  EXPECT_EQ(b.default_precision(), p);
  EXPECT_EQ((b[0, 0].precision()), p);
  EXPECT_DEATH({ (void)linalg::solve(a, b, p); }, "singular matrix in solve");
}

TEST(MpfrLinalg, ConjugateAccessorIsObservedDuringPacking)
{
  auto p = Precision::bits(256);
  DenseMatrix<complex<mpreal>> a(1, 1, p), out;
  a[0, 0] = complex<mpreal>("3", "4", p);
  auto conjugated = conj(a);
  linalg::assign_product(out, a, conjugated);
  EXPECT_EQ((out[0, 0]), complex<mpreal>("25", "0", p));
  auto result = linalg::solve(conjugated, a);
  auto expected = a[0, 0] / conj(a[0, 0]);
  EXPECT_EQ((result[0, 0]), expected);
}

TEST(MpfrLinalg, GemmNoReadCasesAndOutputPrecision)
{
  auto p = Precision::bits(256), q = Precision::bits(80);
  DenseMatrix<mpreal> a(uninitialized, 2, 2, p), b(uninitialized, 2, 1, p), out(2, 1, q);
  out[0, 0] = mpreal(7, q);
  out[1, 0] = mpreal(9, q);
  EXPECT_THROW(linalg::gemm(out, mpreal(0, p), a, b, mpreal(1, p)), std::invalid_argument);
  EXPECT_THROW(linalg::gemm(out, mpreal(0, p), a, b, mpreal(2, p), p), std::invalid_argument);
  EXPECT_EQ(out.default_precision(), q);
  EXPECT_EQ((out[0, 0]), 7);
  out = at_precision(assume_exact(out), p);
  linalg::gemm(out, mpreal(0, p), a, b, mpreal(2, p), p);
  EXPECT_EQ((out[0, 0]), 14);
  EXPECT_EQ((out[1, 0]), 18);
  EXPECT_EQ(out.default_precision(), p);
  out[0, 0] = mpreal(uninitialized);
  out[1, 0] = mpreal(uninitialized);
  linalg::gemm(out, mpreal(0, p), a, b, mpreal(0, p));
  EXPECT_EQ((out[0, 0]), 0);
  EXPECT_EQ((out[1, 0]), 0);
}

// An output that an accumulation reads is converted to the operation precision like any other
// input, so a value that overflows on rounding becomes an infinity. A product has no status to
// report it by.
TEST(MpfrLinalg, AccumulationConvertsItsOutputLikeAnyOtherInput)
{
  auto p = Precision::bits(128), q = Precision::bits(256);
  auto const largest = math::ldexp(mpreal(2, q) - math::ldexp(mpreal(1, q), -200), mpfr_get_emax() - 1);
  ASSERT_TRUE(uni20::isfinite(largest));
  ASSERT_FALSE(uni20::isfinite(largest.at(p)));
  auto const third = mpreal(1, q) / mpreal(3, q);
  DenseMatrix<mpreal> a(2, 2, p), b(2, 1, p), out(2, 1, q);
  a[0, 0] = a[1, 1] = mpreal(1, p);
  b[0, 0] = mpreal(2, p);
  b[1, 0] = mpreal(5, p);
  out[0, 0] = third;
  out[1, 0] = largest;
  linalg::gemm(out, 1, a, b, 1, p);
  EXPECT_EQ(out.default_precision(), p);
  EXPECT_EQ((out[0, 0]), mpreal(2, p) + third.at(p));
  EXPECT_EQ((out[0, 0].precision()), p);
  EXPECT_TRUE(uni20::isinf(out[1, 0]));
  EXPECT_EQ((out[1, 0].precision()), p);

  // Another input that overflows gives the same.
  DenseMatrix<mpreal> one(1, 1, p), wide(1, 1, q), into(1, 1, p);
  one[0, 0] = mpreal(1, p);
  wide[0, 0] = largest;
  linalg::gemm(into, 1, one, wide, 0, p);
  EXPECT_TRUE(uni20::isinf(into[0, 0]));
}

// An operation prepares its output before it dispatches, and that is not undone if the operation
// then fails. An owning output that was at another precision stays prepared, and one already at
// the operation precision is unchanged.
TEST(MpfrLinalg, AnOutputStaysPreparedWhenTheOperationFails)
{
  struct ThrowingErrors
  {
      bool previous = tracer::get_formatting_options().errors_abort();
      ThrowingErrors() { tracer::get_formatting_options().set_errors_abort(false); }
      ~ThrowingErrors() { tracer::get_formatting_options().set_errors_abort(previous); }
  } throwing;
  auto p = Precision::bits(128), q = Precision::bits(256);
  DenseMatrix<mpreal> a(1, 1, p), b(1, 1, p);
  a[0, 0] = mpreal{2};
  b[0, 0] = mpreal{3};
  auto const third = mpreal(1, q) / mpreal(3, q);
  DenseMatrix<mpreal> overwritten(1, 1, q), read(1, 1, q), same(1, 1, p);
  overwritten[0, 0] = read[0, 0] = third;
  same[0, 0] = third.at(p);

  EXPECT_THROW(linalg::gemm(DecliningBackend{}, overwritten, 1, a, b, 0, p), linalg::KernelDispatchError);
  EXPECT_EQ(overwritten.default_precision(), p);
  EXPECT_FALSE((overwritten[0, 0].initialized()));
  EXPECT_THROW(linalg::gemm(DecliningBackend{}, read, 1, a, b, 1, p), linalg::KernelDispatchError);
  EXPECT_EQ(read.default_precision(), p);
  EXPECT_EQ((read[0, 0]), third.at(p));
  EXPECT_THROW(linalg::gemm(DecliningBackend{}, same, 1, a, b, 0, p), linalg::KernelDispatchError);
  EXPECT_EQ(same.default_precision(), p);
  EXPECT_EQ((same[0, 0]), third.at(p));

  // A later call reuses the prepared output.
  linalg::gemm(overwritten, 1, a, b, 0, p);
  EXPECT_EQ((overwritten[0, 0]), 6);
  EXPECT_EQ((overwritten[0, 0].precision()), p);

  // The same holds when a backend reports an error, here for an unset input.
  DenseMatrix<mpreal> unset(uninitialized, 1, 1, p), failed(1, 1, q);
  failed[0, 0] = third;
  EXPECT_THROW(linalg::gemm(failed, 1, unset, b, 0, p), std::logic_error);
  EXPECT_EQ(failed.default_precision(), p);
  EXPECT_FALSE((failed[0, 0].initialized()));
}

// The coefficient of an assigning product may refer to an element of the output. It is read
// before the output is prepared, which can give the output another precision or another shape.
TEST(MpfrLinalg, AssignProductReadsACoefficientThatRefersToTheOutput)
{
  auto p = Precision::bits(128), q = Precision::bits(256);
  DenseMatrix<mpreal> a(2, 2, p), b(2, 2, p);
  a[0, 0] = a[1, 1] = mpreal(1, p);
  b[0, 0] = mpreal(2, p);
  b[1, 1] = mpreal(5, p);

  // Same shape, another precision: preparation discards the old values.
  DenseMatrix<mpreal> same_shape(2, 2, q);
  same_shape[0, 0] = mpreal(3, q);
  linalg::assign_product(same_shape, a, b, same_shape[0, 0], p);
  EXPECT_EQ((same_shape[0, 0]), 6);
  EXPECT_EQ((same_shape[1, 1]), 15);
  EXPECT_EQ(same_shape.default_precision(), p);

  // Another shape: preparation replaces the storage the coefficient lived in.
  DenseMatrix<mpreal> reshaped(1, 1, p);
  reshaped[0, 0] = mpreal(3, p);
  linalg::assign_product(reshaped, a, b, reshaped[0, 0]);
  ASSERT_EQ(reshaped.extent(0), 2);
  EXPECT_EQ((reshaped[0, 0]), 6);
  EXPECT_EQ((reshaped[1, 1]), 15);
}

TEST(MpfrLinalg, RowMajorInputsProduceColumnMajorPreservingSolutions)
{
  auto p = Precision::bits(256);
  RowMajorTensor<mpreal, 2> a(2, 2, p), b(2, 1, p);
  a[0, 0] = mpreal(2, p);
  a[1, 1] = mpreal(4, p);
  b[0, 0] = mpreal(6, p);
  b[1, 0] = mpreal(8, p);
  auto x = linalg::solve(a, b, p);
  static_assert(std::same_as<typename decltype(x)::layout_type, ColumnMajor>);
  EXPECT_EQ((x[0, 0]), 3);
  EXPECT_EQ((x[1, 0]), 2);
  DenseMatrix<mpreal> result;
  linalg::assign_product(result, a, x);
  EXPECT_EQ((result[0, 0]), 6);
  EXPECT_EQ((result[1, 0]), 8);
}

TEST(MpfrLinalg, DiagnosticsAndEmptyNoops)
{
  auto p = Precision::bits(256);
  DenseMatrix<mpreal> a(2, 2, p), b(2, 1, p);
  a[0, 0] = mpreal(1, p);
  auto info = linalg::solve_inplace_with_info(a, b);
  EXPECT_EQ(info.status, linalg::SolveStatus::singular);
  EXPECT_EQ(info.pivot, 1);
  a[1, 1] = mpreal("1e-50", p);
  info = linalg::solve_inplace_with_info(a, b,
                                         linalg::SolveOptions<mpreal>{.relative_pivot_tolerance = mpreal("1e-40", p)});
  EXPECT_EQ(info.status, linalg::SolveStatus::small_pivot);
  a[0, 0] = mpreal("nan", p);
  info = linalg::solve_inplace_with_info(a, b);
  EXPECT_EQ(info.status, linalg::SolveStatus::nonfinite_input);
  DenseMatrix<mpreal> empty(2, 0, p);
  info = linalg::solve_inplace_with_info(a, empty);
  EXPECT_TRUE(info.succeeded());
}

TEST(MpfrLinalg, SolveResolvesAProblemThatRoundsToSingularAtBinary128Precision)
{
  auto p = Precision::bits(400), check = Precision::bits(512);
  auto epsilon = pow(mpreal(2, p), mpreal(-200, p));
  DenseMatrix<mpreal> a(2, 2, p), b(2, 1, p);
  a[0, 0] = mpreal(1, p);
  a[1, 0] = mpreal(1, p);
  a[0, 1] = mpreal(1, p);
  a[1, 1] = 1 + epsilon;
  b[0, 0] = mpreal(3, p);
  b[1, 0] = 3 + 2 * epsilon;
  auto x = linalg::solve(a, b);
  EXPECT_EQ((x[0, 0]), 1);
  EXPECT_EQ((x[1, 0]), 2);
  // Independent scalar residual at a higher precision, without provider GEMM.
  for (int i = 0; i != 2; ++i)
  {
    auto residual = assume_exact(a[i, 0]).at(check) * assume_exact(x[0, 0]).at(check) +
                    assume_exact(a[i, 1]).at(check) * assume_exact(x[1, 0]).at(check) - assume_exact(b[i, 0]).at(check);
    EXPECT_EQ(residual, 0);
  }
  auto info = linalg::solve_inplace_with_info(a, b, Precision::bits(113));
  EXPECT_EQ(info.status, linalg::SolveStatus::singular);
}

TEST(MpfrLinalg, AsyncProductsAndSolvesSelectPrecisionAfterAwaitingInputs)
{
  using namespace uni20::async;
  using Matrix = DenseMatrix<complex<mpreal>>;
  TbbScheduler scheduler{4};
  ScopedScheduler scope(&scheduler);
  std::vector<Async<Matrix>> solutions;
  for (int bits : {80, 256, 400, 512})
  {
    auto p = Precision::bits(bits);
    Async<Matrix> a, x, product;
    // Schedule consumers before publishing the two inputs.
    linalg::assign_product(product, a, x);
    solutions.push_back(linalg::solve(a, product));
    scheduler.schedule([](WriteBuffer<Matrix> a, WriteBuffer<Matrix> x, Precision p) static -> AsyncTask {
      Matrix av(1, 1, p), xv(1, 1, p);
      av[0, 0] = complex<mpreal>("1", "0", p);
      auto delta = pow(mpreal(2, p), mpreal(-p.bit_count() + 10, p));
      xv[0, 0] = complex<mpreal>(mpreal(1, p) + delta, mpreal(2, p));
      co_await a = std::move(av);
      co_await x = std::move(xv);
    }(a.write(), x.write(), p));
  }
  std::size_t i = 0;
  for (int bits : {80, 256, 400, 512})
  {
    auto p = Precision::bits(bits);
    auto const& result = solutions[i++].get_wait();
    EXPECT_EQ(result.default_precision(), p);
    EXPECT_EQ((result[0, 0].real() - 1), pow(mpreal(2, p), mpreal(-bits + 10, p)));
    EXPECT_EQ((result[0, 0].imag()), 2);
  }
}

TEST(MpfrLinalg, AsyncReservedParentAliasesAcceptExplicitOperationPrecision)
{
  using namespace uni20::async;
  using Matrix = DenseMatrix<complex<mpreal>>;
  DebugScheduler scheduler;
  ScopedScheduler scope(&scheduler);
  auto p = Precision::bits(80), q = Precision::bits(256);
  Async<Matrix> a, b, product;
  auto conjugated = uni20::async::conj(a);
  linalg::assign_product(product, conjugated, b, p);
  auto result = linalg::solve(conjugated, product, p);
  Matrix av(1, 1, q), bv(1, 1, q);
  av[0, 0] = complex<mpreal>("3", "4", q);
  bv[0, 0] = complex<mpreal>("1", "2", q);
  scheduler.schedule([](WriteBuffer<Matrix> a, WriteBuffer<Matrix> b, Matrix av, Matrix bv) static -> AsyncTask {
    co_await a = std::move(av);
    co_await b = std::move(bv);
  }(a.write(), b.write(), std::move(av), std::move(bv)));
  auto const& value = result.get_wait(scheduler);
  EXPECT_EQ(value.default_precision(), p);
  EXPECT_EQ((value[0, 0]), complex<mpreal>("1", "2", p));
}

TEST(MpfrLinalg, AsyncViewsInferPrecisionFromEachReadableParentEpoch)
{
  using namespace uni20::async;
  using Matrix = DenseMatrix<complex<mpreal>>;
  DebugScheduler scheduler;
  ScopedScheduler scope(&scheduler);
  auto p = Precision::bits(256), q = Precision::bits(80);
  Async<Matrix> a, b, first, second;
  auto producer_a = a.write();
  auto producer_b = b.write();
  auto conjugated = uni20::async::conj(a);
  auto reshaped = uni20::async::reshape_view(conjugated, 1, 1);
  auto rhs = uni20::async::reshape_view(std::as_const(b), 1, 1);
  linalg::assign_product(first, reshaped, rhs);
  auto first_solution = linalg::solve(reshaped, first);

  // This write belongs after the first consumers, but before the second ones.
  scheduler.schedule([](WriteBuffer<Matrix> a, WriteBuffer<Matrix> b, Precision q) static -> AsyncTask {
    auto av = co_await a;
    auto bv = co_await b;
    av.get() = at_precision(av.get(), q);
    bv.get() = at_precision(bv.get(), q);
  }(a.write(), b.write(), q));
  linalg::assign_product(second, reshaped, rhs);
  auto second_solution = linalg::solve(reshaped, second);

  // Publish only after both sets of consumers have been scheduled.
  scheduler.schedule([](WriteBuffer<Matrix> a, WriteBuffer<Matrix> b, Precision p) static -> AsyncTask {
    Matrix av(1, 1, p), bv(1, 1, p);
    av[0, 0] = complex<mpreal>("3", "4", p);
    bv[0, 0] = complex<mpreal>("1", "2", p);
    co_await a = std::move(av);
    co_await b = std::move(bv);
  }(std::move(producer_a), std::move(producer_b), p));

  auto const& before = first_solution.get_wait(scheduler);
  auto const& after = second_solution.get_wait(scheduler);
  EXPECT_EQ(before.default_precision(), p);
  EXPECT_EQ(after.default_precision(), q);
  EXPECT_EQ((before[0, 0]), complex<mpreal>("1", "2", p));
  EXPECT_EQ((after[0, 0]), complex<mpreal>("1", "2", q));
  EXPECT_EQ(first.get_wait(scheduler).default_precision(), p);
  EXPECT_EQ(second.get_wait(scheduler).default_precision(), q);
}

TEST(MpfrLinalg, AViewOutputMustHaveTheOperationPrecision)
{
  auto p = Precision::bits(256), q = Precision::bits(80);
  DenseMatrix<mpreal> a(1, 1, p), b(1, 1, p), output(1, 1, q);
  a[0, 0] = mpreal(2, p);
  b[0, 0] = mpreal(3, p);
  auto view = reshape_view(output, 1, 1);
  // A view cannot change the precision of its tensor, so nothing is written at another precision.
  EXPECT_THROW(linalg::assign_product(view, a, b), std::invalid_argument);
  EXPECT_THROW(linalg::gemm(view, mpreal(1, p), a, b, mpreal(0, p)), std::invalid_argument);
  EXPECT_EQ((output[0, 0]), 0);
  EXPECT_EQ((output[0, 0].precision()), q);
  EXPECT_EQ(output.default_precision(), q);
  // At the precision of its tensor the view is an ordinary output.
  linalg::assign_product(view, a, b, q);
  EXPECT_EQ((output[0, 0]), 6);
  EXPECT_EQ((output[0, 0].precision()), q);
  linalg::add_product(view, a, b, 1, q);
  EXPECT_EQ((output[0, 0]), 12);
  EXPECT_EQ(view.default_precision(), q);
  // The owning tensor itself takes the operation precision, and its views follow.
  linalg::assign_product(output, a, b);
  EXPECT_EQ(output.default_precision(), p);
  EXPECT_EQ((output[0, 0].precision()), p);
  EXPECT_EQ(view.default_precision(), p);
  linalg::add_product(view, a, b);
  EXPECT_EQ((output[0, 0]), 12);
}

TEST(MpfrLinalg, ExactInputsAndCoefficientsMaterializeAtTheOperationPrecision)
{
  auto exact = Precision::exact(), p = Precision::bits(256);
  DenseMatrix<mpreal> a(1, 1, exact), b(1, 1, exact), out(1, 1, p);
  a[0, 0] = mpreal{2};
  b[0, 0] = mpreal{6};
  linalg::gemm(out, 1, a, b, 0);
  EXPECT_EQ((out[0, 0]), 12);
  EXPECT_TRUE((out[0, 0].is_exact()));
  EXPECT_THROW((void)linalg::solve(a, b), std::logic_error);
  linalg::gemm(out, 1, a, b, 0, exact);
  EXPECT_TRUE((out[0, 0].is_exact()));
  linalg::gemm(out, 1, a, b, 0, p);
  EXPECT_EQ((out[0, 0]), 12);
  EXPECT_EQ((out[0, 0].precision()), p);
  auto x = linalg::solve(a, b, p);
  EXPECT_EQ((x[0, 0]), 3);
  EXPECT_EQ(x.default_precision(), p);
  EXPECT_TRUE((a[0, 0].is_exact()));
  EXPECT_TRUE((b[0, 0].is_exact()));
  // An exact tensor and a finite one give the finite precision.
  auto const b_at_p = at_precision(b, p);
  using namespace uni20::literals;
  linalg::gemm(out, 0.5_mp, a, b_at_p, 0);
  EXPECT_EQ((out[0, 0]), 6);
  EXPECT_EQ((out[0, 0].precision()), p);
  linalg::assign_product(out, a, b_at_p, 1);
  linalg::add_product(out, a, b_at_p, -1);
  EXPECT_EQ((out[0, 0]), 0);
  // An accumulating output is read, so an exact one is converted to the operation precision.
  DenseMatrix<mpreal> exact_output(1, 1, exact);
  linalg::gemm(exact_output, 1, a, b_at_p, 1);
  EXPECT_EQ((exact_output[0, 0]), 12);
  EXPECT_EQ((exact_output[0, 0].precision()), p);
  EXPECT_EQ(exact_output.default_precision(), p);
}

TEST(MpfrLinalg, DefaultToleranceIsExactZeroAndExplicitRationalToleranceIsChecked)
{
  linalg::SolveOptions<mpreal> options;
  EXPECT_TRUE(options.relative_pivot_tolerance.is_exact());
  EXPECT_EQ(options.relative_pivot_tolerance, 0);
  auto p = Precision::bits(128);
  DenseMatrix<mpreal> a(2, 2, p), b(2, 1, p);
  a[0, 0] = mpreal{1};
  a[1, 1] = mpreal{exact_rational("1/100")};
  options.relative_pivot_tolerance = mpreal{exact_rational("1/10")};
  auto info = linalg::solve_inplace_with_info(a, b, options);
  EXPECT_EQ(info.status, linalg::SolveStatus::small_pivot);
  options.relative_pivot_tolerance = mpreal{-1};
  EXPECT_DEATH(
      { (void)linalg::solve_inplace_with_info(a, b, options); }, "finite nonnegative relative pivot tolerance");
}

TEST(MpfrLinalg, AsyncExactCoefficientsSupportGenericAccumulation)
{
  using namespace uni20::async;
  using Matrix = DenseMatrix<complex<mpreal>>;
  DebugScheduler scheduler;
  ScopedScheduler scope(&scheduler);
  auto p = Precision::bits(256);
  Matrix av(1, 1, p), bv(1, 1, p), cv(1, 1, p);
  av[0, 0] = complex<mpreal>(mpreal{1}, mpreal{2});
  bv[0, 0] = complex<mpreal>{3};
  Async<Matrix> a(std::move(av)), b(std::move(bv)), c(std::move(cv));
  linalg::gemm(c, 1, a, b, 0);
  linalg::add_product(c, a, b);
  auto const& result = c.get_wait(scheduler);
  EXPECT_EQ((result[0, 0]), complex<mpreal>(mpreal{6}, mpreal{12}));
  EXPECT_EQ((result[0, 0].precision()), p);
}

TEST(MpfrLinalg, SyncGemmAcceptsNumericCoefficientsInEveryForm)
{
  auto check = []<class S>() {
    using namespace uni20::literals;
    auto p = Precision::bits(128);
    DenseMatrix<S> a(1, 1, p), b(1, 1, p), out(1, 1, p);
    a[0, 0] = S{2};
    b[0, 0] = S{6};
    auto quarter = exact_rational("1/4");
    out[0, 0] = S{4};
    linalg::gemm(out, 0.5_mp, a, b, quarter);
    EXPECT_EQ((out[0, 0]), S{7});
    out[0, 0] = S{4};
    linalg::gemm(linalg::BlasBackend{}, out, 0.5_mp, a, b, quarter);
    EXPECT_EQ((out[0, 0]), S{7});
    out[0, 0] = S{4};
    linalg::gemm(out, quarter, a, b, 0.5_mp, p);
    EXPECT_EQ((out[0, 0]), S{5});
    out[0, 0] = S{4};
    linalg::gemm(linalg::BlasBackend{}, out, quarter, a, b, 0.5_mp, p);
    EXPECT_EQ((out[0, 0]), S{5});
  };
  check.operator()<mpreal>();
  check.operator()<complex<mpreal>>();
}
