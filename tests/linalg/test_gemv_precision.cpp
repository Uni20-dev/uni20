#include "../numerics/precision_cases.hpp"
#include <uni20/async/tbb_scheduler.hpp>
#include <uni20/linalg/async/gemv.hpp>
#include <uni20/linalg/ops/contract.hpp>
#include <uni20/linalg/ops/gemm.hpp>
#include <uni20/tensor/async.hpp>
#include <uni20/tensor/mdspec_tensor_view.hpp>

namespace
{
using namespace uni20;
using namespace uni20::linalg;
template <class S> using Vector = Tensor<S, 1>;
template <class Y, class A, class X, class Alpha = int, class Beta = int>
concept CanGemv = requires(Y& y, A& a, X& x, Alpha alpha, Beta beta) { gemv(y, alpha, a, x, beta); };

using D = Vector<double>;
using F = Vector<float>;
using A = DenseMatrix<float>;
using B = DenseMatrix<double>;
static_assert(!CanGemv<D, A, D> && !CanGemv<D, B, F>);
static_assert(!CanGemv<D, B, D, float> && !CanGemv<D, B, D, int, float>);
static_assert(CanGemv<F, B, D, double>);
static_assert(!CanGemv<async::Async<D>, async::Async<A>, async::Async<D>>);
static_assert(!CanGemv<async::Async<D>, async::Async<B>, async::Async<D>, async::Async<float>>);

TEST(GemvPrecision, FixedInputsAndAwaitedStoredDigits)
{
  A a(1, 1);
  F x(1);
  D y(1);
  a[0, 0] = 3;
  x[0] = 2;
  y[0] = 7;
  EXPECT_THROW(gemv(y, 1, assume_exact(a), assume_exact(x), 0, native_precision<float>()), std::invalid_argument);
  EXPECT_EQ(y[0], 7);
  gemv(y, assume_exact(0.5f), assume_exact(a), assume_exact(x), 1, native_precision<double>());
  EXPECT_EQ(y[0], 10);

  async::DebugScheduler scheduler;
  async::ScopedScheduler use(&scheduler);
  async::Async<A> matrix(a);
  async::Async<F> input(x);
  async::Async<D> out(y);
  async::Async<float> alpha(0.5f);
  gemv(out, assume_exact(alpha), assume_exact(matrix), assume_exact(input), -1, native_precision<double>());
  EXPECT_EQ(out.get_wait(scheduler)[0], -7);
}

TEST(GemvPrecision, RoundEachInputBeforeMultiplication)
{
  B a(1, 1);
  D x(1);
  F y(1);
  auto const gap = numeric_limits<float>::epsilon();
  a[0, 0] = 1. + 0.5 * gap;
  x[0] = a[0, 0];
  gemv(y, 1, a, x, 0);
  EXPECT_EQ(y[0], 1.f);
  EXPECT_NE(y[0], static_cast<float>(a[0, 0] * x[0]));
}

#if UNI20_HAS_MPREAL
constexpr auto low = Precision::bits(128), high = Precision::bits(256);

// Structural mdspans need only per-axis subscripts and the mapping's own observers.
template <class Span> struct StructuralSpan : Span
{
    template <std::integral... I>
      requires(sizeof...(I) == Span::rank())
    decltype(auto) operator[](I... i) const
    {
      return Span::operator[](i...);
    }

    bool is_unique() const = delete;
    bool empty() const = delete;
};

template <class T> auto structural_view(T& owner)
{
  auto out = StructuralSpan<decltype(owner.mdspan())>{owner.mdspan()};
  auto read = StructuralSpan<decltype(std::as_const(owner).mdspan())>{std::as_const(owner).mdspan()};
  return MdspecTensorView<decltype(out), decltype(read), HostStorage>(
      out, read, uni20::detail::descriptor_precision_source(owner));
}

TEST(GemvPrecision, RealProductsAcceptStructuralMdspans)
{
  DenseMatrix<mpreal> a(uninitialized, 1, 2), b(2, 1, high), c(1, 1, high);
  Vector<mpreal> x(uninitialized, 2), y(1, high);
  a[0, 0] = mpreal(2, high);
  a[0, 1] = mpreal(3, high);
  b[0, 0] = x[0] = mpreal(5, high);
  b[1, 0] = x[1] = mpreal(7, high);
  auto matrix = structural_view(c);
  auto vector = structural_view(y);
  gemm(matrix, 1, a, b, 0, high);
  gemv(vector, 1, structural_view(a), structural_view(x), 0, high);
  EXPECT_EQ((c[0, 0]), 31);
  EXPECT_EQ(y[0], 31);

  auto out = matrix.mdspan();
  auto left = std::as_const(a).mdspan();
  auto right = std::as_const(b).mdspan();
  constexpr gemm_batch_op batch{1, 0, 0, 1};
  dispatch_kernel(select_backend_for_storage<HostStorage>(batch), batch, out, mpreal{2}, left, right, mpreal{0}, high);
  EXPECT_EQ((c[0, 0]), 62);

  Vector<mpreal> mixed(uninitialized, 2);
  mixed[0] = mpreal(5, high);
  mixed[1] = mpreal(3, low);
  EXPECT_THROW(gemv(vector, 1, structural_view(a), structural_view(mixed), 0, high), std::invalid_argument);
  EXPECT_EQ(y[0], 31);
}

template <class Case> class RuntimeGemv : public testing::Test {};
using Cases = testing::Types<test::PrecisionCase<test::PrecisionKind::mp128, false>,
                             test::PrecisionCase<test::PrecisionKind::mp128, true>>;
TYPED_TEST_SUITE(RuntimeGemv, Cases);

TYPED_TEST(RuntimeGemv, UnitBetaAddsInfiniteOutputsDirectlyInGemmAndGemv)
{
  using C = TypeParam;
  auto const p = C::precision();
  auto const inf = numeric_limits<mpreal>::infinity(p);
  auto a = C::matrix(2, 1), b = C::matrix(1, 1), c = C::matrix(2, 1);
  Vector<typename C::scalar_type> x(1, p), y(2, p);
  a[0, 0] = a[1, 0] = C::scalar(2);
  b[0, 0] = x[0] = C::scalar(1);
  c[0, 0] = y[0] = C::scalar(inf, C::real(5));
  c[1, 0] = y[1] = C::scalar(C::real(5), inf);

  gemm(c, 1, a, b, 1, p);
  gemv(y, 1, a, x, 1, p);
  EXPECT_EQ((c[0, 0]), C::scalar(inf, C::real(5)));
  EXPECT_EQ((c[1, 0]), C::scalar(C::real(7), inf));
  EXPECT_EQ(y[0], C::scalar(inf, C::real(5)));
  EXPECT_EQ(y[1], C::scalar(C::real(7), inf));
}

TYPED_TEST(RuntimeGemv, ValidateBeforePreparingOutput)
{
  using S = TypeParam::scalar_type;
  auto a = TypeParam::matrix(1, 1);
  Vector<S> x(1, high), y(1, low);
  a[0, 0] = TypeParam::scalar(2, 1);
  x[0] = S{3};
  y[0] = S{7};
  auto const coeff = TypeParam::scalar(1);
  EXPECT_THROW(gemv(y, 1, a, x, 0), std::invalid_argument);
  EXPECT_THROW(gemv(y, 1, a, x, 0, high), std::invalid_argument);
  EXPECT_THROW(gemv(y, coeff, assume_exact(a), x, 0, high), std::invalid_argument);
  EXPECT_THROW(gemv(y, 1, assume_exact(a), x, coeff, high), std::invalid_argument);
  EXPECT_THROW(gemv(y, 1, assume_exact(a), x, 1, high), std::invalid_argument);
  EXPECT_THROW(gemv(y, 1, assume_exact(a), assume_exact(x), 0), std::invalid_argument);
  EXPECT_EQ(precision_of(y), low);
  EXPECT_EQ(y[0], S{7});
  gemv(y, 1, a, x, 0, low);
  EXPECT_EQ(y[0], TypeParam::scalar(6, 3));
  gemv(y, 1, conj(assume_exact(a)), x, 0);
  EXPECT_EQ(precision_of(y), high);
  EXPECT_EQ(y[0], assume_exact(TypeParam::scalar(6, -3)).at(high));
  gemv(y, 1, assume_exact(a), assume_exact(x), 1);
  EXPECT_EQ(y[0], S{12});
}

TYPED_TEST(RuntimeGemv, AsyncPrecisionAndUnusedInputs)
{
  using S = TypeParam::scalar_type;
  using V = Vector<S>;
  auto a = TypeParam::matrix(1, 1);
  V x(1, low), y(1, high);
  a[0, 0] = TypeParam::scalar(2, 1);
  x[0] = S{3};
  y[0] = S{7};
  async::DebugScheduler scheduler;
  async::ScopedScheduler use(&scheduler);
  async::Async<DenseMatrix<S>> matrix(a);
  async::Async<V> input(x), out(y), rejected(y);
  async::Async<S> coeff(TypeParam::scalar(2));
  gemv(out, assume_exact(coeff), assume_exact(matrix), assume_exact(input), -1, high);
  EXPECT_EQ(out.get_wait(scheduler)[0], assume_exact(TypeParam::scalar(5, 6)).at(high));
  gemv(rejected, 1, assume_exact(matrix), input, 0, high);
  EXPECT_THROW((void)rejected.get_wait(scheduler), std::invalid_argument);

  DenseMatrix<S> unset(uninitialized, 1, 1, high);
  V unused(uninitialized, 1, high);
  gemv(y, 0, unset, unused, 2, high);
  EXPECT_EQ(y[0], S{14});
  gemv(y, 0, unset, unused, 0, high);
  EXPECT_EQ(y[0], S{0});
}

TEST(GemvPrecision, UndeclaredMatrixChecksEveryEntryAndMarkedReadsBorrowStorage)
{
  DenseMatrix<mpreal> a(uninitialized, 1, 2);
  Vector<mpreal> x(2, high), y(1, high);
  a[0, 0] = mpreal(3, high);
  a[0, 1] = mpreal(5, low);
  x[0] = x[1] = mpreal{1};
  y[0] = mpreal{7};
  EXPECT_THROW(gemv(y, 1, a, x, 0), std::logic_error);
  EXPECT_THROW(gemv(y, 1, a, x, 0, high), std::invalid_argument);
  EXPECT_EQ(y[0], 7);
  auto marked = assume_exact(a);
  auto operand = uni20::detail::operand_at_precision(marked, high);
  auto access = acquire_host_read_access_sync(operand);
  auto values = cpu::detail::product_operand<mpreal>(access.mdspan());
  EXPECT_EQ((&values[0, 1]), (&a[0, 1]));
  auto mixed = cpu::detail::product_operand<complex<mpreal>>(access.mdspan());
  EXPECT_EQ(precision_of(mixed[0, 1]), high);
  gemv(y, 1, marked, x, 0, high);
  EXPECT_EQ(y[0], 8);
}

TEST(GemvPrecision, ComplexProductBorrowsMarkedDigitsOnlyForTheInPlaceKernel)
{
  using Z = complex<mpreal>;
  DenseMatrix<Z> a(1, 2, low);
  Vector<Z> x(2, low), y(1, high);
  a[0, 0] = Z("2", "3", low);
  a[0, 1] = Z("1", "-2", low);
  x[0] = Z("5", "2", low);
  x[1] = Z("7", "-1", low);
  auto marked = assume_exact(a);
  auto operand = uni20::detail::operand_at_precision(marked, high);
  auto access = acquire_host_read_access_sync(operand);
  auto values = cpu::detail::product_operand<Z>(access.mdspan());
  EXPECT_EQ((&values[0, 1]), (&a[0, 1]));
  EXPECT_EQ(precision_of(values[0, 1]), low);

  auto check = [&](auto... selector) {
    gemv(selector..., y, 1, marked, assume_exact(x), 0, high);
    EXPECT_EQ(y[0], Z("9", "4", high));
    EXPECT_EQ(y[0].precision(), high);
  };
  check();
  check(CpuTilingBackend{});
  check(CpuReferenceBackend{});
  gemv(y, 1, conj(marked), assume_exact(x), 0, high);
  EXPECT_EQ(y[0], Z("25", "2", high));
  EXPECT_EQ(y[0].precision(), high);
}

TEST(GemvPrecision, ComplexDotsKeepPositiveRealZeroInGemmAndGemv)
{
  using Z = complex<mpreal>;
  DenseMatrix<Z> a(1, 2, low), b(2, 1, low), c(1, 1, low);
  Vector<Z> x(2, low), y(1, low);
  a[0, 0] = Z("0", "1", low);
  a[0, 1] = Z("-1", "0", low);
  b[0, 0] = x[0] = Z("2", "0", low);
  // The last term is (-1) * 0. The sign of the real zero selects a side of the atan cut.
  gemm(c, 1, a, b, 0, low);
  gemv(y, 1, a, x, 0, low);
  EXPECT_EQ((c[0, 0]), Z("0", "2", low));
  EXPECT_EQ(y[0], Z("0", "2", low));
  EXPECT_FALSE(signbit(c[0, 0].real()));
  EXPECT_FALSE(signbit(y[0].real()));
}

TEST(GemvPrecision, ExactRationalsRemainExact)
{
  auto const p = Precision::exact();
  DenseMatrix<mpreal> a(1, 1, p);
  Vector<mpreal> x(1, p), y(1, p);
  a[0, 0] = mpreal("1/3", p);
  x[0] = mpreal("2/5", p);
  gemv(y, 1, a, x, 0);
  EXPECT_EQ(y[0], mpreal("2/15", p));
  EXPECT_TRUE(y[0].is_exact());
  gemv(y, 1, a, x, 0, low);
  EXPECT_EQ(y[0], (a[0, 0].at(low) * x[0].at(low)));
  Vector<mpreal> stored(1, low);
  stored[0] = x[0];
  gemv(y, 1, a, assume_exact(stored), 0, high);
  EXPECT_EQ(y[0], (a[0, 0].at(high) * assume_exact(stored[0]).at(high)));
}

TEST(GemvPrecision, FusedDotAndWiderInputs)
{
  auto const p = Precision::bits(3);
  DenseMatrix<mpreal> a(1, 2, p), b(2, 1, p), c(1, 1, p);
  Vector<mpreal> x(2, p), y(1, p);
  a[0, 0] = mpreal{-1};
  a[0, 1] = mpreal("1.25", p);
  x[0] = mpreal{1};
  x[1] = mpreal("0.75", p);
  b[0, 0] = x[0];
  b[1, 0] = x[1];
  // The second product rounds to 1 on its own. The fused dot retains the residual.
  auto const expected = mpreal("-0.0625", p);
  gemv(y, 1, a, x, 0);
  EXPECT_EQ(y[0], expected);
  gemm(c, 1, a, b, 0);
  EXPECT_EQ((c[0, 0]), expected);
  constexpr std::array<std::pair<std::size_t, std::size_t>, 1> axes{{{1, 0}}};
  contract(CpuReferenceBackend{}, c, 1, a, b, axes, 0);
  EXPECT_EQ((c[0, 0]), expected);

  DenseMatrix<mpreal> wide(1, 2, low);
  Vector<mpreal> input(2, low);
  wide[0, 0] = mpreal{-1};
  wide[0, 1] = mpreal("1.0625", low);
  input[0] = mpreal{1};
  input[1] = mpreal("1.0625", low);
  gemv(y, 1, wide, input, 0, p);
  EXPECT_EQ(y[0], mpreal{0});
}

TEST(GemvPrecision, TwicePrecisionResidualMatchesExactRationalAcrossTiles)
{
  auto const delta = mpreal("1/170141183460469231731687303715884105728", Precision::exact());
  auto const left = mpreal{1} + delta, right = mpreal{1} - delta;
  auto const expected = mpreal{1} - left * right;
  ASSERT_NE(expected, mpreal{0});
  constexpr index_type rows = 33, inner = 1024;
  DenseMatrix<mpreal> a(rows, inner, low), b(inner, 2, low);
  Vector<mpreal> x(inner, low);
  for (index_type i = 0; i < rows; ++i)
    a[i, inner - 1] = left;
  x[inner - 1] = right;
  b[inner - 1, 0] = right;
  b[inner - 1, 1] = left;
  for (int threads : {1, 4})
  {
    async::TbbScheduler scheduler(threads);
    async::ScopedScheduler use(&scheduler);
    DenseMatrix<mpreal> c(rows, 2, high);
    Vector<mpreal> y(rows, high);
    for (index_type i = 0; i < rows; ++i)
    {
      y[i] = mpreal{1};
      c[i, 0] = mpreal{1};
    }
    gemv(y, -1, assume_exact(a), assume_exact(x), 1, high);
    gemm(c, -1, assume_exact(a), assume_exact(b), 1, high);
    for (index_type i = 0; i < rows; ++i)
    {
      EXPECT_EQ(y[i], expected);
      EXPECT_EQ((c[i, 0]), expected);
      EXPECT_EQ((c[i, 1]), -(left * left));
    }
    EXPECT_EQ(precision_of(a), low);
  }
}
#endif
} // namespace
