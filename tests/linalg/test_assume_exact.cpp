#include "../numerics/precision_cases.hpp"
#include <uni20/linalg/async/contract.hpp>
#include <uni20/linalg/async/matrix_product.hpp>
#include <uni20/linalg/ops/lu.hpp>
#include <uni20/tensor/async.hpp>

using namespace uni20;
using namespace uni20::linalg;

namespace
{
template <class T>
concept Markable = requires(T&& t) { assume_exact(std::forward<T>(t)); };
template <class S>
concept CanMultiply = requires(S s) { assume_exact(s) * s; };
template <class M>
concept CanOverwrite = requires(M& a) { gemm(assume_exact(a), 1, a, a, 0); };
template <class M>
concept CanSolveInPlace = requires(M& a) { lu_solve_inplace(lu_factor(a), assume_exact(a)); };
static_assert(!Markable<std::string> && !Markable<DenseMatrix<std::string>&>);
static_assert(!Markable<async::Async<AssumedExact<double>>&>);
static_assert(!CanMultiply<double> && !std::convertible_to<AssumedExact<double>, double>);
static_assert(sizeof(AssumedExact<double>) == sizeof(double));

TEST(AssumeExact, FixedScalar)
{
  constexpr auto value = assume_exact(0.1);
  static_assert(precision_of(value).is_exact());
  static_assert(scalar_at_precision<double>(assume_exact(value), native_precision<double>()) == 0.1);
#if UNI20_HAS_FLOAT128
  using S = uni20::float128;
#else
  using S = double;
#endif
  DenseMatrix<S> a(1, 1), result(1, 1);
  a[0, 0] = 1;
  gemm(result, value, a, a, 0);
  EXPECT_TRUE((result[0, 0] == static_cast<S>(0.1)));
}

#if UNI20_HAS_MPREAL
constexpr auto low = Precision::bits(128);
constexpr auto high = Precision::bits(256);
constexpr std::array<std::pair<std::size_t, std::size_t>, 1> axes{{{1, 0}}};

template <class Context> class StoredDigits : public testing::Test {
  public:
    using S = typename Context::scalar_type;
    using M = DenseMatrix<S>;
    static S stored()
    {
      auto x = uni20::pi<mpreal>.at(low);
      return Context::scalar(x, -x);
    }
    // round(pi * 2^126) / 2^126, independent of the stored-value conversion.
    static S rational()
    {
      mpreal x("267257146016241686964920093290467695825/85070591730234615865843651857942052864", Precision::exact());
      return Context::scalar(x, -x);
    }
};
using Cases = testing::Types<test::PrecisionCase<test::PrecisionKind::mp128, false>,
                             test::PrecisionCase<test::PrecisionKind::mp128, true>>;
TYPED_TEST_SUITE(StoredDigits, Cases);

TYPED_TEST(StoredDigits, ScalarAndBorrowedView)
{
  using S = TestFixture::S;
  using M = TestFixture::M;
  static_assert(!Markable<M> && !CanOverwrite<M> && !CanSolveInPlace<M>);
  static_assert(!CanMultiply<S> && !std::convertible_to<AssumedExact<S>, S>);
  auto const exact = this->rational().at(high);
  EXPECT_EQ(assume_exact(this->rational()).at(Precision::exact()), this->rational());
  auto value = assume_exact(this->stored());
  EXPECT_TRUE(precision_of(value).is_exact());
  EXPECT_EQ(value.at(high), exact);
  EXPECT_EQ(scalar_at_precision<S>(value, high), exact);
  EXPECT_NE(value.at(high), TypeParam::scalar(uni20::pi<mpreal>.at(high), -uni20::pi<mpreal>.at(high)));
  EXPECT_THROW((void)value.at(Precision::exact()), std::invalid_argument);

  M a(1, 1, low);
  auto view = assume_exact(assume_exact(a));
  static_assert(!Markable<async::Async<decltype(view)>&>);
  static_assert(!MutableTensorView<decltype(view)>);
  EXPECT_EQ(view.mdspan().data_handle(), a.mdspan().data_handle());
  a[0, 0] = this->stored();
  EXPECT_TRUE(precision_of(view).is_exact());
  auto copy = at_precision(view, high);
  EXPECT_EQ(precision_of(copy), high);
  EXPECT_EQ((copy[0, 0]), exact);
  EXPECT_EQ(precision_of(a), low);
  auto adjoint = permute<1, 0>(conj(assume_exact(a)));
  EXPECT_EQ((at_precision(adjoint, high)[0, 0]), uni20::conj(exact));
  EXPECT_EQ((at_precision(assume_exact(conj(a)), high)[0, 0]), uni20::conj(exact));
}

TYPED_TEST(StoredDigits, InferRoundAndSolve)
{
  using S = TestFixture::S;
  using M = TestFixture::M;
  M a(1, 1, low), b(1, 1, high), out(1, 1, high);
  a[0, 0] = this->stored();
  b[0, 0] = S{1};
  auto const expected = this->rational().at(high);
  EXPECT_THROW(gemm(out, 1, a, b, 0), std::invalid_argument);
  EXPECT_THROW(gemm(out, this->stored(), b, b, 0), std::invalid_argument);
  gemm(out, 1, assume_exact(a), b, 0);
  EXPECT_EQ((out[0, 0]), expected);
  auto coefficient = assume_exact(this->stored());
  auto check_backend = [&](auto backend) {
    gemm(backend, out, coefficient, assume_exact(a), b, S{0});
    EXPECT_EQ((out[0, 0]), expected * expected);
  };
  check_backend(CpuReferenceBackend{});
#if UNI20_HAS_MPLAPACK_MPREAL
  check_backend(BlasBackend{});
#endif
  contract(out, coefficient, b, b, axes, S{0});
  EXPECT_EQ((out[0, 0]), expected);
  add_product(out, b, b, coefficient);
  EXPECT_EQ((out[0, 0]), expected + expected);
  assign_product(out, b, b, coefficient);
  EXPECT_EQ((out[0, 0]), expected);
  gemm(out, 0, assume_exact(a), assume_exact(b), coefficient);
  EXPECT_EQ((out[0, 0]), expected * expected);
  EXPECT_THROW(assign_product(out, assume_exact(a), assume_exact(b)), std::invalid_argument);
  EXPECT_EQ((out[0, 0]), expected * expected);
  contract(out, S{1}, assume_exact(a), assume_exact(b), axes, S{0}, high);
  EXPECT_EQ((out[0, 0]), expected);

  auto residual = at_precision(assume_exact(a), high);
  gemm(residual, -1, assume_exact(a), assume_exact(b), 1, high);
  EXPECT_EQ((residual[0, 0]), S{0});

  auto factors = lu_factor(b);
  EXPECT_THROW((void)lu_solve(factors, a), std::invalid_argument);
  auto result = lu_solve(factors, assume_exact(a));
  EXPECT_EQ(precision_of(result), high);
  EXPECT_EQ((result[0, 0]), expected);
  b[0, 0] = TypeParam::scalar(uni20::pi<mpreal>.at(high), -uni20::pi<mpreal>.at(high));
  a[0, 0] = S{1};
  gemm(out, 1, assume_exact(b), a, 0);
  EXPECT_EQ(precision_of(out), low);
  EXPECT_EQ((out[0, 0]), this->stored());
}

TYPED_TEST(StoredDigits, DeferredInputsAndCoefficients)
{
  using S = TestFixture::S;
  using M = TestFixture::M;
  async::DebugScheduler scheduler;
  async::ScopedScheduler scope(&scheduler);
  M unit(1, 1, high);
  unit[0, 0] = S{1};
  async::Async<M> b(unit), out(unit), a;
  async::Async<S> c(this->stored());
  auto view = assume_exact(assume_exact(a));
  auto coeff = assume_exact(assume_exact(c));
  EXPECT_EQ(&view.queue(), &a.queue());
  EXPECT_EQ(&coeff.queue(), &c.queue());
  assign_product(a, b, b, this->rational(), low);
  gemm(out, coeff, view, b, S{0});
  auto const expected = this->rational().at(high);
  EXPECT_EQ((out.get_wait(scheduler)[0, 0]), expected * expected);
  assign_product(out, view, b, assume_exact(S{1}));
  contract(out, S{0}, view, b, axes, coeff);
  EXPECT_EQ((out.get_wait(scheduler)[0, 0]), expected * expected);
  assign_product(out, async::conj(view), b, coeff);
  EXPECT_EQ((out.get_wait(scheduler)[0, 0]), uni20::conj(expected) * expected);

  async::Async<M> column;
  {
    M row(1, 2, low);
    row[0, 0] = S{1};
    row[0, 1] = this->stored();
    async::Async<M> input(std::move(row));
    assign_product(column, async::permute<1, 0>(async::conj(assume_exact(input))), b);
  }
  auto const& result = column.get_wait(scheduler);
  ASSERT_EQ(result.extent(0), 2);
  ASSERT_EQ(result.extent(1), 1);
  EXPECT_EQ(precision_of(result), high);
  EXPECT_EQ((result[0, 0]), S{1});
  EXPECT_EQ((result[1, 0]), uni20::conj(expected));

  async::Async<M> rejected(unit);
  gemm(rejected, S{1}, a, b, S{0});
  EXPECT_THROW((void)rejected.get_wait(scheduler), std::invalid_argument);
}

TEST(AssumeExact, NonfiniteValues)
{
  DenseMatrix<mpreal> a(1, 2, low);
  a[0, 0] = mpreal("inf", low);
  a[0, 1] = mpreal("nan", low);
  auto result = at_precision(assume_exact(a), high);
  EXPECT_TRUE(math::isinf(result[0, 0]));
  EXPECT_TRUE(math::isnan(result[0, 1]));
  auto z = assume_exact(complex<mpreal>(a[0, 0], a[0, 1])).at(high);
  EXPECT_TRUE(math::isinf(z.real()));
  EXPECT_TRUE(math::isnan(z.imag()));
}
#endif
} // namespace
