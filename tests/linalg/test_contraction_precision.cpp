#include "../numerics/precision_cases.hpp"
#include <uni20/async/debug_scheduler.hpp>
#include <uni20/async/tbb_scheduler.hpp>
#include <uni20/core/math.hpp>
#include <uni20/linalg/async/contract.hpp>
#include <uni20/linalg/async/matrix_product.hpp>
#include <uni20/linalg/dispatch_diagnostics.hpp>
#include <uni20/linalg/ops/gemv.hpp>
#include <uni20/linalg/ops/matrix_product.hpp>
#include <uni20/mdspan/diagonal_accessor.hpp>
#include <uni20/tensor/async.hpp>
#include <uni20/tensor/reshape.hpp>

#include <array>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

using namespace uni20;
using namespace uni20::test;

namespace
{
constexpr std::array<std::pair<std::size_t, std::size_t>, 1> matrix_axes{{{1, 0}}};

TEST(ContractionPrecisionCoverage, ConfiguredBackends)
{
  testing::Test::RecordProperty("native",
                                "double explicit-precision validation; native contractions covered by existing suites");
  testing::Test::RecordProperty("mpfr_mpc_direct_looped_async_128_256",
                                UNI20_HAS_MPLAPACK_MPREAL ? "supported: tiled CPU and explicit MPLAPACK GEMM"
                                                          : "unavailable: MPLAPACK MPFR disabled");
  testing::Test::RecordProperty("runtime_cpu_exact",
                                UNI20_HAS_MPREAL ? "supported: CPU reference" : "unavailable: MPFR scalar disabled");
  testing::Test::RecordProperty("runtime_cpu_finite_53_113_256", UNI20_HAS_MPREAL
                                                                     ? "supported: tiled and reference CPU kernels"
                                                                     : "unavailable: MPFR disabled");
}

TEST(ContractionPrecision, FixedResultRejectsIncompatiblePrecisionBeforeMutation)
{
  DenseMatrix<double> a(1, 1), b(1, 1), out(1, 1);
  a[0, 0] = 2;
  b[0, 0] = 3;
  out[0, 0] = 7;
  EXPECT_THROW(linalg::contract(out, 1., a, b, matrix_axes, 0., Precision::bits(128)), std::invalid_argument);
  EXPECT_EQ((out[0, 0]), 7);
  linalg::contract(out, 1., a, b, matrix_axes, 0., native_precision<double>());
  EXPECT_EQ((out[0, 0]), 6);
}

TEST(ContractionPrecision, MixedFixedInputsUseOutputArithmetic)
{
  DenseMatrix<float> a(1, 1);
  DenseMatrix<double> b(1, 1), out(1, 1);
  a[0, 0] = 1;
  b[0, 0] = 1 + numeric_limits<double>::epsilon();
  linalg::contract(out, 1., assume_exact(a), b, matrix_axes, 0.);
  EXPECT_EQ((out[0, 0]), (b[0, 0]));
  EXPECT_NE((out[0, 0]), 1.);
}

template <class Case> class ReferenceUnitBeta : public testing::Test {};
using UnitBetaCases = testing::Types<
#if UNI20_HAS_MPREAL
    PrecisionCase<PrecisionKind::mp128, false>, PrecisionCase<PrecisionKind::mp128, true>,
#endif
    PrecisionCase<PrecisionKind::float64, false>, PrecisionCase<PrecisionKind::float64, true>>;
TYPED_TEST_SUITE(ReferenceUnitBeta, UnitBetaCases);

TYPED_TEST(ReferenceUnitBeta, AddsToInfiniteOutputWithoutScalingIt)
{
  using C = TypeParam;
  using S = typename C::scalar_type;
  auto const p = C::precision();
  auto const inf = numeric_limits<typename C::real_type>::infinity(p);
  auto const one = C::scalar(1);
  auto const backend = linalg::CpuReferenceBackend{};
  auto a = C::matrix(2, 1), b = C::matrix(1, 1), c = C::matrix(2, 1), out = C::matrix(2, 1);
  Tensor<S, 1> x(1, p), y(2, p);
  Tensor<S, 3> left(2, 2, 2, p), right(2, 2, 1, p);
  constexpr std::array<std::pair<std::size_t, std::size_t>, 2> axes{{{1, 1}, {2, 0}}};
  b[0, 0] = x[0] = right[1, 0, 0] = one;
  for (index_type i = 0; i < 2; ++i)
    a[i, 0] = left[i, 0, 1] = C::scalar(2);
  c[0, 0] = y[0] = out[0, 0] = C::scalar(inf, C::real(5));
  c[1, 0] = y[1] = out[1, 0] = C::scalar(C::real(5), inf);

  linalg::gemm(backend, c, one, a, b, one);
  linalg::gemv(backend, y, one, a, x, one);
  linalg::contract(backend, out, one, left, right, axes, one);
  auto const first = C::scalar(inf, C::real(5));
  auto const second = C::scalar(C::real(7), inf);
  EXPECT_EQ((c[0, 0]), first);
  EXPECT_EQ((c[1, 0]), second);
  EXPECT_EQ(y[0], first);
  EXPECT_EQ(y[1], second);
  EXPECT_EQ((out[0, 0]), first);
  EXPECT_EQ((out[1, 0]), second);
}

TEST(ContractionPrecision, UnitBetaPreservesSignedZeroInTheOldOutput)
{
  using Z = complex<double>;
  DenseMatrix<Z> a(1, 1), b(1, 1), out(1, 1);
  a[0, 0] = Z{0, 1};
  b[0, 0] = Z{1};
  out[0, 0] = Z{-0.0, -1};
  linalg::gemm(linalg::CpuReferenceBackend{}, out, Z{-1}, a, b, Z{1});
  EXPECT_EQ((out[0, 0]), Z(-0.0, -2));
  EXPECT_TRUE(math::signbit(out[0, 0].real()));
}

TEST(ContractionPrecision, UnitBetaWithDiagonalInputsPreservesTheFiniteComponent)
{
  using Z = complex<double>;
  auto const inf = numeric_limits<double>::infinity();
  Tensor<Z, 1> entries(1);
  entries[0] = Z{2};
  auto span = make_diagonal_mdspan(dextents<index_type, 2>{1, 1}, std::as_const(entries).mdspan());
  MdspecTensorView<decltype(span), decltype(span), HostStorage> diagonal{span, span};
  DenseMatrix<Z> dense(1, 1), out(1, 1);
  dense[0, 0] = Z{3};
  auto const backend = linalg::CpuReferenceBackend{};
  out[0, 0] = Z{5, inf};
  linalg::contract(backend, out, Z{1}, diagonal, dense, matrix_axes, Z{1});
  EXPECT_EQ((out[0, 0]), Z(11, inf));
  out[0, 0] = Z{5, inf};
  linalg::contract(backend, out, Z{1}, diagonal, diagonal, matrix_axes, Z{1});
  EXPECT_EQ((out[0, 0]), Z(9, inf));

  Tensor<Z, 1> stored(1);
  stored[0] = Z{5, inf};
  auto write = make_diagonal_mdspan(span.extents(), stored.mdspan());
  auto read = make_diagonal_mdspan(span.extents(), std::as_const(stored).mdspan());
  MdspecTensorView<decltype(write), decltype(read), HostStorage> compressed{write, read};
  linalg::contract(backend, compressed, Z{1}, diagonal, diagonal, matrix_axes, Z{1});
  EXPECT_EQ(stored[0], Z(9, inf));
}

#if UNI20_HAS_MPREAL
TEST(ContractionPrecision, ComplexProductConvertsMarkedRealOnEitherSide)
{
  using Z = complex<mpreal>;
  auto const low = Precision::bits(64), p = Precision::bits(128);
  DenseMatrix<Z> factor(1, 1, p);
  factor[0, 0] = Z("5", "2", p);
  async::DebugScheduler scheduler;
  async::ScopedScheduler scope(&scheduler);
  for (bool mixed : {false, true})
  {
    SCOPED_TRACE(mixed);
    // With mixed precision the first output can be written before the narrow entry is read.
    DenseMatrix<mpreal> column(uninitialized, 2, 1), row(uninitialized, 1, 2);
    column[0, 0] = row[0, 0] = mpreal(2, mixed ? p : low);
    column[1, 0] = row[0, 1] = mpreal(3, low);
    DenseMatrix<Z> left(2, 1, p), right(1, 2, p);
    auto check = [&](auto const& l, auto const& r) {
      EXPECT_EQ((l[0, 0]), Z("10", "4", p));
      EXPECT_EQ((l[1, 0]), Z("15", "6", p));
      EXPECT_EQ((r[0, 0]), Z("10", "4", p));
      EXPECT_EQ((r[0, 1]), Z("15", "6", p));
    };
    linalg::contract(left, 1, assume_exact(column), factor, matrix_axes, 0);
    linalg::contract(right, 1, factor, assume_exact(row), matrix_axes, 0);
    check(left, right);

    async::Async<DenseMatrix<mpreal>> a(column), b(row);
    async::Async<DenseMatrix<Z>> z(factor), l(DenseMatrix<Z>(2, 1, p)), r(DenseMatrix<Z>(1, 2, p));
    linalg::contract(l, 1, assume_exact(a), z, matrix_axes, 0);
    linalg::contract(r, 1, z, assume_exact(b), matrix_axes, 0);
    check(l.get_wait(scheduler), r.get_wait(scheduler));
  }
}

TEST(ContractionPrecision, DiagonalWithMarkedDenseUsesStoredDigitsOnEitherSide)
{
  auto const low = Precision::bits(128), p = Precision::bits(256);
  Tensor<mpreal, 1> entries(2, p);
  entries[0] = mpreal(2, p);
  entries[1] = mpreal(3, p);
  auto span = make_diagonal_mdspan(dextents<index_type, 2>{2, 2}, std::as_const(entries).mdspan());
  MdspecTensorView<decltype(span), decltype(span), HostStorage> diagonal{
      span, span, uni20::detail::descriptor_precision_source(entries)};
  DenseMatrix<mpreal> a(2, 2, low), out(2, 2, p);
  a[0, 1] = mpreal(5, low);
  a[1, 0] = mpreal(7, low);
  auto check = [&](auto... selector) {
    linalg::contract(selector..., out, 1, diagonal, assume_exact(a), matrix_axes, 0, p);
    EXPECT_EQ((out[0, 1]), 10);
    EXPECT_EQ((out[1, 0]), 21);
    linalg::contract(selector..., out, 1, assume_exact(a), diagonal, matrix_axes, 0, p);
    EXPECT_EQ((out[0, 1]), 15);
    EXPECT_EQ((out[1, 0]), 14);
    linalg::contract(selector..., out, 1, assume_exact(diagonal), assume_exact(a), matrix_axes, 0, p);
    EXPECT_EQ((out[0, 1]), 10);
    EXPECT_EQ((out[1, 0]), 21);
  };
  check();
  check(linalg::CpuReferenceBackend{});
}

template <class S> class ProductCoefficients : public testing::Test {};
using RuntimeCoefficients = testing::Types<mpreal, complex<mpreal>>;
TYPED_TEST_SUITE(ProductCoefficients, RuntimeCoefficients);

TYPED_TEST(ProductCoefficients, ExactUnitBetaRequiresAnExactCoefficient)
{
  using S = TypeParam;
  auto const exact = Precision::exact();
  S const approximate_one(1, Precision::bits(53));
  S const initial{exact_rational("1/7")}, sum{exact_rational("10/21")};
  auto check = [&](char const* name, auto& out, S const& expected, auto update) {
    SCOPED_TRACE(name);
    out.data()[0] = initial;
    EXPECT_THROW(update(approximate_one), std::invalid_argument);
    out.data()[0] = initial;
    update(S{1});
    EXPECT_TRUE(out.data()[0].is_exact());
    EXPECT_EQ(out.data()[0], expected);
  };

  DenseMatrix<S> a(1, 1, exact), b(1, 1, exact), c(1, 1, exact);
  Tensor<S, 1> x(1, exact), y(1, exact);
  a[0, 0] = S{exact_rational("1/3")};
  b[0, 0] = x[0] = S{1};
  check("gemm", c, sum, [&](S const& beta) { linalg::gemm(c, 1, a, b, beta); });
  check("gemv", y, sum, [&](S const& beta) { linalg::gemv(y, 1, a, x, beta); });
  check("zero alpha", c, initial, [&](S const& beta) { linalg::gemm(c, 0, a, b, beta); });
  DenseMatrix<S> empty_left(1, 0, exact), empty_right(0, 1, exact);
  check("empty dot", c, initial, [&](S const& beta) { linalg::gemm(c, 1, empty_left, empty_right, beta); });

  Tensor<S, 3> left(1, 2, 2, exact), right(2, 2, 1, exact);
  left[0, 0, 1] = a[0, 0];
  right[1, 0, 0] = S{1};
  constexpr std::array<std::pair<std::size_t, std::size_t>, 2> axes{{{1, 1}, {2, 0}}};
  check("crossed axes", c, sum, [&](S const& beta) { linalg::contract(c, 1, left, right, axes, beta); });

  auto span = make_diagonal_mdspan(dextents<index_type, 2>{1, 1}, std::as_const(x).mdspan());
  MdspecTensorView<decltype(span), decltype(span), HostStorage> diagonal{span, span,
                                                                         uni20::detail::descriptor_precision_source(x)};
  check("one diagonal", c, sum, [&](S const& beta) { linalg::contract(c, 1, diagonal, a, matrix_axes, beta); });
  check("two diagonals", c, S{exact_rational("8/7")},
        [&](S const& beta) { linalg::contract(c, 1, diagonal, diagonal, matrix_axes, beta); });
}

TYPED_TEST(ProductCoefficients, RejectsNarrowCoefficientsBeforePreparingOutput)
{
  using S = TypeParam;
  using M = DenseMatrix<S>;
  auto const p = Precision::bits(256), low = Precision::bits(128);
  async::DebugScheduler scheduler;
  async::ScopedScheduler scope(&scheduler);

  enum class Call
  {
    GemmAlpha,
    GemmBeta,
    ContractAlpha,
    ContractBeta,
    Assign,
    Add
  };
  for (auto call : {Call::GemmAlpha, Call::GemmBeta, Call::ContractAlpha, Call::ContractBeta, Call::Assign, Call::Add})
  {
    SCOPED_TRACE(static_cast<int>(call));
    bool const beta = call == Call::GemmBeta || call == Call::ContractBeta;
    auto run = [&](S const& coefficient, bool scheduled, std::optional<Precision> request = {}) {
      SCOPED_TRACE(scheduled);
      auto const supplied = precision_of(coefficient);
      bool const reject = supplied == low;
      auto const initial = beta || call == Call::Add ? p : low;
      index_type const rows = call == Call::Assign ? 2 : 1;
      M a(1, 1, p), b(1, 1, p), out(rows, 1, initial);
      a[0, 0] = b[0, 0] = S{1};
      out[0, 0] = S{1};
      auto apply = [&](auto& y, auto const& lhs, auto const& rhs, auto const& c) {
        switch (call)
        {
          case Call::GemmAlpha:
            return linalg::gemm(y, c, lhs, rhs, S{0}, request);
          case Call::GemmBeta:
            return linalg::gemm(y, S{0}, lhs, rhs, c, request);
          case Call::ContractAlpha:
            return linalg::contract(y, c, lhs, rhs, matrix_axes, S{0}, request);
          case Call::ContractBeta:
            return linalg::contract(y, S{0}, lhs, rhs, matrix_axes, c, request);
          case Call::Assign:
            return linalg::assign_product(y, lhs, rhs, c, request);
          case Call::Add:
            return linalg::add_product(y, lhs, rhs, c, request);
        }
      };
      auto verify = [&](auto invoke, auto inspect) {
        try
        {
          invoke();
          ASSERT_FALSE(reject);
        }
        catch (std::invalid_argument const& error)
        {
          ASSERT_TRUE(reject) << error.what();
          std::string_view const message(error.what());
          EXPECT_TRUE(message.contains(beta ? "beta" : "alpha"));
          EXPECT_TRUE(message.contains("128"));
          EXPECT_TRUE(message.contains("256"));
          EXPECT_TRUE(message.contains("assume_exact"));
        }
        auto const& result = inspect();
        EXPECT_EQ(result.extent(0), reject ? rows : 1);
        EXPECT_EQ(result.default_precision(), reject ? initial : p);
        EXPECT_EQ((precision_of(result[0, 0])), reject ? initial : p);
        auto const expected = reject ? S{1} : coefficient.at(p) + S{call == Call::Add ? 1 : 0};
        EXPECT_EQ((result[0, 0]), expected);
      };
      if (scheduled)
      {
        async::Async<M> lhs(std::move(a)), rhs(std::move(b)), y(std::move(out));
        async::Async<S> c(coefficient);
        // A failed epoch rethrows on get_wait. Inspect the existing owner only
        // after the debug scheduler has finished the write.
        verify(
            [&] {
              apply(y, lhs, rhs, c);
              (void)y.get_wait(scheduler);
            },
            [&]() -> M const& { return y.unsafe_value_ref(); });
      }
      else
        verify([&] { apply(out, a, b, coefficient); }, [&]() -> M const& { return out; });
    };
    for (bool scheduled : {false, true})
    {
      for (auto bits : {128, 256, 384})
      {
        auto const value = uni20::pi<mpreal>.at(Precision::bits(bits));
        S const coefficient = [&] {
          if constexpr (Complex<S>)
            return S(value, -value);
          else
            return S(value);
        }();
        run(coefficient, scheduled);
        if (bits == 128) run(coefficient, scheduled, p);
      }
      run(S{exact_rational("1/3")}, scheduled);
    }
  }
}

TYPED_TEST(ProductCoefficients, CheckAllLogicalInputsBeforeChangingTheOutput)
{
  using S = TypeParam;
  using M = DenseMatrix<S>;
  auto const low = Precision::bits(64), p = Precision::bits(128), high = Precision::bits(256);
  M a(1, 2, p), b(uninitialized, 2, 1), out(2, 1, low);
  a[0, 0] = a[0, 1] = S{1};
  b[0, 0] = S(1, high);
  b[1, 0] = S(0, low);
  out[0, 0] = S{7};
  EXPECT_THROW((void)at_precision(b, p), std::invalid_argument);
  EXPECT_THROW(linalg::assign_product(out, a, b, S{1}, p), std::invalid_argument);
  auto unchanged = [&](M const& value) {
    EXPECT_EQ(value.extent(0), 2);
    EXPECT_EQ(value.default_precision(), low);
    EXPECT_EQ((value[0, 0]), S{7});
  };
  unchanged(out);
  M c(1, 1, low);
  c[0, 0] = S{3};
  EXPECT_THROW(linalg::contract(c, S{1}, a, b, matrix_axes, S{0}, p), std::invalid_argument);
  auto accepted = at_precision(assume_exact(b), p);
  EXPECT_THROW(linalg::gemm(c, 1, a, accepted, 1, p), std::invalid_argument);
  EXPECT_EQ(c.default_precision(), low);
  EXPECT_EQ((c[0, 0]), S{3});
  M wider(1, 1, high);
  wider[0, 0] = S{3};
  linalg::gemm(wider, 1, a, accepted, 1, p);
  EXPECT_EQ(wider.default_precision(), p);
  EXPECT_EQ((wider[0, 0]), S{4});

  async::DebugScheduler scheduler;
  async::ScopedScheduler scope(&scheduler);
  async::Async<M> lhs(std::move(a)), rhs(std::move(b)), y(std::move(out));
  linalg::assign_product(y, lhs, rhs, S{1}, p);
  EXPECT_THROW((void)y.get_wait(scheduler), std::invalid_argument);
  unchanged(y.unsafe_value_ref());
}

TYPED_TEST(ProductCoefficients, FiniteZerosAndEmptyProductsStillCheckPrecision)
{
  using S = TypeParam;
  auto const p = Precision::bits(256), low = Precision::bits(128);
  DenseMatrix<S> a(0, 1, p), b(1, 1, p), out(0, 1, low), left(1, 0, p);
  EXPECT_THROW(linalg::gemm(out, S{1}, a, b, S(0, low)), std::invalid_argument);
  EXPECT_EQ(out.default_precision(), low);
  EXPECT_THROW(linalg::contract(out, S(0, low), a, b, matrix_axes, S{0}), std::invalid_argument);
  EXPECT_EQ(out.default_precision(), low);
  EXPECT_THROW(linalg::gemm(b, S(0, low), left, a, S{0}), std::invalid_argument);
}

TEST(ContractionPrecision, ExactReferencePreservesRationals)
{
  auto check = []<class S>() {
    auto const exact = Precision::exact();
    DenseMatrix<S> a(1, 1, exact), b(1, 1, exact), out(uninitialized, 1, 1, exact);
    a[0, 0] = S{exact_rational("1/3")};
    b[0, 0] = S{exact_rational("3/7")};
    linalg::contract(linalg::CpuReferenceBackend{}, out, S{1}, a, b, matrix_axes, S{0});
    EXPECT_EQ((out[0, 0]), S{exact_rational("1/7")});
    EXPECT_TRUE((out[0, 0].is_exact()));
    EXPECT_EQ(out.default_precision(), exact);
  };
  check.operator()<mpreal>();
  check.operator()<complex<mpreal>>();
}

using ReferenceCases =
    testing::Types<ScalarPrecisionContext<mpreal, false, 53>, ScalarPrecisionContext<mpreal, true, 53>,
                   ScalarPrecisionContext<mpreal, false, 113>, ScalarPrecisionContext<mpreal, true, 113>,
                   ScalarPrecisionContext<mpreal, false, 256>, ScalarPrecisionContext<mpreal, true, 256>>;
template <class C> class ReferenceProduct : public testing::Test {};
TYPED_TEST_SUITE(ReferenceProduct, ReferenceCases);

TYPED_TEST(ReferenceProduct, ConvertsBeforeMultiplicationAndAccumulatesAtTheRequestedPrecision)
{
  using C = TypeParam;
  using S = typename C::scalar_type;
  auto const p = C::precision(), high = Precision::bits(C::digits() + 32), low = Precision::bits(32);
  auto const backend = linalg::CpuReferenceBackend{};
  DenseMatrix<S> a(1, 2, high), b(2, 1, p);
  auto const delta = assume_exact(C::power_of_two(-C::digits())).at(high);
  a[0, 0] = C::scalar(mpreal(1, high) + delta, mpreal(0, high));
  a[0, 1] = S{-1};
  b[0, 0] = b[1, 0] = S{1};

  // The first entry is halfway between 1 and its successor. Rounding
  // only the final answer would preserve delta instead of cancelling.
  DenseMatrix<S> assigned(2, 2, low);
  linalg::assign_product(backend, assigned, a, b, p);
  EXPECT_EQ(assigned.extent(0), 1);
  EXPECT_EQ(assigned.extent(1), 1);
  EXPECT_EQ((assigned[0, 0]), S{0});
  C::expect_precision(assigned[0, 0]);

  a[0, 0] = C::scalar(mpreal(1, high) + assume_exact(C::gap()).at(high), mpreal(2, high));
  a[0, 1] = assume_exact(C::scalar(-3, 1)).at(high);
  b[1, 0] = C::scalar(2, -3);
  auto const alpha = C::scalar(mpreal(1, high) + delta, mpreal(1, high));
  auto const old = assume_exact(C::scalar(3, 4)).at(high);
  S sum(p);
  for (int k = 0; k < 2; ++k)
    sum += uni20::conj(a[0, k].at(p)) * b[k, 0].at(p);
  for (auto const& beta : std::array{S{0}, S{1}, C::scalar(mpreal(1, high) + 3 * delta, mpreal(-2, high))})
  {
    auto const expected = beta.at(p) * old.at(p) + alpha.at(p) * sum;
    DenseMatrix<S> g(uninitialized, 1, 1, high), c(uninitialized, 1, 1, high);
    if (beta != S{0}) g[0, 0] = c[0, 0] = old;
    linalg::gemm(backend, g, alpha, conj(a), b, beta, p);
    linalg::contract(backend, c, alpha, conj(a), b, matrix_axes, beta, p);
    EXPECT_EQ((g[0, 0]), expected);
    EXPECT_EQ((c[0, 0]), expected);
    C::expect_precision(g[0, 0]);
    C::expect_precision(c[0, 0]);
  }
}

TYPED_TEST(ReferenceProduct, ZeroCoefficientsAndEmptyReductionSkipUnusedElements)
{
  using C = TypeParam;
  using S = typename C::scalar_type;
  auto const p = C::precision();
  auto const backend = linalg::CpuReferenceBackend{};
  for (int k : {0, 2})
  {
    DenseMatrix<S> a(uninitialized, 1, k, p), b(uninitialized, k, 1, p);
    S const alpha = k == 0 ? S{uninitialized} : S{0};
    for (int beta : {0, 1, 3})
    {
      DenseMatrix<S> g(uninitialized, 1, 1, p), c(uninitialized, 1, 1, p);
      if (beta != 0) g[0, 0] = c[0, 0] = S{2};
      linalg::gemm(backend, g, alpha, a, b, S{beta}, p);
      linalg::contract(backend, c, alpha, a, b, matrix_axes, S{beta}, p);
      EXPECT_EQ((g[0, 0]), S{2 * beta});
      EXPECT_EQ((c[0, 0]), S{2 * beta});
      C::expect_precision(g[0, 0]);
      C::expect_precision(c[0, 0]);
    }
  }
}

TYPED_TEST(ReferenceProduct, DefaultContractionIgnoresUnsetAlphaForEmptyReduction)
{
  using C = TypeParam;
  using S = typename C::scalar_type;
  auto const p = C::precision();
  DenseMatrix<S> a(uninitialized, 2, 0, p), b(uninitialized, 0, 2, p);
  for (int beta : {0, 1, 3})
  {
    DenseMatrix<S> c(uninitialized, 2, 2, p);
    if (beta != 0)
      for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
          c[i, j] = C::scalar(1 + i + 2 * j, i - j);

    linalg::contract(c, S{uninitialized}, a, b, matrix_axes, S{beta}, p);
    for (int i = 0; i < 2; ++i)
      for (int j = 0; j < 2; ++j)
      {
        EXPECT_EQ((c[i, j]), C::scalar(beta * (1 + i + 2 * j), beta * (i - j)));
        C::expect_precision(c[i, j]);
      }
  }
}

TYPED_TEST(ReferenceProduct, DefaultSelectorContractsCrossedAxes)
{
  using C = TypeParam;
  using S = typename C::scalar_type;
  auto const p = C::precision();
  using E = dextents<index_type, 4>;
  Tensor<S, 4> a(E(2, 3, 4, 5), p), b(E(5, 4, 2, 3), p), c(uninitialized, E(2, 3, 2, 3), p);
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 3; ++j)
      for (int k = 0; k < 4; ++k)
        for (int l = 0; l < 5; ++l)
        {
          a[i, j, k, l] = C::scalar(1 + i + 2 * j + 3 * k + 5 * l, j - k);
          b[l, k, i, j] = C::scalar(1 + l + 2 * k + 3 * i + 5 * j, l + i);
        }
  constexpr std::array<std::pair<std::size_t, std::size_t>, 2> axes{{{2, 1}, {3, 0}}};
  linalg::contract(c, S{1}, a, b, axes, S{0}, p);
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 3; ++j)
      for (int x = 0; x < 2; ++x)
        for (int y = 0; y < 3; ++y)
        {
          S expected(p);
          for (int k = 0; k < 4; ++k)
            for (int l = 0; l < 5; ++l)
              expected += a[i, j, k, l] * b[l, k, x, y];
          EXPECT_EQ((c[i, j, x, y]), expected);
          C::expect_precision(c[i, j, x, y]);
        }
}

template <class Case> class TiledProduct : public testing::Test {};
using ProductCases =
    testing::Types<PrecisionCase<PrecisionKind::mp256, false>, PrecisionCase<PrecisionKind::mp256, true>>;
TYPED_TEST_SUITE(TiledProduct, ProductCases);

TYPED_TEST(TiledProduct, MatricesMatchGemmAndWholeBatchesAtOneAndFourThreads)
{
  using namespace uni20::linalg;
  using C = TypeParam;
  using S = typename C::scalar_type;
  auto const p = C::precision();
  constexpr index_type n = 32;
  constexpr gemm_batch_op batch{.count = 4, .lhs_stride = 0, .rhs_stride = 0, .output_stride = n * n};
  DenseMatrix<S> a(n, n, p), b(n, n, p), expected(n, n, p);
  for (index_type j = 0; j < n; ++j)
    for (index_type i = 0; i < n; ++i)
    {
      a[i, j] = C::scalar(2 * i - j + 1, i + j) / S{17};
      b[i, j] = C::scalar(i + 3 * j - 2, i - j) / S{13};
    }
  auto const alpha = C::scalar(3, 1) / S{7};
  auto const beta = C::scalar(-2, 3) / S{11};
  for (int threads : {1, 4})
  {
    async::TbbScheduler scheduler(threads);
    async::ScopedScheduler scoped(&scheduler);
    DenseMatrix<S> product(n, n, p), result(n, n, p);
    std::vector<S> entries(batch.count * batch.output_stride, C::scalar(5, 2));
    std::fill_n(product.data(), n * n, C::scalar(5, 2));
    std::fill_n(result.data(), n * n, C::scalar(5, 2));
    gemm(product, alpha, a, b, beta);
    if (threads == 1) expected = product;
    contract(result, alpha, a, b, matrix_axes, beta);
    auto left = std::as_const(a).mdspan();
    auto right = std::as_const(b).mdspan();
    auto out = mdspan<S, dextents<index_type, 2>, layout_left>(entries.data(), n, n);
    dispatch_kernel(select_backend_for_storage<HostStorage>(batch), batch, out, alpha, left, right, beta, p);
    for (index_type i = 0; i < n * n; ++i)
    {
      ASSERT_EQ(product.data()[i], expected.data()[i]);
      ASSERT_EQ(result.data()[i], expected.data()[i]);
      for (std::size_t j = 0; j < batch.count; ++j)
        ASSERT_EQ(entries[j * batch.output_stride + i], expected.data()[i]);
    }
  }
}

TEST(ContractionPrecision, CrossedAxesConvertMarkedRealForComplexProducts)
{
  using Z = complex<mpreal>;
  auto const low = Precision::bits(64), p = Precision::bits(128);
  Tensor<mpreal, 3> a(2, 2, 2, low);
  Tensor<Z, 3> b(2, 2, 2, p);
  a[0, 0, 1] = mpreal(2, low);
  a[1, 1, 0] = mpreal(3, low);
  b[1, 0, 0] = Z("5", "2", p);
  b[0, 1, 1] = Z("7", "-1", p);
  constexpr std::array<std::pair<std::size_t, std::size_t>, 2> axes{{{1, 1}, {2, 0}}};
  DenseMatrix<Z> out(2, 2, p);
  linalg::contract(out, 1, assume_exact(a), b, axes, 0, p);
  EXPECT_EQ((out[0, 0]), Z("10", "4", p));
  EXPECT_EQ((out[1, 1]), Z("21", "-3", p));
  linalg::contract(out, 1, b, assume_exact(a), axes, 0, p);
  EXPECT_EQ((out[0, 0]), Z("21", "-3", p));
  EXPECT_EQ((out[1, 1]), Z("10", "4", p));
}

TEST(ContractionPrecision, CrossedComplexProductsBorrowMarkedFactorsAndRoundWiderInputs)
{
  using Z = complex<mpreal>;
  auto const low = Precision::bits(64), p = Precision::bits(128), wide = Precision::bits(256);
  Tensor<Z, 3> a(2, 2, 2, low), b(2, 2, 2, wide);
  a[0, 0, 1] = Z("2", "3", low);
  a[1, 1, 0] = Z("1", "-2", low);
  // The halfway input rounds to 5 at 128 bits. Without that rounding
  // the real part of the product would be one ulp above 4.
  b[1, 0, 0] = Z(mpreal(5, wide) + math::ldexp(mpreal(1, wide), -126), mpreal(2, wide));
  b[0, 1, 1] = Z("7", "-1", wide);
  constexpr std::array<std::pair<std::size_t, std::size_t>, 2> axes{{{1, 1}, {2, 0}}};
  DenseMatrix<Z> out(2, 2, p);
  auto check = [&](auto... selector) {
    linalg::contract(selector..., out, 1, assume_exact(a), b, axes, 0, p);
    EXPECT_EQ((out[0, 0]), Z("4", "19", p));
    EXPECT_EQ((out[1, 1]), Z("5", "-15", p));
    linalg::contract(selector..., out, 1, b, assume_exact(a), axes, 0, p);
    EXPECT_EQ((out[0, 0]), Z("5", "-15", p));
    EXPECT_EQ((out[1, 1]), Z("4", "19", p));
  };
  check();
  check(linalg::CpuTilingBackend{});
  check(linalg::CpuReferenceBackend{});
}

TEST(ContractionPrecision, CrossedComplexDotsKeepPositiveRealZero)
{
  using Z = complex<mpreal>;
  auto const p = Precision::bits(128);
  Tensor<Z, 3> a(1, 2, 2, p), b(2, 2, 1, p);
  a[0, 0, 0] = Z("0", "1", p);
  a[0, 1, 1] = Z("-1", "0", p);
  b[0, 0, 0] = Z("2", "0", p);
  constexpr std::array<std::pair<std::size_t, std::size_t>, 2> axes{{{1, 1}, {2, 0}}};
  DenseMatrix<Z> out(1, 1, p);
  linalg::contract(linalg::CpuTilingBackend{}, out, 1, a, b, axes, 0, p);
  EXPECT_EQ((out[0, 0]), Z("0", "2", p));
  EXPECT_FALSE(signbit(out[0, 0].real()));
}

TEST(ContractionPrecision, CrossedAxesKeepTheOrderOfEachRealDotAcrossTiles)
{
  using C = PrecisionCase<PrecisionKind::mp256, false>;
  auto const p = C::precision();
  constexpr index_type n = 16;
  Tensor<mpreal, 3> a(n, n, n, p), b(n, n, n, p);
  for (index_type i = 0; i < n * n * n; ++i)
  {
    a.data()[i] = C::real(i % 113 - 57) / 31;
    b.data()[i] = C::real(i % 53 - 25) / 17;
  }
  constexpr std::array<std::pair<std::size_t, std::size_t>, 2> axes{{{1, 1}, {2, 0}}};
  DenseMatrix<mpreal> expected(n, n, p);
  linalg::contract(linalg::CpuReferenceBackend{}, expected, 1, a, b, axes, 0);
  for (int threads : {1, 4})
  {
    async::TbbScheduler scheduler(threads);
    async::ScopedScheduler scoped(&scheduler);
    DenseMatrix<mpreal> out(uninitialized, n, n, p);
    linalg::dispatch_diagnostics::event selected;
    linalg::dispatch_diagnostics::scoped_sink capture([&](auto const& event) { selected = event; });
    linalg::contract(out, 1, a, b, axes, 0);
#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS
    EXPECT_EQ(selected.selected_backend(), linalg::CpuTilingBackend::name);
#endif
    for (index_type i = 0; i < n * n; ++i)
      ASSERT_EQ(out.data()[i], expected.data()[i]);
  }
}
#endif

#if UNI20_HAS_MPLAPACK_MPREAL
using Cases = testing::Types<PrecisionCase<PrecisionKind::mp128, false>, PrecisionCase<PrecisionKind::mp128, true>,
                             PrecisionCase<PrecisionKind::mp256, false>, PrecisionCase<PrecisionKind::mp256, true>>;
template <class C> class MpfrContraction : public PrecisionTest<C> {};
TYPED_TEST_SUITE(MpfrContraction, Cases);

struct DispatchCounts
{
    std::string_view expected;
    int products = 0, direct = 0, looped = 0;
    linalg::dispatch_diagnostics::scoped_sink sink{[this](auto const& event) {
      ASSERT_TRUE(event.succeeded());
      auto const backend = event.selected_backend();
      ASSERT_TRUE(backend);
      if (event.operation == "gemm")
      {
        EXPECT_EQ(*backend, expected);
        ++products;
      }
      else if (event.operation == "contract")
      {
        EXPECT_NE(*backend, "cpu_reference");
        direct += *backend == "direct_gemm_contraction";
        looped += *backend == "looped_gemm_contraction";
      }
    }};
};

TYPED_TEST(MpfrContraction, DirectGemmRetainsSubDoubleIncrementsAndIgnoresOldOutput)
{
  using C = TypeParam;
  using S = typename C::scalar_type;
  auto const p = C::precision();
  auto const gap = C::gap();
  S const input = C::scalar(C::real(1) + gap, gap);
  DenseMatrix<S> a(1, 1, p), b(1, 1, p), out(uninitialized, 1, 1, Precision::bits(32));
  a[0, 0] = input;
  b[0, 0] = C::scalar(1);
  DispatchCounts counts{C::is_complex ? "blas" : "cpu_tiling"};
  linalg::contract(out, S{1}, conj(a), b, matrix_axes, S{0});
  EXPECT_EQ((out[0, 0]), uni20::conj(input));
  C::expect_precision(S(out[0, 0]));
  EXPECT_EQ(out.default_precision(), p);
  EXPECT_EQ(counts.direct, UNI20_ENABLE_DISPATCH_DIAGNOSTICS ? 1 : 0);
  EXPECT_EQ(counts.products, UNI20_ENABLE_DISPATCH_DIAGNOSTICS ? 1 : 0);
}

TYPED_TEST(MpfrContraction, ExplicitPrecisionOnlyRoundsOrdinaryInputs)
{
  using C = TypeParam;
  using S = typename C::scalar_type;
  auto const p = C::precision(), q = Precision::bits(32);
  DenseMatrix<S> a(1, 1, p), b(1, 1, q), out(uninitialized, 1, 1, q);
  a[0, 0] = C::scalar(C::real(1) + C::gap(), C::real(0));
  b[0, 0] = S{1};
  EXPECT_THROW(linalg::contract(out, S{1}, a, b, matrix_axes, S{0}), std::invalid_argument);
  EXPECT_FALSE((out[0, 0].initialized()));
  DispatchCounts counts{"cpu_tiling"};
  EXPECT_THROW(linalg::contract(out, S{1}, a, b, matrix_axes, S{0}, p), std::invalid_argument);
  EXPECT_EQ(out.default_precision(), q);
  EXPECT_FALSE((out[0, 0].initialized()));
  linalg::contract(out, S{1}, a, assume_exact(b), matrix_axes, S{0}, p);
  EXPECT_EQ((out[0, 0]), (a[0, 0]));
  EXPECT_EQ(out.default_precision(), p);
  // An accumulating output is an input too, so without a request its precision must agree.
  auto const b_at_p = at_precision(assume_exact(b), p);
  DenseMatrix<S> low(1, 1, q);
  EXPECT_THROW(linalg::contract(low, S{1}, a, b_at_p, matrix_axes, S{1}), std::invalid_argument);
  // A view cannot change the precision of its tensor, so a view of `out`, now at p, is not an
  // output for an operation at q. Nothing is written.
  auto av = reshape_view(a, 1, 1), bv = reshape_view(b, 1, 1), ov = reshape_view(out, 1, 1);
  EXPECT_THROW(linalg::contract(ov, S{1}, av, bv, matrix_axes, S{0}, q), std::invalid_argument);
  EXPECT_EQ((out[0, 0]), (a[0, 0]));
  EXPECT_EQ(out.default_precision(), p);
  // A low explicit operation precision must round inputs, rather than computing
  // with their stored precision and merely relabeling the result.
  auto lv = reshape_view(low, 1, 1);
  linalg::contract(lv, S{1}, av, bv, matrix_axes, S{0}, q);
  EXPECT_EQ((low[0, 0]), S{1});
  EXPECT_EQ((low[0, 0].precision()), q);
  EXPECT_EQ(a.default_precision(), p);
  EXPECT_NE((a[0, 0]), S{1});
  EXPECT_EQ(counts.products, UNI20_ENABLE_DISPATCH_DIAGNOSTICS ? 2 : 0);
}

TYPED_TEST(MpfrContraction, LoopedGemmForwardsPrecisionAndBetaToEverySlice)
{
  using C = TypeParam;
  using S = typename C::scalar_type;
  auto const p = C::precision();
  using Strided = StridedTensor<S, 3>;
  Strided a(uninitialized, typename Strided::extents_type{2, 2, 3}, std::array<index_type, 3>{10, 3, 1});
  prepare_output(a, a.extents(), p); // Gives the unset tensor its precision.
  RowMajorTensor<S, 2> b(3, 2, p);
  RowMajorTensor<S, 3> out(2, 2, 2, p);
  for (index_type i = 0; i < 2; ++i)
    for (index_type j = 0; j < 2; ++j)
      for (index_type k = 0; k < 3; ++k)
        a[i, j, k] = C::scalar(C::real(1 + 7 * i + 3 * j + k) + C::gap(), C::gap());
  for (index_type k = 0; k < 3; ++k)
    for (index_type n = 0; n < 2; ++n)
      b[k, n] = C::scalar(1);
  for (auto& value : out.storage())
    value = C::scalar(5);
  constexpr std::array<std::pair<std::size_t, std::size_t>, 1> axes{{{2, 0}}};
  DispatchCounts counts{"blas"};
  auto normalized = linalg::make_contraction_axes<3, 2>(axes);
  linalg::contract(linalg::LoopedGemmContractionBackend{linalg::BlasBackend{}}, out, S{2}, a, b, normalized, S{3}, p);
  for (index_type i = 0; i < 2; ++i)
    for (index_type j = 0; j < 2; ++j)
      for (index_type n = 0; n < 2; ++n)
      {
        S const expected = C::scalar(C::real(27 + 42 * i + 18 * j) + 6 * C::gap(), 6 * C::gap());
        EXPECT_EQ((out[i, j, n]), expected);
        C::expect_precision(S(out[i, j, n]));
      }
  EXPECT_EQ(counts.looped, UNI20_ENABLE_DISPATCH_DIAGNOSTICS ? 1 : 0);
  EXPECT_EQ(counts.products, UNI20_ENABLE_DISPATCH_DIAGNOSTICS ? 2 : 0);

  counts.expected = "cpu_tiling";
  RowMajorTensor<S, 3> automatic(2, 2, 2, p);
  for (auto& value : automatic.storage())
    value = C::scalar(5);
  linalg::contract(automatic, S{2}, a, b, normalized, S{3}, p);
  EXPECT_EQ(counts.looped, UNI20_ENABLE_DISPATCH_DIAGNOSTICS ? 2 : 0);
  EXPECT_EQ(counts.products, UNI20_ENABLE_DISPATCH_DIAGNOSTICS ? 4 : 0);
  for (index_type i = 0; i < 8; ++i)
    EXPECT_EQ(automatic.data()[i], out.data()[i]);
}

TYPED_TEST(MpfrContraction, AsyncUsesPrecisionAfterAwaitingInputs)
{
  using C = TypeParam;
  using S = typename C::scalar_type;
  using Matrix = DenseMatrix<S>;
  auto const p = C::precision();
  async::DebugScheduler scheduler;
  async::ScopedScheduler scope(&scheduler);
  Matrix av(1, 1, p), bv(1, 1, p), ov(uninitialized, 1, 1, Precision::bits(32));
  av[0, 0] = C::scalar(C::real(1) + C::gap(), C::gap());
  S const expected = av[0, 0];
  bv[0, 0] = S{1};
  async::Async<Matrix> a, b, out(std::move(ov));
  auto producer_a = a.write();
  auto producer_b = b.write();
  DispatchCounts counts{"cpu_tiling"};
  linalg::contract(out, 1, a, b, matrix_axes, 0);
  // The input defaults do not exist when contract is scheduled.
  scheduler.schedule(
      [](async::WriteBuffer<Matrix> a, async::WriteBuffer<Matrix> b, Matrix av, Matrix bv) static -> async::AsyncTask {
        co_await a = std::move(av);
        co_await b = std::move(bv);
      }(std::move(producer_a), std::move(producer_b), std::move(av), std::move(bv)));
  auto const& result = out.get_wait(scheduler);
  EXPECT_EQ((result[0, 0]), expected);
  EXPECT_EQ(result.default_precision(), p);
  EXPECT_EQ(counts.products, UNI20_ENABLE_DISPATCH_DIAGNOSTICS ? 1 : 0);
  linalg::contract(out, 1, a, b, matrix_axes, 0, Precision::bits(32));
  auto const& rounded = out.get_wait(scheduler);
  EXPECT_EQ((rounded[0, 0]), scalar_at_precision<S>(expected, Precision::bits(32)));
  EXPECT_EQ(rounded.default_precision(), Precision::bits(32));
  EXPECT_EQ(counts.products, UNI20_ENABLE_DISPATCH_DIAGNOSTICS ? 2 : 0);
}
#endif
} // namespace
