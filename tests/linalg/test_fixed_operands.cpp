#include <gtest/gtest.h>
#include <uni20/async/debug_scheduler.hpp>
#include <uni20/core/math.hpp>
#include <uni20/linalg/async/contract.hpp>
#include <uni20/linalg/async/copy.hpp>
#include <uni20/linalg/async/matrix_product.hpp>
#include <uni20/linalg/async/transform.hpp>
#include <uni20/tensor/async.hpp>

namespace
{
using namespace uni20;
using namespace uni20::literals;

constexpr std::array<std::pair<std::size_t, std::size_t>, 1> axes{{{1, 0}}};

template <class S, class V>
concept CanRoundTo = requires(V const& value) { scalar_at_precision<S>(value, native_precision<S>()); };
template <class S, class V>
concept CanMakeLike = requires(S const& exemplar, V const& value) { scalar_like(exemplar, value); };
static_assert(!CanRoundTo<double, float> && !CanMakeLike<double, float>);
static_assert(!CanRoundTo<cdouble, cfloat> && !CanMakeLike<cdouble, cfloat>);
static_assert(CanRoundTo<float, double> && CanMakeLike<float, double>);
static_assert(CanRoundTo<double, AssumedExact<float>> && CanMakeLike<double, AssumedExact<float>>);
static_assert(CanRoundTo<double, decimal_literal> && CanMakeLike<double, decimal_literal>);

template <class M, class V>
concept CanFill = requires(M& out, V value) { uni20::fill(out, value); };
template <class M, class V>
concept CanGemm = requires(M& out, M& a, V value) { linalg::gemm(out, value, a, a, 0); };
template <class M, class V>
concept CanContract = requires(M& out, M& a, V value) { linalg::contract(out, 1, a, a, axes, value); };
template <class M, class A>
concept CanCopyFrom = requires(M& out, A& a) { uni20::copy(out, a); };
template <class M, class A>
concept CanMultiplyFrom = requires(M& out, A& a, M& b) { linalg::gemm(out, 1, a, b, 0); };
template <class M, class A>
concept CanContractFrom = requires(M& out, A& a, M& b) { linalg::contract(out, 1, b, a, axes, 0); };

template <class M, class A, class V>
concept CanAssignProduct = requires(M& out, A& a, M& b, V v) { linalg::assign_product(out, a, b, v); };
template <class M, class A, class V>
concept CanAddProduct = requires(M& out, A& a, M& b, V v) { linalg::add_product(out, b, a, v); };

template <class M, class A, class V, bool accepted> consteval bool check_inputs()
{
  using Marked = decltype(assume_exact(std::declval<A&>()));
  static_assert(CanFill<M, V> == accepted && CanGemm<M, V> == accepted && CanContract<M, V> == accepted);
  static_assert(CanCopyFrom<M, A> == accepted && CanMultiplyFrom<M, A> == accepted &&
                CanContractFrom<M, A> == accepted);
  static_assert(CanAssignProduct<M, A, int> == accepted && CanAddProduct<M, A, int> == accepted);
  static_assert(CanAssignProduct<M, M, V> == accepted && CanAddProduct<M, M, V> == accepted);
  static_assert(CanAssignProduct<M, Marked, AssumedExact<V>> && CanAddProduct<M, Marked, AssumedExact<V>>);
  static_assert(CanCopyFrom<M, Marked> && CanMultiplyFrom<M, Marked> && CanContractFrom<M, Marked>);
  static_assert(CanFill<M, int> && CanGemm<M, int> && CanContract<M, int>);
  static_assert(CanFill<M, decimal_literal> && CanGemm<M, decimal_literal> && CanContract<M, decimal_literal>);
  static_assert(CanFill<M, AssumedExact<V>> && CanGemm<M, AssumedExact<V>> && CanContract<M, AssumedExact<V>>);
  return true;
}
using Matrix = DenseMatrix<double>;
using NarrowMatrix = DenseMatrix<float>;
static_assert(check_inputs<Matrix, NarrowMatrix, float, false>());
static_assert(check_inputs<async::Async<Matrix>, async::Async<NarrowMatrix>, float, false>());
static_assert(check_inputs<DenseMatrix<cdouble>, DenseMatrix<cfloat>, cfloat, false>());
static_assert(!CanGemm<async::Async<Matrix>, async::Async<float>>);
static_assert(!CanFill<Matrix, cdouble> && !CanFill<Matrix, AssumedExact<cdouble>>);
static_assert(check_inputs<NarrowMatrix, Matrix, double, true>());
#if UNI20_HAS_FLOAT128
using WideMatrix = DenseMatrix<float128>;
static_assert(check_inputs<WideMatrix, Matrix, double, false>());

template <class S> consteval bool check_float128_source()
{
  using M = DenseMatrix<S>;
  static_assert(CanRoundTo<S, float128> && CanMakeLike<S, float128>);
  static_assert(CanRoundTo<S, AssumedExact<float128>> && CanMakeLike<S, AssumedExact<float128>>);
  return check_inputs<M, WideMatrix, float128, true>() &&
         check_inputs<async::Async<M>, async::Async<WideMatrix>, float128, true>();
}
static_assert(check_float128_source<float>());
static_assert(check_float128_source<double>());
#if UNI20_HAS_FLOAT80
static_assert(check_float128_source<float80>());
#endif

TEST(FixedOperands, RoundsBinary128CoefficientsAndMatrices)
{
  auto const x = float128(1) / 10;
  EXPECT_EQ(scalar_at_precision<float>(x, native_precision<float>()), 0.1f);
  EXPECT_EQ(scalar_like(0., assume_exact(x)), 0.1);
#if UNI20_HAS_FLOAT80
  EXPECT_EQ(scalar_like(float80{}, x), 0.1L);
#endif
  WideMatrix a(1, 1);
  Matrix out(1, 1);
  uni20::fill(a, 2);
  uni20::copy(out, a);
  EXPECT_EQ((out[0, 0]), 2.);
  linalg::gemm(out, x, a, a, 0);
  EXPECT_EQ((out[0, 0]), 0.4);
  linalg::assign_product(out, assume_exact(a), a, assume_exact(-x));
  EXPECT_EQ((out[0, 0]), -0.4);
  linalg::add_product(out, a, a, x);
  EXPECT_EQ((out[0, 0]), 0.);
  linalg::contract(out, x, a, assume_exact(a), axes, assume_exact(float128(0)));
  EXPECT_EQ((out[0, 0]), 0.4);

  async::DebugScheduler scheduler;
  async::ScopedScheduler scope(&scheduler);
  async::Async<WideMatrix> input(std::move(a));
  async::Async<Matrix> result(Matrix(1, 1));
  uni20::copy(result, input);
  EXPECT_EQ((result.get_wait(scheduler)[0, 0]), 2.);
  linalg::assign_product(result, input, input, x);
  EXPECT_EQ((result.get_wait(scheduler)[0, 0]), 0.4);
  linalg::add_product(result, assume_exact(input), input, assume_exact(x));
  EXPECT_EQ((result.get_wait(scheduler)[0, 0]), 0.8);
  linalg::contract(result, assume_exact(-x), input, input, axes, float128(0));
  EXPECT_EQ((result.get_wait(scheduler)[0, 0]), -0.4);
  uni20::fill(input, x);
  uni20::copy(result, assume_exact(input));
  EXPECT_EQ((result.get_wait(scheduler)[0, 0]), 0.1);
  linalg::gemm(result, x, input, assume_exact(input), 0);
  EXPECT_DOUBLE_EQ((result.get_wait(scheduler)[0, 0]), 0.001);
}
#endif

#if UNI20_HAS_MPREAL
TEST(FixedOperands, ChecksRuntimeTensorDigitsBeforeContractingIntoFixedOutput)
{
  DenseMatrix<mpreal> low(1, 1, Precision::bits(24)), high(1, 1, Precision::bits(128));
  low[0, 0] = mpreal("0.1", Precision::bits(24));
  high[0, 0] = mpreal("0.1", Precision::bits(128));
  Matrix a(1, 1), out(1, 1);
  uni20::fill(a, 2);
  uni20::fill(out, 7);
  EXPECT_THROW(linalg::contract(out, 1, low, a, axes, 0), std::invalid_argument);
  EXPECT_THROW(linalg::contract(out, 1, a, low, axes, 0), std::invalid_argument);
  DenseMatrix<mpreal> undeclared(uninitialized, 1, 1);
  undeclared[0, 0] = numeric_limits<mpreal>::infinity(Precision::bits(24));
  EXPECT_THROW(linalg::contract(out, 1, undeclared, a, axes, 0), std::invalid_argument);
  EXPECT_EQ((out[0, 0]), 7.);
  linalg::contract(out, 1, high, a, axes, 0);
  EXPECT_EQ((out[0, 0]), 0.2);
  linalg::contract(out, 1, a, assume_exact(low), axes, 0);
  EXPECT_EQ((out[0, 0]), 2. * 0.1f);

  async::DebugScheduler scheduler;
  async::ScopedScheduler scope(&scheduler);
  async::Async<DenseMatrix<mpreal>> x(std::move(low));
  async::Async<Matrix> y(std::move(a)), rejected(Matrix(1, 1)), accepted(Matrix(1, 1));
  linalg::contract(rejected, 1, y, x, axes, 0);
  EXPECT_THROW((void)rejected.get_wait(scheduler), std::invalid_argument);
  linalg::contract(accepted, 1, assume_exact(x), y, axes, 0);
  EXPECT_EQ((accepted.get_wait(scheduler)[0, 0]), 2. * 0.1f);
}

TEST(FixedOperands, ChecksRuntimeDigitsBeforeChangingFixedOutput)
{
  mpreal const low("0.1", Precision::bits(24));
  mpreal const equal("0.1", native_precision<double>());
  mpreal const high("0.1", Precision::bits(128));
  Matrix out(1, 1);
  uni20::fill(out, 7);
  EXPECT_THROW(uni20::fill(out, low), std::invalid_argument);
  auto const nan = numeric_limits<mpreal>::quiet_NaN(low.precision());
  EXPECT_THROW(uni20::fill(out, nan), std::invalid_argument);
  EXPECT_EQ((out[0, 0]), 7.);
  uni20::fill(out, assume_exact(low));
  EXPECT_EQ((out[0, 0]), static_cast<double>(0.1f));
  uni20::fill(out, equal);
  EXPECT_EQ((out[0, 0]), 0.1);

  Matrix a(1, 1);
  uni20::fill(a, 2);
  EXPECT_THROW(linalg::gemm(out, low, a, a, 0), std::invalid_argument);
  EXPECT_THROW(linalg::gemm(out, numeric_limits<mpreal>::infinity(low.precision()), a, a, 0), std::invalid_argument);
  EXPECT_EQ((out[0, 0]), 0.1);
  linalg::gemm(out, high, a, a, 0);
  EXPECT_EQ((out[0, 0]), 0.4);

  async::DebugScheduler scheduler;
  async::ScopedScheduler scope(&scheduler);
  async::Async<Matrix> result(std::move(out));
  EXPECT_THROW(uni20::fill(result, low), std::invalid_argument);
  EXPECT_THROW(uni20::fill(result, nan), std::invalid_argument);
  EXPECT_EQ((result.get_wait(scheduler)[0, 0]), 0.4);
  uni20::fill(result, high);
  EXPECT_EQ((result.get_wait(scheduler)[0, 0]), 0.1);
  uni20::fill(result, assume_exact(low));
  EXPECT_EQ((result.get_wait(scheduler)[0, 0]), static_cast<double>(0.1f));
}
#endif

#if UNI20_BACKEND_BLAS
TEST(FixedOperands, MarkedReadsKeepBlasDispatch)
{
  // These selectors cannot fall back to a reference loop.
  auto const blas = linalg::BlasBackend{};
  auto const direct = linalg::DirectGemmContractionBackend{blas};
  Matrix a(2, 2), b(2, 2), out(2, 2);
  a[0, 1] = 2.;
  b[1, 0] = 3.;
  linalg::gemm(blas, out, 1, assume_exact(a), assume_exact(b), 0);
  EXPECT_EQ((out[0, 0]), 6.);
  linalg::assign_product(blas, out, assume_exact(a), assume_exact(b), 2);
  EXPECT_EQ((out[0, 0]), 12.);
  linalg::contract(direct, out, -1, assume_exact(a), assume_exact(b), axes, 0);
  EXPECT_EQ((out[0, 0]), -6.);
#if UNI20_EXACT_DMATCOPY_N
  uni20::copy(blas, out, assume_exact(a));
  EXPECT_EQ((out[0, 1]), 2.);
#endif

  async::DebugScheduler scheduler;
  async::ScopedScheduler scope(&scheduler);
  async::Async<Matrix> x(std::move(a)), y(std::move(b)), result(Matrix(2, 2));
  linalg::gemm(blas, result, 1, assume_exact(x), assume_exact(y), 0);
  EXPECT_EQ((result.get_wait(scheduler)[0, 0]), 6.);
  linalg::assign_product(blas, result, assume_exact(x), assume_exact(y), 2);
  EXPECT_EQ((result.get_wait(scheduler)[0, 0]), 12.);
  linalg::contract(direct, result, -1, assume_exact(x), assume_exact(y), axes, 0);
  EXPECT_EQ((result.get_wait(scheduler)[0, 0]), -6.);
#if UNI20_EXACT_DMATCOPY_N
  uni20::copy(blas, result, assume_exact(x));
  EXPECT_EQ((result.get_wait(scheduler)[0, 1]), 2.);
#endif
}

TEST(FixedOperands, StrippingTheMarkRetainsPermutationAndConjugation)
{
  DenseMatrix<cdouble> a(2, 2), b(2, 2), out(2, 2);
  a[1, 0] = cdouble(2., 3.);
  b[1, 1] = 1.;
  auto const lhs = permute<1, 0>(conj(assume_exact(a)));
  linalg::gemm(linalg::BlasBackend{}, out, 1, lhs, b, 0);
  EXPECT_EQ((out[0, 1]), cdouble(2., -3.));
  auto const marked = assume_exact(conj(a));
  linalg::gemm(linalg::BlasBackend{}, out, -1, permute<1, 0>(marked), b, 0);
  EXPECT_EQ((out[0, 1]), cdouble(-2., 3.));
}
#endif

TEST(FixedOperands, AcceptsStoredInputsAndRoundsWiderOperands)
{
  NarrowMatrix a(1, 1);
  Matrix b(1, 1), out(1, 1);
  uni20::fill(a, 2);
  uni20::fill(b, -0.1_mp);
  uni20::copy(out, assume_exact(a));
  EXPECT_EQ((out[0, 0]), 2.);
  linalg::gemm(out, assume_exact(0.5f), assume_exact(a), b, 0);
  EXPECT_EQ((out[0, 0]), -0.1);
  linalg::contract(out, -0.5_mp, b, assume_exact(a), axes, 0);
  EXPECT_EQ((out[0, 0]), 0.1);
  uni20::fill(out, assume_exact(0.5f));
  EXPECT_EQ((out[0, 0]), 0.5);
  uni20::copy(a, b);
  EXPECT_EQ((a[0, 0]), -0.1f);
  b[0, 0] = 1. + 0x1p-24;
  linalg::gemm(a, 1, b, b, 0);
  EXPECT_EQ((a[0, 0]), 1.f);
#if UNI20_HAS_FLOAT128
  DenseMatrix<float128> wide(1, 1);
  uni20::fill(wide, 0.1_mp);
  EXPECT_TRUE((wide[0, 0] == float128(1) / 10));
  EXPECT_TRUE((wide[0, 0] != float128(0.1)));
#endif
}

TEST(FixedOperands, AsyncRetainsTheMarkThroughReadEpochs)
{
  async::DebugScheduler scheduler;
  async::ScopedScheduler scope(&scheduler);
  async::Async<NarrowMatrix> a(NarrowMatrix(1, 1));
  async::Async<Matrix> b(Matrix(1, 1)), out(Matrix(1, 1));
  uni20::fill(a, 2);
  uni20::fill(b, -0.1_mp);
  uni20::copy(out, assume_exact(a));
  EXPECT_EQ((out.get_wait(scheduler)[0, 0]), 2.);
  linalg::gemm(out, assume_exact(0.5f), assume_exact(a), b, 0);
  EXPECT_EQ((out.get_wait(scheduler)[0, 0]), -0.1);
  linalg::contract(out, -0.5_mp, b, assume_exact(a), axes, 0);
  EXPECT_EQ((out.get_wait(scheduler)[0, 0]), 0.1);
}
} // namespace
