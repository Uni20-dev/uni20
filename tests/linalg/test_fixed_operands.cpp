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

template <class M, class Narrow, class V> consteval bool check_inputs()
{
  using Marked = decltype(assume_exact(std::declval<Narrow&>()));
  static_assert(!CanFill<M, V> && !CanGemm<M, V> && !CanContract<M, V>);
  static_assert(!CanCopyFrom<M, Narrow> && !CanMultiplyFrom<M, Narrow> && !CanContractFrom<M, Narrow>);
  static_assert(CanCopyFrom<M, Marked> && CanMultiplyFrom<M, Marked> && CanContractFrom<M, Marked>);
  static_assert(CanFill<M, int> && CanGemm<M, int> && CanContract<M, int>);
  static_assert(CanFill<M, decimal_literal> && CanGemm<M, decimal_literal> && CanContract<M, decimal_literal>);
  static_assert(CanFill<M, AssumedExact<V>> && CanGemm<M, AssumedExact<V>> && CanContract<M, AssumedExact<V>>);
  return true;
}
using Matrix = DenseMatrix<double>;
using NarrowMatrix = DenseMatrix<float>;
static_assert(check_inputs<Matrix, NarrowMatrix, float>());
static_assert(check_inputs<async::Async<Matrix>, async::Async<NarrowMatrix>, float>());
static_assert(check_inputs<DenseMatrix<cdouble>, DenseMatrix<cfloat>, cfloat>());
static_assert(!CanGemm<async::Async<Matrix>, async::Async<float>>);
static_assert(CanCopyFrom<NarrowMatrix, Matrix> && CanMultiplyFrom<NarrowMatrix, Matrix> &&
              CanContractFrom<NarrowMatrix, Matrix>);
#if UNI20_HAS_FLOAT128
static_assert(check_inputs<DenseMatrix<float128>, Matrix, double>());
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
