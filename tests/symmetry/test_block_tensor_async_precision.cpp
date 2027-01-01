#include "../numerics/precision_cases.hpp"
#include <uni20/symmetry/block_tensor_contract.hpp>
#include <uni20/symmetry/block_tensor_linear.hpp>

using namespace uni20;
using namespace uni20::symmetry;
using namespace uni20::test;

namespace
{
template <class S, class Storage = PackedSparseBlockStorage<>>
using Matrix = BlockTensor<S, Codomain<BlockSpace>, Domain<BlockSpace>, Storage>;

struct Spaces
{
    Symmetry sym{"N:U(1)"};
    QNum q0 = QNum::identity(sym);
    BlockSpace one{sym, {{q0, 1}}, "one"};
    BlockSpace two{sym, {{q0, 1}, {make_qnum(sym, {{"N", 1}}), 1}}, "two"};
    BlockKey<2> k00{{0, 0}}, k11{{1, 1}};
};

template <class S> using Deferred = Matrix<S, AsyncSeparateSparseBlockStorage<>>;

template <class A, class B>
concept CanContract = requires(A const& a, B const& b) { contract(a, b); };
template <class Out, class A, class B>
concept CanAssignProduct = requires(Out& out, A const& a, B const& b) { contract(out, a, b); };
template <class A>
concept CanWiden = requires(A const& a) { at_precision<double>(a); };

static_assert(!CanContract<Deferred<float>, Deferred<double>>);
static_assert(!CanAssignProduct<Deferred<double>, Deferred<float>, Deferred<double>>);
static_assert(!CanWiden<Deferred<float>>);

template <class T> async::AsyncTask publish(async::WriteBuffer<T> output, T value)
{
  co_await output = std::move(value);
}

TEST(AsyncBlockPrecision, PendingWriterAndFixedOutput)
{
  Spaces g;
  auto c = Codomain{g.one};
  auto d = Domain{g.one};
  Deferred<float> a(uninitialized, g.sym, c, d, {g.k00});
  Deferred<double> b(g.sym, c, d, {g.k00});
  Matrix<float> x(g.sym, c, d, {g.k00});
  Matrix<double> y(g.sym, c, d, {g.k00});
  x.block(g.k00)[0, 0] = 3;
  b.async_block(g.k00).unsafe_value_ref()[0, 0] = y.block(g.k00)[0, 0] = 1. + 0x1p-24;
  async::DebugScheduler scheduler;
  async::ScopedScheduler scoped(&scheduler);
  auto writer = a.async_block(g.k00).write();
  auto marked = assume_exact(a);
  static_assert(AsyncBlockTensorView<decltype(marked)> && !MutableBlockTensorView<decltype(marked)>);
  EXPECT_EQ(&marked.async_block(g.k00).queue(), &a.async_block(g.k00).queue());
  auto wide = at_precision<double>(marked);
  EXPECT_EQ(wide.stored_block_count(), 1u);
  EXPECT_EQ(wide.codomain(), c);
  EXPECT_EQ(wide.domain(), d);
  auto promoted = contract(marked, b);
  auto narrowed = contract(a, at_precision<float>(b));
  Deferred<float> narrow(g.sym, c, d, {g.k00});
  Deferred<double> fixed(g.sym, c, d, {g.k00});
  contract(fixed, assume_exact(a), b);
  contract(narrow, a, b);
  DenseMatrix<float> first(1, 1);
  first[0, 0] = 3;
  scheduler.schedule(publish(std::move(writer), std::move(first)));
  auto expected = contract(assume_exact(x), y);
  auto rounded = contract(x, at_precision<float>(y));
  EXPECT_EQ((wide.async_block(g.k00).get_wait(scheduler)[0, 0]), 3.);
  EXPECT_EQ((promoted.async_block(g.k00).get_wait(scheduler)[0, 0]), (expected.block(g.k00)[0, 0]));
  EXPECT_EQ((fixed.async_block(g.k00).get_wait(scheduler)[0, 0]), (expected.block(g.k00)[0, 0]));
  EXPECT_EQ((narrowed.async_block(g.k00).get_wait(scheduler)[0, 0]), (rounded.block(g.k00)[0, 0]));
  EXPECT_EQ((narrow.async_block(g.k00).get_wait(scheduler)[0, 0]), (rounded.block(g.k00)[0, 0]));
}

template <class A, class B>
concept CanAdd = requires(A const& a, B const& b) { add(a, b); };
static_assert(!CanAdd<Deferred<float>, Deferred<double>>);

TEST(AsyncBlockPrecision, LinearOperationsReadAtOutputPrecision)
{
  Spaces g;
  auto c = Codomain{g.two};
  auto d = Domain{g.two};
  Deferred<float> a(g.sym, c, d, {g.k00, g.k11});
  Deferred<double> b(g.sym, c, d, {g.k00});
  Matrix<float> x(g.sym, c, d, {g.k00, g.k11});
  Matrix<double> y(g.sym, c, d, {g.k00});
  a.async_block(g.k00).unsafe_value_ref()[0, 0] = x.block(g.k00)[0, 0] = -1;
  a.async_block(g.k11).unsafe_value_ref()[0, 0] = x.block(g.k11)[0, 0] = 3;
  b.async_block(g.k00).unsafe_value_ref()[0, 0] = y.block(g.k00)[0, 0] = 1. + 0x1p-40;
  async::DebugScheduler scheduler;
  async::ScopedScheduler scoped(&scheduler);
  auto sum = add(assume_exact(a), b);
  auto expected = add(assume_exact(x), y);
  EXPECT_EQ((sum.async_block(g.k00).get_wait(scheduler)[0, 0]), (expected.block(g.k00)[0, 0]));
  EXPECT_EQ((sum.async_block(g.k11).get_wait(scheduler)[0, 0]), (expected.block(g.k11)[0, 0]));
  EXPECT_EQ(inner_product_host(assume_exact(a), b), inner_product_host(assume_exact(x), y));
  copy(sum, assume_exact(a));
  axpy(sum, 2., assume_exact(a));
  add_inplace(sum, assume_exact(sum));
  EXPECT_EQ((sum.async_block(g.k11).get_wait(scheduler)[0, 0]), 18.);
  add_inplace(a, b);
  add_inplace(x, y);
  EXPECT_EQ((a.async_block(g.k00).get_wait(scheduler)[0, 0]), (x.block(g.k00)[0, 0]));
  EXPECT_THROW(contract(b, assume_exact(b), b), std::invalid_argument);
}

TEST(AsyncBlockPrecision, ComplexComponentsAndConjugateLinearReduction)
{
  Spaces g;
  auto c = Codomain{g.one};
  auto d = Domain{g.one};
  Deferred<complex<float>> a(g.sym, c, d, {g.k00});
  Deferred<double> b(g.sym, c, d, {g.k00});
  Matrix<complex<float>> x(g.sym, c, d, {g.k00});
  Matrix<double> y(g.sym, c, d, {g.k00});
  a.async_block(g.k00).unsafe_value_ref()[0, 0] = x.block(g.k00)[0, 0] = complex<float>{1, 3};
  b.async_block(g.k00).unsafe_value_ref()[0, 0] = y.block(g.k00)[0, 0] = 1. + 0x1p-40;
  async::DebugScheduler scheduler;
  async::ScopedScheduler scoped(&scheduler);
  auto product = contract(assume_exact(a), b);
  auto expected = contract(assume_exact(x), y);
  EXPECT_EQ((product.async_block(g.k00).get_wait(scheduler)[0, 0]), (expected.block(g.k00)[0, 0]));
  EXPECT_EQ(inner_product_host(assume_exact(a), b), inner_product_host(assume_exact(x), y));
}

#if UNI20_HAS_MPREAL
TEST(AsyncBlockPrecision, RejectMetadataAtSubmissionAndValuesAtRead)
{
  Spaces g;
  auto c = Codomain{g.one};
  auto d = Domain{g.one};
  auto const p = Precision::bits(128), q = Precision::bits(256);
  Deferred<mpreal> empty(g.sym, c, d, {}, p);
  Deferred<mpreal> target(g.sym, c, d, {}, q);
  async::DebugScheduler scheduler;
  async::ScopedScheduler scoped(&scheduler);
  EXPECT_THROW((void)at_precision(empty, q), std::invalid_argument);
  EXPECT_THROW((void)contract(empty, target), std::invalid_argument);
  EXPECT_THROW((void)contract(empty, target, q), std::invalid_argument);
  EXPECT_THROW((void)add(empty, target), std::invalid_argument);
  EXPECT_THROW((void)add(assume_exact(empty), assume_exact(target)), std::invalid_argument);
  EXPECT_THROW(copy(target, empty), std::invalid_argument);
  auto raised = at_precision(assume_exact(empty), q);
  EXPECT_EQ(raised.stored_block_count(), 0u);
  EXPECT_EQ(precision_of(raised), q);
  EXPECT_EQ(precision_of(contract(assume_exact(empty), target)), q);
  EXPECT_EQ(precision_of(norm(assume_exact(empty))), p);

  Deferred<mpreal> unknown(uninitialized, g.sym, c, d, {g.k00});
  unknown.async_block(g.k00).unsafe_value_ref()[0, 0] = mpreal("1/3", p);
  auto rejected = at_precision(unknown, q);
  EXPECT_THROW((void)rejected.async_block(g.k00).get_wait(scheduler), std::invalid_argument);
}

TEST(AsyncBlockPrecision, RuntimeRoundingAndExactSource)
{
  Spaces g;
  auto c = Codomain{g.one};
  auto d = Domain{g.one};
  auto const p = Precision::bits(128), q = Precision::bits(256);
  Deferred<mpreal> exact(g.sym, c, d, {g.k00}, Precision::exact());
  Matrix<mpreal> host(g.sym, c, d, {g.k00}, Precision::exact());
  exact.async_block(g.k00).unsafe_value_ref()[0, 0] = mpreal{exact_rational("1/3")};
  host.block(g.k00)[0, 0] = mpreal{exact_rational("1/3")};
  async::DebugScheduler scheduler;
  async::ScopedScheduler scoped(&scheduler);
  auto wide = at_precision(exact, q);
  auto equal = at_precision(wide, q);
  auto narrow = at_precision(equal, p);
  auto marked = assume_exact(narrow);
  auto sum = add(marked, wide);
  auto host_wide = at_precision(host, q);
  auto host_narrow = at_precision(host_wide, p);
  auto host_sum = add(assume_exact(host_narrow), host_wide);
  EXPECT_EQ(precision_of(sum), q);
  EXPECT_EQ((sum.async_block(g.k00).get_wait(scheduler)[0, 0]), (host_sum.block(g.k00)[0, 0]));
  EXPECT_EQ((narrow.async_block(g.k00).get_wait(scheduler)[0, 0].precision()), p);
  EXPECT_EQ(inner_product_host(marked, wide), inner_product_host(assume_exact(host_narrow), host_wide));
#if UNI20_HAS_MPLAPACK_MPREAL
  auto product = contract(marked, wide);
  auto host_product = contract(at_precision(assume_exact(host_narrow), q), host_wide);
  EXPECT_EQ(precision_of(product), q);
  EXPECT_EQ((product.async_block(g.k00).get_wait(scheduler)[0, 0]), (host_product.block(g.k00)[0, 0]));
#endif
}

TEST(AsyncBlockPrecision, EnergyRetainsTheLowProductBit)
{
  Spaces g;
  auto const p = Precision::bits(256);
  Deferred<double> a(g.sym, Codomain{g.one}, Domain{g.one}, {g.k00});
  Matrix<double> x(g.sym, Codomain{g.one}, Domain{g.one}, {g.k00});
  a.async_block(g.k00).unsafe_value_ref()[0, 0] = x.block(g.k00)[0, 0] = 1. + 0x1p-40;
  async::DebugScheduler scheduler;
  async::ScopedScheduler scoped(&scheduler);
  auto state = at_precision<mpreal>(assume_exact(a), p);
  auto reference = at_precision<mpreal>(assume_exact(x), p);
  auto energy = inner_product_host(state, state);
  EXPECT_EQ(energy.precision(), p);
  EXPECT_EQ(energy, inner_product_host(reference, reference));
  EXPECT_EQ(energy - 1 - ldexp(mpreal(1, p), -39), ldexp(mpreal(1, p), -80));
}
#endif
} // namespace
