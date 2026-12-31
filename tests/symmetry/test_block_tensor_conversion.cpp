#include <gtest/gtest.h>
#include <uni20/symmetry/block_tensor_adjoint.hpp>
#include <uni20/symmetry/block_tensor_contract.hpp>
#include <uni20/symmetry/block_tensor_linear.hpp>
#include <uni20/symmetry/block_tensor_permute.hpp>

using namespace uni20;
using namespace uni20::symmetry;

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

template <class T, class U>
concept CanContract = requires(T const& a, U const& b) { contract(a, b); };
template <class O, class T, class U>
concept CanWriteContract = requires(O& out, T const& a, U const& b) { contract(out, a, b); };
template <class S, class T>
concept CanConvert = requires(T const& a) { at_precision<S>(a); };
template <class T>
concept CanMarkTemporary = requires { assume_exact(std::declval<T>()); };

static_assert(!CanContract<Matrix<float>, Matrix<double>>);
static_assert(!CanWriteContract<Matrix<double>, Matrix<float>, Matrix<double>>);
static_assert(!CanConvert<double, DenseMatrix<float>>);
static_assert(!CanConvert<double, Matrix<float>>);
static_assert(!CanConvert<double, DenseMatrix<complex<double>>>);
static_assert(!CanConvert<double, Matrix<complex<double>>>);
static_assert(!CanMarkTemporary<Matrix<float>>);

template <class L, class R>
concept CanInner = requires(L const& a, R const& b) { inner_product(a, b); };
template <class L, class R>
concept CanAdd = requires(L const& a, R const& b) { add(a, b); };
template <class L, class R>
concept CanAxpy = requires(L& a, R const& b) { axpy(a, 1, b); };
static_assert(!CanInner<Matrix<float>, Matrix<double>>);
static_assert(!CanAdd<Matrix<double>, Matrix<float>>);
static_assert(!CanAxpy<Matrix<double>, Matrix<float>>);

TEST(BlockTensorConversion, MixedLinearOperations)
{
  Spaces g;
  Matrix<float> a(g.sym, Codomain{g.one}, Domain{g.one}, {g.k00});
  Matrix<double> b(g.sym, Codomain{g.one}, Domain{g.one}, {g.k00});
  a.block(g.k00)[0, 0] = 3;
  b.block(g.k00)[0, 0] = 1. + 0x1p-40;
  auto sum = add(assume_exact(a), b);
  static_assert(std::same_as<decltype(sum), Matrix<double>>);
  EXPECT_EQ((sum.block(g.k00)[0, 0]), 4. + 0x1p-40);
  EXPECT_EQ(inner_product(assume_exact(a), b)[], 3. + 3 * 0x1p-40);
  EXPECT_EQ(inner_product_host(b, assume_exact(a)), 3. + 3 * 0x1p-40);
  copy(sum, assume_exact(a));
  EXPECT_EQ((sum.block(g.k00)[0, 0]), 3.);
  assign_scale(a, 2, b);
  EXPECT_EQ((a.block(g.k00)[0, 0]), 2);
  add_inplace(a, b);
  axpy(sum, 2, assume_exact(a));
  EXPECT_EQ((sum.block(g.k00)[0, 0]), 9.);
  add(a, b, sum);
  EXPECT_EQ((a.block(g.k00)[0, 0]), 10);
}

TEST(BlockTensorConversion, MixedRealAndComplexUseTheWiderComponent)
{
  using C = complex<double>;
  Spaces g;
  auto check = [&]<class Narrow, class Wide>(Narrow x, Wide y) {
    using A = Matrix<Narrow>;
    using B = Matrix<Wide>;
    static_assert(!CanContract<A, B> && !CanContract<B, A>);
    static_assert(!CanWriteContract<Matrix<C>, A, B>);
    static_assert(!CanWriteContract<Matrix<float>, A, B>);
    static_assert(!CanInner<A, B> && !CanInner<B, A>);
    static_assert(!CanAdd<A, B> && !CanAdd<B, A>);
    A a(g.sym, Codomain{g.one}, Domain{g.one}, {g.k00});
    B b(g.sym, Codomain{g.one}, Domain{g.one}, {g.k00});
    a.block(g.k00)[0, 0] = x;
    b.block(g.k00)[0, 0] = y;
    auto marked = assume_exact(a);
    auto product = contract(marked, b);
    auto sum = add(b, marked);
    static_assert(std::same_as<decltype(product), Matrix<C>>);
    static_assert(std::same_as<decltype(sum), Matrix<C>>);
    EXPECT_EQ((product.block(g.k00)[0, 0]), C(x) * C(y));
    contract(product, b, marked);
    EXPECT_EQ((product.block(g.k00)[0, 0]), C(y) * C(x));
    EXPECT_EQ((sum.block(g.k00)[0, 0]), C(y) + C(x));
    Matrix<complex<float>> narrow(g.sym, Codomain{g.one}, Domain{g.one}, {g.k00});
    contract(narrow, a, b);
    EXPECT_EQ((narrow.block(g.k00)[0, 0]), complex<float>(x) * complex<float>(y));
    EXPECT_EQ(inner_product(marked, b)[], uni20::conj(C(x)) * C(y));
    EXPECT_EQ(inner_product_host(b, marked), uni20::conj(C(y)) * C(x));
  };
  check(3.f, C(1. + 0x1p-40, -2.));
  check(complex<float>(2, 3), 1. + 0x1p-40);
  check(complex<float>(2, 3), C(1. + 0x1p-40, -2.));
}

TEST(BlockTensorConversion, OutputSelectsWorkingPrecision)
{
  Spaces g;
  Matrix<float> a(g.sym, Codomain{g.one}, Domain{g.one}, {g.k00});
  Matrix<double> b(g.sym, Codomain{g.one}, Domain{g.one}, {g.k00});
  auto marked = assume_exact(a);
  static_assert(!MutableBlockTensorView<decltype(marked)>);
  EXPECT_EQ(marked.stored_keys().data(), a.stored_keys().data());
  a.block(g.k00)[0, 0] = 3;
  b.block(g.k00)[0, 0] = 1. + 0x1p-40;
  auto wide = contract(marked, b);
  auto narrow = contract(a, at_precision<float>(b));
  EXPECT_EQ((wide.block(g.k00)[0, 0]), 3. + 3 * 0x1p-40);
  EXPECT_EQ((narrow.block(g.k00)[0, 0]), 3);
  contract(narrow, a, b);
  EXPECT_EQ((narrow.block(g.k00)[0, 0]), 3);
  contract(wide, assume_exact(a), b);
  EXPECT_EQ((wide.block(g.k00)[0, 0]), 3. + 3 * 0x1p-40);
  // Rounding the product instead would leave one float ulp above one.
  b.block(g.k00)[0, 0] = 1. + 0x1p-24;
  contract(narrow, b, b);
  EXPECT_EQ((narrow.block(g.k00)[0, 0]), 1.f);
  auto copy = at_precision<double>(assume_exact(permute<0, 1>(a)));
  EXPECT_EQ((copy.block(g.k00)[0, 0]), 3);
  auto dense = at_precision<double>(assume_exact(a.block(g.k00)));
  EXPECT_EQ((dense[0, 0]), 3);
}

TEST(BlockTensorConversion, PermutationReordersTheLogicalSpacesAndAxes)
{
  Spaces g;
  BlockSpace rows{g.sym, {{g.q0, 2}}, "rows"}, cols{g.sym, {{g.q0, 3}}, "cols"};
  using T = BlockTensor<float, Codomain<BlockSpace, BlockSpace>, Domain<>, PackedSparseBlockStorage<>>;
  T source(g.sym, Codomain{rows, cols}, Domain<>{}, {g.k00});
  source.block(g.k00)[1, 2] = 17;
  auto result = at_precision<double>(permute<1, 0>(assume_exact(source)));
  EXPECT_EQ(result.symmetry(), g.sym);
  EXPECT_EQ(result.codomain(), (Codomain{cols, rows}));
  EXPECT_EQ((result.block(g.k00)[2, 1]), 17.);
}

#if UNI20_HAS_MPREAL
TEST(BlockTensorConversion, ExactAndComplete)
{
  Spaces g;
  auto p = Precision::bits(128);
  using M = Matrix<mpreal, PackedCompleteBlockStorage<>>;
  M x(g.sym, Codomain{g.two}, Domain{g.two}, Precision::exact());
  x.block(g.k00)[0, 0] = mpreal(exact_rational("1/3"));
  auto exact = at_precision(x, Precision::exact());
  EXPECT_EQ((exact.block(g.k00)[0, 0]), mpreal(exact_rational("1/3")));
  auto rounded = at_precision(x, p);
  static_assert(std::same_as<decltype(rounded), M>);
  EXPECT_EQ(rounded.stored_block_count(), 2u);
  EXPECT_EQ((rounded.block(g.k00)[0, 0]), mpreal("1/3", p));
  EXPECT_EQ((rounded.block(g.k11)[0, 0].precision()), p);
}

TEST(BlockTensorConversion, LinearOperationsUseOutputOrUnmarkedSource)
{
  Spaces g;
  auto p = Precision::bits(128), q = Precision::bits(256);
  auto check = [&]<class Storage>() {
    using M = Matrix<mpreal, Storage>;
    M a(g.sym, Codomain{g.two}, Domain{g.two}, {g.k00, g.k11}, p);
    M b(g.sym, Codomain{g.two}, Domain{g.two}, {g.k00}, q);
    M result(g.sym, Codomain{g.two}, Domain{g.two}, {g.k00, g.k11}, q);
    a.block(g.k00)[0, 0] = mpreal{3, p};
    a.block(g.k11)[0, 0] = mpreal{7, p};
    b.block(g.k00)[0, 0] = mpreal{5, q};
    auto marked = assume_exact(a);
    EXPECT_EQ(precision_of(norm(marked)), p);
    EXPECT_EQ(norm(marked)[], norm(a)[]);
    EXPECT_THROW((void)add(marked, marked), std::invalid_argument);
    EXPECT_THROW((void)inner_product(marked, marked), std::invalid_argument);
    EXPECT_THROW((void)inner_product_host(marked, marked), std::invalid_argument);
    EXPECT_THROW(copy(result, a), std::invalid_argument);
    auto sum = add(marked, b);
    EXPECT_EQ(precision_of(sum), q);
    EXPECT_EQ((mpreal(sum.block(g.k00)[0, 0])), 8);
    EXPECT_EQ((mpreal(sum.block(g.k11)[0, 0])), 7);
    auto inner = inner_product(marked, b);
    EXPECT_EQ(precision_of(inner), q);
    EXPECT_EQ(inner[], 15);
    copy(result, marked);
    axpy(result, 2, marked);
    EXPECT_EQ((mpreal(result.block(g.k11)[0, 0])), 21);
    assign_scale(result, assume_exact(mpreal(2, p)), marked);
    add_inplace(result, marked);
    EXPECT_EQ((mpreal(result.block(g.k00)[0, 0])), 9);
    add(a, b, result);
    EXPECT_EQ((mpreal(a.block(g.k00)[0, 0])), 14);
    EXPECT_EQ((mpreal(a.block(g.k11)[0, 0])), 21);
  };
  check.template operator()<PackedSparseBlockStorage<>>();
  check.template operator()<PackedDiagonalBlockStorage<>>();
}

TEST(BlockTensorConversion, LinearOperationsWithUnlabelledBlocks)
{
  Spaces g;
  auto const p = Precision::bits(128), q = Precision::bits(256);
  auto check = [&]<class S, class Storage>() {
    using M = Matrix<S, Storage>;
    M high(g.sym, Codomain{g.two}, Domain{g.two}, {g.k00, g.k11}, q);
    high.block(g.k00)[0, 0] = S{2};
    high.block(g.k11)[0, 0] = S{3};
    M work(uninitialized, g.sym, Codomain{g.two}, Domain{g.two}, {g.k00, g.k11});
    copy(work, high);
    EXPECT_FALSE(work.default_precision_if_set());
    EXPECT_EQ((work.block(g.k00)[0, 0].precision()), q);
    EXPECT_EQ(inner_product_host(work, high), S{13});

    // Without a declared precision each element keeps its own precision.
    M mixed(uninitialized, g.sym, Codomain{g.two}, Domain{g.two}, {g.k00, g.k11});
    mixed.block(g.k00)[0, 0] = S{exact_rational("1/3"), q};
    mixed.block(g.k11)[0, 0] = S{1, p};
    auto sum = add(mixed, mixed);
    EXPECT_FALSE(sum.default_precision_if_set());
    EXPECT_EQ((sum.block(g.k00)[0, 0].precision()), q);
    EXPECT_EQ((sum.block(g.k11)[0, 0].precision()), p);
    EXPECT_EQ((sum.block(g.k11)[0, 0]), S{2});
    EXPECT_THROW((void)add(work, mixed), std::invalid_argument);
    EXPECT_THROW((void)inner_product_host(work, mixed), std::invalid_argument);

    // An output label rounds wider entries and rejects a narrower second
    // block before the first block is overwritten.
    M low(g.sym, Codomain{g.two}, Domain{g.two}, {g.k00, g.k11}, p);
    low.block(g.k00)[0, 0] = S{exact_rational("-1/3"), p};
    axpy(low, 1, mixed);
    EXPECT_EQ((low.block(g.k00)[0, 0]), S{0});
    EXPECT_EQ((low.block(g.k11)[0, 0]), S{1});
    EXPECT_THROW(copy(high, mixed), std::invalid_argument);
    EXPECT_EQ((high.block(g.k00)[0, 0]), S{2});
    EXPECT_EQ((high.block(g.k11)[0, 0]), S{3});
  };
  check.template operator()<mpreal, PackedSparseBlockStorage<>>();
  check.template operator()<mpreal, SeparateSparseBlockStorage<>>();
  check.template operator()<complex<mpreal>, PackedSparseBlockStorage<>>();
}

TEST(BlockTensorConversion, NormUsesTheSourcePrecisionThroughMarkedViews)
{
  Spaces g;
  auto const p = Precision::bits(128);
  auto check = [&]<class S>() {
    Matrix<S> zeros(g.sym, Codomain{g.one}, Domain{g.one}, {g.k00}, p);
    Matrix<S> empty(g.sym, Codomain{g.one}, Domain{g.one}, {}, p);
    for (auto const* a : {&zeros, &empty})
    {
      auto mapped = adjoint(assume_exact(*a));
      EXPECT_EQ(precision_of(mapped), Precision::exact());
      auto result = norm(mapped);
      EXPECT_EQ(result[], 0);
      EXPECT_EQ(precision_of(result), p);
      EXPECT_EQ(precision_of(norm(assume_exact(adjoint(*a)))), p);
      EXPECT_EQ(precision_of(norm(permute<0, 1>(mapped))), p);
    }
    Matrix<S> unlabelled(uninitialized, g.sym, Codomain{g.one}, Domain{g.one}, {g.k00});
    unlabelled.block(g.k00)[0, 0] = S(3, p);
    auto result = norm(adjoint(assume_exact(unlabelled)));
    EXPECT_EQ(result.default_precision_if_set(), norm(unlabelled).default_precision_if_set());
    EXPECT_EQ(result[], 3);
    EXPECT_EQ(precision_of(result[]), p);
  };
  check.template operator()<mpreal>();
  check.template operator()<complex<mpreal>>();
}

TEST(BlockTensorConversion, StoredDoubleResidualAt256Bits)
{
  Spaces g;
  auto q = Precision::bits(256);
  Matrix<double> a(g.sym, Codomain{g.one}, Domain{g.one}, {g.k00});
  Matrix<double> x(g.sym, Codomain{g.one}, Domain{g.one}, {g.k00});
  a.block(g.k00)[0, 0] = 1. + 0x1p-52;
  x.block(g.k00)[0, 0] = 1. - 0x1p-52;
  auto product = contract(at_precision<mpreal>(assume_exact(a), q), at_precision<mpreal>(assume_exact(x), q));
  mpreal residual = mpreal(1, q) - product.block(g.k00)[0, 0];
  EXPECT_EQ(residual.precision(), q);
  EXPECT_EQ(residual, mpreal(exact_rational("1/20282409603651670423947251286016"), q));
}

TEST(BlockTensorConversion, ConjugatedCompressedBlocks)
{
  Spaces g;
  using D = PackedDiagonalBlockStorage<>;
  using C = complex<mpreal>;
  Matrix<complex<double>, D> a(g.sym, Codomain{g.one}, Domain{g.one}, {g.k00});
  auto block = a.block(g.k00);
  diagonal_components(block.mdspan())[0] = complex<double>(2, 3);
  auto p = Precision::bits(128), q = Precision::bits(256);
  auto marked = conj(assume_exact(a));
  static_assert(DiagonalBlockTensorView<decltype(marked)>);
  auto x = at_precision<C>(marked, p);
  auto y = at_precision<C>(assume_exact(conj(a)), q);
  auto wide = contract(assume_exact(x), y);
  auto converted = contract(at_precision(assume_exact(x), q), y);
  EXPECT_EQ(precision_of(wide), q);
  EXPECT_EQ((wide.block(g.k00)[0, 0]), (converted.block(g.k00)[0, 0]));
  EXPECT_EQ((wide.block(g.k00)[0, 0]), C(mpreal{-5}, mpreal{-12}));
  auto back = at_precision<complex<double>>(x);
  EXPECT_EQ((complex<double>(back.block(g.k00)[0, 0])), complex<double>(2, -3));
  EXPECT_THROW((void)contract(assume_exact(x), assume_exact(y)), std::invalid_argument);
  EXPECT_EQ(precision_of(contract(assume_exact(x), assume_exact(y), q)), q);
}

TEST(BlockTensorConversion, RaiseRoundAndEmpty)
{
  Spaces g;
  auto p = Precision::bits(128), q = Precision::bits(256);
  auto check = [&]<class Storage>() {
    using M = Matrix<mpreal, Storage>;
    M a(g.sym, Codomain{g.two}, Domain{g.two}, {g.k00, g.k11}, p);
    a.block(g.k00)[0, 0] = mpreal{3, p};
    EXPECT_THROW((void)at_precision(a, q), std::invalid_argument);
    auto raised = at_precision(permute<0, 1>(assume_exact(a)), q);
    static_assert(std::same_as<M, decltype(raised)>);
    EXPECT_EQ(precision_of(raised), q);
    EXPECT_TRUE(std::ranges::equal(a.stored_keys(), raised.stored_keys()));
    auto rounded = at_precision(raised, p);
    EXPECT_EQ((mpreal(rounded.block(g.k00)[0, 0])), 3);
    EXPECT_EQ((mpreal(rounded.block(g.k11)[0, 0])), 0);
  };
  check.template operator()<PackedSparseBlockStorage<>>();
  check.template operator()<SeparateSparseBlockStorage<>>();
  check.template operator()<PackedDiagonalBlockStorage<>>();
  Matrix<mpreal> empty(g.sym, Codomain{g.one}, Domain{g.one}, {}, p);
  EXPECT_THROW((void)at_precision(empty, q), std::invalid_argument);
  EXPECT_EQ(precision_of(at_precision(assume_exact(empty), q)), q);
  Matrix<double> d(g.sym, Codomain{g.one}, Domain{g.one}, {g.k00});
  d.block(g.k00)[0, 0] = 0.1;
  auto raised = at_precision<mpreal>(assume_exact(d), q);
  EXPECT_EQ(precision_of(raised), q);
  EXPECT_THROW((void)at_precision<mpreal>(d, q), std::invalid_argument);
  auto native = at_precision<double>(raised);
  EXPECT_EQ((native.block(g.k00)[0, 0]), 0.1);
}
#endif
} // namespace
