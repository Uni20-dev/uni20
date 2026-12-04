#include "block_tensor_test_indices.hpp"
#include <gtest/gtest.h>
#include <uni20/symmetry/block_tensor_pairs.hpp>

namespace
{
using namespace uni20;

using Matrix = BlockTensor<double, Domain<BlockSpace>, Codomain<BlockSpace>, PackedSparseBlockStorage<>>;
template <class A, class B, AxisPair... P>
concept Contracts = requires(A const& a, B const& b) { contract<P...>(a, b); };
template <class Out, class A, class B, AxisPair... P>
concept ContractsInto = requires(Out& out, A const& a, B const& b) { contract<P...>(out, a, b); };
template <class A, AxisPair... P>
concept Traces = requires(A const& a) { partial_trace<P...>(a); };
static_assert(Contracts<Matrix, Matrix, AxisPair{1, 0}> && Traces<Matrix, AxisPair{0, 1}>);
static_assert(ContractsInto<Matrix, Matrix, Matrix, AxisPair{1, 0}>);
static_assert(!Contracts<Matrix, Matrix> && !ContractsInto<Matrix, Matrix, Matrix> && !Traces<Matrix>);
static_assert(!Contracts<Matrix, Matrix, AxisPair{0, 0}> && !Contracts<Matrix, Matrix, AxisPair{2, 0}>);
static_assert(!Contracts<Matrix, Matrix, AxisPair{1, 0}, AxisPair{1, 0}>);
static_assert(!Traces<Matrix, AxisPair{1, 0}> && !Traces<Matrix, AxisPair{0, 2}>);

// A diagonal descriptor can expose static extents solely through its extents_type.
template <class Span> struct ExtentsOnlyDiagonal : Span
{
  private:
    using Span::static_extent;
};

TEST(BlockTensorPairs, CompressedPermutationPreservesStaticExtentsAndStorage)
{
  double values[] = {3, 5};
  auto components = mdspan<double, extents<index_type, 2>>{values, 2};
  auto diagonal = make_diagonal_mdspan(extents<index_type, 2, dynamic_extent>{3}, components);
  ExtentsOnlyDiagonal<decltype(diagonal)> source{diagonal};
  static_assert(DiagonalMdspecLike<decltype(source)>);
  auto result = detail::permute_block_spec<std::array<std::size_t, 2>{1, 0}>(source);
  static_assert(decltype(result)::static_extent(0) == dynamic_extent && decltype(result)::static_extent(1) == 2);
  EXPECT_EQ(result.extent(0), 3);
  EXPECT_EQ(diagonal_components(result).data_handle(), values);
}

TEST(BlockTensorPairs, HotrgGramMatchesExplicitBendsAndDenseReference)
{
  Symmetry sym{"N:U(1)"};
  BlockSpace leg{sym, {{QNum::identity(sym), 2}, {make_qnum(sym, {{"N", 1}}), 3}}, "leg"};
  auto d = dual(leg);
  using Upper = BlockTensor<double, decltype(Domain{leg, d}), decltype(Codomain{leg, d}), PackedSparseBlockStorage<>>;
  using Lower =
      BlockTensor<double, decltype(Domain{leg, leg}), decltype(Codomain{leg, leg}), PackedSparseBlockStorage<>>;
  Upper upper(sym, Domain{leg, d}, Codomain{leg, d},
              {BlockKey<4>{{0, 0, 0, 0}}, BlockKey<4>{{0, 1, 0, 1}}, BlockKey<4>{{1, 1, 1, 1}}});
  Lower lower(sym, Domain{leg, leg}, Codomain{leg, leg},
              {BlockKey<4>{{0, 0, 0, 0}}, BlockKey<4>{{1, 0, 1, 0}}, BlockKey<4>{{1, 1, 1, 1}}});
  double next = 0;
  for (auto key : upper.stored_keys())
  {
    auto b = upper.block(key);
    test::for_each_block_index(b, [&](auto... i) { b[i...] = ++next; });
  }
  for (auto key : lower.stored_keys())
  {
    auto b = lower.block(key);
    test::for_each_block_index(b, [&](auto... i) { b[i...] = ++next; });
  }
  auto bend = [](auto const& t) {
    auto v = repartition<MorphismSide::Domain, BoundaryEnd::Right>(t);
    return repartition<MorphismSide::Codomain, BoundaryEnd::Right>(permute<0, 3, 2, 1>(v));
  };
  auto planned_left = detail::adjacent_operand<true, AxisPair{1, 0}, AxisPair{3, 2}>(upper);
  auto planned_right = detail::adjacent_operand<false, AxisPair{1, 0}, AxisPair{3, 2}>(lower);
  EXPECT_EQ(planned_left.block(BlockKey<4>{{0, 0, 1, 1}}).mdspan().data_handle(),
            upper.block(BlockKey<4>{{0, 1, 0, 1}}).mdspan().data_handle());
  EXPECT_EQ(planned_right.block(BlockKey<4>{{1, 1, 0, 0}}).mdspan().data_handle(),
            lower.block(BlockKey<4>{{1, 0, 1, 0}}).mdspan().data_handle());
  auto paired = contract_adjacent<2>(bend(upper), bend(lower));
  auto reference = bend(paired);
  auto gram = contract<AxisPair{1, 0}, AxisPair{3, 2}>(upper, lower);
  EXPECT_EQ(gram.domain(), Domain(leg, leg));
  EXPECT_EQ(gram.codomain(), Codomain(leg, leg));
  ASSERT_TRUE(std::ranges::equal(gram.stored_keys(), reference.stored_keys()));
  auto check = [&] {
    for (auto key : gram.stored_keys())
    {
      auto block = gram.block(key);
      auto expected = reference.block(key);
      test::for_each_block_index(block, [&](auto i, auto j, auto k, auto l) {
        double sum = 0;
        for (std::size_t s = 0; s < leg.size(); ++s)
          for (std::size_t t = 0; t < leg.size(); ++t)
          {
            BlockKey<4> u{{key.coordinate(0), s, key.coordinate(2), t}};
            BlockKey<4> v{{s, key.coordinate(1), t, key.coordinate(3)}};
            if (!upper.contains(u) || !lower.contains(v)) continue;
            for (index_type m = 0; m < upper.block(u).extent(1); ++m)
              for (index_type n = 0; n < upper.block(u).extent(3); ++n)
                sum += upper.block(u)[i, m, k, n] * lower.block(v)[m, j, n, l];
          }
        EXPECT_EQ((block[i, j, k, l]), sum);
        EXPECT_EQ((expected[i, j, k, l]), sum);
      });
    }
  };
  check();
  contract<AxisPair{3, 2}, AxisPair{1, 0}>(gram, upper, lower);
  check();
}

// The real-valued #323 network. Supply the transposed factors explicitly so this
// regression also runs independently of the adjoint-view implementation.
TEST(BlockTensorPairs, FullHotrgGramAndIsometryUpdate)
{
  Symmetry sym{"N:U(1)"};
  BlockSpace leg(sym, {{QNum::identity(sym), 2}}, "leg");
  auto d = dual(leg);
  using Storage = PackedSparseBlockStorage<>;
  using Site = BlockTensor<double, Domain<BlockSpace, BlockSpace>, Codomain<BlockSpace, BlockSpace>, Storage>;
  using XAdjoint = BlockTensor<double, decltype(Domain{d, leg}), decltype(Codomain{leg, d}), Storage>;
  BlockKey<4> k{};
  Site t(sym, Domain{leg, leg}, Codomain{leg, leg}, {k}), tt(sym, Domain{leg, leg}, Codomain{leg, leg}, {k});
  XAdjoint xt(sym, Domain{d, leg}, Codomain{leg, d}, {k});
  auto tblock = t.block(k);
  test::for_each_block_index(tblock, [&](auto u, auto l, auto r, auto down) {
    auto value = 1 + u + 2 * l + 4 * r - 3 * down;
    tblock[u, l, r, down] = value;
    tt.block(k)[r, down, u, l] = value;
    xt.block(k)[u, r, l, down] = value;
  });
  auto x =
      repartition<MorphismSide::Domain, BoundaryEnd::Left>(repartition<MorphismSide::Codomain, BoundaryEnd::Right>(t));
  auto upper = contract<AxisPair{2, 0}, AxisPair{3, 1}>(x, xt);
  auto lower = contract<AxisPair{2, 0}, AxisPair{3, 1}>(t, tt);
  auto gram = contract<AxisPair{1, 0}, AxisPair{3, 2}>(upper, lower);
  auto g = gram.block(k);
  test::for_each_block_index(g, [&](auto l1, auto l2, auto p1, auto p2) {
    double expected = 0;
    for (int u = 0; u < 2; ++u)
      for (int r = 0; r < 2; ++r)
        for (int s = 0; s < 2; ++s)
          for (int z = 0; z < 2; ++z)
            for (int r2 = 0; r2 < 2; ++r2)
              for (int down = 0; down < 2; ++down)
                expected +=
                    tblock[u, l1, r, s] * tblock[u, p1, r, z] * tblock[s, l2, r2, down] * tblock[z, p2, r2, down];
    EXPECT_EQ((g[l1, l2, p1, p2]), expected);
  });

  using W = BlockTensor<double, Domain<BlockSpace>, Codomain<BlockSpace, BlockSpace>, Storage>;
  using WAdjoint = BlockTensor<double, Domain<BlockSpace, BlockSpace>, Codomain<BlockSpace>, Storage>;
  BlockKey<3> wk{};
  W w(sym, Domain{leg}, Codomain{leg, leg}, {wk});
  WAdjoint wt(sym, Domain{leg, leg}, Codomain{leg}, {wk});
  auto wb = w.block(wk);
  test::for_each_block_index(
      wb, [&](auto k1, auto l1, auto l2) { wb[k1, l1, l2] = wt.block(wk)[l1, l2, k1] = 1 + k1 - 3 * l1 + 2 * l2; });
  auto h1 = contract<AxisPair{1, 1}>(w, t);
  auto h2 = contract<AxisPair{4, 0}, AxisPair{2, 1}>(h1, t);
  auto h3 = contract<AxisPair{2, 0}, AxisPair{3, 1}>(h2, wt);
  auto update = permute<1, 0, 3, 2>(h3);
  auto b = update.block(k);
  test::for_each_block_index(b, [&](auto u, auto k1, auto k2, auto down) {
    double expected = 0;
    for (int l1 = 0; l1 < 2; ++l1)
      for (int l2 = 0; l2 < 2; ++l2)
        for (int s = 0; s < 2; ++s)
          for (int r1 = 0; r1 < 2; ++r1)
            for (int r2 = 0; r2 < 2; ++r2)
              expected += wb[k1, l1, l2] * tblock[u, l1, r1, s] * tblock[s, l2, r2, down] * wb[k2, r1, r2];
    EXPECT_EQ((b[u, k1, k2, down]), expected);
  });
}

TEST(BlockTensorPairs, MultipleBendsAcrossAnEmptyBoundary)
{
  Symmetry sym{"N:U(1)"};
  auto q = QNum::identity(sym);
  BlockSpace a(sym, {{q, 2}}, "a"), b(sym, {{q, 3}}, "b");
  using Left = BlockTensor<double, Domain<BlockSpace, BlockSpace>, Codomain<>, PackedSparseBlockStorage<>>;
  using Right = BlockTensor<double, Domain<>, Codomain<BlockSpace, BlockSpace>, PackedSparseBlockStorage<>>;
  BlockKey<2> key{};
  Left left(sym, Domain{a, b}, Codomain<>{}, {key});
  Right right(sym, Domain<>{}, Codomain{b, a}, {key});
  auto l = left.block(key), r = right.block(key);
  double expected = 0;
  test::for_each_block_index(l, [&](auto i, auto j) {
    l[i, j] = 4 * i + j;
    r[j, i] = 2 * i - 3 * j;
    expected += l[i, j] * r[j, i];
  });
  auto scalar = contract<AxisPair{1, 0}, AxisPair{0, 1}>(left, right);
  EXPECT_EQ((scalar.block(BlockKey<0>{})[]), expected);
}

TEST(BlockTensorPairs, TraceMatchesOccurrencesAndDenseCoordinates)
{
  using C = complex<double>;
  Symmetry sym{"N:U(1)"};
  auto q = QNum::identity(sym);
  LocalSpace states(sym, {q, q}, "states");
  BlockSpace free(sym, {{q, 3}}, "free"), spin(sym, {{q, 2}}, "spin");
  using T = BlockTensor<C, Domain<LocalSpace, BlockSpace, BlockSpace>, Codomain<BlockSpace, LocalSpace, BlockSpace>,
                        PackedSparseBlockStorage<>>;
  T tensor(sym, Domain{states, free, spin}, Codomain{spin, states, free},
           {BlockKey<6>{{0, 0, 0, 0, 0, 0}}, BlockKey<6>{{0, 0, 0, 0, 1, 0}}, BlockKey<6>{{1, 0, 0, 0, 0, 0}},
            BlockKey<6>{{1, 0, 0, 0, 1, 0}}});
  for (auto key : tensor.stored_keys())
  {
    auto b = tensor.block(key);
    test::for_each_block_index(b, [&](auto i, auto m, auto n, auto j) {
      b[i, m, n, j] = C(10 * i + j + 3 * m + 2 * n + key.coordinate(0), 20.0 + key.coordinate(4));
    });
  }
  auto result = partial_trace<AxisPair{2, 3}, AxisPair{0, 4}>(tensor);
  auto out = result.block(BlockKey<2>{});
  for (index_type i = 0; i < 3; ++i)
    for (index_type j = 0; j < 3; ++j)
      EXPECT_EQ((out[i, j]), C(4 * (10 * i + j) + 12, 82));
  auto total = partial_trace<AxisPair{1, 5}, AxisPair{0, 4}, AxisPair{2, 3}>(tensor);
  EXPECT_EQ((total.block(BlockKey<0>{})[]), C(168, 246));
}

TEST(BlockTensorPairs, ReverseMatrixPairUsesTwoBendsAndCompressedInput)
{
  Symmetry sym{"N:U(1)"};
  BlockSpace space(sym, {{QNum::identity(sym), 3}}, "row");
  using Diag = BlockTensor<double, Domain<BlockSpace>, Codomain<BlockSpace>, PackedDiagonalBlockStorage<>>;
  BlockKey<2> key{};
  Diag diagonal(sym, Domain{space}, Codomain{space}, {key});
  Matrix m(sym, Domain{space}, Codomain{space}, {key});
  auto d = diagonal.block(key);
  auto components = diagonal_components(d.mdspan());
  auto b = m.block(key);
  for (int i = 0; i < 3; ++i)
  {
    components[i] = 2 - i;
    for (int j = 0; j < 3; ++j)
      b[i, j] = 10 * i + j + 1;
  }
  auto result = contract<AxisPair{0, 1}>(diagonal, m);
  auto out = result.block(key);
  test::for_each_block_index(out, [&](auto i, auto j) { EXPECT_EQ((out[i, j]), (b[i, j] * components[j])); });
  EXPECT_THROW((contract<AxisPair{0, 1}>(m, diagonal, m)), std::invalid_argument);
}

TEST(BlockTensorPairs, CompressedDiagonalTracePreservesExternalZeros)
{
  Symmetry sym{"N:U(1)"};
  auto q = QNum::identity(sym);
  BlockSpace outer(sym, {{q, 3}}, "outer"), inner(sym, {{q, 2}}, "inner");
  using T = BlockTensor<double, Domain<BlockSpace, BlockSpace>, Codomain<BlockSpace, BlockSpace>,
                        PackedDiagonalBlockStorage<>>;
  T t(sym, Domain{outer, inner}, Codomain{inner, outer}, {BlockKey<4>{}});
  auto input = t.block(BlockKey<4>{});
  auto values = diagonal_components(input.mdspan());
  values[0] = 7;
  values[1] = -3;
  auto reduced = partial_trace<AxisPair{1, 2}>(t);
  auto b = reduced.block(BlockKey<2>{});
  test::for_each_block_index(b, [&](auto i, auto j) { EXPECT_EQ((b[i, j]), i == j && i < 2 ? values[i] : 0); });
  auto scalar = partial_trace<AxisPair{1, 2}, AxisPair{0, 3}>(t);
  EXPECT_EQ((scalar.block(BlockKey<0>{})[]), 4);
}

TEST(BlockTensorPairs, FixedChargeAndLocalStatesHaveNoDenseTraceAxis)
{
  Symmetry sym{"N:U(1)"};
  auto q = QNum::identity(sym);
  LocalSpace l(sym, {q, q}, "l");
  QNumSpace fixed(q, "fixed");
  using T =
      BlockTensor<double, Domain<QNumSpace, LocalSpace>, Codomain<LocalSpace, QNumSpace>, SeparateSparseBlockStorage<>>;
  T t(sym, Domain{fixed, l}, Codomain{l, fixed}, {BlockKey<2>{{0, 0}}, BlockKey<2>{{1, 0}}, BlockKey<2>{{1, 1}}});
  t.block(BlockKey<2>{{0, 0}})[] = 5;
  t.block(BlockKey<2>{{1, 0}})[] = 100;
  t.block(BlockKey<2>{{1, 1}})[] = 7;
  auto tr = partial_trace<AxisPair{0, 3}, AxisPair{1, 2}>(t);
  EXPECT_EQ((tr.block(BlockKey<0>{})[]), 12);
}

#if UNI20_HAS_MPREAL
TEST(BlockTensorPairs, TraceUsesRequestedArithmeticPrecision)
{
  Symmetry sym{"N:U(1)"};
  BlockSpace leg(sym, {{QNum::identity(sym), 2}}, "leg");
  using T = BlockTensor<mpreal, Domain<BlockSpace>, Codomain<BlockSpace>, PackedSparseBlockStorage<>>;
  auto p = Precision::bits(128), narrow = Precision::bits(32);
  T t(sym, Domain{leg}, Codomain{leg}, {BlockKey<2>{}}, p);
  auto b = t.block(BlockKey<2>{});
  // At 32 bits the perturbation rounds away before the cancellation.
  auto delta = mpreal(1, p) / mpreal(1099511627776LL, p);
  b[0, 0] = mpreal(1, p) + delta;
  b[1, 1] = mpreal(-1, p);
  auto full = partial_trace<AxisPair{0, 1}>(t);
  auto rounded = partial_trace<AxisPair{0, 1}>(t, narrow);
  auto a = full.block(BlockKey<0>{})[], z = rounded.block(BlockKey<0>{})[];
  EXPECT_EQ(a, delta);
  EXPECT_EQ(z, 0);
  EXPECT_EQ(a.precision(), p);
  EXPECT_EQ(z.precision(), narrow);
  EXPECT_EQ(precision_of(rounded), narrow);
}
#endif

TEST(BlockTensorPairs, NoMatchingOccurrenceProducesAnEmptyStructure)
{
  Symmetry sym{"N:U(1)"};
  auto q = QNum::identity(sym);
  LocalSpace l(sym, {q, q}, "l");
  using T = BlockTensor<double, Domain<LocalSpace>, Codomain<LocalSpace>, PackedSparseBlockStorage<>>;
  T tensor(sym, Domain{l}, Codomain{l}, {BlockKey<2>{{1, 0}}});
  EXPECT_EQ((partial_trace<AxisPair{0, 1}>(tensor).stored_block_count()), 0u);
  auto other = l;
  other.set_label("other");
  T mismatch(sym, Domain{l}, Codomain{other}, {});
  EXPECT_THROW((partial_trace<AxisPair{0, 1}>(mismatch)), std::invalid_argument);
  EXPECT_THROW((contract<AxisPair{1, 0}>(mismatch, tensor)), std::invalid_argument);
}
} // namespace
