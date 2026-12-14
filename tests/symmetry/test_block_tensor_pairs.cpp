#include "block_tensor_test_indices.hpp"
#include <gtest/gtest.h>
#include <uni20/symmetry/block_tensor_adjoint.hpp>
#include <uni20/symmetry/block_tensor_pairs.hpp>

namespace
{
using namespace uni20;
using namespace uni20::symmetry;

using Matrix = BlockTensor<double, Codomain<BlockSpace>, Domain<BlockSpace>, PackedSparseBlockStorage<>>;
template <class A, class B, AxisPair... P>
concept Contracts = requires(A const& a, B const& b) { contract_pairs<P...>(a, b); };
template <class Out, class A, class B, AxisPair... P>
concept ContractsInto = requires(Out& out, A const& a, B const& b) { contract_pairs<P...>(out, a, b); };
template <class A, AxisPair... P>
concept Traces = requires(A const& a) { partial_trace<P...>(a); };
static_assert(Contracts<Matrix, Matrix, AxisPair{1, 0}> && Traces<Matrix, AxisPair{0, 1}>);
static_assert(ContractsInto<Matrix, Matrix, Matrix, AxisPair{1, 0}>);
static_assert(!Contracts<Matrix, Matrix> && !ContractsInto<Matrix, Matrix, Matrix> && !Traces<Matrix>);
static_assert(!Contracts<Matrix, Matrix, AxisPair{0, 0}> && !Contracts<Matrix, Matrix, AxisPair{2, 0}>);
static_assert(!Contracts<Matrix, Matrix, AxisPair{1, 0}, AxisPair{1, 0}>);
static_assert(!Traces<Matrix, AxisPair{1, 0}> && !Traces<Matrix, AxisPair{0, 2}>);

using LocalMatrix = BlockTensor<double, Codomain<LocalSpace>, Domain<LocalSpace>, PackedSparseBlockStorage<>>;
using Diagonal = BlockTensor<double, Codomain<BlockSpace>, Domain<BlockSpace>, PackedDiagonalBlockStorage<>>;
using Mixed = BlockTensor<double, Codomain<BlockSpace>, Domain<LocalSpace>, PackedSparseBlockStorage<>>;
using Site =
    BlockTensor<double, Codomain<BlockSpace, BlockSpace>, Domain<BlockSpace, BlockSpace>, PackedSparseBlockStorage<>>;
static_assert(!Contracts<Matrix, LocalMatrix, AxisPair{1, 0}>);
static_assert(!Contracts<Site, Site, AxisPair{2, 0}, AxisPair{2, 1}>);
static_assert(!Contracts<Site, Site, AxisPair{2, 0}, AxisPair{3, 0}>);
static_assert(!Traces<Site, AxisPair{0, 2}, AxisPair{1, 2}>);
static_assert(!Traces<Site, AxisPair{0, 1}> && !Traces<Site, AxisPair{2, 3}>);
static_assert(!Traces<Mixed, AxisPair{0, 1}> && !Traces<Diagonal, AxisPair{0, 1}>);

template <class Cat> consteval bool excludes_pairs()
{
  using T = BlockTensor<double, Codomain<BlockSpace>, Domain<BlockSpace>, PackedSparseBlockStorage<>, Cat>;
  static_assert(BlockTensorView<T>);
  return !Contracts<T, T, AxisPair{1, 0}> && !Contracts<T, Matrix, AxisPair{1, 0}> &&
         !Contracts<Matrix, T, AxisPair{1, 0}> && !ContractsInto<T, Matrix, Matrix, AxisPair{1, 0}> &&
         !Traces<T, AxisPair{0, 1}>;
}
static_assert(excludes_pairs<Category<FusionStyle::unique, BraidingStyle::none>>());
static_assert(excludes_pairs<Category<FusionStyle::unique, BraidingStyle::fermionic>>());
static_assert(excludes_pairs<Category<FusionStyle::unique, BraidingStyle::general>>());
static_assert(excludes_pairs<Category<FusionStyle::multiplicity_free, BraidingStyle::bosonic>>());

TEST(BlockTensorPairs, CompressedPermutationPreservesStaticExtentsAndStorage)
{
  double values[] = {3, 5};
  auto components = mdspan<double, extents<index_type, 2>>{values, 2};
  auto source = make_diagonal_mdspan(extents<index_type, 2, dynamic_extent>{3}, components);
  static_assert(DiagonalMdspecLike<decltype(source)>);
  static_assert(decltype(source)::static_extent(0) == 2 && decltype(source)::static_extent(1) == dynamic_extent);
  auto result = detail::permute_block_spec<std::array<std::size_t, 2>{1, 0}>(source);
  static_assert(decltype(result)::static_extent(0) == dynamic_extent && decltype(result)::static_extent(1) == 2);
  EXPECT_EQ(result.extent(0), 3);
  EXPECT_EQ(result.extent(1), 2);
  EXPECT_EQ(diagonal_components(result).data_handle(), values);
}

TEST(BlockTensorPairs, HotrgGramMatchesExplicitBendsAndDenseReference)
{
  Symmetry sym{"N:U(1)"};
  BlockSpace leg{sym, {{QNum::identity(sym), 2}, {make_qnum(sym, {{"N", 1}}), 3}}, "leg"};
  auto d = dual(leg);
  using Upper = BlockTensor<double, decltype(Codomain{leg, d}), decltype(Domain{leg, d}), PackedSparseBlockStorage<>>;
  using Lower =
      BlockTensor<double, decltype(Codomain{leg, leg}), decltype(Domain{leg, leg}), PackedSparseBlockStorage<>>;
  Upper upper(sym, Codomain{leg, d}, Domain{leg, d},
              {BlockKey<4>{{0, 0, 0, 0}}, BlockKey<4>{{0, 1, 0, 1}}, BlockKey<4>{{1, 1, 1, 1}}});
  Lower lower(sym, Codomain{leg, leg}, Domain{leg, leg},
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
    auto v = repartition<MorphismSide::Codomain, BoundaryEnd::Right>(t);
    return repartition<MorphismSide::Domain, BoundaryEnd::Right>(permute<0, 3, 2, 1>(v));
  };
  auto planned_left = detail::adjacent_operand<true, AxisPair{1, 0}, AxisPair{3, 2}>(upper);
  auto planned_right = detail::adjacent_operand<false, AxisPair{1, 0}, AxisPair{3, 2}>(lower);
  EXPECT_EQ(planned_left.block(BlockKey<4>{{0, 0, 1, 1}}).mdspan().data_handle(),
            upper.block(BlockKey<4>{{0, 1, 0, 1}}).mdspan().data_handle());
  EXPECT_EQ(planned_right.block(BlockKey<4>{{1, 1, 0, 0}}).mdspan().data_handle(),
            lower.block(BlockKey<4>{{1, 0, 1, 0}}).mdspan().data_handle());
  auto paired = contract_adjacent<2>(bend(upper), bend(lower));
  auto reference = bend(paired);
  auto gram = contract_pairs<AxisPair{1, 0}, AxisPair{3, 2}>(upper, lower);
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
  contract_pairs<AxisPair{3, 2}, AxisPair{1, 0}>(gram, upper, lower);
  check();
}

// T : (l,d) <- (u,r). Check the stacked Gram, isometry update and strip at
// every coordinate without using the planner or a tensor operation in the sums.
TEST(BlockTensorPairs, FullHotrgGramAndIsometryUpdate)
{
  Symmetry sym{"N:U(1)"};
  BlockSpace leg(sym, {{QNum::identity(sym), 2}}, "leg");
  using Storage = PackedSparseBlockStorage<>;
  using Vertex = BlockTensor<cdouble, Codomain<BlockSpace, BlockSpace>, Domain<BlockSpace, BlockSpace>, Storage>;
  using Isometry = BlockTensor<cdouble, Codomain<BlockSpace, BlockSpace>, Domain<BlockSpace>, Storage>;
  using P = AxisPair;
  BlockKey<4> k{};
  Vertex t(sym, Codomain{leg, leg}, Domain{leg, leg}, {k});
  auto v = t.block(k);
  test::for_each_block_index(v, [&](auto l, auto d, auto u, auto r) {
    v[l, d, u, r] = cdouble(1 + u + 2 * l + 4 * r - 3 * d, l + 2 * d - u - r);
  });

  auto upper = contract_pairs<P{2, 0}, P{0, 2}>(adjoint(t), t);
  auto lower = contract(adjoint(t), t);
  auto gram = contract_pairs<P{1, 2}, P{2, 0}>(upper, lower);
  auto g = gram.block(k);
  test::for_each_block_index(g, [&](auto a, auto b, auto c, auto e) {
    cdouble expected{};
    for (int u = 0; u < 2; ++u)
      for (int d = 0; d < 2; ++d)
        for (int l = 0; l < 2; ++l)
          for (int m = 0; m < 2; ++m)
            for (int s = 0; s < 2; ++s)
              for (int z = 0; z < 2; ++z)
                expected += uni20::conj(v[l, s, u, a] * v[m, d, s, b]) * v[l, z, u, c] * v[m, d, z, e];
    EXPECT_EQ((g[a, b, c, e]), expected);
  });

  BlockKey<3> wk{};
  Isometry w(sym, Codomain{leg, leg}, Domain{leg}, {wk});
  auto wb = w.block(wk);
  test::for_each_block_index(wb,
                             [&](auto a, auto b, auto j) { wb[a, b, j] = cdouble(1 + j - 3 * a + 2 * b, j + a - b); });
  auto top = contract_pairs<P{3, 0}>(t, w);
  auto bottom = contract_pairs<P{2, 0}>(adjoint(w), t);
  auto update = contract(bottom, top);
  auto next = update.block(k);
  test::for_each_block_index(next, [&](auto i, auto d, auto u, auto j) {
    cdouble expected{};
    for (int l = 0; l < 2; ++l)
      for (int m = 0; m < 2; ++m)
        for (int s = 0; s < 2; ++s)
          for (int r = 0; r < 2; ++r)
            for (int h = 0; h < 2; ++h)
              expected += uni20::conj(wb[l, m, i]) * v[l, s, u, r] * v[m, d, s, h] * wb[r, h, j];
    EXPECT_EQ((next[i, d, u, j]), expected);
  });

  auto strip = partial_trace<P{0, 3}>(t);
  auto block = strip.block(BlockKey<2>{});
  auto adj = partial_trace<P{1, 2}>(adjoint(t));
  auto adj_block = adj.block(BlockKey<2>{});
  test::for_each_block_index(block, [&](auto d, auto u) {
    EXPECT_EQ((block[d, u]), (v[0, d, u, 0] + v[1, d, u, 1]));
    EXPECT_EQ((adj_block[u, d]), uni20::conj(block[d, u]));
  });
}

TEST(BlockTensorPairs, MultipleBendsAcrossAnEmptyBoundary)
{
  Symmetry sym{"N:U(1)"};
  auto q = QNum::identity(sym);
  BlockSpace a(sym, {{q, 2}}, "a"), b(sym, {{q, 3}}, "b");
  using Left = BlockTensor<double, Codomain<BlockSpace, BlockSpace>, Domain<>, PackedSparseBlockStorage<>>;
  using Right = BlockTensor<double, Codomain<>, Domain<BlockSpace, BlockSpace>, PackedSparseBlockStorage<>>;
  BlockKey<2> key{};
  Left left(sym, Codomain{a, b}, Domain<>{}, {key});
  Right right(sym, Codomain<>{}, Domain{b, a}, {key});
  auto l = left.block(key), r = right.block(key);
  double expected = 0;
  test::for_each_block_index(l, [&](auto i, auto j) {
    l[i, j] = 4 * i + j;
    r[j, i] = 2 * i - 3 * j;
    expected += l[i, j] * r[j, i];
  });
  auto scalar = contract_pairs<AxisPair{1, 0}, AxisPair{0, 1}>(left, right);
  EXPECT_EQ((scalar.block(BlockKey<0>{})[]), expected);
}

TEST(BlockTensorPairs, TraceMatchesOccurrencesAndDenseCoordinates)
{
  using C = complex<double>;
  Symmetry sym{"N:U(1)"};
  auto q = QNum::identity(sym);
  LocalSpace states(sym, {q, q}, "states");
  BlockSpace free(sym, {{q, 3}}, "free"), spin(sym, {{q, 2}}, "spin");
  using T = BlockTensor<C, Codomain<LocalSpace, BlockSpace, BlockSpace>, Domain<BlockSpace, LocalSpace, BlockSpace>,
                        PackedSparseBlockStorage<>>;
  T tensor(sym, Codomain{states, free, spin}, Domain{spin, states, free},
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
  auto reversed = partial_trace<AxisPair{2, 3}, AxisPair{0, 4}, AxisPair{1, 5}>(tensor);
  EXPECT_EQ((reversed.block(BlockKey<0>{})[]), C(168, 246));
  EXPECT_EQ((total.block(BlockKey<0>{})[]), C(168, 246));
}

TEST(BlockTensorPairs, ReverseMatrixPairUsesTwoBendsAndCompressedInput)
{
  Symmetry sym{"N:U(1)"};
  BlockSpace space(sym, {{QNum::identity(sym), 3}}, "row");
  using Diag = BlockTensor<double, Codomain<BlockSpace>, Domain<BlockSpace>, PackedDiagonalBlockStorage<>>;
  BlockKey<2> key{};
  Diag diagonal(sym, Codomain{space}, Domain{space}, {key});
  Matrix m(sym, Codomain{space}, Domain{space}, {key});
  auto d = diagonal.block(key);
  auto components = diagonal_components(d.mdspan());
  auto b = m.block(key);
  for (int i = 0; i < 3; ++i)
  {
    components[i] = 2 - i;
    for (int j = 0; j < 3; ++j)
      b[i, j] = 10 * i + j + 1;
  }
  auto result = contract_pairs<AxisPair{0, 1}>(diagonal, m);
  auto out = result.block(key);
  test::for_each_block_index(out, [&](auto i, auto j) { EXPECT_EQ((out[i, j]), (b[i, j] * components[j])); });
  EXPECT_THROW((contract_pairs<AxisPair{0, 1}>(m, diagonal, m)), std::invalid_argument);
}

TEST(BlockTensorPairs, FixedChargeAndLocalStatesHaveNoDenseTraceAxis)
{
  Symmetry sym{"N:U(1)"};
  auto q = QNum::identity(sym);
  LocalSpace l(sym, {q, q}, "l");
  QNumSpace fixed(q, "fixed");
  using T =
      BlockTensor<double, Codomain<QNumSpace, LocalSpace>, Domain<LocalSpace, QNumSpace>, SeparateSparseBlockStorage<>>;
  T t(sym, Codomain{fixed, l}, Domain{l, fixed}, {BlockKey<2>{{0, 0}}, BlockKey<2>{{1, 0}}, BlockKey<2>{{1, 1}}});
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
  using T = BlockTensor<mpreal, Codomain<BlockSpace>, Domain<BlockSpace>, PackedSparseBlockStorage<>>;
  auto p = Precision::bits(128), narrow = Precision::bits(32);
  T t(sym, Codomain{leg}, Domain{leg}, {BlockKey<2>{}}, p);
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

  // A later mismatched pair must be rejected before resolving precision or
  // launching the first reduction, even when there are no stored blocks.
  using Pair =
      BlockTensor<mpreal, Codomain<BlockSpace, BlockSpace>, Domain<BlockSpace, BlockSpace>, PackedSparseBlockStorage<>>;
  auto other = leg;
  other.set_label("other");
  Pair mismatch(uninitialized, sym, Codomain{leg, leg}, Domain{leg, other}, {});
  EXPECT_THROW((partial_trace<AxisPair{0, 2}, AxisPair{1, 3}>(mismatch)), std::invalid_argument);
}
#endif

TEST(BlockTensorPairs, LaterSpaceMismatchLeavesFixedOutputUntouched)
{
  Symmetry sym{"N:U(1)"};
  BlockSpace a(sym, {{QNum::identity(sym), 2}}, "a");
  BlockSpace b(sym, {{QNum::identity(sym), 2}}, "b");
  Site left(sym, Codomain{a, a}, Domain{a, a}, {BlockKey<4>{}});
  Site right(sym, Codomain{b, a}, Domain{a, a}, {BlockKey<4>{}});
  Site out(sym, Codomain{a, a}, Domain{a, a}, {BlockKey<4>{}});
  out.block(BlockKey<4>{})[0, 0, 0, 0] = 17;
  EXPECT_THROW((contract_pairs<AxisPair{2, 1}, AxisPair{3, 0}>(out, left, right)), std::invalid_argument);
  EXPECT_EQ((out.block(BlockKey<4>{})[0, 0, 0, 0]), 17);
}

TEST(BlockTensorPairs, NoMatchingOccurrenceProducesAnEmptyStructure)
{
  Symmetry sym{"N:U(1)"};
  auto q = QNum::identity(sym);
  LocalSpace l(sym, {q, q}, "l");
  using T = BlockTensor<double, Codomain<LocalSpace>, Domain<LocalSpace>, PackedSparseBlockStorage<>>;
  T tensor(sym, Codomain{l}, Domain{l}, {BlockKey<2>{{1, 0}}});
  EXPECT_EQ((partial_trace<AxisPair{0, 1}>(tensor).stored_block_count()), 0u);
  auto other = l;
  other.set_label("other");
  T mismatch(sym, Codomain{l}, Domain{other}, {});
  EXPECT_THROW((partial_trace<AxisPair{0, 1}>(mismatch)), std::invalid_argument);
  EXPECT_THROW((contract_pairs<AxisPair{1, 0}>(mismatch, tensor)), std::invalid_argument);
}
} // namespace
