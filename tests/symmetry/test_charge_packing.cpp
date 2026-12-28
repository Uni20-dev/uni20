#include <uni20/symmetry/bounded_cantor_packing.hpp>
#include <uni20/symmetry/qnum.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <vector>

namespace
{
using namespace uni20;
using namespace uni20::symmetry;
using Word = std::uint64_t;
using Codes = std::vector<Word>;
constexpr Word last_inline = (Word{1} << 63) - 1;

TEST(ChargeCount, ClassifiesProductsIncludingTheEmptyProduct)
{
  Symmetry const trivial{detail::SymmetryImpl::intern({})};
  EXPECT_TRUE(trivial.is_finite());
  EXPECT_EQ(trivial.charge_count(), 1u);
  EXPECT_THROW((void)QNum(trivial, 1), std::invalid_argument);
  EXPECT_EQ(Symmetry{"P:Parity"}.charge_count(), 2u);
  EXPECT_EQ(Symmetry{"Q:Z(3)"}.charge_count(), 6u);
  EXPECT_EQ(Symmetry{"Q:Z(3),P:Parity,R:Z(5)"}.charge_count(), 6u * 2u * 10u);
  for (auto const* spec : {"N:U(1)", "Q:Z(3),N:U(1)", "N:U(1),P:Parity"})
  {
    EXPECT_FALSE(Symmetry{spec}.is_finite());
    EXPECT_EQ(Symmetry{spec}.charge_count(), std::nullopt);
  }
  EXPECT_THROW((void)Symmetry{}.is_finite(), std::logic_error);
  EXPECT_THROW((void)Symmetry{}.charge_count(), std::logic_error);
}

TEST(ChargeCount, FiniteCountOverflowIsIndependentOfCodeOverflow)
{
  Symmetry const exact{"Q:Z(2305843009213693952),P:Parity"};
  EXPECT_EQ(exact.charge_count(), Word{1} << 63);
  auto const q = make_qnum(exact, {{"Q", Z(Word{1} << 61)(half_int{std::int64_t{1} << 60})}, {"P", Parity{-1}}});
  EXPECT_EQ(q.raw_code(), last_inline);
  EXPECT_EQ(dual(QNum(exact, last_inline)), q);
  EXPECT_EQ(Symmetry{"Q:Z(1152921504606846976),R:Z(3)"}.charge_count(), Word{3} << 62);

  Symmetry const huge{"Q:Z(2305843009213693952),P:Parity,R:Parity"};
  EXPECT_TRUE(huge.is_finite());
  EXPECT_THROW((void)huge.charge_count(), std::overflow_error);
  EXPECT_EQ(make_qnum(huge, {{"P", Parity{-1}}}).raw_code(), 5u);
  auto const near_end = QNum(huge, last_inline - 1);
  EXPECT_TRUE(is_identity(near_end + dual(near_end)));
  EXPECT_TRUE(is_identity(QNum(huge, last_inline) + dual(QNum(huge, last_inline))));
  Symmetry const u1{"N:U(1)"};
  EXPECT_THROW((void)dual(QNum(u1, last_inline)), std::overflow_error);
  EXPECT_THROW((void)(QNum(u1, last_inline) + QNum(u1, 1)), std::overflow_error);
  EXPECT_THROW((void)(QNum(u1, last_inline) + QNum(u1, last_inline)), std::overflow_error);
  EXPECT_EQ((QNum(u1, last_inline) + QNum(u1, last_inline - 1)).raw_code(), 1u);
  EXPECT_THROW((void)make_qnum(huge, {{"Q", zn_component(q, "Q")}, {"P", Parity{-1}}, {"R", Parity{-1}}}),
               std::overflow_error);
  Symmetry const infinite{"Q:Z(2305843009213693952),P:Parity,R:Parity,N:U(1)"};
  EXPECT_FALSE(infinite.is_finite());
  EXPECT_EQ(infinite.charge_count(), std::nullopt);
}

TEST(ChargePacking, ThreefoldAndParityHaveTwelveConsecutiveCodes)
{
  Symmetry const sym{"Q:Z(3),P:Parity"};
  std::array const twice{0, 1, -1, 2, -2, 0, 1, -1, 2, -2, 3, 3};
  std::array const signs{1, 1, 1, 1, 1, -1, -1, -1, -1, -1, 1, -1};
  // Check each step in the canonical order from the QNum product table.
  auto previous = QNum::identity(sym);
  for (Word i = 0; i < twice.size(); ++i)
  {
    auto const z = Z(3)(from_twice(twice[i]));
    auto const p = Parity{signs[i]};
    auto const q = make_qnum(sym, {{"Q", z}, {"P", p}});
    EXPECT_EQ(q.raw_code(), i);
    if (i > 0)
    {
      EXPECT_LT(previous, q);
    }
    previous = q;
    EXPECT_EQ(zn_component(QNum(sym, i), "Q"), z);
    EXPECT_EQ(parity_component(QNum(sym, i), "P"), p);
  }
  EXPECT_THROW((void)QNum(sym, twice.size()), std::invalid_argument);
}

// Generate the Cartesian product independently, then sort by exact radius in
// units of 1/30 and by the rightmost local code first.
TEST(ChargePacking, MatchesSortedFiniteProductsWithUnequalScales)
{
  using enum detail::ChargeSteps;
  for (std::vector<detail::ChargeAxis> axes : std::vector<std::vector<detail::ChargeAxis>>{
           {{6, signed_pairs, 2}, {1, nonnegative, 1}, {9, nonnegative, 3}, {4, signed_pairs, 5}},
           {{2, nonnegative, 1}, {4, signed_pairs, 2}},
           {{2, nonnegative, 1}, {16, signed_pairs, 2}},
           {{17, signed_pairs, 2}, {2, nonnegative, 1}},
           {{4, signed_pairs, 5}, {9, nonnegative, 3}},
           {{1, nonnegative, 3}, {1, signed_pairs, 2}}})
  {
    detail::ChargePacking const packing{axes};
    std::vector<Codes> tuples(1);
    for (auto const& axis : axes)
    {
      std::vector<Codes> next;
      for (auto const& prefix : tuples)
        for (Word code = 0; code < *axis.count; ++code)
        {
          next.push_back(prefix);
          next.back().push_back(code);
        }
      tuples = std::move(next);
    }
    auto radius = [&](Codes const& codes) {
      Word r = 0;
      for (std::size_t i = 0; i < codes.size(); ++i)
      {
        auto const magnitude = axes[i].steps == signed_pairs ? (codes[i] + 1) / 2 : codes[i];
        r = std::max(r, magnitude * (30 / axes[i].denominator));
      }
      return r;
    };
    std::ranges::sort(tuples, [&](Codes const& a, Codes const& b) {
      if (radius(a) != radius(b)) return radius(a) < radius(b);
      return std::lexicographical_compare(a.rbegin(), a.rend(), b.rbegin(), b.rend());
    });
    ASSERT_EQ(packing.charge_count(), tuples.size());
    EXPECT_THROW((void)packing.unpack(tuples.size()), std::invalid_argument);
    for (Word i = 0; i < tuples.size(); ++i)
    {
      ASSERT_EQ(packing.pack(tuples[i]), i);
      ASSERT_EQ(packing.unpack(i), tuples[i]);
    }
  }
}

TEST(ChargePacking, FourSignedAxesUseTheWholeBox)
{
  Symmetry const sym{"A:U(1),B:U(1),C:U(1),D:U(1)"};
  auto const* impl = sym.impl();
  auto const corner = make_qnum(sym, {{"A", U1{-250}}, {"B", U1{-250}}, {"C", U1{-250}}, {"D", U1{-250}}});
  EXPECT_EQ(corner.raw_code(), 1001ULL * 1001 * 1001 * 1001 - 1);
  EXPECT_EQ(impl->unpack(corner.raw_code()), (Codes{1000, 1000, 1000, 1000}));
  EXPECT_LT(impl->pack(Codes{7, 7, 7, 7}), impl->pack(Codes{11, 0, 0, 0}));
  for (Word width : {3u, 101u, 55107u})
  {
    Word const edge = width * width * width * width;
    EXPECT_EQ(impl->unpack(edge - 1), Codes(4, width - 1));
    EXPECT_EQ(impl->unpack(edge), (Codes{width, 0, 0, 0}));
  }
  EXPECT_EQ(impl->pack(impl->unpack(last_inline)), last_inline);
  EXPECT_THROW((void)impl->pack(Codes(4, 55110)), std::overflow_error);
}

TEST(ChargePacking, LocatesLargeSquareAndCubeBoundaries)
{
  for (unsigned n : {2u, 3u})
  {
    std::vector<detail::ChargeAxis> const axes(n, {std::nullopt, detail::ChargeSteps::signed_pairs, 2});
    detail::ChargePacking const packing{axes};
    Word const width = n == 2 ? 3037000499 : 2097151;
    Word const first = n == 2 ? width * width : width * width * width;
    EXPECT_EQ(packing.unpack(first - 1), Codes(n, width - 1));
    Codes next(n);
    next.front() = width;
    EXPECT_EQ(packing.unpack(first), next);
    EXPECT_EQ(packing.pack(next), first);
    EXPECT_EQ(packing.pack(packing.unpack(last_inline)), last_inline);
  }
}

// Enumerate each finite prefix explicitly and sort the next set of pairs by
// diagonal, then by the right coordinate. The sorted index is the next prefix rank.
TEST(BoundedCantorPacking, EnumeratesBoundedProductsWithoutGaps)
{
  for (Codes const& widths : std::vector<Codes>{{1, 7}, {8, 1}, {2, 3}, {7, 3}, {3, 7}, {6, 2, 5, 1}, {2, 4, 3, 6}})
  {
    std::vector<std::optional<Word>> counts(widths.begin(), widths.end());
    detail::BoundedCantorPacking const packing{counts};
    std::vector<Codes> states(1);
    for (auto width : widths)
    {
      std::vector<std::pair<Word, Word>> pairs;
      for (Word x = 0; x < states.size(); ++x)
        for (Word y = 0; y < width; ++y) pairs.emplace_back(x + y, y);
      std::ranges::sort(pairs);
      std::vector<Codes> next;
      for (auto [diagonal, y] : pairs)
      {
        next.push_back(states[diagonal - y]);
        next.back().push_back(y);
      }
      states = std::move(next);
    }
    EXPECT_FALSE(packing.contains(states.size()));
    EXPECT_THROW((void)packing.unpack(states.size()), std::invalid_argument);
    for (Word i = 0; i < states.size(); ++i)
    {
      ASSERT_EQ(packing.pack(states[i]), i);
      ASSERT_EQ(packing.unpack(i), states[i]);
    }
  }
}

TEST(BoundedCantorPacking, UnboundedFactorsRetainRecursiveCantorCodes)
{
  detail::BoundedCantorPacking const impl{std::array<std::optional<Word>, 4>{}};
  for (Word n = 0; n < 100; ++n)
  {
    Codes const codes{n, 99 - n, n / 3, n % 7};
    Word rank = codes.front();
    for (std::size_t i = 1; i < codes.size(); ++i)
    {
      Word const diagonal = rank + codes[i];
      rank = diagonal * (diagonal + 1) / 2 + codes[i];
    }
    EXPECT_EQ(impl.pack(codes), rank);
    EXPECT_EQ(impl.unpack(rank), codes);
  }
  EXPECT_THROW((void)impl.pack(Codes{1000, 1000, 1000, 1000}), std::overflow_error);
}

TEST(BoundedCantorPacking, RoundsLargeTriangularBoundariesExactlyInBothCorners)
{
  detail::BoundedCantorPacking const plane{std::array<std::optional<Word>, 2>{}};
  Word const side = (Word{1} << 32) - 1;
  Word const start = side * (side + 1) / 2;
  EXPECT_EQ(plane.unpack(start - 1), (Codes{0, side - 1}));
  EXPECT_EQ(plane.unpack(start), (Codes{side, 0}));
  EXPECT_EQ(plane.unpack(start + 1), (Codes{side - 1, 1}));
  EXPECT_EQ(plane.pack(plane.unpack(last_inline)), last_inline);
  EXPECT_THROW((void)plane.pack(Codes{side + 1, 0}), std::overflow_error);

  Word const width = Word{1} << 31;
  Word const last = width * width - 1;
  detail::BoundedCantorPacking const square{std::array<std::optional<Word>, 2>{width, width}};
  Word const d = width - 2;
  Word const corner = last - d * (d + 1) / 2;
  for (Word rank : {corner - 1, corner, corner + 1, last})
    EXPECT_EQ(square.pack(square.unpack(rank)), rank);
  EXPECT_EQ(square.unpack(corner), (Codes{1, width - 1}));
}

TEST(ChargeArithmetic, WideProductsKeepEveryFactor)
{
  Symmetry const sym{"A:Parity,B:Parity,C:Parity,D:Parity,E:Parity,F:Parity,G:Parity,H:Parity,N:U(1)"};
  auto const a = make_qnum(sym, {{"A", Parity{-1}}, {"H", Parity{-1}}, {"N", 2}});
  auto const b = make_qnum(sym, {{"H", Parity{-1}}, {"N", 1}});
  EXPECT_EQ(a + b, make_qnum(sym, {{"A", Parity{-1}}, {"N", 3}}));
  EXPECT_EQ(dual(a), make_qnum(sym, {{"A", Parity{-1}}, {"H", Parity{-1}}, {"N", -2}}));
  EXPECT_EQ(QNum::identity(sym) + a, a);
}

TEST(ChargePacking, LargeChargeWithFiniteSpectatorsUsesOnlyTheirWidths)
{
  std::string spec = "A:U(1)";
  for (unsigned i = 0; i < 12; ++i)
    spec += ",Q" + std::to_string(i) + ":Z(2)";
  auto const* impl = Symmetry{spec}.impl();
  Codes codes(13);
  codes.front() = Word{1} << 36;
  // Each spectator is saturated. The negative U(1) label is the second
  // tuple on this shell when all the spectators are the identity.
  Word const expected = (codes.front() - 1) * (Word{1} << 24) + 1;
  EXPECT_EQ(impl->pack(codes), expected);
  EXPECT_EQ(impl->unpack(expected), codes);
}

TEST(ChargePacking, CountOverflowPreservesTheInlineRangeInEitherAxisOrder)
{
  for (auto const* spec : {"A:Parity,B:U(1)", "A:U(1),B:Parity", "A:Z(65536),B:U(1),C:Z(64)"})
  {
    auto const* impl = Symmetry{spec}.impl();
    for (Word rank : {Word{0}, Word{1}, Word{3}, last_inline - 1, last_inline})
      ASSERT_EQ(impl->pack(impl->unpack(rank)), rank);
  }
  std::vector<detail::ChargeAxis> const parities(80, {2, detail::ChargeSteps::nonnegative, 1});
  detail::ChargePacking const many{parities};
  EXPECT_TRUE(many.is_finite());
  EXPECT_THROW((void)many.charge_count(), std::overflow_error);
  Codes binary(80);
  std::fill_n(binary.begin(), 63, 1);
  EXPECT_EQ(many.unpack(last_inline), binary);
  binary[63] = 1;
  EXPECT_THROW((void)many.pack(binary), std::overflow_error);
  std::vector<detail::ChargeAxis> const signed_axes(80, {std::nullopt, detail::ChargeSteps::signed_pairs, 2});
  detail::ChargePacking const signed_product{signed_axes};
  Word ternary = last_inline;
  Codes digits(80);
  for (auto& digit : digits)
  {
    digit = ternary % 3;
    ternary /= 3;
  }
  EXPECT_EQ(signed_product.unpack(last_inline), digits);
  EXPECT_EQ(signed_product.pack(digits), last_inline);
  EXPECT_EQ(many.pack(many.unpack(last_inline)), last_inline);
}

} // namespace
