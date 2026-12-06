#include <uni20/symmetry/qnum.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <numeric>
#include <optional>
#include <vector>

namespace
{
using namespace uni20;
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
  EXPECT_EQ(make_qnum(huge, {{"P", Parity{-1}}}).raw_code(), 3u);
  EXPECT_TRUE(is_identity(QNum(huge, last_inline) + dual(QNum(huge, last_inline))));
  EXPECT_THROW((void)make_qnum(huge, {{"Q", zn_component(q, "Q")}, {"P", Parity{-1}}, {"R", Parity{-1}}}),
               std::overflow_error);
  Symmetry const infinite{"Q:Z(2305843009213693952),P:Parity,R:Parity,N:U(1)"};
  EXPECT_FALSE(infinite.is_finite());
  EXPECT_EQ(infinite.charge_count(), std::nullopt);
}

TEST(ChargePacking, ThreefoldAndParityHaveTheAgreedTwelveCodes)
{
  Symmetry const sym{"Q:Z(3),P:Parity"};
  std::array const twice{0, 1, -1, 0, 2, -2, 1, -1, 3, 2, -2, 3};
  std::array const signs{1, 1, 1, -1, 1, 1, -1, -1, 1, -1, -1, -1};
  for (Word i = 0; i < twice.size(); ++i)
  {
    auto const z = Z(3)(from_twice(twice[i]));
    auto const p = Parity{signs[i]};
    EXPECT_EQ(make_qnum(sym, {{"Q", z}, {"P", p}}).raw_code(), i);
    EXPECT_EQ(zn_component(QNum(sym, i), "Q"), z);
    EXPECT_EQ(parity_component(QNum(sym, i), "P"), p);
  }
  EXPECT_THROW((void)QNum(sym, twice.size()), std::invalid_argument);
}

// Enumerate a Cartesian box independently of the counting algorithm; restrict infinite
// factors to complete shells. The ordering key is total steps, then reversed local codes.
void check_order(std::string_view spec, Codes const& widths, Word max_grade)
{
  Symmetry const sym{spec};
  auto const* impl = sym.impl();
  auto grade_sum = [](Codes const& codes) {
    return std::accumulate(codes.begin(), codes.end(), Word{0}, [](Word sum, Word c) { return sum + (c + 1) / 2; });
  };
  std::vector<Codes> states(1);
  for (Word n : widths)
  {
    std::vector<Codes> expanded;
    for (auto const& prefix : states)
      for (Word c = 0; c < n; ++c)
      {
        auto s = prefix;
        s.push_back(c);
        if (grade_sum(s) <= max_grade) expanded.push_back(std::move(s));
      }
    states = std::move(expanded);
  }
  std::ranges::sort(states, [&](Codes const& a, Codes const& b) {
    auto const da = grade_sum(a), db = grade_sum(b);
    if (da != db) return da < db;
    return std::lexicographical_compare(a.rbegin(), a.rend(), b.rbegin(), b.rend());
  });
  for (Word i = 0; i < states.size(); ++i)
  {
    ASSERT_EQ(impl->pack(states[i]), i) << spec;
    ASSERT_EQ(impl->unpack(i), states[i]) << spec;
  }
}

TEST(ChargePacking, RanksEveryTupleInFiniteAndMixedProducts)
{
  check_order("A:Parity,B:Parity", {2, 2}, 2);
  check_order("A:Parity,B:Z(7)", {2, 14}, 8);
  check_order("A:Z(3),B:Z(4),C:Parity", {6, 8, 2}, 8);
  check_order("A:U(1),B:Z(3),C:Parity,D:U(1)", {17, 6, 2, 17}, 8);
  check_order("A:Parity,B:U(1)", {2, 133}, 66);
  check_order("A:U(1),B:Parity", {133, 2}, 66);
}

TEST(ChargePacking, CountsLargeShellsWithoutATableProportionalToRadius)
{
  Symmetry const sym{"A:U(1),B:U(1),C:U(1)"};
  // A ball of radius s in Z^3 contains 1 + 6s + 12 choose(s,2) + 8 choose(s,3).
  Word const s = 1000000;
  Word const start = 1 + 6 * s + 6 * s * (s - 1) + 4 * (s * (s - 1) * (s - 2) / 3);
  auto const first = make_qnum(sym, {{"A", U1{from_twice(static_cast<std::int64_t>(s + 1))}}});
  EXPECT_EQ(first.raw_code(), start);
  EXPECT_EQ(QNum(sym, start), dual(dual(first)));
  for (auto const* spec : {"A:U(1),B:Parity,C:Z(3)", "A:Z(97),B:U(1),C:Z(101),D:U(1)"})
  {
    Symmetry const mixed{spec};
    auto const* impl = mixed.impl();
    for (Word rank : {Word{3214567238}, Word{1} << 58, last_inline})
      EXPECT_EQ(impl->pack(impl->unpack(rank)), rank);
  }
}

TEST(ChargePacking, FiniteSpectatorsHaveAnExactLargeChargeRank)
{
  // Each Z(2) factor has four states of mean grade one. The U(1) interval
  // at each point of this finite product has width 2*(r-1-spectator_grade)+1.
  std::string spec = "A:U(1)";
  for (unsigned i = 0; i < 12; ++i)
    spec += ",Q" + std::to_string(i) + ":Z(2)";
  Symmetry const sym{spec};
  Word const r = Word{1} << 36;
  Word const expected = (Word{1} << 24) * (2 * r - 25);
  auto const q = make_qnum(sym, {{"A", U1{from_twice(static_cast<std::int64_t>(r))}}});
  EXPECT_EQ(q.raw_code(), expected);
  EXPECT_EQ(u1_component(QNum(sym, expected), "A"), U1{from_twice(static_cast<std::int64_t>(r))});
}

TEST(ChargePacking, ManyParityFactorsOrderByNumberOfOddCharges)
{
  std::string spec;
  for (unsigned i = 0; i < 80; ++i)
    spec += (i ? "," : "") + std::string{"P"} + std::to_string(i) + ":Parity";
  Symmetry const many{spec};
  EXPECT_TRUE(many.is_finite());
  EXPECT_THROW((void)many.charge_count(), std::overflow_error);
  Codes single(80);
  single.back() = 1;
  EXPECT_EQ(many.impl()->pack(single), 80u);
  EXPECT_EQ(many.impl()->pack(many.impl()->unpack(last_inline)), last_inline);
}
} // namespace
