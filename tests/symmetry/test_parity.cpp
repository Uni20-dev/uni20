#include <uni20/symmetry/block_tensor_permute.hpp>
#include <uni20/symmetry/block_tensor_svd.hpp>
#include <uni20/symmetry/parity.hpp>
#include <uni20/symmetry/qnum.hpp>

#include <fmt/format.h>
#include <fmt/ranges.h>
#include <gtest/gtest.h>

#include <array>
#include <concepts>
#include <format>
#include <limits>
#include <sstream>
#include <unordered_set>

namespace
{
using namespace uni20;
using namespace uni20::symmetry;

constexpr Parity even{+1};
constexpr Parity odd{-1};
static_assert(Parity{} == even);
static_assert(odd + odd == even && dual(odd) == odd && even < odd);
static_assert(!std::constructible_from<Parity, double>);
static_assert(!std::convertible_to<int, Parity>);

TEST(ParityTest, AcceptsOnlyTheTwoCharacters)
{
  EXPECT_EQ(Parity{1u}, even);
  EXPECT_THROW((void)Parity{0}, std::invalid_argument);
  EXPECT_THROW((void)Parity{-2}, std::invalid_argument);
  EXPECT_THROW((void)Parity{2}, std::invalid_argument);
  EXPECT_THROW((void)Parity{std::numeric_limits<unsigned>::max()}, std::invalid_argument);
  EXPECT_EQ((std::unordered_set<Parity>{even, odd, even}).size(), 2u);

  for (auto a : {even, odd})
  {
    EXPECT_EQ(dual(a), a);
    EXPECT_EQ(degree(a), 1);
    EXPECT_EQ(qdim(a), 1.0);
    for (auto b : {even, odd})
    {
      EXPECT_EQ((a + b).value(), a.value() * b.value());
      EXPECT_EQ(a - b, a + b);
    }
  }
}

TEST(ParityTest, FormatsNumbersOrBareSigns)
{
  EXPECT_EQ(to_string(even), "1");
  EXPECT_EQ(std::format("{}", odd), "-1");
  EXPECT_EQ(fmt::format("{:r} {:r}", even, odd), "1 -1");
  EXPECT_EQ(std::format("{:p} {:p}", even, odd), "+ -");
  EXPECT_EQ(fmt::format("{:+} {:+}", even, odd), "+1 -1");
  EXPECT_EQ(std::format("{:+:>{}}", even, 4), "  +1");
  EXPECT_EQ(fmt::format("{:+:r} {:+:p}", even, even), "+1 +");
  EXPECT_EQ(fmt::format("{:+>4}", even), "+++1");
  std::array const charges{even, odd};
  EXPECT_EQ(fmt::format("{}", charges), "[1, -1]");
  EXPECT_EQ(fmt::format("{::+}", charges), "[+1, -1]");
  EXPECT_EQ(fmt::format("{::p}", charges), "[+, -]");
  std::ostringstream out;
  out << even << ' ' << odd;
  EXPECT_EQ(out.str(), "1 -1");
}

TEST(ParityTest, PacksExtractsAndCoercesNamedFactors)
{
  Symmetry const p{"P:Parity"};
  auto const plus = make_qnum(p, {{"P", even}});
  auto const minus = make_qnum(p, {{"P", odd}});
  EXPECT_EQ(plus, QNum::identity(p));
  EXPECT_EQ(plus, make_qnum(p, {}));
  EXPECT_EQ(plus.raw_code(), 0u);
  EXPECT_EQ(minus.raw_code(), 1u);
  EXPECT_EQ(dual(minus), minus);
  EXPECT_EQ(degree(minus), 1);
  EXPECT_EQ(qdim(minus), 1.0);
  EXPECT_EQ(plus + minus, minus);
  EXPECT_EQ(minus + minus, plus);
  EXPECT_EQ(parity_component(minus, "P"), odd);
  EXPECT_THROW((void)parity_component(QNum(p, 2), "P"), std::invalid_argument);

  Symmetry const mixed{"N:U(1),P:Parity,Q:Z(3)"};
  auto const q = make_qnum(mixed, {{"P", odd}, {"N", U1{0.5}}, {"Q", Z(3)(1)}});
  EXPECT_EQ(parity_component(q, "P"), odd);
  EXPECT_EQ(to_string(q), "N=0.5,P=-1,Q=1");
  EXPECT_EQ(fmt::format("{:types:p}", q), "N:U(1)=½,P:Parity=-,Q:Z(3)=1");
  EXPECT_EQ(std::format("{:values:r}", q), "1/2,-1,1");
  EXPECT_EQ(fmt::format("{:p}", plus), "P=+");
  EXPECT_EQ(to_string(q + q), "N=1,P=1,Q=2");
  EXPECT_TRUE(is_identity(q + dual(q)));
  EXPECT_EQ(coerce(coerce(minus, mixed), p), minus);
  EXPECT_THROW((void)parity_component(q, "Q"), std::invalid_argument);
  EXPECT_THROW((void)parity_component(q, "missing"), std::invalid_argument);
  EXPECT_THROW((void)make_qnum(p, {{"P", Z(2)(1)}}), std::invalid_argument);
  EXPECT_THROW((void)make_qnum(p, {{"P", -1}}), std::invalid_argument);
  EXPECT_THROW((void)make_qnum(mixed, {{"N", odd}}), std::invalid_argument);
  EXPECT_THROW((void)coerce(minus, Symmetry{"P:Z(2)"}), std::invalid_argument);
}

TEST(ParityTest, ConservesTheProductAndSwapsOddLegsWithPositiveAmplitude)
{
  Symmetry const sym{"P:Parity"};
  auto const qe = QNum::identity(sym);
  auto const qo = make_qnum(sym, {{"P", odd}});
  BlockSpace const leg(sym, {{qe, 1}, {qo, 2}});
  using Tensor =
      BlockTensor<double, Codomain<BlockSpace>, Domain<BlockSpace, BlockSpace>, PackedCompleteBlockStorage<>>;
  using Key = Tensor::key_type;
  Tensor t(sym, Codomain{leg}, Domain{leg, leg});
  ASSERT_EQ(t.stored_block_count(), 4u);
  for (std::size_t a : {0u, 1u})
    for (std::size_t b : {0u, 1u})
      for (std::size_t c : {0u, 1u})
        EXPECT_EQ(t.is_legal(Key{{c, a, b}}), (a ^ b) == c);

  // The output is even and both inputs are odd.
  Key const even_odd_odd{{0, 1, 1}};
  t.block(even_odd_odd)[0, 1, 0] = 7.0;
  auto swapped = permute<0, 2, 1>(t);
  EXPECT_EQ((swapped.block(even_odd_odd)[0, 0, 1]), 7.0);
}

TEST(ParityTest, EqualSingularValuesAreOrderedEvenThenOdd)
{
  Symmetry const sym{"P:Parity"};
  auto const qe = QNum::identity(sym);
  auto const qo = make_qnum(sym, {{"P", odd}});
  BlockSpace const leg(sym, {{qe, 1}, {qo, 1}});
  using Matrix = BlockTensor<double, Codomain<BlockSpace>, Domain<BlockSpace>, PackedCompleteBlockStorage<>>;
  Matrix t(sym, Codomain{leg}, Domain{leg});
  t.block(Matrix::key_type{{0, 0}})[0, 0] = 2.0;
  t.block(Matrix::key_type{{1, 1}})[0, 0] = -2.0;
  auto const decomposition = block_svd(t);
  auto const spectrum = decomposition.spectrum();
  ASSERT_EQ(spectrum.size(), 2u);
  EXPECT_EQ(spectrum[0].id.sector, qe);
  EXPECT_EQ(spectrum[1].id.sector, qo);
  EXPECT_EQ(spectrum[0].singular_value, 2.0);
  EXPECT_EQ(spectrum[1].singular_value, 2.0);
}
} // namespace
