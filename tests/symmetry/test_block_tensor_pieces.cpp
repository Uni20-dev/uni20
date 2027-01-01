#include <uni20/symmetry/block_tensor_pieces.hpp>
#include <uni20/symmetry/u1.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <type_traits>
#include <vector>

namespace
{
using namespace uni20;
using namespace uni20::symmetry;
template <class T> using Matrix = BlockTensor<T, Codomain<BlockSpace>, Domain<BlockSpace>, PackedSparseBlockStorage<>>;

TEST(BlockTensorPieces, SparseIdentityKeepsOnlyStoredKeysAndSplitsEachCharge)
{
  Symmetry sym{"N:U(1)"};
  BlockSpace b(sym, {{QNum::identity(sym), 5}, {make_qnum(sym, {{"N", 1}}), 4}, {make_qnum(sym, {{"N", 2}}), 3}}, "b");
  Matrix<double> a(sym, Codomain{b}, Domain{b}, {BlockKey<2>{{0, 0}}, BlockKey<2>{{2, 2}}});
  double value = 0;
  for (auto& entry : a.storage().buffer())
    entry = ++value;
  std::vector<std::size_t> widths;
  auto result = contract_in_pieces(a, 2, [&](auto const& piece) {
    EXPECT_EQ(piece.domain().template space<0>().label(), "b");
    EXPECT_EQ(piece.stored_block_count(), 1u);
    widths.push_back(piece.block_by_ordinal(0).extent(1));
    return piece;
  });
  EXPECT_EQ(widths, (std::vector<std::size_t>{2, 2, 1, 2, 1}));
  EXPECT_EQ(result.domain(), a.domain());
  EXPECT_TRUE(std::ranges::equal(result.stored_keys(), a.stored_keys()));
  EXPECT_TRUE(std::ranges::equal(result.storage().buffer(), a.storage().buffer()));
}

TEST(BlockTensorPieces, EmptyInputStillDeterminesResultSpaces)
{
  auto sym = Symmetry::trivial();
  BlockSpace b(sym, {{QNum::identity(sym), 3}}, "b");
  for (auto const& leg : {BlockSpace(sym, "empty"), b})
  {
    Matrix<double> a(sym, Codomain{b}, Domain{leg}, std::vector<BlockKey<2>>{});
    auto identity = [](auto const& piece) { return piece; };
    auto result = contract_in_pieces(a, 2, identity);
    EXPECT_EQ(result.domain(), a.domain());
    EXPECT_EQ(result.codomain(), a.codomain());
    EXPECT_TRUE(result.stored_keys().empty());
    EXPECT_THROW(static_cast<void>(contract_in_pieces(a, 0, identity)), std::invalid_argument);
    EXPECT_THROW(static_cast<void>(contract_in_pieces(a, -1, identity)), std::invalid_argument);
  }
}

TEST(BlockTensorPieces, PartialOutputBlockIsRejected)
{
  auto sym = Symmetry::trivial();
  BlockSpace b(sym, {{QNum::identity(sym), 3}});
  Matrix<double> a(sym, Codomain{b}, Domain{b}, {BlockKey<2>{{0, 0}}});
  auto drop_tail = [](auto const& piece) {
    using Piece = std::remove_cvref_t<decltype(piece)>;
    if (piece.block_by_ordinal(0).extent(1) == 1)
      return Piece(piece.symmetry(), piece.codomain(), piece.domain(), std::vector<BlockKey<2>>{});
    return piece;
  };
  EXPECT_THROW(static_cast<void>(contract_in_pieces(a, 2, drop_tail)), std::invalid_argument);
}

#if UNI20_HAS_MPREAL
TEST(BlockTensorPieces, RealProductKeepsWorkingPrecisionAndLowBits)
{
  auto sym = Symmetry::trivial();
  BlockSpace b(sym, {{QNum::identity(sym), 3}});
  auto const p = Precision::bits(173);
  BlockKey<2> key{{0, 0}};
  Matrix<mpreal> a(sym, Codomain{b}, Domain{b}, {key}, p);
  auto const x = mpreal(1, p) + math::ldexp(mpreal(1, p), -151);
  for (index_type i = 0; i < 3; ++i)
    a.block(key)[i, i] = x;
  auto result = contract_in_pieces(a, 2, [&](auto const& piece) {
    EXPECT_EQ(precision_of(piece), p);
    return contract_adjacent<1>(a, piece);
  });
  EXPECT_EQ(precision_of(result), p);
  for (index_type i = 0; i < 3; ++i)
  {
    EXPECT_EQ((result.block(key)[i, i]), x * x);
    EXPECT_EQ(precision_of(result.block(key)[i, i]), p);
  }
}
#endif
} // namespace
