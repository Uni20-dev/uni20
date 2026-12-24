#include <uni20/symmetry/block_space.hpp>
#include <uni20/symmetry/local_space.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <vector>

using namespace uni20;
using namespace uni20::symmetry;

TEST(BlockSpaceTest, TracksMembershipAndDimensions)
{
  Symmetry const sym{"N:U(1)"};

  BlockSpace space(sym,
                   {
                       {make_qnum(sym, {{"N", 1}}), 2},
                       {make_qnum(sym, {{"N", -1}}), 3},
                   },
                   "bond");

  EXPECT_EQ(space.size(), 2);
  EXPECT_EQ(space.total_dim(), 5);
  EXPECT_FALSE(space.empty());
  EXPECT_EQ(space.label(), "bond");
  EXPECT_TRUE(space.contains(make_qnum(sym, {{"N", 1}})));
  EXPECT_FALSE(space.contains(make_qnum(sym, {{"N", 0}})));

  EXPECT_THROW(static_cast<void>(BlockSpace(sym, {{make_qnum(sym, {{"N", 0}}), 0}})), std::invalid_argument);
}

TEST(BlockSpaceTest, CanonicalizesSectorsAndRejectsDuplicates)
{
  Symmetry const sym{"N:U(1)"};

  std::vector<BlockSector> const sectors{
      {make_qnum(sym, {{"N", -1}}), 3},
      {make_qnum(sym, {{"N", 0}}), 1},
      {make_qnum(sym, {{"N", 1}}), 2},
  };
  BlockSpace const space(sym, sectors);

  QNumList charges(sym);
  for (auto const& sector : sectors)
    charges.push_back(sector.q);
  charges.sort();
  EXPECT_EQ(space.qnums(), charges);
  EXPECT_TRUE(std::ranges::is_sorted(space.qnums()));

  ASSERT_EQ(space.size(), 3);
  EXPECT_EQ(u1_component(space[0].q, "N"), U1{0});
  EXPECT_EQ(u1_component(space[1].q, "N"), U1{1});
  EXPECT_EQ(u1_component(space[2].q, "N"), U1{-1});

  EXPECT_THROW(static_cast<void>(BlockSpace(sym,
                                            {
                                                {make_qnum(sym, {{"N", 1}}), 2},
                                                {make_qnum(sym, {{"N", 1}}), 3},
                                            })),
               std::invalid_argument);
}

TEST(BlockSpaceTest, EmptySpaceRetainsSymmetryAndLabelRemainsMutable)
{
  Symmetry const sym{"N:U(1)"};
  BlockSpace space(sym, "left");

  EXPECT_TRUE(space.empty());
  EXPECT_EQ(space.symmetry(), sym);
  EXPECT_EQ(space.label(), "left");

  auto same = space;
  EXPECT_EQ(same, space);
  same.set_label("right");
  EXPECT_NE(same, space);
  EXPECT_EQ(same.symmetry(), sym);
}

#ifndef NDEBUG
TEST(BlockSpaceDeathTest, RequiresValidSymmetryAndMatchingCharges)
{
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  Symmetry const sym{"N:U(1)"};
  auto const other = QNum::identity(Symmetry{"Sz:U(1)"});
  BlockSpace const empty(sym);

  EXPECT_DEATH(static_cast<void>(BlockSpace(Symmetry{})), "BlockSpace::BlockSpace");
  EXPECT_DEATH(static_cast<void>(BlockSpace(sym, {{QNum{}, 1}})), "BlockSpace::BlockSpace");
  EXPECT_DEATH(static_cast<void>(BlockSpace(sym, {{other, 1}})), "BlockSpace::BlockSpace");
  EXPECT_DEATH(empty.contains(QNum{}), "BlockSpace::contains");
  EXPECT_DEATH(empty.contains(other), "BlockSpace::contains");
}
#endif

TEST(BlockSpaceTest, QNumListRegularizationProducesCanonicalBlockSpace)
{
  Symmetry const sym{"N:U(1)"};

  QNumList list(sym, {
                         make_qnum(sym, {{"N", 1}}),
                         make_qnum(sym, {{"N", -1}}),
                         make_qnum(sym, {{"N", 1}}),
                         make_qnum(sym, {{"N", 0}}),
                         make_qnum(sym, {{"N", -1}}),
                     });

  auto const regularized = regularize(list);

  ASSERT_EQ(regularized.regular.size(), 3);
  EXPECT_EQ(u1_component(regularized.regular[0].q, "N"), U1{0});
  EXPECT_EQ(regularized.regular[0].dim, 1);
  EXPECT_EQ(u1_component(regularized.regular[1].q, "N"), U1{1});
  EXPECT_EQ(regularized.regular[1].dim, 2);
  EXPECT_EQ(u1_component(regularized.regular[2].q, "N"), U1{-1});
  EXPECT_EQ(regularized.regular[2].dim, 2);

  ASSERT_EQ(regularized.block_index.size(), list.size());
  ASSERT_EQ(regularized.block_offset.size(), list.size());
  EXPECT_EQ(regularized.block_index[0], 1);
  EXPECT_EQ(regularized.block_offset[0], 0);
  EXPECT_EQ(regularized.block_index[1], 2);
  EXPECT_EQ(regularized.block_offset[1], 0);
  EXPECT_EQ(regularized.block_index[2], 1);
  EXPECT_EQ(regularized.block_offset[2], 1);
  EXPECT_EQ(regularized.block_index[3], 0);
  EXPECT_EQ(regularized.block_offset[3], 0);
  EXPECT_EQ(regularized.block_index[4], 2);
  EXPECT_EQ(regularized.block_offset[4], 1);

  QNumList const restored(sym, list.codes());
  LocalSpace const local(restored, "physical");
  EXPECT_EQ(local.symmetry(), sym);
  EXPECT_EQ(local.label(), "physical");
  ASSERT_EQ(local.size(), list.size());
  for (std::size_t i = 0; i < list.size(); ++i)
    EXPECT_EQ(local[i], list[i]);

  auto const from_codes = regularize(restored);
  EXPECT_EQ(from_codes.original, list);
  EXPECT_EQ(from_codes.block_index, regularized.block_index);
  EXPECT_EQ(from_codes.block_offset, regularized.block_offset);
  EXPECT_EQ(to_block_space(restored), regularized.regular);

  auto const as_block_space = to_block_space(list);
  EXPECT_EQ(as_block_space, regularized.regular);
}
