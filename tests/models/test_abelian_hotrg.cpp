#include "../../examples/models/abelian_hotrg.hpp"
#include <gtest/gtest.h>

#include <cstddef>
#include <stdexcept>

namespace
{
using namespace uni20;
using namespace uni20::symmetry;
using uni20::examples::abelian_hotrg::charge_group;

TEST(AbelianHotrgCharges, U1MatchesUpstreamCharges)
{
  Symmetry const sym{"N:U(1)"};
  auto const group = charge_group::of(sym);
  EXPECT_EQ(group.name(), "N");
  EXPECT_EQ(group.order(), 0u);
  EXPECT_EQ(group.label(make_qnum(sym, {{"N", -3}})), -3);
  EXPECT_EQ(group.identity(), 0);
  EXPECT_EQ(group.dual(-3), 3);
  EXPECT_EQ(group.add(2, -5), -3);
  EXPECT_EQ(group.distance(-4), 4);
  EXPECT_TRUE(group.self_dual(0));
  EXPECT_FALSE(group.self_dual(1));
  EXPECT_TRUE(group.representative(0));
  EXPECT_TRUE(group.representative(2));
  EXPECT_FALSE(group.representative(-2));
  EXPECT_TRUE(group.has_twist());
  EXPECT_TRUE(group.twist_flips(-3));
  EXPECT_FALSE(group.twist_flips(4));
  EXPECT_EQ(group.qnum(5), make_qnum(sym, {{"N", 5}}));
}

TEST(AbelianHotrgCharges, ZnUsesResidues)
{
  Symmetry const sym{"Q:Z(3)"};
  auto const group = charge_group::of(sym);
  EXPECT_EQ(group.order(), 3u);
  EXPECT_EQ(group.label(make_qnum(sym, {{"Q", Z(3)(2)}})), 2);
  EXPECT_EQ(group.label(make_qnum(sym, {{"Q", Z(3)(-1)}})), 2);
  EXPECT_EQ(group.dual(1), 2);
  EXPECT_EQ(group.dual(0), 0);
  EXPECT_EQ(group.add(2, 2), 1);
  EXPECT_EQ(group.distance(2), 1);
  EXPECT_TRUE(group.representative(1));
  EXPECT_FALSE(group.representative(2));
  EXPECT_FALSE(group.has_twist());
  EXPECT_THROW(static_cast<void>(group.twist_flips(1)), std::invalid_argument);
  EXPECT_EQ(group.qnum(2), make_qnum(sym, {{"Q", Z(3)(2)}}));
}

TEST(AbelianHotrgCharges, EvenZnHasASelfDualChargeAndATwist)
{
  auto const four = charge_group::of(Symmetry{"Q:Z(4)"});
  EXPECT_TRUE(four.self_dual(2));
  EXPECT_TRUE(four.representative(2));
  EXPECT_EQ(four.distance(2), 2);
  EXPECT_TRUE(four.has_twist());
  EXPECT_TRUE(four.twist_flips(3));
  EXPECT_FALSE(four.twist_flips(2));

  auto const two = charge_group::of(Symmetry{"Q:Z(2)"});
  EXPECT_TRUE(two.self_dual(1));
  EXPECT_TRUE(two.representative(1));
}

TEST(AbelianHotrgCharges, RefusesWhatItCannotDescribe)
{
  EXPECT_THROW(static_cast<void>(charge_group::of(Symmetry{"A:U(1),B:U(1)"})), std::invalid_argument);
  EXPECT_THROW(static_cast<void>(charge_group::of(Symmetry::trivial())), std::invalid_argument);
  EXPECT_THROW(static_cast<void>(charge_group::of(Symmetry{"P:Parity"})), std::invalid_argument);
  EXPECT_THROW(static_cast<void>(charge_group::of(Symmetry{"Q:Z(1073741825)"})), std::invalid_argument);

  Symmetry const sym{"Q:Z(3)"};
  auto const group = charge_group::of(sym);
  EXPECT_THROW(static_cast<void>(group.label(make_qnum(sym, {{"Q", Z(3)(half_int{0.5})}}))), std::invalid_argument);
}

TEST(AbelianHotrgCharges, ChargesOfReadsASpaceInSectorOrder)
{
  Symmetry const sym{"N:U(1)"};
  auto const group = charge_group::of(sym);
  BlockSpace const space(sym, {{make_qnum(sym, {{"N", 1}}), 2}, {make_qnum(sym, {{"N", -1}}), 3}});
  auto const labels = uni20::examples::abelian_hotrg::charges_of(space);
  ASSERT_EQ(labels.size(), space.size());
  for (std::size_t i = 0; i < labels.size(); ++i)
    EXPECT_EQ(labels[i], group.label(space.sectors()[i].q));
  EXPECT_EQ(group.labels_of(space), labels);
}
} // namespace
