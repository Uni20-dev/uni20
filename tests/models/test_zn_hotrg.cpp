#include "../../examples/models/u1_hotrg.hpp"
#include "../numerics/precision_cases.hpp"
#include <gtest/gtest.h>

#include <cstddef>
#include <map>
#include <stdexcept>
#include <vector>

namespace
{
using namespace uni20;
using namespace uni20::symmetry;
using namespace uni20::test;
namespace hotrg = uni20::examples::u1_hotrg;
using hotrg::charge_group;
using hotrg::idx;

// The element types uni20::block_svd has a provider for, as in test_u1_hotrg.cpp.
using Cases = testing::Types<PrecisionCase<PrecisionKind::float32, false>, PrecisionCase<PrecisionKind::float64, false>
#if UNI20_HAS_MPLAPACK_FLOAT128
                             ,
                             PrecisionCase<PrecisionKind::float128, false>
#endif
                             >;

TEST(HotrgChargeGroup, U1UsesTheIntegerCharge)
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

TEST(HotrgChargeGroup, ZnUsesResidues)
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

TEST(HotrgChargeGroup, EvenZnHasASelfDualChargeAndATwist)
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

TEST(HotrgChargeGroup, RefusesWhatItCannotDescribe)
{
  EXPECT_THROW(static_cast<void>(charge_group::of(Symmetry{"A:U(1),B:U(1)"})), std::invalid_argument);
  EXPECT_THROW(static_cast<void>(charge_group::of(Symmetry::trivial())), std::invalid_argument);
  EXPECT_THROW(static_cast<void>(charge_group::of(Symmetry{"P:Parity"})), std::invalid_argument);
  EXPECT_THROW(static_cast<void>(charge_group::of(Symmetry{"Q:Z(1073741825)"})), std::invalid_argument);

  Symmetry const sym{"Q:Z(3)"};
  auto const group = charge_group::of(sym);
  EXPECT_THROW(static_cast<void>(group.label(make_qnum(sym, {{"Q", Z(3)(half_int{0.5})}}))), std::invalid_argument);
}

TEST(HotrgChargeGroup, ChargesOfReadsASpaceInSectorOrder)
{
  Symmetry const sym{"N:U(1)"};
  auto const group = charge_group::of(sym);
  BlockSpace const space(sym, {{make_qnum(sym, {{"N", 1}}), 2}, {make_qnum(sym, {{"N", -1}}), 3}});
  auto const labels = uni20::examples::u1_hotrg::charges_of(space);
  ASSERT_EQ(labels.size(), space.size());
  for (std::size_t i = 0; i < labels.size(); ++i)
    EXPECT_EQ(labels[i], group.label(space.sectors()[i].q));
  EXPECT_EQ(group.labels_of(space), labels);
}

TEST(HotrgChargeGroup, CutRefusesTwoFactors)
{
  Symmetry const sym{"A:U(1),B:U(1)"};
  auto const q = QNum::identity(sym);
  BlockSpace const a(sym, {{q, 2}}, "a"), b(sym, {{q, 2}}, "b");
  hotrg::site_tensor<double> theta(sym, Codomain{a, b}, Domain{a, b}, {BlockKey<4>{{0, 0, 0, 0}}});
  auto block = theta.block_by_ordinal(0);
  block[0, 0, 0, 0] = 9;
  block[1, 0, 1, 0] = 5;
  block[0, 1, 0, 1] = 5;
  block[1, 1, 1, 1] = 2;
  hotrg::cut_record<double> record;
  EXPECT_THROW((void)hotrg::detail::cut_isometry(theta, hotrg::cut_rule{.total = 2}, record), std::invalid_argument);
  EXPECT_TRUE(record.spectrum.empty());
}

// ---------------------------------------------------------------------------------------------
// The cut on hand-made spectra: self-dual charges and missing duals
// ---------------------------------------------------------------------------------------------

template <class C> class ZnHotrgCuts : public PrecisionTest<C> {};
TYPED_TEST_SUITE(ZnHotrgCuts, Cases);

// The pairs rule with a largest bond dimension.
hotrg::cut_rule pairs_rule(idx total) { return {.kind = hotrg::cut_kind::conjugate_pairs, .total = total}; }

TYPED_TEST(ZnHotrgCuts, ZTwoLabelOneCountsOnce)
{
  using C = TypeParam;
  using R = typename C::real_type;
  // In Z(2) the label 1 is its own dual: each of its states is a unit of cost 1.
  auto const g = charge_group::of(Symmetry{"Q:Z(2)"});
  std::map<int, std::vector<R>> const spectrum{{0, {C::real(1), C::real(1) / 2}},
                                               {1, {C::real(8) / 10, C::real(1) / 10}}};
  EXPECT_EQ(hotrg::detail::counts_for(g, spectrum, pairs_rule(3)), (std::map<int, idx>{{0, 2}, {1, 1}}));
}

TYPED_TEST(ZnHotrgCuts, ZFourLabelTwoIsSelfDual)
{
  using C = TypeParam;
  using R = typename C::real_type;
  // In Z(4) the labels 1 and 3 are a pair of cost 2, and the label 2 is its own dual.
  auto const g = charge_group::of(Symmetry{"Q:Z(4)"});
  std::map<int, std::vector<R>> const spectrum{
      {0, {C::real(1)}}, {1, {C::real(9) / 10}}, {2, {C::real(8) / 10}}, {3, {C::real(9) / 10}}};
  EXPECT_EQ(hotrg::detail::counts_for(g, spectrum, pairs_rule(3)), (std::map<int, idx>{{0, 1}, {1, 1}, {3, 1}}));
  EXPECT_EQ(hotrg::detail::counts_for(g, spectrum, pairs_rule(4)),
            (std::map<int, idx>{{0, 1}, {1, 1}, {2, 1}, {3, 1}}));
}

TYPED_TEST(ZnHotrgCuts, MissingDualKeepsNoUnpairedCharge)
{
  using C = TypeParam;
  using R = typename C::real_type;
  // The label 1 of Z(3) has no partner 2 in the spectrum, so the pairs rule keeps none of its states.
  auto const g = charge_group::of(Symmetry{"Q:Z(3)"});
  std::map<int, std::vector<R>> const spectrum{{0, {C::real(1)}}, {1, {C::real(9) / 10}}};
  std::map<int, idx> counts;
  EXPECT_NO_THROW(counts = hotrg::detail::counts_for(g, spectrum, pairs_rule(5)));
  EXPECT_EQ(counts, (std::map<int, idx>{{0, 1}}));
}

TYPED_TEST(ZnHotrgCuts, ExplicitCountsAreNotCutByTheDistanceBound)
{
  using C = TypeParam;
  using R = typename C::real_type;
  // `max_charge` bounds the charges a rule chooses among.  Explicit D_q are the whole rule: a listed
  // charge beyond the bound is kept, and a listed charge keeps at most the states it has.
  auto const g = charge_group::of(Symmetry{"Q:Z(3)"});
  std::map<int, std::vector<R>> const spectrum{
      {0, {C::real(1), C::real(1) / 2}}, {1, {C::real(9) / 10}}, {2, {C::real(9) / 10}}};
  hotrg::cut_rule rule{.kind = hotrg::cut_kind::global, .total = 3, .max_charge = 0};
  EXPECT_EQ(hotrg::detail::counts_for(g, spectrum, rule), (std::map<int, idx>{{0, 2}}));
  rule.sector_counts = {{0, 1}, {1, 1}, {2, 3}};
  EXPECT_EQ(hotrg::detail::counts_for(g, spectrum, rule), (std::map<int, idx>{{0, 1}, {1, 1}, {2, 1}}));

  // The same for U(1), where the bound is on abs(q).
  auto const u1 = charge_group::of(Symmetry{"N:U(1)"});
  std::map<int, std::vector<R>> const xy{{-2, {C::real(1) / 4}}, {0, {C::real(1)}}, {2, {C::real(1) / 4}}};
  hotrg::cut_rule bounded{.kind = hotrg::cut_kind::global, .total = 3, .max_charge = 1};
  EXPECT_EQ(hotrg::detail::counts_for(u1, xy, bounded), (std::map<int, idx>{{0, 1}}));
  bounded.sector_counts = {{0, 1}, {2, 1}};
  EXPECT_EQ(hotrg::detail::counts_for(u1, xy, bounded), (std::map<int, idx>{{0, 1}, {2, 1}}));
}

TYPED_TEST(ZnHotrgCuts, ZFourAsymmetryComesFromTheConjugatePair)
{
  using C = TypeParam;
  using R = typename C::real_type;
  // In Z(4) the pair (1, 3) is the only one with a partner other than itself, so the mismatch
  // of its kept states is the record's conjugate asymmetry, and the self-dual 0 and 2 add none.
  auto const g = charge_group::of(Symmetry{"Q:Z(4)"});
  hotrg::cut_record<R> record;
  record.spectrum = {{0, {C::real(1)}}, {1, {C::real(8) / 10}}, {2, {C::real(5) / 10}}, {3, {C::real(6) / 10}}};
  for (auto const& [q, values] : record.spectrum)
    record.trace += values.front();
  hotrg::detail::tally(g, record, pairs_rule(4));
  EXPECT_EQ(record.kept, (std::map<int, idx>{{0, 1}, {1, 1}, {2, 1}, {3, 1}}));
  expect_equal(record.discarded, C::real(0));
  R const expected = (C::real(8) / 10 - C::real(6) / 10) / (C::real(8) / 10);
  expect_error_at_most(record.conjugate_asymmetry, expected, 4 * C::epsilon());

  // The self-dual labels alone: unequal, but neither is the other's partner.
  hotrg::cut_record<R> self_dual;
  self_dual.spectrum = {{0, {C::real(1)}}, {2, {C::real(5) / 10}}};
  self_dual.trace = C::real(15) / 10;
  hotrg::detail::tally(g, self_dual, pairs_rule(2));
  EXPECT_EQ(self_dual.kept, (std::map<int, idx>{{0, 1}, {2, 1}}));
  expect_equal(self_dual.conjugate_asymmetry, C::real(0));
}

TYPED_TEST(ZnHotrgCuts, GlobalRuleResolvesATiedPairByClusterMode)
{
  using C = TypeParam;
  using R = typename C::real_type;
  // The cut of two states falls between the equal leading states of the partners 1 and 2 of Z(3).
  auto const g = charge_group::of(Symmetry{"Q:Z(3)"});
  std::map<int, std::vector<R>> const spectrum{
      {0, {C::real(1), C::real(1) / 2}}, {1, {C::real(9) / 10}}, {2, {C::real(9) / 10}}};
  hotrg::cut_rule rule{.kind = hotrg::cut_kind::global, .total = 2};
  EXPECT_EQ(hotrg::detail::counts_for(g, spectrum, rule), (std::map<int, idx>{{0, 1}, {1, 1}, {2, 1}}));
  rule.clusters = linalg::ClusterMode::Split;
  EXPECT_EQ(hotrg::detail::counts_for(g, spectrum, rule), (std::map<int, idx>{{0, 1}, {1, 1}}));
  rule.clusters = linalg::ClusterMode::Drop;
  EXPECT_EQ(hotrg::detail::counts_for(g, spectrum, rule), (std::map<int, idx>{{0, 1}}));
}

} // namespace
