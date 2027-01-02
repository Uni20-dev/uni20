#include "../../examples/models/abelian_hotrg.hpp"
#include "../../examples/models/abelian_hotrg_reference.hpp"
#include "../../examples/models/abelian_hotrg_replay.hpp"
#include "../../examples/models/charge_labels.hpp"
#include "../../examples/models/clock_model.hpp"
#include "../../examples/models/clock_potts_hotrg.hpp"
#include "../../examples/models/dense_tensors.hpp"
#include "../../examples/models/empty_symmetry.hpp"
#include "../../examples/models/potts_model.hpp"
#include "../numerics/precision_cases.hpp"
#include "hotrg_test_support.hpp"
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>
#include <map>
#include <numbers>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace
{
using namespace uni20;
using namespace uni20::symmetry;
using namespace uni20::test;
namespace hotrg = uni20::examples::abelian_hotrg;
namespace charge_labels = uni20::examples::charge_labels;
using charge_labels::charge_group;
using hotrg::idx;
using uni20::examples::with_empty_symmetry;
using uni20::test::hotrg_support::block_vertex_of;
using uni20::test::hotrg_support::critical_coupling_of;
using uni20::test::hotrg_support::every_move;
using uni20::test::hotrg_support::model;
using uni20::test::hotrg_support::pairs_rule;
using uni20::test::hotrg_support::relatively_near;
using uni20::test::hotrg_support::trace_name;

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
  EXPECT_EQ(group.label(make_qnum(sym, {{"N", -3}})), -3);
  EXPECT_EQ(group.identity(), 0);
  EXPECT_EQ(group.add(2, -5), -3);
  EXPECT_EQ(group.distance(-4), 4);
  EXPECT_TRUE(group.has_twist());
  EXPECT_TRUE(group.twist_flips(-3));
  EXPECT_FALSE(group.twist_flips(4));
  EXPECT_EQ(group.qnum(5), make_qnum(sym, {{"N", 5}}));
}

TEST(HotrgChargeGroup, ZnUsesResidues)
{
  Symmetry const sym{"Q:Z(3)"};
  auto const group = charge_group::of(sym);
  EXPECT_EQ(group.label(make_qnum(sym, {{"Q", Z(3)(2)}})), 2);
  EXPECT_EQ(group.label(make_qnum(sym, {{"Q", Z(3)(-1)}})), 2);
  EXPECT_EQ(group.add(2, 2), 1);
  EXPECT_EQ(group.distance(2), 1);
  EXPECT_FALSE(group.has_twist());
  EXPECT_THROW(static_cast<void>(group.twist_flips(1)), std::invalid_argument);
  EXPECT_EQ(group.qnum(2), make_qnum(sym, {{"Q", Z(3)(2)}}));
}

TEST(HotrgChargeGroup, EvenZnHasATwist)
{
  auto const four = charge_group::of(Symmetry{"Q:Z(4)"});
  EXPECT_EQ(four.distance(2), 2);
  EXPECT_TRUE(four.has_twist());
  EXPECT_TRUE(four.twist_flips(3));
  EXPECT_FALSE(four.twist_flips(2));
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
  auto const labels = charge_labels::charges_of(space);
  ASSERT_EQ(labels.size(), space.size());
  for (std::size_t i = 0; i < labels.size(); ++i)
    EXPECT_EQ(labels[i], group.label(space.sectors()[i].q));
  EXPECT_EQ(group.labels_of(space), labels);
}

TEST(HotrgChargeGroup, AdaptersSpeakInCharges)
{
  Symmetry const u1{"N:U(1)"}, z5{"Q:Z(5)"}, z4{"Q:Z(4)"}, z3{"Q:Z(3)"};
  auto const n = charge_group::of(u1), five = charge_group::of(z5);
  auto const near = n.within_distance(1);
  for (int q : {-1, 0, 1})
    EXPECT_TRUE(near(n.qnum(q))) << q;
  for (int q : {-2, 2})
    EXPECT_FALSE(near(n.qnum(q))) << q;
  auto const cyclic = five.within_distance(1);
  for (int k : {0, 1, 4})
    EXPECT_TRUE(cyclic(five.qnum(k))) << k;
  for (int k : {2, 3})
    EXPECT_FALSE(cyclic(five.qnum(k))) << k;
  auto const neutral = n.within_distance(0);
  ASSERT_TRUE(static_cast<bool>(neutral)); // not the empty function, which admits every charge
  EXPECT_TRUE(neutral(n.qnum(0)));
  EXPECT_FALSE(neutral(n.qnum(1)));
  EXPECT_FALSE(n.within_distance(-1)(n.qnum(0))); // a negative bound admits no charge

  auto const sign = n.twist_sign();
  for (int q : {-3, 1})
    EXPECT_TRUE(sign(n.qnum(q))) << q;
  for (int q : {0, 2, -4})
    EXPECT_FALSE(sign(n.qnum(q))) << q;
  auto const four = charge_group::of(z4);
  EXPECT_TRUE(four.twist_sign()(four.qnum(3)));
  EXPECT_FALSE(four.twist_sign()(four.qnum(2)));
  EXPECT_THROW(static_cast<void>(charge_group::of(z3).twist_sign()), std::invalid_argument);

  std::map<int, std::size_t> const table{{-2, 1}, {0, 3}, {2, 1}};
  auto const by_charge = n.by_charge(table);
  ASSERT_EQ(by_charge.size(), 3u);
  EXPECT_EQ(by_charge.at(n.qnum(-2)), 1u);
  EXPECT_EQ(by_charge.begin()->first, n.qnum(0)); // the library's order: the identity first
  EXPECT_EQ(n.by_label(by_charge), table);
}

// ---------------------------------------------------------------------------------------------
// The cut on hand-made spectra: self-dual charges and missing duals
// ---------------------------------------------------------------------------------------------

template <class C> class ZnHotrgCuts : public PrecisionTest<C> {};
TYPED_TEST_SUITE(ZnHotrgCuts, Cases);

TYPED_TEST(ZnHotrgCuts, ZTwoLabelOneCountsOnce)
{
  using C = TypeParam;
  using R = typename C::real_type;
  // In Z(2) the label 1 is its own dual: each of its states is a unit of cost 1.
  auto const g = charge_group::of(Symmetry{"Q:Z(2)"});
  auto const spectrum = g.by_charge(
      std::map<int, std::vector<R>>{{0, {C::real(1), C::real(1) / 2}}, {1, {C::real(8) / 10, C::real(1) / 10}}});
  EXPECT_EQ(hotrg::detail::counts_for(spectrum, pairs_rule(3)), g.by_charge(std::map<int, idx>{{0, 2}, {1, 1}}));
}

TYPED_TEST(ZnHotrgCuts, ZFourLabelTwoIsSelfDual)
{
  using C = TypeParam;
  using R = typename C::real_type;
  // In Z(4) the labels 1 and 3 are a pair of cost 2, and the label 2 is its own dual.
  auto const g = charge_group::of(Symmetry{"Q:Z(4)"});
  auto const spectrum = g.by_charge(std::map<int, std::vector<R>>{
      {0, {C::real(1)}}, {1, {C::real(9) / 10}}, {2, {C::real(8) / 10}}, {3, {C::real(9) / 10}}});
  EXPECT_EQ(hotrg::detail::counts_for(spectrum, pairs_rule(3)),
            g.by_charge(std::map<int, idx>{{0, 1}, {1, 1}, {3, 1}}));
  EXPECT_EQ(hotrg::detail::counts_for(spectrum, pairs_rule(4)),
            g.by_charge(std::map<int, idx>{{0, 1}, {1, 1}, {2, 1}, {3, 1}}));
}

TYPED_TEST(ZnHotrgCuts, MissingDualKeepsNoUnpairedCharge)
{
  using C = TypeParam;
  using R = typename C::real_type;
  // The label 1 of Z(3) has no partner 2 in the spectrum, so the pairs rule keeps none of its states.
  auto const g = charge_group::of(Symmetry{"Q:Z(3)"});
  auto const spectrum = g.by_charge(std::map<int, std::vector<R>>{{0, {C::real(1)}}, {1, {C::real(9) / 10}}});
  std::map<QNum, idx> kept;
  EXPECT_NO_THROW(kept = hotrg::detail::counts_for(spectrum, pairs_rule(5)));
  EXPECT_EQ(kept, g.by_charge(std::map<int, idx>{{0, 1}}));
}

TYPED_TEST(ZnHotrgCuts, ExplicitCountsAreNotCutByTheDistanceBound)
{
  using C = TypeParam;
  using R = typename C::real_type;
  // `allowed` bounds the charges a rule chooses among.  Explicit D_q are the whole rule: a listed
  // charge beyond the bound is kept, and a listed charge keeps at most the states it has.
  auto const g = charge_group::of(Symmetry{"Q:Z(3)"});
  auto const spectrum = g.by_charge(
      std::map<int, std::vector<R>>{{0, {C::real(1), C::real(1) / 2}}, {1, {C::real(9) / 10}}, {2, {C::real(9) / 10}}});
  hotrg::cut_rule rule{.kind = hotrg::cut_kind::global, .total = 3, .allowed = g.within_distance(0)};
  EXPECT_EQ(hotrg::detail::counts_for(spectrum, rule), g.by_charge(std::map<int, idx>{{0, 2}}));
  rule.sector_counts = g.by_charge(std::map<int, idx>{{0, 1}, {1, 1}, {2, 3}});
  EXPECT_EQ(hotrg::detail::counts_for(spectrum, rule), g.by_charge(std::map<int, idx>{{0, 1}, {1, 1}, {2, 1}}));

  // The same for U(1), where the bound is on abs(q).
  auto const u1 = charge_group::of(Symmetry{"N:U(1)"});
  auto const xy =
      u1.by_charge(std::map<int, std::vector<R>>{{-2, {C::real(1) / 4}}, {0, {C::real(1)}}, {2, {C::real(1) / 4}}});
  hotrg::cut_rule bounded{.kind = hotrg::cut_kind::global, .total = 3, .allowed = u1.within_distance(1)};
  EXPECT_EQ(hotrg::detail::counts_for(xy, bounded), u1.by_charge(std::map<int, idx>{{0, 1}}));
  bounded.sector_counts = u1.by_charge(std::map<int, idx>{{0, 1}, {2, 1}});
  EXPECT_EQ(hotrg::detail::counts_for(xy, bounded), u1.by_charge(std::map<int, idx>{{0, 1}, {2, 1}}));
}

TYPED_TEST(ZnHotrgCuts, DistanceBoundCutsByTheShorterWayRoundTheCycle)
{
  using C = TypeParam;
  using R = typename C::real_type;
  // In Z(5) the labels 1 and 4 are at distance 1 from the identity, and 2 and 3 at distance 2.
  auto const g = charge_group::of(Symmetry{"Q:Z(5)"});
  auto const spectrum = g.by_charge(std::map<int, std::vector<R>>{{0, {C::real(1)}},
                                                                  {1, {C::real(5) / 10}},
                                                                  {2, {C::real(9) / 10}},
                                                                  {3, {C::real(9) / 10}},
                                                                  {4, {C::real(5) / 10}}});
  for (auto const kind : {hotrg::cut_kind::global, hotrg::cut_kind::conjugate_pairs})
  {
    hotrg::cut_rule const rule{.kind = kind, .total = 5, .allowed = g.within_distance(1)};
    EXPECT_EQ(hotrg::detail::counts_for(spectrum, rule), g.by_charge(std::map<int, idx>{{0, 1}, {1, 1}, {4, 1}}));
  }
}

TYPED_TEST(ZnHotrgCuts, ZFourAsymmetryComesFromTheConjugatePair)
{
  using C = TypeParam;
  using R = typename C::real_type;
  // In Z(4) the pair (1, 3) is the only one with a partner other than itself, so the mismatch
  // of its kept states is the record's conjugate asymmetry, and the self-dual 0 and 2 add none.
  auto const g = charge_group::of(Symmetry{"Q:Z(4)"});
  hotrg::cut_record<R> record;
  record.spectrum = g.by_charge(std::map<int, std::vector<R>>{
      {0, {C::real(1)}}, {1, {C::real(8) / 10}}, {2, {C::real(5) / 10}}, {3, {C::real(6) / 10}}});
  for (auto const& [q, values] : record.spectrum)
    record.trace += values.front();
  hotrg::detail::tally(record, pairs_rule(4));
  EXPECT_EQ(record.kept, g.by_charge(std::map<int, idx>{{0, 1}, {1, 1}, {2, 1}, {3, 1}}));
  expect_equal(record.discarded, C::real(0));
  R const expected = (C::real(8) / 10 - C::real(6) / 10) / (C::real(8) / 10);
  expect_error_at_most(record.conjugate_asymmetry, expected, 4 * C::epsilon());

  // The self-dual labels alone: unequal, but neither is the other's partner.
  hotrg::cut_record<R> self_dual;
  self_dual.spectrum = g.by_charge(std::map<int, std::vector<R>>{{0, {C::real(1)}}, {2, {C::real(5) / 10}}});
  self_dual.trace = C::real(15) / 10;
  hotrg::detail::tally(self_dual, pairs_rule(2));
  EXPECT_EQ(self_dual.kept, g.by_charge(std::map<int, idx>{{0, 1}, {2, 1}}));
  expect_equal(self_dual.conjugate_asymmetry, C::real(0));
}

TYPED_TEST(ZnHotrgCuts, AsymmetryComparesTheStatesBothChargesKeep)
{
  using C = TypeParam;
  using R = typename C::real_type;
  // The partners 1 and 2 of Z(3) differ by 1/4 in their leading states and by 4/5 in their second ones.  Explicit
  // counts can keep a state of one charge and drop the state of the same rank of the other.
  auto const g = charge_group::of(Symmetry{"Q:Z(3)"});
  auto const asymmetry = [&](std::map<int, idx> const& counts) {
    hotrg::cut_record<R> record;
    record.spectrum = g.by_charge(std::map<int, std::vector<R>>{
        {0, {C::real(1)}}, {1, {C::real(8) / 10, C::real(5) / 10}}, {2, {C::real(6) / 10, C::real(1) / 10}}});
    record.trace = C::real(3);
    hotrg::detail::tally(record, {.sector_counts = g.by_charge(counts)});
    EXPECT_EQ(record.kept, g.by_charge(counts));
    return record.conjugate_asymmetry;
  };
  R const leading = C::real(1) / 4, second = C::real(4) / 5, bound = 4 * C::epsilon();
  expect_error_at_most(asymmetry({{0, 1}, {1, 2}, {2, 2}}), second, bound);
  expect_error_at_most(asymmetry({{0, 1}, {1, 2}, {2, 1}}), leading, bound);
  expect_error_at_most(asymmetry({{0, 1}, {1, 1}, {2, 2}}), leading, bound);
  expect_equal(asymmetry({{0, 1}, {1, 2}}), C::real(0));
  expect_equal(asymmetry({{0, 1}, {2, 2}}), C::real(0));
}

TYPED_TEST(ZnHotrgCuts, ExplicitCountsKeepStatesOfZeroWeight)
{
  using C = TypeParam;
  using R = typename C::real_type;
  // An eigensolver can return the zero weights of a Gram with either sign.
  auto const g = charge_group::of(Symmetry{"Q:Z(3)"});
  R const rounding = C::real(1) / 1000000;
  auto const spectrum =
      g.by_charge(std::map<int, std::vector<R>>{{0, {C::real(1), rounding}}, {1, {C::real(0)}}, {2, {-rounding}}});
  auto const all = g.by_charge(std::map<int, idx>{{0, 2}, {1, 1}, {2, 1}});
  hotrg::cut_rule rule{.kind = hotrg::cut_kind::global, .total = 4};
  EXPECT_EQ(hotrg::detail::counts_for(spectrum, rule), g.by_charge(std::map<int, idx>{{0, 2}}));
  rule.sector_counts = all;
  EXPECT_EQ(hotrg::detail::counts_for(spectrum, rule), all);
  // A cutoff applies to explicit counts too.
  rule.relative_cutoff = 1e-3;
  EXPECT_EQ(hotrg::detail::counts_for(spectrum, rule), g.by_charge(std::map<int, idx>{{0, 1}}));
}

TYPED_TEST(ZnHotrgCuts, GlobalRuleResolvesATiedPairByClusterMode)
{
  using C = TypeParam;
  using R = typename C::real_type;
  // The cut of two states falls between the equal leading states of the partners 1 and 2 of Z(3).
  auto const g = charge_group::of(Symmetry{"Q:Z(3)"});
  auto const spectrum = g.by_charge(
      std::map<int, std::vector<R>>{{0, {C::real(1), C::real(1) / 2}}, {1, {C::real(9) / 10}}, {2, {C::real(9) / 10}}});
  hotrg::cut_rule rule{.kind = hotrg::cut_kind::global, .total = 2};
  EXPECT_EQ(hotrg::detail::counts_for(spectrum, rule), g.by_charge(std::map<int, idx>{{0, 1}, {1, 1}, {2, 1}}));
  rule.clusters = linalg::ClusterMode::Split;
  EXPECT_EQ(hotrg::detail::counts_for(spectrum, rule), g.by_charge(std::map<int, idx>{{0, 1}, {1, 1}}));
  rule.clusters = linalg::ClusterMode::Drop;
  EXPECT_EQ(hotrg::detail::counts_for(spectrum, rule), g.by_charge(std::map<int, idx>{{0, 1}}));
}

TYPED_TEST(ZnHotrgCuts, GapWindowMovesTheGlobalCut)
{
  using C = TypeParam;
  using R = typename C::real_type;
  // The values 1, 0.55, 0.55, 0.5, 0.05, 0.04, 0.04 of Z(3).  The cut of three states has the gap 0.55 to 0.5.
  auto const g = charge_group::of(Symmetry{"Q:Z(3)"});
  auto const spectrum = g.by_charge(std::map<int, std::vector<R>>{{0, {C::real(1), C::real(1) / 2, C::real(1) / 20}},
                                                                  {1, {C::real(11) / 20, C::real(1) / 25}},
                                                                  {2, {C::real(11) / 20, C::real(1) / 25}}});
  hotrg::cut_rule rule{.kind = hotrg::cut_kind::global, .total = 3};
  auto const at_three = g.by_charge(std::map<int, idx>{{0, 1}, {1, 1}, {2, 1}});
  EXPECT_EQ(hotrg::detail::counts_for(spectrum, rule), at_three);
  EXPECT_TRUE(hotrg::detail::leading_candidates(rule).has_value());

  // Gaps are compared in square roots.  Up to five states: the gap 0.5 to 0.05 is larger than every later one.
  rule.gap_window = 0.5;
  EXPECT_EQ(hotrg::detail::counts_for(spectrum, rule), g.by_charge(std::map<int, idx>{{0, 2}, {1, 1}, {2, 1}}));
  // The comparison with the later gaps takes the full spectrum.
  EXPECT_FALSE(hotrg::detail::leading_candidates(rule).has_value());

  // Down to one state: none exceeds the later ones, and 1 to 0.55 is the largest relative gap.
  rule.clusters = linalg::ClusterMode::Drop;
  EXPECT_EQ(hotrg::detail::counts_for(spectrum, rule), g.by_charge(std::map<int, idx>{{0, 1}}));

  rule.clusters = linalg::ClusterMode::Split;
  EXPECT_EQ(hotrg::detail::counts_for(spectrum, rule), at_three);
  EXPECT_TRUE(hotrg::detail::leading_candidates(rule).has_value());
}

// ---------------------------------------------------------------------------------------------
// The temperature of the clock and Potts example
// ---------------------------------------------------------------------------------------------

namespace clock_model = uni20::examples::clock_model;
namespace clock_potts = uni20::examples::clock_potts_hotrg;
namespace dense = uni20::examples::dense_tensors;
namespace potts_model = uni20::examples::potts_model;

template <class C> class ClockPottsVertex : public PrecisionTest<C> {};
TYPED_TEST_SUITE(ClockPottsVertex, Cases);

TYPED_TEST(ClockPottsVertex, CouplingIsInverseTemperature)
{
  using C = TypeParam;
  using R = typename C::real_type;
  auto const p = C::precision();
  expect_equal(clock_potts::coupling<R>("2", p), C::real(1) / 2);
  expect_equal(clock_potts::coupling<R>("0.893", p), C::real(1) / parse_real<R>("0.893"));
  for (std::string const text : {"0", "-1", "inf", "nan", "abc", "1x"})
  {
    try
    {
      static_cast<void>(clock_potts::coupling<R>(text, p));
      ADD_FAILURE() << "no exception for " << text;
    }
    catch (std::invalid_argument const& error)
    {
      EXPECT_NE(std::string(error.what()).find(text), std::string::npos) << error.what();
    }
  }
}

template <class C> class ClockPottsRun : public PrecisionTest<C> {};
TYPED_TEST_SUITE(ClockPottsRun, Cases);

// Each round of a measured run against a flow whose steps are saved and replayed up to the end of that round.
TYPED_TEST(ClockPottsRun, EachRoundIsTheReplayOfItsSteps)
{
  using C = TypeParam;
  using R = typename C::real_type;
  auto const p = C::precision();
  R const K = C::real(3) / 4, h = C::real(1) / 5;
  bool y_keeps_more = false, x_keeps_more = false;
  auto const check = [&](std::string const& name, hotrg::scaled_vertex<R> const& vertex,
                         hotrg::site_tensor<R> const& first, hotrg::site_tensor<R> const& second,
                         hotrg::cut_rule const& rule) {
    SCOPED_TRACE(name + ", bond " + std::to_string(rule.total));
    std::vector<clock_potts::measured_round<R>> rows;
    auto const record = clock_potts::measured_run(
        vertex, first, second, rule, 3, [&](clock_potts::measured_round<R> const& row) { rows.push_back(row); });

    std::vector<hotrg::saved_step<R>> steps;
    auto t = vertex.tensor;
    auto const flow = hotrg::flow(t, vertex.log_prefactor, every_move(rule), 3, nullptr, hotrg::step_saver<R>{&steps});
    expect_equal(record.unit_lnz, flow.unit_lnz);
    ASSERT_EQ(rows.size(), 3u);
    ASSERT_EQ(steps.size(), 6u);
    for (std::size_t r = 0; r < rows.size(); ++r)
    {
      SCOPED_TRACE("round " + std::to_string(r));
      idx const y = flow.cut_y[r].bond(), x = flow.cut_x[r].bond();
      y_keeps_more = y_keeps_more || y > x;
      x_keeps_more = x_keeps_more || x > y;
      EXPECT_EQ(rows[r].log2_width, static_cast<int>(r) + 1);
      EXPECT_EQ(rows[r].bond, std::max(y, x));
      expect_equal(rows[r].discarded_y, flow.cut_y[r].discarded);
      expect_equal(rows[r].discarded_x, flow.cut_x[r].discarded);
      expect_equal(rows[r].lnz, flow.lnz[r]);
      auto const end = steps.begin() + 2 * static_cast<std::ptrdiff_t>(r + 1);
      auto const carried = hotrg::replay(vertex, {steps.begin(), end}, {first, second});
      // Measured on macOS arm64: no difference in float32 and float64.
      expect_error_at_most(rows[r].magnetization, expectation(carried, 0), 32 * C::epsilon());
      expect_error_at_most(rows[r].energy, expectation(carried, 1), 32 * C::epsilon());
    }
  };
  // The gap window makes a run that drops a part of the rule visible.  Every gap at a cut of this run is at least 1e-4
  // of the largest value (measured 1.9e-4).
  check("no symmetry", with_empty_symmetry(clock_model::spin_vertex<R>(3, K, h)),
        with_empty_symmetry(clock_model::spin_magnetization<R>(3, K, h), p),
        with_empty_symmetry(clock_model::spin_energy<R>(3, K, h), p), {.total = 6, .gap_window = 0.5});
  // With Z(3) the vertex stands in for the first impurity, whose expectation value is then 1.  At bond 4 the y cut of
  // the second round keeps one state more than the x cut, at bond 5 one less; every gap at a cut is at least 4e-4 of
  // the largest value.
  auto const vertex = clock_model::block_vertex<R>(3, K);
  y_keeps_more = x_keeps_more = false;
  for (idx const bond : {4, 5})
  {
    check("Z(3)", vertex, vertex.tensor, clock_model::block_energy<R>(3, K), {.total = bond});
  }
  EXPECT_TRUE(y_keeps_more && x_keeps_more);
}

// ---------------------------------------------------------------------------------------------
// The engine on Z(N): exact checks and conventions
// ---------------------------------------------------------------------------------------------

template <class C> class ZnHotrg : public PrecisionTest<C> {};
TYPED_TEST_SUITE(ZnHotrg, Cases);

// K = (numerator / denominator) K_c.
template <class C> auto fraction_of_critical(model which, int q, int numerator, int denominator)
{
  using R = typename C::real_type;
  return critical_coupling_of<R>(which, q, C::precision()) * C::real(numerator) / C::real(denominator);
}

// A rule that keeps every state above rounding, so that a step is a change of basis.
hotrg::cut_rule untruncated() { return {.relative_cutoff = 1e-14}; }

// The largest |a - b| over two dense arrays of one shape, and the largest |b|.
template <class R>
std::pair<R, R> dense_distance(hotrg::reference::dense_site<R> const& a, hotrg::reference::dense_site<R> const& b)
{
  using math::abs;
  EXPECT_EQ(a.n, b.n);
  R worst = R(0), largest = R(0);
  for (idx i = 0; i < b.data.size(); ++i)
  {
    worst = std::max(worst, abs(a.data[i] - b.data[i]));
    largest = std::max(largest, abs(b.data[i]));
  }
  return {worst, largest};
}

// The q-state clock model on the 2 x 2 torus at coupling K: the sum over the q^4 spin
// configurations of exp(K sum cos(2 pi (s_i - s_j) / q)) over its eight bonds, two between each
// pair of neighbours.  Compensated (Kahan) summation in long double, or in the element type where
// that is wider.
template <class C> typename C::real_type enumerated_clock_torus(int q, typename C::real_type const& K)
{
  using R = typename C::real_type;
  using S = std::conditional_t<(C::digits() > std::numeric_limits<long double>::digits), R, long double>;
  std::vector<S> cosine;
  for (int n = 0; n < q; ++n)
    if constexpr (std::same_as<S, long double>)
      cosine.push_back(std::cos(2 * std::numbers::pi_v<long double> * n / q));
    else
      cosine.push_back(math::cospi(C::real(2 * n) / C::real(q)));
  auto bond = [&](int a, int b) { return cosine[static_cast<std::size_t>((a - b + q) % q)]; };
  S const coupling = static_cast<S>(K);
  S sum = S(0), compensation = S(0);
  for (int s0 = 0; s0 < q; ++s0)
    for (int s1 = 0; s1 < q; ++s1)
      for (int s2 = 0; s2 < q; ++s2)
        for (int s3 = 0; s3 < q; ++s3)
        {
          S const energy = 2 * (bond(s0, s1) + bond(s2, s3) + bond(s0, s2) + bond(s1, s3));
          S weight;
          if constexpr (std::same_as<S, long double>)
            weight = std::exp(coupling * energy);
          else
            weight = math::exp(coupling * energy);
          S const term = weight - compensation;
          S const next = sum + term;
          compensation = (next - sum) - term;
          sum = next;
        }
  return static_cast<R>(sum);
}

// The number of states a cut kept in one charge sector; the group is that of the charges the cut kept.
template <class R> idx kept_in(hotrg::cut_record<R> const& cut, int q)
{
  if (cut.kept.empty()) return 0;
  auto const found = cut.kept.find(charge_group::of(cut.kept.begin()->first.symmetry()).qnum(q));
  return found == cut.kept.end() ? 0 : found->second;
}

// (smallest kept - largest discarded) / smallest kept over every charge of a cut; 1 if nothing was discarded.
template <class R> R cut_gap(hotrg::cut_record<R> const& cut)
{
  std::optional<R> smallest_kept, largest_discarded;
  for (auto const& [q, values] : cut.spectrum)
  {
    auto const found = cut.kept.find(q);
    idx const kept = found == cut.kept.end() ? 0 : found->second;
    if (kept > 0) smallest_kept = std::min(smallest_kept.value_or(values[kept - 1]), values[kept - 1]);
    if (kept < values.size()) largest_discarded = std::max(largest_discarded.value_or(values[kept]), values[kept]);
  }
  if (!largest_discarded) return R(1);
  return (*smallest_kept - *largest_discarded) / *smallest_kept;
}

// The number of states of each label of a space.
std::map<int, idx> bond_counts(BlockSpace const& space)
{
  auto const labels = charge_labels::charges_of(space);
  std::map<int, idx> out;
  for (std::size_t i = 0; i < labels.size(); ++i)
    out[labels[i]] += space.sectors()[i].dim;
  return out;
}

// The largest |a - b| over two dense arrays of one shape, over the largest |b|.
template <class R>
R relative_distance(hotrg::reference::dense_site<R> const& a, hotrg::reference::dense_site<R> const& b)
{
  auto const [worst, largest] = dense_distance(a, b);
  return worst / largest;
}

// The dense cut and the two Gram eigensolvers keep the same subspace on a Z(3) vertex.
TYPED_TEST(ZnHotrg, GramEigensolversKeepTheSvdSubspace)
{
  using C = TypeParam;
  using R = typename C::real_type;
  auto const theta =
      hotrg::gram_y(potts_model::block_vertex<R>(3, fraction_of_critical<C>(model::potts, 3, 9, 10)).tensor);
  auto projection = [&](hotrg::cut_rule const& rule, hotrg::cut_record<R>& record) {
    auto const w = hotrg::detail::cut_isometry(theta, rule, record);
    // A projector is independent of eigenvector signs and rotations within a kept cluster.
    return hotrg::reference::to_dense_reference(contract(w, adjoint(w)));
  };
  hotrg::cut_rule rule{.kind = hotrg::cut_kind::conjugate_pairs, .total = 3};
  hotrg::cut_record<R> expected;
  auto const reference_projector = projection(rule, expected);
  ASSERT_EQ(expected.kept, charge_group::of(theta.symmetry()).by_charge(std::map<int, idx>{{0, 1}, {1, 1}, {2, 1}}));
  for (auto method : {hotrg::gram_cut::eigh, hotrg::gram_cut::selected_eigh})
  {
    rule.method = method;
    hotrg::cut_record<R> actual;
    auto const projector = projection(rule, actual);
    EXPECT_EQ(actual.kept, expected.kept);
    EXPECT_TRUE(relative_distance(projector, reference_projector) <= 512 * C::epsilon());
    expect_error_at_most(actual.trace, expected.trace, 128 * C::epsilon());
    expect_error_at_most(actual.discarded, expected.discarded, 128 * C::epsilon());
  }
}

// A gap window compares all later gaps, so with it the selected eigensolver has to compute the whole spectrum.
// At the critical point a budget of 4 states divides a pair in both cuts of the first round.  Keep completes the
// pair to 5 states.  In the x cut the square roots of the Gram eigenvalues have the gap 0.0184 after 5 states and
// 0.0225 after 6, so the window moves that cut to 6.  Each charge has only 3 states in the first round, fewer than
// the budget: only the second round shows whether the solver stops at the leading states.
TYPED_TEST(ZnHotrg, GramEigensolversFindTheSameWideGap)
{
  using C = TypeParam;
  using R = typename C::real_type;
  auto const unit = potts_model::block_vertex<R>(3, fraction_of_critical<C>(model::potts, 3, 1, 1));
  auto run = [&](hotrg::gram_cut method, double window) {
    auto t = unit.tensor; // The flow coarse-grains its argument in place.
    return hotrg::flow(
        t, unit.log_prefactor,
        every_move({.kind = hotrg::cut_kind::global, .total = 4, .method = method, .gap_window = window}), 2);
  };
  auto listed = [](hotrg::cut_record<R> const& cut) {
    std::size_t count = 0;
    for (auto const& [charge, values] : cut.spectrum)
      count += values.size();
    return count;
  };
  for (auto const& [window, bond] : {std::pair{0.0, idx{5}}, std::pair{0.5, idx{6}}})
  {
    auto const expected = run(hotrg::gram_cut::svd, window);
    EXPECT_EQ(expected.cut_y.at(0).bond(), 5u);
    EXPECT_EQ(expected.cut_x.at(0).bond(), bond);
    for (auto const method : {hotrg::gram_cut::eigh, hotrg::gram_cut::selected_eigh})
    {
      SCOPED_TRACE("window " + std::to_string(window) + ", gram_cut " + std::to_string(static_cast<int>(method)));
      auto const record = run(method, window);
      bool const partial = method == hotrg::gram_cut::selected_eigh && window == 0;
      for (idx r = 0; r < 2; ++r)
        for (auto const cuts : {&hotrg::flow_record<R>::cut_y, &hotrg::flow_record<R>::cut_x})
        {
          auto const& actual = (record.*cuts).at(r);
          auto const& reference = (expected.*cuts).at(r);
          EXPECT_EQ(actual.kept, reference.kept) << "round " << r;
          if (partial && r == 1)
            EXPECT_LT(listed(actual), listed(reference));
          else
            EXPECT_EQ(listed(actual), listed(reference)) << "round " << r;
        }
    }
  }
}

// Against definitions: the Gram of the fused right pair.
TYPED_TEST(ZnHotrg, GramMatchesItsDefinition)
{
  using C = TypeParam;
  using R = typename C::real_type;
  for (auto const& [which, q] : std::vector<std::pair<model, int>>{{model::clock, 3}, {model::potts, 4}})
  {
    SCOPED_TRACE(trace_name(which, q));
    auto const t = block_vertex_of<R>(which, q, fraction_of_critical<C>(which, q, 9, 10)).tensor;
    auto const [worst, largest] =
        dense_distance(hotrg::reference::to_dense_reference(hotrg::gram_y(t)),
                       hotrg::reference::gram_reference(hotrg::reference::to_dense_reference(t)));
    // Measured: 3.6 eps of the largest (float64, Potts 4), 1.8 eps (float32, clock 3).  The bound is
    // the power of two at or above 8 times the larger.
    EXPECT_TRUE(worst <= 32 * C::epsilon() * largest) << format_scalar(worst) << " of " << format_scalar(largest);
  }
}

// Against definitions: an untruncated step keeps the 1 x 2 torus, an untruncated round the 2 x 2 torus.
TYPED_TEST(ZnHotrg, UntruncatedStepAndRoundKeepTheTorus)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using math::abs;
  for (auto const& [which, q] : std::vector<std::pair<model, int>>{{model::clock, 3}, {model::potts, 4}})
  {
    SCOPED_TRACE(trace_name(which, q));
    auto [t, log_prefactor] = block_vertex_of<R>(which, q, fraction_of_critical<C>(which, q, 9, 10));
    auto const d = hotrg::reference::to_dense_reference(t);
    R const column = hotrg::reference::column_torus_reference(d);
    R const step = hotrg::torus_trace(hotrg::step_y(t, untruncated()).tensor);
    // Measured: 12.7 eps (float32, Potts 4), 10.6 eps (float64, Potts 4).  The bound is the power of
    // two at or above 8 times the larger.
    EXPECT_TRUE(abs(step - column) <= 128 * C::epsilon() * column)
        << format_scalar(step) << " against " << format_scalar(column);

    R const expected = log_prefactor + math::log(hotrg::reference::square_torus_reference(d)) / 4;
    auto const record = hotrg::flow(t, log_prefactor, every_move(untruncated()), 1);
    // Measured: 4 eps (Potts 4, float32 and float64), against 64 eps.
    expect_error_at_most(record.lnz.at(0), expected, 64 * C::epsilon());
  }
}

// Against exact results: enumerated 2 x 2 tori at N = 3 and 4, with a compensated sum.
TYPED_TEST(ZnHotrg, TwoByTwoTorusMatchesEnumeration)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using math::abs;
  for (int q : {3, 4})
  {
    SCOPED_TRACE(trace_name(model::clock, q));
    R const K = fraction_of_critical<C>(model::clock, q, 9, 10);
    auto [t, log_prefactor] = clock_model::block_vertex<R>(q, K);
    auto const record = hotrg::flow(t, log_prefactor, every_move(untruncated()), 1);
    R const z = math::exp(4 * record.lnz.at(0));
    R const exact = enumerated_clock_torus<C>(q, K);
    // Measured: 6.0 eps (float32, q = 3), 5.0 eps (float64, q = 3), against 128 eps.
    EXPECT_TRUE(abs(z - exact) <= 128 * C::epsilon() * exact)
        << format_scalar(z) << " against " << format_scalar(exact);
  }
}

// The Onsager bounds below bound the truncation at bond 8, and float32 rounding is above them: its
// error at K = 0.40 measured 2.1e-5 against the bound of 1e-5.  Float32 is therefore not a
// supported combination of this check, and the suite registers float64 and float128 only.
using OnsagerCases = testing::Types<PrecisionCase<PrecisionKind::float64, false>
#if UNI20_HAS_MPLAPACK_FLOAT128
                                    ,
                                    PrecisionCase<PrecisionKind::float128, false>
#endif
                                    >;
template <class C> class ZnHotrgOnsager : public PrecisionTest<C> {};
TYPED_TEST_SUITE(ZnHotrgOnsager, OnsagerCases);

// Against exact results: Onsager's ln Z/N at q = 2, at the bounds of the dense example at
// bond 8 (ising_hotrg_example.cpp, onsager()).  They bound the truncation, not the rounding.
// Measured in float64: 2.9e-6 at K = 0.40 and 1.4e-5 at K_c, the dense example's own errors.
TYPED_TEST(ZnHotrgOnsager, IsingFlowMatchesOnsager)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using math::abs;
  R const critical = clock_model::critical_coupling<R>(2, C::precision());
  for (auto const& [K, bound] :
       std::vector<std::pair<R, R>>{{C::real(4) / 10, C::real(1) / 100000}, {critical, C::real(5) / 100000}})
  {
    auto [t, log_prefactor] = clock_model::block_vertex<R>(2, K);
    auto const record = hotrg::flow(t, log_prefactor, every_move(pairs_rule(8)), 12);
    R const exact = dense::onsager_lnz(K);
    R const error = abs(record.lnz.back() - exact) / exact;
    EXPECT_TRUE(error < bound) << "K " << format_scalar(K) << ": relative error " << format_scalar(error);
  }
}

// Against exact results: the 4-state clock model at K is two Ising copies at K/2.
TYPED_TEST(ZnHotrg, FourStateClockIsTwoIsingCopies)
{
  using C = TypeParam;
  using R = typename C::real_type;
  R const K = C::real(3) / 10;
  auto [four, log_four] = clock_model::block_vertex<R>(4, K);
  auto [two, log_two] = clock_model::block_vertex<R>(2, K / 2);
  auto const clock = hotrg::flow(four, log_four, every_move(untruncated()), 1);
  auto const ising = hotrg::flow(two, log_two, every_move(untruncated()), 1);
  // Measured: 6 eps (float64), 0 (float32).
  expect_error_at_most(clock.lnz.at(0), 2 * ising.lnz.at(0), 64 * C::epsilon());
}

// Against the run without symmetry: a truncated flow whose cuts split no degenerate group.
TYPED_TEST(ZnHotrg, BlocksAgreeWithTheFlowWithoutSymmetry)
{
  using C = TypeParam;
  using R = typename C::real_type;
  R const K = fraction_of_critical<C>(model::potts, 3, 9, 10);
  auto [t, log_prefactor] = potts_model::block_vertex<R>(3, K);
  hotrg::cut_rule const rule{.kind = hotrg::cut_kind::global, .total = 12};
  auto const block = hotrg::flow(t, log_prefactor, every_move(rule), 3);
  auto [bare, bare_prefactor] = with_empty_symmetry(potts_model::charge_vertex<R>(3, K));
  auto const reference = hotrg::flow(bare, bare_prefactor, every_move(rule), 3);
  ASSERT_EQ(block.lnz.size(), 3u);
  ASSERT_EQ(reference.lnz.size(), 3u);
  // Without a gap at the cut the two runs could keep different states of one degenerate group.
  // Measured: the smallest gap is 0.15, at round 2 along x.
  R const no_tie = C::real(1) / 1000000;
  for (idx r = 0; r < block.lnz.size(); ++r)
  {
    ASSERT_GT(cut_gap(block.cut_y[r]), no_tie) << "round " << r << ", y";
    ASSERT_GT(cut_gap(block.cut_x[r]), no_tie) << "round " << r << ", x";
  }
  // Measured, in epsilon, the largest over the rounds, against 512:
  //   Linux x86-64   float32:   1.0
  //   Linux x86-64   float64:   1.0
  //   Linux x86-64   float128:  1.6
  //   macOS arm64    float32:   0.5
  //   macOS arm64    float64:   0.9
  for (idx r = 0; r < block.lnz.size(); ++r)
  {
    EXPECT_EQ(block.cut_y[r].bond(), reference.cut_y[r].bond()) << "round " << r;
    EXPECT_EQ(block.cut_x[r].bond(), reference.cut_x[r].bond()) << "round " << r;
    EXPECT_TRUE(relatively_near(block.lnz[r], reference.lnz[r], 512 * C::epsilon()))
        << "round " << r << ": " << format_scalar(block.lnz[r]) << " against " << format_scalar(reference.lnz[r]);
  }
}

// The pairs rule keeps the k-th states of a charge and of its dual together.
TYPED_TEST(ZnHotrg, PairsRuleKeepsConjugatesTogether)
{
  using C = TypeParam;
  using R = typename C::real_type;
  R const K = clock_model::critical_coupling<R>(3, C::precision());
  auto [t, log_prefactor] = clock_model::block_vertex<R>(3, K);
  auto const record = hotrg::flow(t, log_prefactor, every_move(pairs_rule(10)), 3);
  ASSERT_EQ(record.lnz.size(), 3u);
  // The charges 1 and 2 are partners, so their kept Gram eigenvalues differ by rounding only.  Measured:
  // 7.7 eps (float64), 4.3 eps (float32); the size depends on the BLAS, so the bound is sqrt(eps).
  for (idx r = 0; r < record.lnz.size(); ++r)
    for (auto const& [cut, along] : {std::pair{&record.cut_y[r], "y"}, std::pair{&record.cut_x[r], "x"}})
    {
      EXPECT_EQ(kept_in(*cut, 1), kept_in(*cut, 2)) << "round " << r << ", " << along;
      EXPECT_TRUE(cut->conjugate_asymmetry <= math::sqrt(C::epsilon()))
          << "round " << r << ", " << along << ": " << format_scalar(cut->conjugate_asymmetry);
    }
}

// The 3-state clock vertex at K = 0.9 K_c, the input of the charge-conjugation-breaking tests.
template <class C> auto clock_three()
{
  using R = typename C::real_type;
  return clock_model::block_vertex<R>(3, fraction_of_critical<C>(model::clock, 3, 9, 10)).tensor;
}

// Explicit D_k with D_1 != D_2: a step with these counts leaves a tensor that is not C-symmetric.
std::map<int, idx> conjugation_breaking_counts() { return {{0, 3}, {1, 3}, {2, 2}}; }

// With a charge-conjugation-breaking input: the labels of the cut's spectrum are the
// charges of the fused right pair, which is the dense left pair of the mirror image.
TYPED_TEST(ZnHotrg, ConjugationBreakingLabelsMatchTheDefinition)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using math::abs;
  auto const p = C::precision();
  auto const t = clock_three<C>();
  auto const g = charge_group::of(t.symmetry());
  // D_1 != D_2: the coarse tensor is not C-symmetric.
  std::map<int, idx> const counts = conjugation_breaking_counts();
  hotrg::cut_rule const breaking{.sector_counts = g.by_charge(counts)};
  auto const coarse = hotrg::step_y(t, breaking);
  EXPECT_EQ(coarse.cut.kept, breaking.sector_counts);
  // The new bond carries the label of the fused input pair, not its dual: on both horizontal
  // faces after a step along y, and on both vertical faces after a step along x.
  EXPECT_EQ(bond_counts(coarse.tensor.domain().template space<1>()), counts);
  EXPECT_EQ(bond_counts(coarse.tensor.codomain().template space<0>()), counts);
  auto const across = hotrg::step_x(t, breaking);
  EXPECT_EQ(across.cut.kept, breaking.sector_counts);
  EXPECT_EQ(bond_counts(across.tensor.domain().template space<0>()), counts);
  EXPECT_EQ(bond_counts(across.tensor.codomain().template space<1>()), counts);
  auto const spectrum = hotrg::step_y(coarse.tensor, untruncated()).cut.spectrum;

  // The Gram by its definition, one block per charge of the fused pair, labelled by the charge
  // group's sum of the two horizontal charges.
  auto const horizontal = hotrg::reference::dense_charges(coarse.tensor.domain().template space<1>());
  auto const theta = hotrg::reference::gram_reference(hotrg::reference::to_dense_reference(coarse.tensor));
  std::map<int, std::vector<std::pair<idx, idx>>> fused;
  for (idx a = 0; a < horizontal.size(); ++a)
    for (idx b = 0; b < horizontal.size(); ++b)
      fused[g.add(horizontal[a], horizontal[b])].push_back({a, b});
  std::map<int, std::vector<R>> expected;
  R largest = R(0);
  for (auto const& [k, pairs] : fused)
  {
    auto const m = static_cast<index_type>(pairs.size());
    Tensor<R, 2> block(m, m, p);
    for (index_type i = 0; i < m; ++i)
      for (index_type j = 0; j < m; ++j)
      {
        auto const [a1, a2] = pairs[static_cast<idx>(i)];
        auto const [b1, b2] = pairs[static_cast<idx>(j)];
        block[i, j] = theta.at(a1, a2, b1, b2);
      }
    std::vector<complex<R>> values(pairs.size(), complex<R>(R(0)));
    Tensor<complex<R>, 2> unused(1, 1, p);
    linalg::nonsymmetric_eigen(block, std::span<complex<R>>(values), unused, false, p);
    auto& levels = expected[k];
    for (auto const& value : values)
    {
      levels.push_back(value.real());
      largest = std::max(largest, abs(value.real()));
    }
    std::sort(levels.begin(), levels.end(), [](R const& x, R const& y) { return x > y; });
  }

  // A label error would show: the sectors 1 and 2 differ, here even in size (22 and 21 states).
  ASSERT_EQ(spectrum.size(), expected.size());
  EXPECT_NE(spectrum.at(g.qnum(1)), spectrum.at(g.qnum(2))) << "the input does not break charge conjugation";
  // Measured: 3.7 eps of the largest (float64), 1.8 eps (float32).
  for (auto const& [k, levels] : expected)
  {
    ASSERT_EQ(spectrum.count(g.qnum(k)), 1u) << "charge " << k;
    auto const& values = spectrum.at(g.qnum(k));
    ASSERT_EQ(values.size(), levels.size()) << "charge " << k;
    for (idx i = 0; i < levels.size(); ++i)
      EXPECT_TRUE(abs(values[i] - levels[i]) <= 64 * C::epsilon() * largest)
          << "charge " << k << " level " << i << ": " << format_scalar(values[i]) << " against "
          << format_scalar(levels[i]);
  }
}

// The coarse clock tensor after two rounds of the pairs rule at bond 8, at K_c.
template <class C> auto coarse_clock(int q)
{
  using R = typename C::real_type;
  auto [t, log_prefactor] = clock_model::block_vertex<R>(q, clock_model::critical_coupling<R>(q, C::precision()));
  (void)hotrg::flow(t, log_prefactor, every_move(pairs_rule(8)), 2);
  return std::move(t);
}

// The sum of every level of a one-tensor ring.
template <class R> R level_sum(hotrg::ring_result<R> const& ring)
{
  R sum = R(0);
  for (auto const& [q, values] : ring.eigenvalues)
    for (auto const& value : values)
      sum += value;
  return sum;
}

// Arnoldi's stop: it ends once every Ritz residual is at most epsilon^(3/4) of its level, the
// default tolerance of block_ring_levels, computed as it does: 6.4e-6 (float32), 2^13 eps = 1.8e-12
// (float64), 2^28 eps = 5.2e-26 (float128).
template <class C> typename C::real_type ring_stop()
{
  using math::sqrt;
  auto const eps = C::epsilon();
  return sqrt(eps) * sqrt(sqrt(eps));
}

// The bound of a ring level read by Arnoldi, relative to the largest modulus of its sector.  As in
// test_u1_hotrg.cpp, the solver's residual is asserted and the levels are compared at a bound above
// its stop.  A simple level read at a residual r lies within its condition number times
// r of the exact level, so the bound is 8 times the stop, rounded up to a power of two times
// epsilon: 2^9 eps = 6.1e-5 (float32), 2^16 eps = 1.5e-11 (float64), 2^31 eps = 4.1e-25 (float128).
// The epsilon^(1/2) of that file would be 3.5e-4 in float32, the gap that the C-breaking test below
// must resolve.  Stopped at 1e-6 (float64) or 1e-3 (float32) in place of the stop, every level read on the
// tensors of the two tests below came within 7.8e-4 (float64) and 1.4e-3 (float32) times that
// tolerance of the dense level: these rings are well conditioned, and the factor 8 is a margin, not
// a measured need.  float128 is not measured.
template <class C> typename C::real_type ring_tolerance()
{
  // 8 eps^(3/4) = 2^(3 + (digits - 1) / 4) eps, with the exponent rounded up.
  return C::power_of_two(3 + (C::digits() + 2) / 4) * C::epsilon();
}

// The solver's account of a read: it reports every level converged, and its largest residual within the stop.
template <class C, class Spectrum> void expect_converged_ring(Spectrum const& ring)
{
  EXPECT_TRUE(ring.all_converged());
  auto const residual = ring.max_residual();
  ASSERT_TRUE(residual);
  EXPECT_TRUE(*residual <= ring_stop<C>()) << "residual " << format_scalar(*residual);
}

// The two leading levels block_ring_levels reads in one sector, against the dense sector
// diagonalized whole, within ring_tolerance of the largest modulus.  An exactly degenerate pair is
// read once or twice, so the second level read is the second dense level or the first one that
// differs from the leading.
template <class C>
void expect_leading_ring_levels(hotrg::site_tensor<typename C::real_type> const& t, int blocks, int charge, bool twist)
{
  using R = typename C::real_type;
  using math::abs;
  R const tolerance = ring_tolerance<C>();
  auto const group = charge_group::of(t.symmetry());
  auto const dense_any = hotrg::reference::ring_levels_reference(t, blocks, charge, twist);
  auto const ring =
      hotrg::block_ring_levels(t, blocks, group.qnum(charge), twist ? group.twist_sign() : hotrg::charge_sign{},
                               hotrg::ring_options{.count = 2});
  ASSERT_EQ(ring.eigenvalues.size(), 2u);
  ASSERT_GE(dense_any.size(), 2u);
  EXPECT_EQ(ring.dimension, dense_any.size());
  expect_converged_ring<C>(ring);
  R const scale = abs(dense_any[0]);
  idx next = 1;
  while (next + 1 < dense_any.size() && abs(dense_any[next] - dense_any[0]) <= tolerance * scale)
    ++next;
  EXPECT_TRUE(abs(ring.eigenvalues[0] - dense_any[0]) <= tolerance * scale)
      << format_scalar(ring.eigenvalues[0]) << " against " << format_scalar(dense_any[0]);
  EXPECT_TRUE(abs(ring.eigenvalues[1] - dense_any[1]) <= tolerance * scale ||
              abs(ring.eigenvalues[1] - dense_any[next]) <= tolerance * scale)
      << format_scalar(ring.eigenvalues[1]) << " against " << format_scalar(dense_any[1]) << " or "
      << format_scalar(dense_any[next]);
}

// Against definitions: the rings of one, two and three tensors against dense sectors
// diagonalized whole, with and without the zero-momentum projection.
TYPED_TEST(ZnHotrg, RingsMatchDenseReferenceAtZ3AndZ4)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using math::abs;
  // Measured: 23 eps of the leading modulus (float64, Z(4)), 8.3 eps (float32, Z(4)), the zero-momentum
  // levels 15.5 eps (float64, Z(3)) and 6.9 eps (float32, Z(4)); the largest residuals 1.8e-12
  // (float64) and 4.5e-6 (float32), within the stop, after at most 29 ring applications of 600.
  R const tolerance = ring_tolerance<C>();
  for (int q : {3, 4})
  {
    SCOPED_TRACE(trace_name(model::clock, q));
    auto const t = coarse_clock<C>(q);
    auto const group = charge_group::of(t.symmetry());
    R const trace = hotrg::torus_trace(t);
    R const sum = level_sum(hotrg::ring_levels(t));
    // Measured: 5.7 eps (float32, Z(3)), 1.2 eps (float64, Z(4)).
    expect_error_at_most(sum, trace, 64 * C::epsilon() * trace);

    // At even N the rings are also read with the twist (-1)^k on the closing bond.
    std::vector<bool> const twists = q % 2 == 0 ? std::vector<bool>{false, true} : std::vector<bool>{false};
    for (int blocks : {2, 3})
      for (int charge = 0; charge < q; ++charge)
        for (bool twist : twists)
        {
          SCOPED_TRACE("blocks " + std::to_string(blocks) + " charge " + std::to_string(charge) + " twist " +
                       std::to_string(twist));
          expect_leading_ring_levels<C>(t, blocks, charge, twist);

          // With the twist a sector of odd charge has no zero-momentum levels.
          if (twist && charge % 2 != 0) continue;
          hotrg::ring_options const zero{.count = 3, .momentum = hotrg::ring_momentum::zero};
          auto const dense_zero = hotrg::reference::ring_levels_reference(t, blocks, charge, twist, true);
          auto const levels = hotrg::block_ring_levels(t, blocks, group.qnum(charge),
                                                       twist ? group.twist_sign() : hotrg::charge_sign{}, zero);
          ASSERT_EQ(levels.eigenvalues.size(), 3u);
          ASSERT_GE(dense_zero.size(), 3u);
          expect_converged_ring<C>(levels);
          R const zero_scale = abs(dense_zero[0]);
          for (idx level = 0; level < 3; ++level)
          {
            EXPECT_TRUE(abs(levels.eigenvalues[level] - dense_zero[level]) <= tolerance * zero_scale)
                << "level " << level << ": " << format_scalar(levels.eigenvalues[level]) << " against "
                << format_scalar(dense_zero[level]);
          }
        }
    // The reference reduces a charge as charge_group::qnum does: -1 is the label 2 of Z(3).
    if (q == 3)
    {
      EXPECT_TRUE(hotrg::reference::ring_levels_reference(t, 2, -1, false) ==
                  hotrg::reference::ring_levels_reference(t, 2, 2, false));
    }
  }
}

// With a charge-conjugation-breaking input: ring sector k is the total vertical charge k
// in the engine and in the dense reference.  The coarse tensors of the test above are C-symmetric,
// with equal sectors k and N - k, so they cannot see the two exchanged.  Nor can the tensor of the
// step along y alone with D_1 != D_2: C followed by the reflection l <-> r keeps its horizontal
// labels and maps the vertical charge k to N - k, so its ring sectors 1 and 2 still agree to
// rounding.  The step along x with the same counts breaks the ring's own legs.
TYPED_TEST(ZnHotrg, ConjugationBreakingRingSectorsMatchTheDefinition)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using math::abs;
  auto const unit = clock_three<C>();
  auto const counts = charge_group::of(unit.symmetry()).by_charge(conjugation_breaking_counts());
  hotrg::cut_rule const breaking{.sector_counts = counts};
  auto const t = hotrg::step_x(hotrg::step_y(unit, breaking).tensor, breaking).tensor;
  // The rings of two and three tensors are compared at ring_tolerance.  Measured: 8.9 eps of the
  // leading modulus (float64), 7.4 eps (float32); the one-tensor ring, compared below at 64 eps, 0.
  R const tolerance = ring_tolerance<C>();

  // One tensor: every sector diagonalized whole on both sides.
  auto const one = charge_group::of(t.symmetry()).by_label(hotrg::ring_levels(t).eigenvalues);
  std::map<int, std::vector<R>> expected;
  R largest = R(0);
  for (int charge = 0; charge < 3; ++charge)
  {
    auto levels = hotrg::reference::ring_levels_reference(t, 1, charge, false);
    std::sort(levels.begin(), levels.end(), [](R const& x, R const& y) { return x > y; });
    for (auto const& level : levels)
      largest = std::max(largest, abs(level));
    expected[charge] = std::move(levels);
  }
  // The sector sizes are 3, 3 and 2, the D_k of the vertical bond.  The bound is the one-tensor
  // ring sum's of the test above.
  ASSERT_EQ(one.size(), expected.size());
  for (auto const& [charge, levels] : expected)
  {
    ASSERT_EQ(one.count(charge), 1u) << "charge " << charge;
    auto const& values = one.at(charge);
    ASSERT_EQ(values.size(), levels.size()) << "charge " << charge;
    for (idx i = 0; i < levels.size(); ++i)
      EXPECT_TRUE(abs(values[i] - levels[i]) <= 64 * C::epsilon() * largest)
          << "charge " << charge << " level " << i << ": " << format_scalar(values[i]) << " against "
          << format_scalar(levels[i]);
  }

  // The rings of two and three tensors, every sector.
  for (int blocks : {2, 3})
    for (int charge = 0; charge < 3; ++charge)
    {
      SCOPED_TRACE("blocks " + std::to_string(blocks) + " charge " + std::to_string(charge));
      expect_leading_ring_levels<C>(t, blocks, charge, false);
    }

  // The sectors 1 and 2 differ by more than twice the bound, so that a level read from the other
  // sector, within the bound of its own, misses this one's.  Measured: they differ by 2.3e-3, 7.2e-4
  // and 3.5e-4 of the larger level for m = 1, 2, 3.  At m = 3 that is 5.8 times the bound in
  // float32 and 2.4e7 times in float64; float128 is not measured, and its bound is 4.1e-25.
  for (int blocks : {1, 2, 3})
  {
    auto const first = hotrg::reference::ring_levels_reference(t, blocks, 1, false);
    auto const second = hotrg::reference::ring_levels_reference(t, blocks, 2, false);
    ASSERT_FALSE(first.empty());
    ASSERT_FALSE(second.empty());
    R const scale = std::max(abs(first[0]), abs(second[0]));
    EXPECT_GT(abs(first[0] - second[0]), 2 * tolerance * scale)
        << "blocks " << blocks << ": " << format_scalar(first[0]) << " against " << format_scalar(second[0]);
  }
}

// The twist exists only where the group has one, and is (-1)^k at even N.
TYPED_TEST(ZnHotrg, TwistFollowsTheGroup)
{
  using C = TypeParam;
  using R = typename C::real_type;
  auto const odd = coarse_clock<C>(3);
  auto const three = charge_group::of(odd.symmetry());
  EXPECT_THROW((void)three.twist_sign(), std::invalid_argument);
  EXPECT_THROW((void)hotrg::reference::twisted_trace_reference(odd), std::invalid_argument);
  EXPECT_THROW((void)hotrg::reference::ring_levels_reference(odd, 2, 0, true), std::invalid_argument);

  auto const even = coarse_clock<C>(4);
  auto const four = charge_group::of(even.symmetry());
  R const trace = hotrg::torus_trace(even);
  R const sum = level_sum(hotrg::ring_levels(even, four.twist_sign()));
  // Measured: 0.07 eps of the periodic trace (float32), 0 (float64); the bound of the periodic sum.
  expect_error_at_most(sum, hotrg::reference::twisted_trace_reference(even), 64 * C::epsilon() * trace);
  // With the twist the label 1 flips, so its sector has no zero-momentum levels.
  EXPECT_THROW((void)hotrg::block_ring_levels(even, 2, four.qnum(1), four.twist_sign(),
                                              hotrg::ring_options{.momentum = hotrg::ring_momentum::zero}),
               std::invalid_argument);
}

TYPED_TEST(ClockPottsRun, ArnoldiReportsEachLevelOfTheSameSector)
{
  using C = TypeParam;
  using R = typename C::real_type;
  // Keep only T[0,d;d,0]. The neutral, zero-momentum ring of two tensors
  // is diagonal on 00, (14 + 41) and (23 + 32), with eigenvalues
  // 1, 4 epsilon and 0. Arnoldi resolves the first before breakdown.
  auto t = potts_model::block_vertex<R>(5, C::real(1)).tensor;
  auto const horizontal = charge_labels::charges_of(t.codomain().template space<0>());
  auto const vertical = charge_labels::charges_of(t.codomain().template space<1>());
  for (auto const& key : t.stored_keys())
  {
    R value{};
    if (horizontal[key.coordinate(0)] == 0 && horizontal[key.coordinate(3)] == 0)
    {
      int const d = vertical[key.coordinate(1)];
      if (d == 0) value = R(1);
      if (d == 1 || d == 4) value = R(2) * math::sqrt(C::epsilon());
    }
    t.block(key)[0, 0, 0, 0] = value;
  }

  auto const sectors = clock_potts::read_ring_levels(t, 2, 5, 2, 0);
  auto const& ring = sectors.at(0);
  ASSERT_EQ(ring.eigenvalues.size(), 2u);
  expect_error_at_most(ring.eigenvalues[0], R(1), R(16) * C::epsilon());
  EXPECT_LE(math::abs(ring.eigenvalues[1]), R(16) * C::epsilon());
  EXPECT_EQ(ring.converged, (std::vector<bool>{true, false}));
  EXPECT_FALSE(ring.all_converged());
  ASSERT_EQ(ring.residuals.size(), 2u);
  ASSERT_TRUE(ring.residuals[0] && ring.residuals[1]);
  EXPECT_NE(*ring.residuals[0], *ring.residuals[1]);
  EXPECT_EQ(ring.max_residual(), std::max(ring.residuals[0], ring.residuals[1]));
}

TYPED_TEST(ClockPottsRun, NonzeroResidualWithoutAScaleHasNoRatio)
{
  using R = typename TypeParam::real_type;
  using hotrg::detail::relative_ring_residual;
  EXPECT_EQ(relative_ring_residual(R(0), R(0)), R(0));
  EXPECT_EQ(relative_ring_residual(R(1), R(4)), R(1) / R(4));
  hotrg::ring_spectrum<R> ring;
  ring.residuals = {R(0), relative_ring_residual(R(1), R(0))};
  EXPECT_FALSE(ring.residuals[1]);
  auto const missing = ring.max_residual(R(1));
  EXPECT_FALSE(missing);
  ring.residuals = {R(1)};
  EXPECT_FALSE(ring.max_residual(missing));
}

// The example's ring reader works on the storage of its tensor: parallel packed blocks here, device blocks in
// tests/symmetry/test_zn_hotrg_cuda.cpp.
TYPED_TEST(ClockPottsRun, RingReaderTakesTheStorageOfTheTensor)
{
  using C = TypeParam;
  using R = typename C::real_type;
  R const K = potts_model::critical_coupling<R>(3, C::precision());
  auto const serial = potts_model::block_vertex<R>(3, K).tensor;
  auto const parallel = potts_model::block_vertex<R, ParallelPackedSparseBlockStorage<>>(3, K).tensor;
  for (int blocks : {1, 2, 3})
  {
    auto const expected = clock_potts::read_ring_levels(serial, blocks, 3, 2, 0);
    auto const levels = clock_potts::read_ring_levels(parallel, blocks, 3, 2, 0);
    ASSERT_EQ(levels.size(), 3u);
    for (std::size_t charge = 0; charge < 3; ++charge)
    {
      SCOPED_TRACE("blocks " + std::to_string(blocks) + " charge " + std::to_string(charge));
      auto const& values = levels[charge].eigenvalues;
      auto const& reference = expected[charge].eigenvalues;
      // The ring of one vertex has one state in each charge.
      ASSERT_EQ(reference.size(), blocks == 1 ? 1u : 2u);
      ASSERT_EQ(values.size(), reference.size());
      EXPECT_TRUE(levels[charge].all_converged());
      ASSERT_EQ(levels[charge].converged.size(), values.size());
      ASSERT_EQ(levels[charge].residuals.size(), values.size());
      for (auto const& residual : levels[charge].residuals)
      {
        EXPECT_EQ(residual.has_value(), blocks != 1);
      }
      for (std::size_t k = 0; k < reference.size(); ++k)
        expect_error_at_most(values[k], reference[k], ring_tolerance<C>() * reference[0]);
    }
  }
}

} // namespace
