#include "../../examples/models/abelian_hotrg.hpp"
#include "../../examples/models/abelian_hotrg_reference.hpp"
#include "../../examples/models/clock_potts_hotrg.hpp"
#include "../../examples/models/dense_hotrg.hpp"
#include "../../examples/models/u1_hotrg.hpp"
#include "../../examples/models/u1_hotrg_reference.hpp"
#include "../numerics/precision_cases.hpp"
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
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

// ---------------------------------------------------------------------------------------------
// The generic engine against upstream's XY engine
// ---------------------------------------------------------------------------------------------

namespace xy = uni20::examples::u1_hotrg;
namespace abelian = uni20::examples::abelian_hotrg;
namespace abelian_reference = uni20::examples::abelian_hotrg::reference;
namespace xy_reference = uni20::examples::u1_hotrg::reference;
using abelian::idx;
using namespace uni20::test;

// The element types uni20::block_svd has a provider for, as in test_u1_hotrg.cpp.
using Cases = testing::Types<PrecisionCase<PrecisionKind::float32, false>, PrecisionCase<PrecisionKind::float64, false>
#if UNI20_HAS_MPLAPACK_FLOAT128
                             ,
                             PrecisionCase<PrecisionKind::float128, false>
#endif
                             >;
template <class C> class AbelianHotrgMatchesXy : public PrecisionTest<C> {};
TYPED_TEST_SUITE(AbelianHotrgMatchesXy, Cases);

// The XY vertex at T = 0.893 with Fourier window 2: the input of both engines.
template <class C> auto xy_input() { return xy::xy_vertex(C::real(1000) / 893, 2); }

// Whether |a - b| is at most `bound` times the larger of |a| and |b|.
template <class R> bool relatively_near(R const& a, R const& b, R const& bound)
{
  using math::abs;
  return abs(a - b) <= bound * std::max(abs(a), abs(b));
}

// The two engines' records of one flow: the same D_q at every move, and the same log Z and discarded
// weights within `bound`, relative.  The XY vertex is charge-conjugation symmetric, so each engine's
// conjugate asymmetry is rounding noise.  It is a relative mismatch, so it grows with the ratio of the
// largest Gram eigenvalue to the kept one, and its size depends on the contraction path and the BLAS.
// The two are therefore not compared with each other: each is at most `noise`.
template <class R>
void expect_same_flow(xy::flow_record<R> const& a, abelian::flow_record<R> const& b, R const& bound, R const& noise)
{
  EXPECT_TRUE(relatively_near(a.unit_lnz, b.unit_lnz, bound))
      << "unit_lnz: " << format_scalar(a.unit_lnz) << " against " << format_scalar(b.unit_lnz);
  ASSERT_EQ(a.lnz.size(), b.lnz.size());
  ASSERT_EQ(a.cut_y.size(), b.cut_y.size());
  ASSERT_EQ(a.cut_x.size(), b.cut_x.size());
  for (idx r = 0; r < a.lnz.size(); ++r)
  {
    EXPECT_EQ(a.cut_y[r].kept, b.cut_y[r].kept) << "round " << r << ", y";
    EXPECT_EQ(a.cut_x[r].kept, b.cut_x[r].kept) << "round " << r << ", x";
    EXPECT_TRUE(relatively_near(a.lnz[r], b.lnz[r], bound))
        << "round " << r << " lnz: " << format_scalar(a.lnz[r]) << " against " << format_scalar(b.lnz[r]);
    EXPECT_TRUE(relatively_near(a.cut_y[r].discarded, b.cut_y[r].discarded, bound))
        << "round " << r << " y discarded: " << format_scalar(a.cut_y[r].discarded) << " against "
        << format_scalar(b.cut_y[r].discarded);
    EXPECT_TRUE(relatively_near(a.cut_x[r].discarded, b.cut_x[r].discarded, bound))
        << "round " << r << " x discarded: " << format_scalar(a.cut_x[r].discarded) << " against "
        << format_scalar(b.cut_x[r].discarded);
    EXPECT_TRUE(a.cut_y[r].conjugate_asymmetry <= noise && b.cut_y[r].conjugate_asymmetry <= noise)
        << "round " << r << " y conjugate asymmetry: " << format_scalar(a.cut_y[r].conjugate_asymmetry) << " and "
        << format_scalar(b.cut_y[r].conjugate_asymmetry);
    EXPECT_TRUE(a.cut_x[r].conjugate_asymmetry <= noise && b.cut_x[r].conjugate_asymmetry <= noise)
        << "round " << r << " x conjugate asymmetry: " << format_scalar(a.cut_x[r].conjugate_asymmetry) << " and "
        << format_scalar(b.cut_x[r].conjugate_asymmetry);
  }
}

TYPED_TEST(AbelianHotrgMatchesXy, PairsFlow)
{
  using C = TypeParam;
  xy::cut_schedule upstream;
  upstream.rule = {.kind = xy::cut_kind::conjugate_pairs, .total = 9};
  abelian::cut_schedule generic;
  generic.rule = {.kind = abelian::cut_kind::conjugate_pairs, .total = 9};
  auto [a, log_a] = xy_input<C>();
  auto [b, log_b] = xy_input<C>();
  auto const first = xy::flow(a, log_a, upstream, 3);
  auto const second = abelian::flow(b, log_b, generic, 3);
  ASSERT_EQ(second.lnz.size(), 3u);
  expect_same_flow(first, second, 16 * C::epsilon(), math::sqrt(C::epsilon()));
}

TYPED_TEST(AbelianHotrgMatchesXy, GlobalFlowWithLargestCharge)
{
  using C = TypeParam;
  xy::cut_schedule upstream;
  upstream.rule = {.kind = xy::cut_kind::global, .total = 9, .max_charge = 2};
  abelian::cut_schedule generic;
  generic.rule = {.kind = abelian::cut_kind::global, .total = 9, .max_distance = 2};
  auto [a, log_a] = xy_input<C>();
  auto [b, log_b] = xy_input<C>();
  auto const first = xy::flow(a, log_a, upstream, 2);
  auto const second = abelian::flow(b, log_b, generic, 2);
  ASSERT_EQ(second.lnz.size(), 2u);
  expect_same_flow(first, second, 16 * C::epsilon(), math::sqrt(C::epsilon()));
}

TYPED_TEST(AbelianHotrgMatchesXy, ReplayedCounts)
{
  using C = TypeParam;
  xy::cut_schedule pairs;
  pairs.rule = {.kind = xy::cut_kind::conjugate_pairs, .total = 9};
  auto [source, log_source] = xy_input<C>();
  auto const recorded = xy::flow(source, log_source, pairs, 3);

  // The D_q of every move, fed back as explicit counts under a rule that would keep one state.
  xy::cut_schedule upstream;
  upstream.rule = {.kind = xy::cut_kind::global, .total = 1};
  abelian::cut_schedule generic;
  generic.rule = {.kind = abelian::cut_kind::global, .total = 1};
  for (idx r = 0; r < recorded.lnz.size(); ++r)
    for (auto const* move : {&recorded.cut_y[r].kept, &recorded.cut_x[r].kept})
    {
      upstream.moves.push_back(*move);
      generic.moves.push_back(*move);
    }
  auto [a, log_a] = xy_input<C>();
  auto [b, log_b] = xy_input<C>();
  auto const first = xy::flow(a, log_a, upstream, 3);
  auto const second = abelian::flow(b, log_b, generic, 3);
  ASSERT_EQ(second.lnz.size(), 3u);
  for (idx r = 0; r < recorded.lnz.size(); ++r)
  {
    EXPECT_EQ(second.cut_y[r].kept, recorded.cut_y[r].kept);
    EXPECT_EQ(second.cut_x[r].kept, recorded.cut_x[r].kept);
  }
  expect_same_flow(first, second, 16 * C::epsilon(), math::sqrt(C::epsilon()));
}

// The coarse tensor of both engines after two rounds of the pairs rule, as in test_u1_hotrg.cpp's rings.
template <class C> auto coarse_pair()
{
  xy::cut_schedule upstream;
  upstream.rule = {.kind = xy::cut_kind::conjugate_pairs, .total = 7};
  abelian::cut_schedule generic;
  generic.rule = {.kind = abelian::cut_kind::conjugate_pairs, .total = 7};
  auto [a, log_a] = xy_input<C>();
  auto [b, log_b] = xy_input<C>();
  (void)xy::flow(a, log_a, upstream, 2);
  (void)abelian::flow(b, log_b, generic, 2);
  return std::pair{std::move(a), std::move(b)};
}

TYPED_TEST(AbelianHotrgMatchesXy, OneTensorRings)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using math::abs;
  auto const [a, b] = coarse_pair<C>();
  // A twisted level is a signed sum of the terms of the untwisted ring, and the two engines add
  // them in different orders, so the bound scales with the largest untwisted level.
  R largest = R(0);
  for (auto const& [q, levels] : xy::ring_levels(a, false).eigenvalues)
    for (auto const& level : levels)
      largest = std::max(largest, abs(level));
  for (bool twist : {false, true})
  {
    auto const first = xy::ring_levels(a, twist);
    auto const second = abelian::ring_levels(b, twist);
    ASSERT_EQ(first.eigenvalues.size(), second.eigenvalues.size()) << "twist " << twist;
    for (auto const& [q, levels] : first.eigenvalues)
    {
      ASSERT_EQ(second.eigenvalues.count(q), 1u) << "twist " << twist << " charge " << q;
      auto const& other = second.eigenvalues.at(q);
      ASSERT_EQ(levels.size(), other.size()) << "twist " << twist << " charge " << q;
      for (idx k = 0; k < levels.size(); ++k)
        EXPECT_TRUE(abs(levels[k] - other[k]) <= 16 * C::epsilon() * largest)
            << "twist " << twist << " charge " << q << " level " << k << ": " << format_scalar(levels[k]) << " against "
            << format_scalar(other[k]);
    }
  }
}

TYPED_TEST(AbelianHotrgMatchesXy, BlockRings)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using math::abs;
  auto const [a, b] = coarse_pair<C>();
  for (int blocks : {2, 3})
    for (auto const momentum : {abelian::ring_momentum::any, abelian::ring_momentum::zero})
      for (auto const& [charge, twist] :
           std::vector<std::pair<int, bool>>{{-1, false}, {0, false}, {1, false}, {0, true}})
      {
        bool const zero = momentum == abelian::ring_momentum::zero;
        idx const count = zero ? 3 : 2;
        auto const first = xy::block_ring_levels(
            a, blocks, charge, twist,
            xy::ring_options{.count = count, .momentum = zero ? xy::ring_momentum::zero : xy::ring_momentum::any});
        auto const second = abelian::block_ring_levels(b, blocks, charge, twist,
                                                       abelian::ring_options{.count = count, .momentum = momentum});
        ASSERT_EQ(first.eigenvalues.size(), second.eigenvalues.size())
            << "blocks " << blocks << " charge " << charge << " twist " << twist << " zero " << zero;
        EXPECT_EQ(first.dimension, second.dimension);
        if (first.eigenvalues.empty()) continue;
        // A twisted level is a signed sum of the terms of the untwisted ring, so its bound scales
        // with the largest untwisted level of the same ring.
        auto const scale = twist ? xy::block_ring_levels(a, blocks, charge, false,
                                                         xy::ring_options{.count = count,
                                                                          .momentum = zero ? xy::ring_momentum::zero
                                                                                           : xy::ring_momentum::any})
                                 : first;
        R largest = R(0);
        for (auto const& level : scale.eigenvalues)
          largest = std::max(largest, abs(level));
        R const bound = std::max(R(16) * C::epsilon(), R(4) * std::max(first.residual, second.residual)) * largest;
        for (idx k = 0; k < first.eigenvalues.size(); ++k)
          EXPECT_TRUE(abs(first.eigenvalues[k] - second.eigenvalues[k]) <= bound)
              << "blocks " << blocks << " charge " << charge << " twist " << twist << " zero " << zero << " level " << k
              << ": " << format_scalar(first.eigenvalues[k]) << " against " << format_scalar(second.eigenvalues[k]);
      }
}

// The two reference headers read the same numbers from one tensor, by the same loops.
TYPED_TEST(AbelianHotrgMatchesXy, DenseReferencesAgree)
{
  using C = TypeParam;
  auto const coarse = coarse_pair<C>().second;
  auto const& vertical = coarse.domain().template space<0>();
  EXPECT_EQ(abelian_reference::dense_charges(vertical), xy_reference::dense_charges(vertical));
  EXPECT_EQ(abelian_reference::offsets(vertical), xy_reference::offsets(vertical));
  auto const dense = abelian_reference::to_dense_reference(coarse);
  auto const upstream = xy_reference::to_dense_reference(coarse);
  EXPECT_EQ(dense.n, upstream.n);
  EXPECT_TRUE(dense.data == upstream.data);
  EXPECT_TRUE(abelian_reference::gram_reference(dense).data == xy_reference::gram_reference(upstream).data);
  EXPECT_TRUE(abelian_reference::column_torus_reference(dense) == xy_reference::column_torus_reference(upstream));
  EXPECT_TRUE(abelian_reference::square_torus_reference(dense) == xy_reference::square_torus_reference(upstream));
  EXPECT_TRUE(abelian_reference::twisted_trace_reference(coarse) == xy_reference::twisted_trace_reference(coarse));
  for (int blocks : {2, 3})
    for (auto const& [charge, twist] :
         std::vector<std::pair<int, bool>>{{-1, false}, {0, false}, {1, false}, {0, true}, {1, true}})
      for (bool zero : {false, true})
      {
        if (zero && twist && charge % 2 != 0) continue;
        EXPECT_TRUE(abelian_reference::ring_levels_reference(coarse, blocks, charge, twist, zero) ==
                    xy_reference::ring_levels_reference(coarse, blocks, charge, twist, zero))
            << "blocks " << blocks << " charge " << charge << " twist " << twist << " zero " << zero;
      }
}

// ---------------------------------------------------------------------------------------------
// The cut on hand-made spectra: self-dual charges and missing duals
// ---------------------------------------------------------------------------------------------

template <class C> class AbelianHotrgCuts : public PrecisionTest<C> {};
TYPED_TEST_SUITE(AbelianHotrgCuts, Cases);

// The pairs rule with a largest bond dimension.
abelian::cut_rule pairs_rule(idx total) { return {.kind = abelian::cut_kind::conjugate_pairs, .total = total}; }

TYPED_TEST(AbelianHotrgCuts, ZTwoLabelOneCountsOnce)
{
  using C = TypeParam;
  using R = typename C::real_type;
  // In Z(2) the label 1 is its own dual: each of its states is a unit of cost 1.
  auto const g = charge_group::of(Symmetry{"Q:Z(2)"});
  std::map<int, std::vector<R>> const spectrum{{0, {C::real(1), C::real(1) / 2}},
                                               {1, {C::real(8) / 10, C::real(1) / 10}}};
  EXPECT_EQ(abelian::detail::counts_for(g, spectrum, pairs_rule(3)), (std::map<int, idx>{{0, 2}, {1, 1}}));
}

TYPED_TEST(AbelianHotrgCuts, ZFourLabelTwoIsSelfDual)
{
  using C = TypeParam;
  using R = typename C::real_type;
  // In Z(4) the labels 1 and 3 are a pair of cost 2, and the label 2 is its own dual.
  auto const g = charge_group::of(Symmetry{"Q:Z(4)"});
  std::map<int, std::vector<R>> const spectrum{
      {0, {C::real(1)}}, {1, {C::real(9) / 10}}, {2, {C::real(8) / 10}}, {3, {C::real(9) / 10}}};
  EXPECT_EQ(abelian::detail::counts_for(g, spectrum, pairs_rule(3)), (std::map<int, idx>{{0, 1}, {1, 1}, {3, 1}}));
  EXPECT_EQ(abelian::detail::counts_for(g, spectrum, pairs_rule(4)),
            (std::map<int, idx>{{0, 1}, {1, 1}, {2, 1}, {3, 1}}));
}

TYPED_TEST(AbelianHotrgCuts, MissingDualKeepsNoUnpairedCharge)
{
  using C = TypeParam;
  using R = typename C::real_type;
  // The label 1 of Z(3) has no partner 2 in the spectrum, so the pairs rule keeps none of its states.
  auto const g = charge_group::of(Symmetry{"Q:Z(3)"});
  std::map<int, std::vector<R>> const spectrum{{0, {C::real(1)}}, {1, {C::real(9) / 10}}};
  std::map<int, idx> counts;
  EXPECT_NO_THROW(counts = abelian::detail::counts_for(g, spectrum, pairs_rule(5)));
  EXPECT_EQ(counts, (std::map<int, idx>{{0, 1}}));
}

TYPED_TEST(AbelianHotrgCuts, ExplicitCountsAreNotCutByTheDistanceBound)
{
  using C = TypeParam;
  using R = typename C::real_type;
  // `max_distance` bounds the charges a rule chooses among.  Explicit D_q are the whole rule: a listed
  // charge beyond the bound is kept, and a listed charge keeps at most the states it has.
  auto const g = charge_group::of(Symmetry{"Q:Z(3)"});
  std::map<int, std::vector<R>> const spectrum{
      {0, {C::real(1), C::real(1) / 2}}, {1, {C::real(9) / 10}}, {2, {C::real(9) / 10}}};
  abelian::cut_rule rule{.kind = abelian::cut_kind::global, .total = 3, .max_distance = 0};
  EXPECT_EQ(abelian::detail::counts_for(g, spectrum, rule), (std::map<int, idx>{{0, 2}}));
  rule.sector_counts = {{0, 1}, {1, 1}, {2, 3}};
  EXPECT_EQ(abelian::detail::counts_for(g, spectrum, rule), (std::map<int, idx>{{0, 1}, {1, 1}, {2, 1}}));
}

TYPED_TEST(AbelianHotrgCuts, ZFourAsymmetryComesFromTheConjugatePair)
{
  using C = TypeParam;
  using R = typename C::real_type;
  // In Z(4) the pair (1, 3) is the only one with a partner other than itself, so the mismatch
  // of its kept states is the record's conjugate asymmetry, and the self-dual 0 and 2 add none.
  auto const g = charge_group::of(Symmetry{"Q:Z(4)"});
  abelian::cut_record<R> record;
  record.spectrum = {{0, {C::real(1)}}, {1, {C::real(8) / 10}}, {2, {C::real(5) / 10}}, {3, {C::real(6) / 10}}};
  for (auto const& [q, values] : record.spectrum)
    record.trace += values.front();
  abelian::detail::tally(g, record, pairs_rule(4));
  EXPECT_EQ(record.kept, (std::map<int, idx>{{0, 1}, {1, 1}, {2, 1}, {3, 1}}));
  expect_equal(record.discarded, C::real(0));
  R const expected = (C::real(8) / 10 - C::real(6) / 10) / (C::real(8) / 10);
  expect_error_at_most(record.conjugate_asymmetry, expected, 4 * C::epsilon());

  // The self-dual labels alone: unequal, but neither is the other's partner.
  abelian::cut_record<R> self_dual;
  self_dual.spectrum = {{0, {C::real(1)}}, {2, {C::real(5) / 10}}};
  self_dual.trace = C::real(15) / 10;
  abelian::detail::tally(g, self_dual, pairs_rule(2));
  EXPECT_EQ(self_dual.kept, (std::map<int, idx>{{0, 1}, {2, 1}}));
  expect_equal(self_dual.conjugate_asymmetry, C::real(0));
}

// ---------------------------------------------------------------------------------------------
// The Z(N) clock and Potts vertex
// ---------------------------------------------------------------------------------------------

namespace clock_potts = uni20::examples::clock_potts_hotrg;
namespace dense = uni20::examples::dense_hotrg;

template <class C> class ClockPottsVertex : public PrecisionTest<C> {};
TYPED_TEST_SUITE(ClockPottsVertex, Cases);

TYPED_TEST(ClockPottsVertex, DenseFormIsTheDenseVertex)
{
  using C = TypeParam;
  using R = typename C::real_type;
  R const K = C::real(1) / 2;
  for (auto const& [which, q] : std::vector<std::pair<dense::model, int>>{{dense::model::clock, 2},
                                                                          {dense::model::clock, 3},
                                                                          {dense::model::clock, 4},
                                                                          {dense::model::clock, 5},
                                                                          {dense::model::potts, 3},
                                                                          {dense::model::potts, 4}})
  {
    SCOPED_TRACE(std::string(clock_potts::model_name(which)) + " q=" + std::to_string(q));
    auto const block = clock_potts::zn_vertex<R>(which, q, K);
    auto const reference = dense::vertex<R>(which, q, K);
    auto const mirrored = abelian_reference::to_dense_reference(block.tensor);
    ASSERT_EQ(mirrored.n, (std::array<idx, 4>{idx(q), idx(q), idx(q), idx(q)}));
    // A BlockSpace keeps its sectors in the packed order of the charges, which for Z(4) is not the
    // residue order, so the dense index of the mirror image is looked up by its charge.
    auto const vertical = abelian_reference::dense_charges(block.tensor.domain().template space<0>());
    auto const horizontal = abelian_reference::dense_charges(block.tensor.domain().template space<1>());
    R largest = C::real(0);
    R worst = C::real(0);
    for (idx u = 0; u < idx(q); ++u)
      for (idx l = 0; l < idx(q); ++l)
        for (idx r = 0; r < idx(q); ++r)
          for (idx d = 0; d < idx(q); ++d)
          {
            R const expected = reference.tensor[vertical[u], horizontal[l], horizontal[r], vertical[d]];
            largest = std::max(largest, math::abs(expected));
            worst = std::max(worst, math::abs(mirrored.at(u, l, r, d) - expected));
          }
    EXPECT_LE(worst, 4 * C::epsilon() * largest) << "largest difference " << format_scalar(worst);
    expect_equal(block.log_prefactor, 2 * K);
  }
}

TYPED_TEST(ClockPottsVertex, StoresEveryConservingKey)
{
  using C = TypeParam;
  using R = typename C::real_type;
  R const K = C::real(1) / 2;
  EXPECT_EQ(clock_potts::zn_vertex<R>(dense::model::potts, 3, K).tensor.stored_block_count(), 27u);
  EXPECT_EQ(clock_potts::zn_vertex<R>(dense::model::clock, 4, K).tensor.stored_block_count(), 64u);
}

TYPED_TEST(ClockPottsVertex, ThreeStateClockIsPotts)
{
  using C = TypeParam;
  using R = typename C::real_type;
  R const K = C::real(1) / 2;
  R const lhs = math::exp(2 * K) * abelian::torus_trace(clock_potts::zn_vertex<R>(dense::model::clock, 3, K).tensor);
  R const potts_K = 3 * K / 2;
  R const rhs = math::exp(-K) * math::exp(2 * potts_K) *
                abelian::torus_trace(clock_potts::zn_vertex<R>(dense::model::potts, 3, potts_K).tensor);
  EXPECT_TRUE(relatively_near(lhs, rhs, 16 * C::epsilon())) << format_scalar(lhs) << " against " << format_scalar(rhs);
}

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

TYPED_TEST(ClockPottsVertex, LowTemperatureVertexIsFinite)
{
  using C = TypeParam;
  using R = typename C::real_type;
  R const K = clock_potts::coupling<R>("0.0001", C::precision());
  for (auto const& [which, q] :
       std::vector<std::pair<dense::model, int>>{{dense::model::clock, 5}, {dense::model::potts, 3}})
  {
    SCOPED_TRACE(std::string(clock_potts::model_name(which)) + " q=" + std::to_string(q));
    auto const vertex = clock_potts::zn_vertex<R>(which, q, K);
    for (auto const& key : vertex.tensor.stored_keys())
      EXPECT_TRUE(math::isfinite(vertex.tensor.block(key)[0, 0, 0, 0]));
    EXPECT_TRUE(math::isfinite(abelian::torus_trace(vertex.tensor)));
    expect_equal(vertex.log_prefactor, 2 * K);
  }
}

// ---------------------------------------------------------------------------------------------
// The engine on Z(N): exact checks and the conventions of spec 6.4
// ---------------------------------------------------------------------------------------------

template <class C> class AbelianHotrgZn : public PrecisionTest<C> {};
TYPED_TEST_SUITE(AbelianHotrgZn, Cases);

// K = (numerator / denominator) K_c.
template <class C> auto fraction_of_critical(dense::model which, int q, int numerator, int denominator)
{
  using R = typename C::real_type;
  return dense::critical_coupling<R>(which, q, C::precision()) * C::real(numerator) / C::real(denominator);
}

// A rule that keeps every state above rounding, so that a step is a change of basis.
abelian::cut_rule untruncated() { return {.relative_cutoff = 1e-14}; }

// A schedule with one rule for every move.
abelian::cut_schedule every_move(abelian::cut_rule const& rule) { return {.rule = rule}; }

// The trace label of a model, as "clock q=3".
std::string trace_name(dense::model which, int q)
{
  return std::string(clock_potts::model_name(which)) + " q=" + std::to_string(q);
}

// The largest |a - b| over two dense arrays of one shape, and the largest |b|.
template <class R>
std::pair<R, R> dense_distance(abelian_reference::dense_site<R> const& a, abelian_reference::dense_site<R> const& b)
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

// The number of states a cut kept in one charge sector.
template <class R> idx kept_in(abelian::cut_record<R> const& cut, int q)
{
  auto const found = cut.kept.find(q);
  return found == cut.kept.end() ? 0 : found->second;
}

// (smallest kept - largest discarded) / smallest kept over every charge of a cut; 1 if nothing was discarded.
template <class R> R cut_gap(abelian::cut_record<R> const& cut)
{
  std::optional<R> smallest_kept, largest_discarded;
  for (auto const& [q, values] : cut.spectrum)
  {
    idx const kept = kept_in(cut, q);
    if (kept > 0) smallest_kept = std::min(smallest_kept.value_or(values[kept - 1]), values[kept - 1]);
    if (kept < values.size()) largest_discarded = std::max(largest_discarded.value_or(values[kept]), values[kept]);
  }
  if (!largest_discarded) return R(1);
  return (*smallest_kept - *largest_discarded) / *smallest_kept;
}

// The number of states of each label of a space.
std::map<int, idx> bond_counts(BlockSpace const& space)
{
  auto const labels = abelian::charges_of(space);
  std::map<int, idx> out;
  for (std::size_t i = 0; i < labels.size(); ++i)
    out[labels[i]] += space.sectors()[i].dim;
  return out;
}

// Spec 6.6, against definitions: the Gram of the fused right pair.
TYPED_TEST(AbelianHotrgZn, GramMatchesItsDefinition)
{
  using C = TypeParam;
  using R = typename C::real_type;
  for (auto const& [which, q] :
       std::vector<std::pair<dense::model, int>>{{dense::model::clock, 3}, {dense::model::potts, 4}})
  {
    SCOPED_TRACE(trace_name(which, q));
    auto const t = clock_potts::zn_vertex<R>(which, q, fraction_of_critical<C>(which, q, 9, 10)).tensor;
    auto const [worst, largest] =
        dense_distance(abelian_reference::to_dense_reference(abelian::gram_y(t)),
                       abelian_reference::gram_reference(abelian_reference::to_dense_reference(t)));
    // Measured: 3.6 eps of the largest (float64, Potts 4), 1.8 eps (float32, clock 3).  The plan's
    // 16 eps is less than 8 times that, so the bound is widened to 32 eps.
    EXPECT_TRUE(worst <= 32 * C::epsilon() * largest) << format_scalar(worst) << " of " << format_scalar(largest);
  }
}

// Spec 6.6, against definitions: an untruncated step keeps the 1 x 2 torus, an untruncated round the 2 x 2 torus.
TYPED_TEST(AbelianHotrgZn, UntruncatedStepAndRoundKeepTheTorus)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using math::abs;
  for (auto const& [which, q] :
       std::vector<std::pair<dense::model, int>>{{dense::model::clock, 3}, {dense::model::potts, 4}})
  {
    SCOPED_TRACE(trace_name(which, q));
    auto [t, log_prefactor] = clock_potts::zn_vertex<R>(which, q, fraction_of_critical<C>(which, q, 9, 10));
    auto const d = abelian_reference::to_dense_reference(t);
    R const column = abelian_reference::column_torus_reference(d);
    R const step = abelian::torus_trace(abelian::step_y(t, untruncated()).tensor);
    // Measured: 15.5 eps (float32, Potts 4), 10.6 eps (float64, Potts 4).  The plan's 64 eps is
    // less than 8 times that, so the bound is widened to 128 eps.
    EXPECT_TRUE(abs(step - column) <= 128 * C::epsilon() * column)
        << format_scalar(step) << " against " << format_scalar(column);

    R const expected = log_prefactor + math::log(abelian_reference::square_torus_reference(d)) / 4;
    auto const record = abelian::flow(t, log_prefactor, every_move(untruncated()), 1);
    // Measured: 6 eps (float32, Potts 4), 5 eps (float64, clock 3).
    expect_error_at_most(record.lnz.at(0), expected, 64 * C::epsilon());
  }
}

// Spec 6.6, against exact results: enumerated 2 x 2 tori at N = 3 and 4, with a compensated sum.
TYPED_TEST(AbelianHotrgZn, TwoByTwoTorusMatchesEnumeration)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using math::abs;
  for (int q : {3, 4})
  {
    SCOPED_TRACE(trace_name(dense::model::clock, q));
    R const K = fraction_of_critical<C>(dense::model::clock, q, 9, 10);
    auto [t, log_prefactor] = clock_potts::zn_vertex<R>(dense::model::clock, q, K);
    auto const record = abelian::flow(t, log_prefactor, every_move(untruncated()), 1);
    R const z = math::exp(4 * record.lnz.at(0));
    R const exact = enumerated_clock_torus<C>(q, K);
    // Measured: 12.6 eps (float64, q = 3), 6.0 eps (float32, q = 3).  The plan's 64 eps is less
    // than 8 times that, so the bound is widened to 128 eps.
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
template <class C> class AbelianHotrgZnOnsager : public PrecisionTest<C> {};
TYPED_TEST_SUITE(AbelianHotrgZnOnsager, OnsagerCases);

// Spec 6.6, against exact results: Onsager's ln Z/N at q = 2, at the bounds of the dense example at
// bond 8 (ising_hotrg_example.cpp, onsager()).  They bound the truncation, not the rounding.
// Measured in float64: 2.9e-6 at K = 0.40 and 1.4e-5 at K_c, the dense example's own errors.
TYPED_TEST(AbelianHotrgZnOnsager, IsingFlowMatchesOnsager)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using math::abs;
  R const critical = dense::critical_coupling<R>(dense::model::clock, 2, C::precision());
  for (auto const& [K, bound] :
       std::vector<std::pair<R, R>>{{C::real(4) / 10, C::real(1) / 100000}, {critical, C::real(5) / 100000}})
  {
    auto [t, log_prefactor] = clock_potts::zn_vertex<R>(dense::model::clock, 2, K);
    auto const record = abelian::flow(t, log_prefactor, every_move(pairs_rule(8)), 12);
    R const exact = dense::onsager_lnz(K);
    R const error = abs(record.lnz.back() - exact) / exact;
    EXPECT_TRUE(error < bound) << "K " << format_scalar(K) << ": relative error " << format_scalar(error);
  }
}

// Spec 6.6, against exact results: the 4-state clock model at K is two Ising copies at K/2.
TYPED_TEST(AbelianHotrgZn, FourStateClockIsTwoIsingCopies)
{
  using C = TypeParam;
  using R = typename C::real_type;
  R const K = C::real(3) / 10;
  auto [four, log_four] = clock_potts::zn_vertex<R>(dense::model::clock, 4, K);
  auto [two, log_two] = clock_potts::zn_vertex<R>(dense::model::clock, 2, K / 2);
  auto const clock = abelian::flow(four, log_four, every_move(untruncated()), 1);
  auto const ising = abelian::flow(two, log_two, every_move(untruncated()), 1);
  // Measured: 6 eps (float64), 0 (float32).
  expect_error_at_most(clock.lnz.at(0), 2 * ising.lnz.at(0), 64 * C::epsilon());
}

// Spec 6.6, against the dense engine: a truncated flow whose cuts split no degenerate group.
TYPED_TEST(AbelianHotrgZn, DenseEngineAgreesWithoutTies)
{
  using C = TypeParam;
  using R = typename C::real_type;
  R const K = fraction_of_critical<C>(dense::model::potts, 3, 9, 10);
  auto [t, log_prefactor] = clock_potts::zn_vertex<R>(dense::model::potts, 3, K);
  auto const block = abelian::flow(t, log_prefactor, every_move({.kind = abelian::cut_kind::global, .total = 12}), 3);
  auto const reference = dense::flow(dense::vertex<R>(dense::model::potts, 3, K), 12, 3);
  ASSERT_EQ(block.lnz.size(), 3u);
  ASSERT_EQ(reference.lnz.size(), 3u);
  // Without a gap at the cut the two engines could keep different states of one degenerate group.
  // Measured: the smallest gap is 0.15, at round 2 along x.
  R const no_tie = C::real(1) / 1000000;
  for (idx r = 0; r < block.lnz.size(); ++r)
  {
    ASSERT_GT(cut_gap(block.cut_y[r]), no_tie) << "round " << r << ", y";
    ASSERT_GT(cut_gap(block.cut_x[r]), no_tie) << "round " << r << ", x";
  }
  // The engines normalize differently; log Z does not depend on that.  Measured: 2.1 eps (float64),
  // 0.9 eps (float32); the plan's 1e3 eps is taken as 512 eps, the power of two at or below it.
  for (idx r = 0; r < block.lnz.size(); ++r)
    EXPECT_TRUE(relatively_near(block.lnz[r], reference.lnz[r], 512 * C::epsilon()))
        << "round " << r << ": " << format_scalar(block.lnz[r]) << " against " << format_scalar(reference.lnz[r]);
}

// Spec 6.4: the pairs rule keeps the k-th states of a charge and of its dual together.
TYPED_TEST(AbelianHotrgZn, PairsRuleKeepsConjugatesTogether)
{
  using C = TypeParam;
  using R = typename C::real_type;
  R const K = dense::critical_coupling<R>(dense::model::clock, 3, C::precision());
  auto [t, log_prefactor] = clock_potts::zn_vertex<R>(dense::model::clock, 3, K);
  auto const record = abelian::flow(t, log_prefactor, every_move(pairs_rule(10)), 3);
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
  return clock_potts::zn_vertex<R>(dense::model::clock, 3, fraction_of_critical<C>(dense::model::clock, 3, 9, 10))
      .tensor;
}

// Explicit D_k with D_1 != D_2: a step with these counts leaves a tensor that is not C-symmetric.
std::map<int, idx> conjugation_breaking_counts() { return {{0, 3}, {1, 3}, {2, 2}}; }

// Spec 6.4, with a charge-conjugation-breaking input: the labels of the cut's spectrum are the
// charges of the fused right pair, which is the dense left pair of the mirror image.
TYPED_TEST(AbelianHotrgZn, ConjugationBreakingLabelsMatchTheDefinition)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using math::abs;
  auto const p = C::precision();
  auto const t = clock_three<C>();
  // D_1 != D_2: the coarse tensor is not C-symmetric.
  std::map<int, idx> const counts = conjugation_breaking_counts();
  auto const coarse = abelian::step_y(t, abelian::cut_rule{.sector_counts = counts});
  EXPECT_EQ(coarse.cut.kept, counts);
  // The new bond carries the label of the fused input pair, not its dual: on both horizontal
  // faces after a step along y, and on both vertical faces after a step along x.
  EXPECT_EQ(bond_counts(coarse.tensor.domain().template space<1>()), counts);
  EXPECT_EQ(bond_counts(coarse.tensor.codomain().template space<0>()), counts);
  auto const across = abelian::step_x(t, abelian::cut_rule{.sector_counts = counts});
  EXPECT_EQ(across.cut.kept, counts);
  EXPECT_EQ(bond_counts(across.tensor.domain().template space<0>()), counts);
  EXPECT_EQ(bond_counts(across.tensor.codomain().template space<1>()), counts);
  auto const spectrum = abelian::step_y(coarse.tensor, untruncated()).cut.spectrum;

  // The Gram by its definition, one block per charge of the fused pair, labelled by the charge
  // group's sum of the two horizontal charges.
  auto const g = charge_group::of(coarse.tensor.symmetry());
  auto const horizontal = abelian_reference::dense_charges(coarse.tensor.domain().template space<1>());
  auto const theta = abelian_reference::gram_reference(abelian_reference::to_dense_reference(coarse.tensor));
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
  EXPECT_NE(spectrum.at(1), spectrum.at(2)) << "the input does not break charge conjugation";
  // Measured: 3.7 eps of the largest (float64), 1.8 eps (float32).
  for (auto const& [k, levels] : expected)
  {
    ASSERT_EQ(spectrum.count(k), 1u) << "charge " << k;
    auto const& values = spectrum.at(k);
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
  auto [t, log_prefactor] = clock_potts::zn_vertex<R>(
      dense::model::clock, q, dense::critical_coupling<R>(dense::model::clock, q, C::precision()));
  (void)abelian::flow(t, log_prefactor, every_move(pairs_rule(8)), 2);
  return std::move(t);
}

// The sum of every level of a one-tensor ring.
template <class R> R level_sum(abelian::ring_result<R> const& ring)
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
// upstream's test_u1_hotrg.cpp, the solver's residual is asserted and the levels are compared at a
// bound above its stop.  A simple level read at a residual r lies within its condition number times
// r of the exact level, so the bound is 8 times the stop, rounded up to a power of two times
// epsilon: 2^9 eps = 6.1e-5 (float32), 2^16 eps = 1.5e-11 (float64), 2^31 eps = 4.1e-25 (float128).
// Upstream's epsilon^(1/2) would be 3.5e-4 in float32, the gap that the C-breaking test below must
// resolve.  Stopped at 1e-6 (float64) or 1e-3 (float32) in place of the stop, every level read on the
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
  EXPECT_TRUE(ring.converged);
  EXPECT_TRUE(ring.residual <= ring_stop<C>()) << "residual " << format_scalar(ring.residual);
}

// The two leading levels block_ring_levels reads in one sector, against the dense sector
// diagonalized whole, within ring_tolerance of the largest modulus.  An exactly degenerate pair is
// read once or twice, so the second level read is the second dense level or the first one that
// differs from the leading.
template <class C>
void expect_leading_ring_levels(abelian::site_tensor<typename C::real_type> const& t, int blocks, int charge,
                                bool twist)
{
  using R = typename C::real_type;
  using math::abs;
  R const tolerance = ring_tolerance<C>();
  auto const dense_any = abelian_reference::ring_levels_reference(t, blocks, charge, twist);
  auto const ring = abelian::block_ring_levels(t, blocks, charge, twist, abelian::ring_options{.count = 2});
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

// Spec 6.6, against definitions: the rings of one, two and three tensors against dense sectors
// diagonalized whole, with and without the zero-momentum projection.
TYPED_TEST(AbelianHotrgZn, RingsMatchDenseReferenceAtZ3AndZ4)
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
    SCOPED_TRACE(trace_name(dense::model::clock, q));
    auto const t = coarse_clock<C>(q);
    R const trace = abelian::torus_trace(t);
    R const sum = level_sum(abelian::ring_levels(t));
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
          abelian::ring_options const zero{.count = 3, .momentum = abelian::ring_momentum::zero};
          auto const dense_zero = abelian_reference::ring_levels_reference(t, blocks, charge, twist, true);
          auto const levels = abelian::block_ring_levels(t, blocks, charge, twist, zero);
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
    // The reference reduces a charge as the engine does: -1 is the label 2 of Z(3).
    if (q == 3)
    {
      EXPECT_TRUE(abelian_reference::ring_levels_reference(t, 2, -1, false) ==
                  abelian_reference::ring_levels_reference(t, 2, 2, false));
    }
  }
}

// Spec 6.4, with a charge-conjugation-breaking input: ring sector k is the total vertical charge k
// in the engine and in the dense reference.  The coarse tensors of the test above are C-symmetric,
// with equal sectors k and N - k, so they cannot see the two exchanged.  Nor can the tensor of the
// step along y alone with D_1 != D_2: C followed by the reflection l <-> r keeps its horizontal
// labels and maps the vertical charge k to N - k, so its ring sectors 1 and 2 still agree to
// rounding.  The step along x with the same counts breaks the ring's own legs.
TYPED_TEST(AbelianHotrgZn, ConjugationBreakingRingSectorsMatchTheDefinition)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using math::abs;
  abelian::cut_rule const breaking{.sector_counts = conjugation_breaking_counts()};
  auto const t = abelian::step_x(abelian::step_y(clock_three<C>(), breaking).tensor, breaking).tensor;
  // The rings of two and three tensors are compared at ring_tolerance.  Measured: 8.9 eps of the
  // leading modulus (float64), 7.4 eps (float32); the one-tensor ring, compared below at 64 eps, 0.
  R const tolerance = ring_tolerance<C>();

  // One tensor: every sector diagonalized whole on both sides.
  auto const one = abelian::ring_levels(t);
  std::map<int, std::vector<R>> expected;
  R largest = R(0);
  for (int charge = 0; charge < 3; ++charge)
  {
    auto levels = abelian_reference::ring_levels_reference(t, 1, charge, false);
    std::sort(levels.begin(), levels.end(), [](R const& x, R const& y) { return x > y; });
    for (auto const& level : levels)
      largest = std::max(largest, abs(level));
    expected[charge] = std::move(levels);
  }
  // The sector sizes are 3, 3 and 2, the D_k of the vertical bond.  The bound is the one-tensor
  // ring sum's of the test above.
  ASSERT_EQ(one.eigenvalues.size(), expected.size());
  for (auto const& [charge, levels] : expected)
  {
    ASSERT_EQ(one.eigenvalues.count(charge), 1u) << "charge " << charge;
    auto const& values = one.eigenvalues.at(charge);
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
    auto const first = abelian_reference::ring_levels_reference(t, blocks, 1, false);
    auto const second = abelian_reference::ring_levels_reference(t, blocks, 2, false);
    ASSERT_FALSE(first.empty());
    ASSERT_FALSE(second.empty());
    R const scale = std::max(abs(first[0]), abs(second[0]));
    EXPECT_GT(abs(first[0] - second[0]), 2 * tolerance * scale)
        << "blocks " << blocks << ": " << format_scalar(first[0]) << " against " << format_scalar(second[0]);
  }
}

// Review focus 3: the twist exists only where the group has one, and is (-1)^k at even N.
TYPED_TEST(AbelianHotrgZn, TwistFollowsTheGroup)
{
  using C = TypeParam;
  using R = typename C::real_type;
  auto const odd = coarse_clock<C>(3);
  EXPECT_THROW((void)abelian::ring_levels(odd, true), std::invalid_argument);
  EXPECT_THROW((void)abelian::block_ring_levels(odd, 2, 0, true), std::invalid_argument);

  auto const even = coarse_clock<C>(4);
  R const trace = abelian::torus_trace(even);
  R const sum = level_sum(abelian::ring_levels(even, true));
  // Measured: 0.07 eps of the periodic trace (float32), 0 (float64); the bound of the periodic sum.
  expect_error_at_most(sum, abelian_reference::twisted_trace_reference(even), 64 * C::epsilon() * trace);
  // With the twist the label 1 flips, so its sector has no zero-momentum levels.
  EXPECT_THROW((void)abelian::block_ring_levels(even, 2, 1, true,
                                                abelian::ring_options{.momentum = abelian::ring_momentum::zero}),
               std::invalid_argument);
}
} // namespace
