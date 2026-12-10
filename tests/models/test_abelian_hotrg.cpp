#include "../../examples/models/abelian_hotrg.hpp"
#include "../../examples/models/abelian_hotrg_reference.hpp"
#include "../../examples/models/clock_potts_hotrg.hpp"
#include "../../examples/models/dense_hotrg.hpp"
#include "../../examples/models/u1_hotrg.hpp"
#include "../../examples/models/u1_hotrg_reference.hpp"
#include "../numerics/precision_cases.hpp"
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <map>
#include <stdexcept>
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

// The two engines' records of one flow: the same D_q at every move, and the same log Z and
// discarded weights within `bound`, relative.
template <class R> void expect_same_flow(xy::flow_record<R> const& a, abelian::flow_record<R> const& b, R const& bound)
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
  expect_same_flow(first, second, 16 * C::epsilon());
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
  expect_same_flow(first, second, 16 * C::epsilon());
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
  expect_same_flow(first, second, 16 * C::epsilon());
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
} // namespace
