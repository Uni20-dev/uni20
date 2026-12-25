// The block HOTRG engine with charges labelled by QNum: no symmetry, parity and a product of factors, which
// integer labels of one U(1) or Z(N) factor cannot name.
#include "../../examples/models/abelian_hotrg.hpp"
#include "../../examples/models/charge_labels.hpp"
#include "../../examples/models/clock_model.hpp"
#include "../../examples/models/dense_hotrg.hpp"
#include "../../examples/models/xy_model.hpp"
#include "../numerics/precision_cases.hpp"
#include <gtest/gtest.h>
#include <uni20/symmetry/parity.hpp>

#include <algorithm>
#include <cstddef>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace
{
using namespace uni20;
using namespace uni20::symmetry;
using namespace uni20::test;
namespace hotrg = uni20::examples::abelian_hotrg;
namespace charge_labels = uni20::examples::charge_labels;
namespace clock_model = uni20::examples::clock_model;
namespace dense = uni20::examples::dense_hotrg;
namespace xy_model = uni20::examples::xy_model;
using hotrg::idx;

// The element types uni20::block_svd has a provider for, as in test_zn_hotrg.cpp.
using Cases = testing::Types<PrecisionCase<PrecisionKind::float32, false>, PrecisionCase<PrecisionKind::float64, false>
#if UNI20_HAS_MPLAPACK_FLOAT128
                             ,
                             PrecisionCase<PrecisionKind::float128, false>
#endif
                             >;
template <class C> class AbelianHotrgLabels : public PrecisionTest<C> {};
TYPED_TEST_SUITE(AbelianHotrgLabels, Cases);

// Whether |a - b| is at most `bound` times the larger of |a| and |b|.
template <class R> bool relatively_near(R const& a, R const& b, R const& bound)
{
  using math::abs;
  return abs(a - b) <= bound * std::max(abs(a), abs(b));
}

// (smallest kept - largest discarded) over the largest value, over every charge of a cut; 1 if nothing was
// discarded.
template <class R> R gap_over_largest(hotrg::cut_record<R> const& cut)
{
  std::optional<R> smallest_kept, largest_discarded;
  R largest = R(0);
  for (auto const& [q, values] : cut.spectrum)
  {
    auto const found = cut.kept.find(q);
    idx const kept = found == cut.kept.end() ? 0 : found->second;
    if (!values.empty()) largest = std::max(largest, values.front());
    if (kept > 0) smallest_kept = std::min(smallest_kept.value_or(values[kept - 1]), values[kept - 1]);
    if (kept < values.size()) largest_discarded = std::max(largest_discarded.value_or(values[kept]), values[kept]);
  }
  if (!largest_discarded) return R(1);
  return (*smallest_kept - *largest_discarded) / largest;
}

// A dense tensor in the layout [u, l, r, d] as the single block of T : (l, d) <- (u, r), over one sector
// of the neutral charge.
template <class R> hotrg::site_tensor<R> one_block(Symmetry const& symmetry, dense::tensor4<R> const& t, Precision p)
{
  auto const nv = t.extent(0), nh = t.extent(1);
  QNum const neutral = QNum::identity(symmetry);
  BlockSpace const vertical(symmetry, {{neutral, static_cast<std::size_t>(nv)}}, "y");
  BlockSpace const horizontal(symmetry, {{neutral, static_cast<std::size_t>(nh)}}, "x");
  hotrg::site_tensor<R> out(symmetry, Codomain{horizontal, vertical}, Domain{vertical, horizontal},
                            {BlockKey<4>{{0, 0, 0, 0}}}, p);
  auto block = out.block_by_ordinal(0);
  for (index_type l = 0; l < nh; ++l)
    for (index_type d = 0; d < nv; ++d)
      for (index_type u = 0; u < nv; ++u)
        for (index_type r = 0; r < nh; ++r)
          block[l, d, u, r] = t[u, l, r, d];
  return out;
}

// One state per listed charge, T[l, d; u, r] = sqrt(w_l w_d w_u w_r) on every block that conserves the
// charge.  The sectors go to the spaces in the order given; a BlockSpace keeps them in the library's order.
template <class R>
hotrg::site_tensor<R> weights_vertex(Symmetry const& symmetry, std::vector<std::pair<QNum, R>> const& weights,
                                     Precision p)
{
  std::vector<BlockSector> sectors;
  std::map<QNum, R> weight;
  for (auto const& [q, value] : weights)
  {
    sectors.push_back({q, 1});
    weight.emplace(q, value);
  }
  BlockSpace const vertical(symmetry, sectors, "y");
  BlockSpace const horizontal(symmetry, sectors, "x");
  using Site = hotrg::site_tensor<R>;
  using Complete =
      BlockTensor<R, typename Site::codomain_type, typename Site::domain_type, PackedCompleteBlockStorage<>>;
  auto const codomain = Codomain{horizontal, vertical};
  auto const domain = Domain{vertical, horizontal};
  auto keys = Complete(symmetry, codomain, domain, p).legal_block_keys();
  Site t(symmetry, codomain, domain, std::move(keys), p);
  // The factors in the order u, r, l, d, as zn_vertex::block_from_weights multiplies them.
  for (auto const& key : t.stored_keys())
    t.block(key)[0, 0, 0, 0] =
        math::sqrt(weight.at(vertical[key.coordinate(2)].q) * weight.at(horizontal[key.coordinate(3)].q) *
                   weight.at(horizontal[key.coordinate(0)].q) * weight.at(vertical[key.coordinate(1)].q));
  return t;
}

// The Ising model in a field, K = 1/2 and h = -1/10, in the spin basis: the field leaves no symmetry.
template <class C> dense::scaled_tensor<typename C::real_type> field_ising_vertex()
{
  using R = typename C::real_type;
  return clock_model::spin_vertex<R>(2, C::real(1) / 2, -C::real(1) / 10);
}

// The no-symmetry vertex: field_ising_vertex as one block over Symmetry::trivial(), with its log prefactor.
template <class C> hotrg::scaled_vertex<typename C::real_type> no_symmetry_vertex()
{
  auto const spin = field_ising_vertex<C>();
  return {one_block(Symmetry::trivial(), spin.tensor, C::precision()), spin.log_scale};
}

// The symmetry of the product vertex and its charge (a, b).
Symmetry product_symmetry() { return Symmetry{"A:Z(2),B:Z(2)"}; }
QNum product_charge(int a, int b) { return make_qnum(product_symmetry(), {{"A", Z(2)(a)}, {"B", Z(2)(b)}}); }

// The coupling of the product vertex.
template <class C> typename C::real_type product_coupling() { return C::real(3) / 5; }

// The product vertex: the 4-state clock model at K = 3/5 as two Ising models at K / 2, over A:Z(2),B:Z(2).
// The charge (a, b) carries the weight half[a] half[b], and the log prefactor is 2 K.  The charges are
// listed as (0,0), (0,1), (1,0), (1,1), or in the reverse of that order.
template <class C> hotrg::scaled_vertex<typename C::real_type> product_vertex(bool reversed = false)
{
  using R = typename C::real_type;
  R const K = product_coupling<C>();
  auto const half = clock_model::bond_weights<R>(2, K / 2);
  std::vector<std::pair<QNum, R>> weights;
  for (int a : {0, 1})
    for (int b : {0, 1})
      weights.push_back({product_charge(a, b), half[static_cast<std::size_t>(a)] * half[static_cast<std::size_t>(b)]});
  if (reversed) std::reverse(weights.begin(), weights.end());
  return {weights_vertex(product_symmetry(), weights, C::precision()), 2 * K};
}

// A schedule with one rule for every move.
hotrg::cut_schedule every_move(hotrg::cut_rule const& rule) { return {.rule = rule}; }

// Against the dense engine: a tensor without symmetry is one block of the neutral charge, and every rule
// cuts it as the dense engine does.
TYPED_TEST(AbelianHotrgLabels, NoSymmetryMatchesTheDenseEngine)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using linalg::ClusterMode;
  idx const bond = 8;
  int const rounds = 8;
  auto const reference = dense::flow(field_ising_vertex<C>(), bond, rounds);
  ASSERT_EQ(reference.lnz.size(), static_cast<std::size_t>(rounds));
  QNum const neutral = QNum::identity(Symmetry::trivial());
  std::map<QNum, idx> const whole_bond{{neutral, bond}};

  std::vector<std::pair<std::string, hotrg::cut_rule>> const rules{
      {"global, keep", {.kind = hotrg::cut_kind::global, .total = bond, .clusters = ClusterMode::Keep}},
      {"global, drop", {.kind = hotrg::cut_kind::global, .total = bond, .clusters = ClusterMode::Drop}},
      {"global, split", {.kind = hotrg::cut_kind::global, .total = bond, .clusters = ClusterMode::Split}},
      {"pairs", {.kind = hotrg::cut_kind::conjugate_pairs, .total = bond}},
      {"explicit counts", {.sector_counts = whole_bond}}};
  // Without a gap at the cut, rounding decides which states are kept, and the two engines differ by more.
  // Measured: the smallest gap is 4.2e-6 of the largest value (float32 and float64), the same under every rule.
  R const no_tie = C::real(1) / 1000000;
  for (auto const& [name, rule] : rules)
  {
    SCOPED_TRACE(name);
    auto [t, log_prefactor] = no_symmetry_vertex<C>();
    auto const block = hotrg::flow(t, log_prefactor, every_move(rule), rounds);
    ASSERT_EQ(block.lnz.size(), reference.lnz.size());
    for (idx r = 0; r < block.lnz.size(); ++r)
    {
      ASSERT_GT(gap_over_largest(block.cut_y[r]), no_tie) << "round " << r << ", y";
      ASSERT_GT(gap_over_largest(block.cut_x[r]), no_tie) << "round " << r << ", x";
      // The engines normalize differently; log Z does not depend on that.  Measured: 2.8 eps (float32),
      // 1.9 eps (float64), the same under every rule.
      EXPECT_TRUE(relatively_near(block.lnz[r], reference.lnz[r], 512 * C::epsilon()))
          << "round " << r << ": " << format_scalar(block.lnz[r]) << " against " << format_scalar(reference.lnz[r]);
    }
    EXPECT_EQ(block.cut_x.back().kept, whole_bond);
  }
}

// The Ising vertex over ordinary parity is the Ising vertex over Z(2), with even as 0 and odd as 1.
TYPED_TEST(AbelianHotrgLabels, ParityMatchesZ2)
{
  using C = TypeParam;
  using R = typename C::real_type;
  R const K = C::real(2) / 5;
  auto const lambda = clock_model::bond_weights<R>(2, K);
  Symmetry const parity{"P:Parity"};
  QNum const even = make_qnum(parity, {{"P", Parity{+1}}}), odd = make_qnum(parity, {{"P", Parity{-1}}});
  auto over_parity = weights_vertex<R>(parity, {{even, lambda[0]}, {odd, lambda[1]}}, C::precision());
  auto [over_z2, log_prefactor] = clock_model::block_vertex<R>(2, K);
  auto const z2 = charge_labels::charge_group::of(over_z2.symmetry());
  auto as_z2 = [&](std::map<QNum, idx> const& kept) {
    std::map<QNum, idx> out;
    for (auto const& [q, count] : kept)
      out.emplace(z2.qnum(q == even ? 0 : 1), count);
    return out;
  };

  auto const pairs = every_move({.kind = hotrg::cut_kind::conjugate_pairs, .total = 8});
  int const rounds = 6;
  auto const a = hotrg::flow(over_parity, 2 * K, pairs, rounds);
  auto const b = hotrg::flow(over_z2, log_prefactor, pairs, rounds);
  ASSERT_EQ(a.lnz.size(), static_cast<std::size_t>(rounds));
  ASSERT_EQ(b.lnz.size(), a.lnz.size());
  for (idx r = 0; r < a.lnz.size(); ++r)
  {
    // Measured: 0 (float32 and float64).
    EXPECT_TRUE(relatively_near(a.lnz[r], b.lnz[r], 8 * C::epsilon()))
        << "round " << r << ": " << format_scalar(a.lnz[r]) << " against " << format_scalar(b.lnz[r]);
    EXPECT_EQ(as_z2(a.cut_y[r].kept), b.cut_y[r].kept) << "round " << r << ", y";
    EXPECT_EQ(as_z2(a.cut_x[r].kept), b.cut_x[r].kept) << "round " << r << ", x";
  }
}

// The 4-state clock model at K is two Ising models at K / 2: a product of two Z(2) factors against Z(4).
TYPED_TEST(AbelianHotrgLabels, ProductMatchesZ4)
{
  using C = TypeParam;
  using R = typename C::real_type;
  R const K = product_coupling<C>();
  {
    // One round without truncation: the 2 x 2 torus.
    auto [product, log_product] = product_vertex<C>();
    auto [z4, log_z4] = clock_model::block_vertex<R>(4, K);
    auto const a = hotrg::flow(product, log_product, hotrg::cut_schedule{}, 1);
    auto const b = hotrg::flow(z4, log_z4, hotrg::cut_schedule{}, 1);
    // Measured: 1.1 eps (float32), 0 (float64).
    EXPECT_TRUE(relatively_near(a.lnz.at(0), b.lnz.at(0), 64 * C::epsilon()))
        << format_scalar(a.lnz.at(0)) << " against " << format_scalar(b.lnz.at(0));
  }
  {
    auto [product, log_product] = product_vertex<C>();
    auto [z4, log_z4] = clock_model::block_vertex<R>(4, K);
    auto const global = every_move({.kind = hotrg::cut_kind::global, .total = 16});
    int const rounds = 12;
    auto const a = hotrg::flow(product, log_product, global, rounds);
    auto const b = hotrg::flow(z4, log_z4, global, rounds);
    ASSERT_EQ(a.lnz.size(), static_cast<std::size_t>(rounds));
    ASSERT_EQ(b.lnz.size(), a.lnz.size());
    // Measured over the twelve rounds: 1.9 eps (float32), 0 (float64).
    for (idx r = 0; r < a.lnz.size(); ++r)
      EXPECT_TRUE(relatively_near(a.lnz[r], b.lnz[r], 512 * C::epsilon()))
          << "round " << r << ": " << format_scalar(a.lnz[r]) << " against " << format_scalar(b.lnz[r]);
    // The truncation at total 16, not rounding.  Measured: 2.4e-6 (float64, both), and in float32 1.1e-6
    // (the product) and 9.8e-7 (Z(4)).
    R const exact = 2 * dense::onsager_lnz(K / 2);
    R const truncation = C::real(1) / 10000;
    EXPECT_TRUE(relatively_near(a.lnz.back(), exact, truncation))
        << format_scalar(a.lnz.back()) << " against " << format_scalar(exact);
    EXPECT_TRUE(relatively_near(b.lnz.back(), exact, truncation))
        << format_scalar(b.lnz.back()) << " against " << format_scalar(exact);
  }
}

// Explicit D_q keyed by the charges of a product are kept as given.
TYPED_TEST(AbelianHotrgLabels, ExplicitCountsKeyedByProductCharges)
{
  using C = TypeParam;
  auto const t = product_vertex<C>().tensor;
  std::map<QNum, idx> const counts{{product_charge(0, 0), 2}, {product_charge(1, 0), 1}, {product_charge(1, 1), 1}};
  EXPECT_EQ(hotrg::step_y(t, hotrg::cut_rule{.sector_counts = counts}).cut.kept, counts);
}

// The order in which a caller lists the sectors of a space is no order of charges.  A BlockSpace keeps its
// sectors in the library's order, so the two vertices are one tensor, and the cut sees no other order.
TYPED_TEST(AbelianHotrgLabels, SectorOrderOfASpaceDoesNotMatter)
{
  using C = TypeParam;
  auto [forward, log_forward] = product_vertex<C>();
  auto [reverse, log_reverse] = product_vertex<C>(true);
  auto const keep = every_move({.kind = hotrg::cut_kind::global, .total = 8});
  int const rounds = 3;
  auto const a = hotrg::flow(forward, log_forward, keep, rounds);
  auto const b = hotrg::flow(reverse, log_reverse, keep, rounds);
  ASSERT_EQ(a.lnz.size(), static_cast<std::size_t>(rounds));
  ASSERT_EQ(b.lnz.size(), a.lnz.size());
  for (idx r = 0; r < a.lnz.size(); ++r)
  {
    EXPECT_EQ(a.cut_y[r].kept, b.cut_y[r].kept) << "round " << r << ", y";
    EXPECT_EQ(a.cut_x[r].kept, b.cut_x[r].kept) << "round " << r << ", x";
    // Measured: 0 (float32 and float64).
    EXPECT_TRUE(relatively_near(a.lnz[r], b.lnz[r], 64 * C::epsilon()))
        << "round " << r << ": " << format_scalar(a.lnz[r]) << " against " << format_scalar(b.lnz[r]);
  }
}

// A cut serves a symmetry of two factors: the Gram of one block with the eigenvalues 9, 5, 5 and 2.
TEST(AbelianHotrgLabels, CutAcceptsAProduct)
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
  EXPECT_NO_THROW((void)hotrg::detail::cut_isometry(theta, hotrg::cut_rule{.total = 3}, record));
  ASSERT_EQ(record.spectrum.size(), 1u);
  ASSERT_EQ(record.spectrum.count(q), 1u);
  std::vector<double> const expected{9, 5, 5, 2};
  auto const& values = record.spectrum.at(q);
  ASSERT_EQ(values.size(), expected.size());
  // Measured: 0.
  for (std::size_t i = 0; i < expected.size(); ++i)
    EXPECT_NEAR(values[i], expected[i], 8 * std::numeric_limits<double>::epsilon() * 9) << "value " << i;
  EXPECT_EQ(record.bond(), 3u);
}

// A table keyed by a charge of another symmetry, or by no charge, is refused before any key is compared.
TEST(AbelianHotrgLabels, ChargesOfAnotherSymmetryAreRefused)
{
  auto [t, log_prefactor] = xy_model::block_vertex(1.1, 1);
  QNum const stranger = QNum::identity(Symmetry{"Q:Z(3)"});
  EXPECT_THROW((void)hotrg::step_y(t, hotrg::cut_rule{.sector_counts = {{stranger, 1}}}), std::invalid_argument);
  EXPECT_THROW((void)hotrg::step_y(t, hotrg::cut_rule{.sector_counts = {{QNum{}, 1}}}), std::invalid_argument);

  // The second move is refused before the first is made: the flow leaves its tensor as it was.
  hotrg::cut_schedule schedule;
  schedule.moves = {{{QNum::identity(t.symmetry()), 1}}, {{stranger, 1}}};
  double const before = hotrg::torus_trace(t);
  EXPECT_THROW((void)hotrg::flow(t, log_prefactor, schedule, 2), std::invalid_argument);
  EXPECT_EQ(hotrg::torus_trace(t), before);
}

} // namespace
