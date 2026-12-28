// The block HOTRG engine with charges labelled by QNum: no symmetry, parity and a product of factors, which
// integer labels of one U(1) or Z(N) factor cannot name.
#include "../../examples/models/abelian_hotrg.hpp"
#include "../../examples/models/abelian_hotrg_replay.hpp"
#include "../../examples/models/charge_labels.hpp"
#include "../../examples/models/clock_model.hpp"
#include "../../examples/models/dense_tensors.hpp"
#include "../../examples/models/empty_symmetry.hpp"
#include "../../examples/models/potts_model.hpp"
#include "../../examples/models/xy_model.hpp"
#include "../numerics/precision_cases.hpp"
#include "hotrg_reference_values.hpp"
#include "hotrg_test_support.hpp"
#include <gtest/gtest.h>
#include <uni20/symmetry/parity.hpp>

#include <algorithm>
#include <cstddef>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace
{
using namespace uni20;
using namespace uni20::symmetry;
using namespace uni20::test;
using namespace uni20::test::hotrg_support;
namespace hotrg = uni20::examples::abelian_hotrg;
namespace charge_labels = uni20::examples::charge_labels;
namespace clock_model = uni20::examples::clock_model;
namespace dense = uni20::examples::dense_tensors;
namespace potts_model = uni20::examples::potts_model;
namespace xy_model = uni20::examples::xy_model;
using hotrg::idx;
using uni20::examples::with_empty_symmetry;

// The element types uni20::block_svd has a provider for, as in test_zn_hotrg.cpp.
using Cases = testing::Types<PrecisionCase<PrecisionKind::float32, false>, PrecisionCase<PrecisionKind::float64, false>
#if UNI20_HAS_MPLAPACK_FLOAT128
                             ,
                             PrecisionCase<PrecisionKind::float128, false>
#endif
                             >;
template <class C> class AbelianHotrgLabels : public PrecisionTest<C> {};
TYPED_TEST_SUITE(AbelianHotrgLabels, Cases);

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

// The no-symmetry vertex: field_ising_vertex with an empty symmetry.
template <class C> hotrg::scaled_vertex<typename C::real_type> no_symmetry_vertex()
{
  return with_empty_symmetry(field_ising_vertex<C>());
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

// The message of the std::invalid_argument a call throws; empty if it throws nothing.
template <class Call> std::string refusal(Call&& call)
{
  try
  {
    call();
  }
  catch (std::invalid_argument const& error)
  {
    return error.what();
  }
  return {};
}

// A tensor of extents (u, l, r, d) with different entries.
template <class C>
dense::tensor4<typename C::real_type> numbered_tensor(dense::idx u, dense::idx l, dense::idx r, dense::idx d)
{
  dense::tensor4<typename C::real_type> t(u, l, r, d, C::precision());
  int next = 0;
  for (dense::idx a = 0; a < u; ++a)
    for (dense::idx b = 0; b < l; ++b)
      for (dense::idx c = 0; c < r; ++c)
        for (dense::idx e = 0; e < d; ++e)
          t[a, b, c, e] = C::real(++next);
  return t;
}

TYPED_TEST(AbelianHotrgLabels, EmptySymmetryKeepsEveryElement)
{
  using C = TypeParam;
  using R = typename C::real_type;
  auto const t = numbered_tensor<C>(2, 3, 3, 2);
  auto const expect_the_elements_of_t = [&](auto const& site) {
    ASSERT_EQ(site.stored_block_count(), 1u);
    EXPECT_TRUE(site.symmetry() == Symmetry::trivial());
    EXPECT_EQ(site.codomain().template space<0>().label(), "x");
    EXPECT_EQ(site.codomain().template space<1>().label(), "y");
    EXPECT_EQ(site.domain().template space<0>().label(), "y");
    EXPECT_EQ(site.domain().template space<1>().label(), "x");
    auto const block = site.block(site.stored_keys().front());
    for (dense::idx l = 0; l < 3; ++l)
      for (dense::idx d = 0; d < 2; ++d)
        for (dense::idx u = 0; u < 2; ++u)
          for (dense::idx r = 0; r < 3; ++r)
            expect_equal(block[l, d, u, r], t[u, l, r, d]);
  };
  auto const site = with_empty_symmetry(t, C::precision());
  expect_the_elements_of_t(site);
  expect_the_elements_of_t(with_empty_symmetry<R, ParallelPackedSparseBlockStorage<>>(t, C::precision()));

  R const log_scale = C::real(3) / 4;
  auto const scaled = with_empty_symmetry(dense::scaled_tensor<R>{t, log_scale});
  EXPECT_TRUE(same_tensor(scaled.tensor, site));
  expect_equal(scaled.log_prefactor, log_scale);
}

TYPED_TEST(AbelianHotrgLabels, EmptySymmetryRefusesBadLegs)
{
  using C = TypeParam;
  auto const refused = [](dense::idx u, dense::idx l, dense::idx r, dense::idx d) {
    auto const t = numbered_tensor<C>(u, l, r, d);
    return refusal([&] { (void)with_empty_symmetry(t, C::precision()); });
  };
  EXPECT_EQ(refused(2, 3, 3, 4), "empty_symmetry: u and d differ in dimension");
  EXPECT_EQ(refused(2, 3, 4, 2), "empty_symmetry: l and r differ in dimension");
  // A leg of dimension zero: the refusal is the library's.
  EXPECT_THROW((void)with_empty_symmetry(numbered_tensor<C>(0, 3, 3, 0), C::precision()), std::invalid_argument);
  EXPECT_THROW((void)with_empty_symmetry(numbered_tensor<C>(2, 0, 0, 2), C::precision()), std::invalid_argument);
}

// A vertex in a field with the impurities of m and of u, in one basis.
template <class R> struct field_tensors
{
    dense::scaled_tensor<R> vertex;
    dense::tensor4<R> m, u;
};

// ln Z / N, m and u after one round of the block engine without truncation.
template <class R> observables<R> one_untruncated_round(field_tensors<R> const& at)
{
  auto const unit = with_empty_symmetry(at.vertex);
  auto const p = uni20::precision_of(at.vertex.log_scale);
  auto state = hotrg::start(unit, {with_empty_symmetry(at.m, p), with_empty_symmetry(at.u, p)});
  auto t = unit.tensor;
  auto const record = hotrg::flow(
      t, unit.log_prefactor, every_move({.relative_cutoff = 1e-14}), 1, nullptr,
      [&](hotrg::axis along, auto const& step, R const& norm) { hotrg::advance(state, {along, step.isometry, norm}); });
  return {record.lnz.at(0), hotrg::expectation(state, 0), hotrg::expectation(state, 1)};
}

// At q = 3 the charge basis in a field is not its own mirror image; the spin basis is.
TYPED_TEST(AbelianHotrgLabels, EmptySymmetryGivesTheSamePhysicsInBothBases)
{
  using C = TypeParam;
  using R = typename C::real_type;
  auto const check = [](char const* name, field_tensors<R> const& spin, field_tensors<R> const& charge) {
    SCOPED_TRACE(name);
    auto const expected = one_untruncated_round(spin);
    EXPECT_TRUE(expected.m != 0 && expected.u != 0);
    // Measured on macOS arm64, in epsilon, the largest of the three cases, float32 and float64: ln Z / N 3 and 2,
    // m 3.3 and 1.5, u 6 and 6.
    expect_observables_near(one_untruncated_round(charge), expected,
                            {64 * C::epsilon(), 64 * C::epsilon(), 128 * C::epsilon()});
  };
  auto const clock = [&](char const* name, int q, R const& K, R const& h) {
    check(name,
          {clock_model::spin_vertex<R>(q, K, h), clock_model::spin_magnetization<R>(q, K, h),
           clock_model::spin_energy<R>(q, K, h)},
          {clock_model::charge_vertex<R>(q, K, h), clock_model::charge_magnetization<R>(q, K, h),
           clock_model::charge_energy<R>(q, K, h)});
  };
  clock("clock q=2", 2, C::real(1) / 2, -C::real(1) / 10);
  clock("clock q=3", 3, C::real(3) / 4, C::real(1) / 5);
  R const K = C::real(1), h = -C::real(1) / 5;
  check("potts q=3",
        {potts_model::spin_vertex<R>(3, K, h), potts_model::spin_magnetization<R>(3, K, h),
         potts_model::spin_energy<R>(3, K, h)},
        {potts_model::charge_vertex<R>(3, K, h), potts_model::charge_magnetization<R>(3, K, h),
         potts_model::charge_energy<R>(3, K, h)});
}

// Against a stored flow (hotrg_reference_values.hpp): a tensor without symmetry is one block of the neutral
// charge, and every rule keeps the states of that flow.
TYPED_TEST(AbelianHotrgLabels, NoSymmetryMatchesTheStoredFlow)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using linalg::ClusterMode;
  idx const bond = 8;
  int const rounds = static_cast<int>(ising_in_field.size());
  QNum const neutral = QNum::identity(Symmetry::trivial());
  std::map<QNum, idx> const whole_bond{{neutral, bond}};

  std::vector<std::pair<std::string, hotrg::cut_rule>> const rules{
      {"global, keep", {.kind = hotrg::cut_kind::global, .total = bond, .clusters = ClusterMode::Keep}},
      {"global, drop", {.kind = hotrg::cut_kind::global, .total = bond, .clusters = ClusterMode::Drop}},
      {"global, split", {.kind = hotrg::cut_kind::global, .total = bond, .clusters = ClusterMode::Split}},
      {"pairs", {.kind = hotrg::cut_kind::conjugate_pairs, .total = bond}},
      {"explicit counts", {.sector_counts = whole_bond}}};
  // Without a gap at the cut, rounding decides which states are kept, and the flow leaves the stored one.
  // Measured: the smallest gap is 4.2e-6 of the largest value (float32 and float64), the same under every rule,
  // at the x cut of the third round, where the largest discarded value is 2.7e-6 of the largest value.  Relative
  // to the smallest kept value, every gap is at least 0.055.  The library ties values within 2.5e-3 of each
  // other in float32 (spectral_clusters.hpp), and the smallest gap is also above 32 eps of the largest value,
  // which is 3.8e-6 in float32, so no cut of this flow is tied.
  R const no_tie = C::real(1) / 1000000;
  for (auto const& [name, rule] : rules)
  {
    SCOPED_TRACE(name);
    auto [t, log_prefactor] = no_symmetry_vertex<C>();
    auto const block = hotrg::flow(t, log_prefactor, every_move(rule), rounds);
    ASSERT_EQ(block.lnz.size(), ising_in_field.size());
    for (idx r = 0; r < block.lnz.size(); ++r)
    {
      ASSERT_GT(gap_over_largest(block.cut_y[r]), no_tie) << "round " << r << ", y";
      ASSERT_GT(gap_over_largest(block.cut_x[r]), no_tie) << "round " << r << ", x";
      EXPECT_EQ(block.cut_y[r].bond(), ising_in_field[r].kept_y) << "round " << r;
      EXPECT_EQ(block.cut_x[r].bond(), ising_in_field[r].kept_x) << "round " << r;
      // Measured against the stored values, the largest over the rounds, the same under every rule:
      //   Linux x86-64   float32:   ln Z / N 1.9
      //   Linux x86-64   float64:   ln Z / N 1.9
      //   Linux x86-64   float128:  ln Z / N 1.9
      //   macOS arm64    float32:   ln Z / N 1.9
      //   macOS arm64    float64:   ln Z / N 0.9
      R const expected = parse_real<R>(ising_in_field[r].lnz);
      EXPECT_TRUE(relatively_near(block.lnz[r], expected, R(32 * C::epsilon())))
          << "round " << r << ": " << format_scalar(block.lnz[r]) << " against " << format_scalar(expected);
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
    // Measured: 0 for every scalar, on macOS arm64 and on Linux x86-64.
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
    // Measured on macOS arm64: 1.1 eps (float32) and 0 (float64); on Linux x86-64: 1.7 eps (float32), 0.57 eps
    // (float64) and 0 (float128).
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
    // Measured over the twelve rounds, on macOS arm64: 1.9 eps (float32) and 0 (float64); on Linux x86-64:
    // 1.9 eps (float32) and 0.63 eps (float64 and float128).
    for (idx r = 0; r < a.lnz.size(); ++r)
      EXPECT_TRUE(relatively_near(a.lnz[r], b.lnz[r], 512 * C::epsilon()))
          << "round " << r << ": " << format_scalar(a.lnz[r]) << " against " << format_scalar(b.lnz[r]);
    // The truncation at total 16, not rounding.  Measured on macOS arm64: 2.4e-6 (float64, both), and in float32
    // 1.1e-6 (the product) and 9.8e-7 (Z(4)); on Linux x86-64: 2.4e-6 (float64 and float128, both), and in
    // float32 1.1e-6 (the product) and 9.0e-7 (Z(4)).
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
  EXPECT_EQ(forward.codomain(), reverse.codomain());
  EXPECT_EQ(forward.domain(), reverse.domain());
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
    // Measured: 0 for every scalar, on macOS arm64 and on Linux x86-64.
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

// The order of exactly equal values.  The cut of two states falls between the leading states of two charges,
// which are one number and so equal to the last bit: the tie rule decides here, not rounding.  Of exactly
// equal values the one whose charge comes first in the library's order is ranked first, and a Split cut keeps
// the first two of the ranking.  By hand: the library puts the U(1) charge +1 before -1, so the values rank
// 1 (charge 0), 9/10 (+1), 9/10 (-1), and the cut keeps a state of 0 and of +1.  It puts the Z(4) charge 3
// before 2, so the values rank 1 (charge 0), 9/10 (3), 9/10 (2), and the cut keeps a state of 0 and of 3.
TYPED_TEST(AbelianHotrgLabels, SplitCutOfEqualValuesKeepsTheEarlierCharge)
{
  using C = TypeParam;
  using R = typename C::real_type;
  R const one = C::real(1), tied = C::real(9) / 10;
  hotrg::cut_rule const split{.kind = hotrg::cut_kind::global, .total = 2, .clusters = linalg::ClusterMode::Split};

  Symmetry const u1{"N:U(1)"};
  auto n = [&](int charge) { return make_qnum(u1, {{"N", charge}}); };
  // The fact of the library this case stands on: a change of the order shows here, not as a wrong cut.
  ASSERT_TRUE(n(+1) < n(-1));
  std::map<QNum, std::vector<R>> const integers{{n(-1), {tied}}, {n(0), {one}}, {n(+1), {tied}}};
  EXPECT_EQ(hotrg::detail::counts_for(integers, split), (std::map<QNum, idx>{{n(0), 1}, {n(+1), 1}}));

  Symmetry const z4{"Q:Z(4)"};
  auto k = [&](int residue) { return make_qnum(z4, {{"Q", Z(4)(residue)}}); };
  ASSERT_TRUE(k(3) < k(2));
  std::map<QNum, std::vector<R>> const residues{{k(0), {one}}, {k(2), {tied}}, {k(3), {tied}}};
  EXPECT_EQ(hotrg::detail::counts_for(residues, split), (std::map<QNum, idx>{{k(0), 1}, {k(3), 1}}));
}

// The pairs rule on a product with a U(1) factor, where a charge differs from its dual and no integer names
// either.  By hand: (0,0) is its own dual, so its states 1 and 1/2 are units of cost 1.  The dual of (1,1) is
// (-1,2), so their k-th states together are a unit of cost 2 with the smaller of the two as its value: 7/10,
// then 1/10.  The dual (-1,0) of (1,0) is absent, so (1,0) gives no unit.  In descending order the units are
// 1, 7/10 (cost 2), 1/2, 1/10 (cost 2).  A total of 3 takes the first two and a total of 4 the first three;
// the last unit fits neither.  The one kept pair holds 8/10 against 7/10, a mismatch of 1/10 over 8/10.
TYPED_TEST(AbelianHotrgLabels, PairsRuleOnAProductWithAU1Factor)
{
  using C = TypeParam;
  using R = typename C::real_type;
  Symmetry const symmetry{"A:U(1),B:Z(3)"};
  auto charge = [&](int a, int b) { return make_qnum(symmetry, {{"A", a}, {"B", Z(3)(b)}}); };
  // The fact of the library this case stands on.
  ASSERT_EQ(dual(charge(1, 1)), charge(-1, 2));
  hotrg::cut_record<R> record;
  record.spectrum = {{charge(0, 0), {C::real(1), C::real(1) / 2}},
                     {charge(1, 1), {C::real(8) / 10, C::real(1) / 10}},
                     {charge(-1, 2), {C::real(7) / 10, C::real(1) / 10}},
                     {charge(1, 0), {C::real(6) / 10}}};
  std::map<QNum, idx> const three{{charge(0, 0), 1}, {charge(1, 1), 1}, {charge(-1, 2), 1}};
  std::map<QNum, idx> const four{{charge(0, 0), 2}, {charge(1, 1), 1}, {charge(-1, 2), 1}};
  EXPECT_EQ(hotrg::detail::counts_for(record.spectrum, pairs_rule(3)), three);
  EXPECT_EQ(hotrg::detail::counts_for(record.spectrum, pairs_rule(4)), four);

  for (auto const& [q, values] : record.spectrum)
    for (auto const& value : values)
      record.trace += value;
  hotrg::detail::tally(record, pairs_rule(3));
  EXPECT_EQ(record.kept, three);
  // Measured: 0 for every scalar, on macOS arm64 and on Linux x86-64; the same expression as the engine's.
  R const mismatch = (C::real(8) / 10 - C::real(7) / 10) / (C::real(8) / 10);
  expect_error_at_most(record.conjugate_asymmetry, mismatch, 8 * C::epsilon());
}

// The pairs rule on the half-integer charges of U(1).  By hand: +1/2 and -1/2 are duals, so their leading
// states together are a unit of cost 2 with the value 8/10, ranked after the unit 1 of the charge 0.  A total
// of 3 takes both units, a state of each charge; a total of 2 has no room for the pair and keeps the charge 0
// alone.  The two states of the pair are equal, so the kept pair has no mismatch.
TYPED_TEST(AbelianHotrgLabels, PairsRuleOnHalfIntegerCharges)
{
  using C = TypeParam;
  using R = typename C::real_type;
  Symmetry const symmetry{"N:U(1)"};
  QNum const zero = QNum::identity(symmetry);
  QNum const plus = make_qnum(symmetry, {{"N", U1{half_int{0.5}}}});
  QNum const minus = make_qnum(symmetry, {{"N", U1{half_int{-0.5}}}});
  // The fact of the library this case stands on.
  ASSERT_EQ(dual(plus), minus);
  R const paired = C::real(8) / 10;
  hotrg::cut_record<R> record;
  record.spectrum = {{zero, {C::real(1)}}, {plus, {paired}}, {minus, {paired}}};
  std::map<QNum, idx> const all{{zero, 1}, {plus, 1}, {minus, 1}};
  EXPECT_EQ(hotrg::detail::counts_for(record.spectrum, pairs_rule(3)), all);
  EXPECT_EQ(hotrg::detail::counts_for(record.spectrum, pairs_rule(2)), (std::map<QNum, idx>{{zero, 1}}));

  record.trace = C::real(1) + paired + paired;
  hotrg::detail::tally(record, pairs_rule(3));
  EXPECT_EQ(record.kept, all);
  expect_equal(record.conjugate_asymmetry, C::real(0));
}

// A table keyed by a charge of another symmetry, or by no charge, is refused before any key is compared.
TEST(AbelianHotrgLabels, ChargesOfAnotherSymmetryAreRefused)
{
  auto [t, log_prefactor] = xy_model::block_vertex(1.1, 1);
  QNum const stranger = QNum::identity(Symmetry{"Q:Z(3)"});
  char const* const message = "cut: a sector count is keyed by a charge of another symmetry";
  EXPECT_EQ(refusal([&] { (void)hotrg::step_y(t, hotrg::cut_rule{.sector_counts = {{stranger, 1}}}); }), message);
  EXPECT_EQ(refusal([&] { (void)hotrg::step_y(t, hotrg::cut_rule{.sector_counts = {{QNum{}, 1}}}); }), message);

  // The second move is refused before the first is made: the flow leaves its tensor as it was.
  hotrg::cut_schedule schedule;
  schedule.moves = {{{QNum::identity(t.symmetry()), 1}}, {{stranger, 1}}};
  double const before = hotrg::torus_trace(t);
  EXPECT_EQ(refusal([&] { (void)hotrg::flow(t, log_prefactor, schedule, 2); }), message);
  EXPECT_EQ(hotrg::torus_trace(t), before);

  // So is the table of the base rule, and the flow again leaves its tensor as it was.
  hotrg::cut_schedule by_rule;
  by_rule.rule.sector_counts = {{stranger, 1}};
  EXPECT_EQ(refusal([&] { (void)hotrg::flow(t, log_prefactor, by_rule, 1); }), message);
  EXPECT_EQ(hotrg::torus_trace(t), before);
}

// ---------------------------------------------------------------------------------------------------------
// the ring readers: a sector is named by its charge, a twist is a sign per charge
// ---------------------------------------------------------------------------------------------------------

// Arnoldi's stop, as in test_zn_hotrg.cpp: it ends once every Ritz residual is at most epsilon^(3/4) of its
// level, the default tolerance of block_ring_levels.
template <class C> typename C::real_type ring_stop()
{
  using math::sqrt;
  auto const eps = C::epsilon();
  return sqrt(eps) * sqrt(sqrt(eps));
}

// The bound of a ring level against its reference, relative to the leading modulus of its sector:
// ring_tolerance of test_zn_hotrg.cpp, 8 times the stop rounded up to a power of two times epsilon.  2^9 eps
// (float32), 2^16 eps (float64), 2^31 eps (float128).
template <class C> typename C::real_type ring_tolerance()
{
  return C::power_of_two(3 + (C::digits() + 2) / 4) * C::epsilon();
}

// A level found by power iteration, and how well the iteration has converged.
template <class R> struct loop_level
{
    R value;    // v . M v of the last unit vector v
    R residual; // |M v - value v| over |value|
};

// The leading level of the ring of `blocks` copies of a tensor that is one block, T : (l, d) <- (u, r), by
// plain loops over the definition and power iteration: nothing of the engine's ring code.  The left leg of
// each tensor meets the right leg of the next, and the last tensor closes on the first, as in the engine's
// ring_apply:
//
//   out[u1, ..., um] = sum T[b,d1 ; u1,a] T[e,d2 ; u2,b] ... T[a,dm ; um,z] v[d1, ..., dm]
template <class C>
loop_level<typename C::real_type> leading_ring_level_by_loops(hotrg::site_tensor<typename C::real_type> const& t,
                                                              int blocks)
{
  using R = typename C::real_type;
  using math::abs;
  using math::sqrt;
  auto const block = t.block(t.stored_keys().front());
  auto const nh = static_cast<std::size_t>(block.extent(0)), nv = static_cast<std::size_t>(block.extent(1));
  std::vector<R> dense(nh * nv * nv * nh);
  auto element = [&](std::size_t l, std::size_t d, std::size_t u, std::size_t r) -> R& {
    return dense[((l * nv + d) * nv + u) * nh + r];
  };
  for (std::size_t l = 0; l < nh; ++l)
    for (std::size_t d = 0; d < nv; ++d)
      for (std::size_t u = 0; u < nv; ++u)
        for (std::size_t r = 0; r < nh; ++r)
          element(l, d, u, r) = block[static_cast<index_type>(l), static_cast<index_type>(d),
                                      static_cast<index_type>(u), static_cast<index_type>(r)];
  std::size_t states = 1;
  for (int k = 0; k < blocks; ++k)
    states *= nv;

  auto apply = [&](std::vector<R> const& v) {
    // x[a, b, U, D] after k tensors: a is the right leg of the first tensor, b the left leg of the k-th,
    // U = (u1, ..., uk) and D = (d(k+1), ..., dm), both row-major.  Before the first tensor a = b.
    std::size_t done = 1, rest = states;
    std::vector<R> x(nh * nh * states, C::real(0));
    for (std::size_t a = 0; a < nh; ++a)
      for (std::size_t D = 0; D < states; ++D)
        x[(a * nh + a) * states + D] = v[D];
    for (int k = 0; k < blocks; ++k)
    {
      rest /= nv;
      std::vector<R> next(nh * nh * done * nv * rest, C::real(0));
      for (std::size_t a = 0; a < nh; ++a)
        for (std::size_t b = 0; b < nh; ++b)
          for (std::size_t U = 0; U < done; ++U)
            for (std::size_t d = 0; d < nv; ++d)
              for (std::size_t D = 0; D < rest; ++D)
              {
                R const& from = x[(((a * nh + b) * done + U) * nv + d) * rest + D];
                if (from == C::real(0)) continue;
                for (std::size_t e = 0; e < nh; ++e)
                  for (std::size_t u = 0; u < nv; ++u)
                    next[(((a * nh + e) * done + U) * nv + u) * rest + D] += element(e, d, u, b) * from;
              }
      x = std::move(next);
      done *= nv;
    }
    std::vector<R> out(states, C::real(0));
    for (std::size_t a = 0; a < nh; ++a)
      for (std::size_t U = 0; U < states; ++U)
        out[U] += x[(a * nh + a) * states + U];
    return out;
  };

  // Sweeps until the residual stops falling, which is where rounding holds it, and at most 1000.  The level
  // itself settles earlier and is no sign of convergence.  A caller asserts the residual, so a stop that came
  // too early shows.
  std::vector<R> v(states, C::real(1));
  loop_level<R> level{C::real(0), C::real(0)};
  for (int sweep = 0; sweep < 1000; ++sweep)
  {
    R size = C::real(0);
    for (auto const& x : v)
      size += x * x;
    size = sqrt(size);
    for (auto& x : v)
      x /= size;
    auto w = apply(v);
    R value = C::real(0);
    for (std::size_t i = 0; i < states; ++i)
      value += v[i] * w[i];
    R residual = C::real(0);
    for (std::size_t i = 0; i < states; ++i)
      residual += (w[i] - value * v[i]) * (w[i] - value * v[i]);
    residual = sqrt(residual) / abs(value);
    if (sweep > 0 && !(residual < level.residual)) break;
    level = {value, residual};
    v = std::move(w);
  }
  return level;
}

// Without a symmetry the one sector of a ring is the whole ring: its leading level against plain loops.
TYPED_TEST(AbelianHotrgLabels, NoSymmetryRingsMatchPlainLoops)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using math::abs;
  auto [t, log_prefactor] = no_symmetry_vertex<C>();
  (void)hotrg::flow(t, log_prefactor, every_move({.kind = hotrg::cut_kind::global, .total = 8}), 2);
  QNum const neutral = QNum::identity(Symmetry::trivial());
  // A level against plain loops, relative to the level.  Measured on macOS arm64, float32 then float64: one
  // tensor 1.1 eps and 0.54 eps; two tensors 4.1 eps and 4.7 eps at any momentum, 1.8 eps and 7.7 eps at zero
  // momentum; three tensors 3.9 eps and 12.2 eps, 13.5 eps and 1.3 eps.  The largest on Linux x86-64: 9.0 eps
  // (float32), 14.1 eps (float64) and 8.3 eps (float128).  The largest over both machines are 13.5 eps = 1.6e-6
  // (float32), 14.1 eps = 3.1e-15 (float64) and 8.3 eps = 1.6e-33 (float128), under the bounds 2^9 eps, 2^16 eps
  // and 2^31 eps.
  R const tolerance = ring_tolerance<C>();
  // Where the residual of the power iteration stops falling.  Measured on one, two and three tensors, on macOS
  // arm64: 0.21 eps, 0.38 eps and 5.9 eps (float32); 0.51 eps, 1.7 eps and 12.2 eps (float64).  The largest on
  // Linux x86-64, each on three tensors: 5.8 eps (float32), 12.2 eps (float64) and 1.3 eps (float128).
  R const converged = 128 * C::epsilon();

  auto const one = hotrg::ring_levels(t);
  ASSERT_EQ(one.eigenvalues.size(), 1u);
  ASSERT_EQ(one.eigenvalues.count(neutral), 1u);
  ASSERT_FALSE(one.eigenvalues.at(neutral).empty());
  auto const loops_one = leading_ring_level_by_loops<C>(t, 1);
  EXPECT_TRUE(loops_one.residual <= converged) << "residual " << format_scalar(loops_one.residual);
  R const level_one = one.eigenvalues.at(neutral).front();
  EXPECT_TRUE(abs(level_one - loops_one.value) <= tolerance * abs(loops_one.value))
      << format_scalar(level_one) << " against " << format_scalar(loops_one.value);

  for (int blocks : {2, 3})
  {
    auto const loops = leading_ring_level_by_loops<C>(t, blocks);
    EXPECT_TRUE(loops.residual <= converged) << "blocks " << blocks << ": residual " << format_scalar(loops.residual);
    for (auto momentum : {hotrg::ring_momentum::any, hotrg::ring_momentum::zero})
    {
      SCOPED_TRACE("blocks " + std::to_string(blocks) +
                   (momentum == hotrg::ring_momentum::zero ? ", zero momentum" : ", any momentum"));
      auto const ring = hotrg::block_ring_levels(t, blocks, neutral, {}, hotrg::ring_options{.momentum = momentum});
      ASSERT_FALSE(ring.eigenvalues.empty());
      EXPECT_TRUE(ring.converged);
      EXPECT_TRUE(ring.residual <= ring_stop<C>()) << "residual " << format_scalar(ring.residual);
      EXPECT_TRUE(abs(ring.eigenvalues.front() - loops.value) <= tolerance * abs(loops.value))
          << format_scalar(ring.eigenvalues.front()) << " against " << format_scalar(loops.value);
    }
  }
}

// The ring readers on a product of two factors, and a twist by one factor alone.
TYPED_TEST(AbelianHotrgLabels, RingsOnAProduct)
{
  using C = TypeParam;
  using R = typename C::real_type;
  // The sign of the factor A: -1 where a = 1, whatever b is.  It multiplies as the charges add.
  hotrg::charge_sign const a_is_one = [first = product_charge(1, 0), second = product_charge(1, 1)](QNum const& q) {
    return q == first || q == second;
  };

  // Before any round every sector of the product vertex is one state, of the weight half[a] half[b], and the
  // ring of one tensor in the sector (a, b) is one number, the sum over the charge x of the closing bond of
  // s(x) T[x,(a,b) ; (a,b),x]:
  //
  //   periodic:              half[a] (half[0] + half[1]) half[b] (half[0] + half[1])
  //   the sign of A on x:    half[a] (half[0] - half[1]) half[b] (half[0] + half[1])
  //
  // Each is a ring of the Ising vertex at K / 2 in the sector a, periodic or twisted, times the periodic ring
  // of that vertex in the sector b.  The two factors are equal, so the numbers tell the sign of A from no sign
  // and from a sign of both factors, but not from the sign of B.
  {
    auto const product = product_vertex<C>().tensor;
    auto const ising = clock_model::block_vertex<R>(2, product_coupling<C>() / 2).tensor;
    auto const z2 = charge_labels::charge_group::of(ising.symmetry());
    auto const periodic = hotrg::ring_levels(ising).eigenvalues;
    auto const twisted = hotrg::ring_levels(ising, z2.twist_sign()).eigenvalues;
    for (bool twist : {false, true})
    {
      auto const levels = hotrg::ring_levels(product, twist ? a_is_one : hotrg::charge_sign{}).eigenvalues;
      ASSERT_EQ(levels.size(), 4u);
      for (int a : {0, 1})
        for (int b : {0, 1})
        {
          SCOPED_TRACE("sector (" + std::to_string(a) + ", " + std::to_string(b) +
                       (twist ? "), twisted" : "), periodic"));
          auto const& level = levels.at(product_charge(a, b));
          ASSERT_EQ(level.size(), 1u);
          R const factors = (twist ? twisted : periodic).at(z2.qnum(a)).at(0) * periodic.at(z2.qnum(b)).at(0);
          // Measured over the eight levels: 1.5 eps (float32) and 1.7 eps (float64), on macOS arm64 and on
          // Linux x86-64; 1.3 eps (float128) on Linux x86-64.
          EXPECT_TRUE(relatively_near(level[0], factors, 64 * C::epsilon()))
              << format_scalar(level[0]) << " against " << format_scalar(factors);
        }
    }
  }

  auto [t, log_prefactor] = product_vertex<C>();
  (void)hotrg::flow(t, log_prefactor, every_move({.kind = hotrg::cut_kind::global, .total = 16}), 2);
  EXPECT_EQ(hotrg::ring_levels(t).eigenvalues.size(), 4u);
  EXPECT_TRUE(hotrg::block_ring_levels(t, 2, product_charge(1, 0)).converged);
  EXPECT_EQ(hotrg::ring_levels(t, a_is_one).eigenvalues.size(), 4u);
  EXPECT_NO_THROW((void)hotrg::twisted(t, a_is_one));
}

// A sign that flips nothing, given as a function, is the periodic ring of the empty sign, level for level.
TYPED_TEST(AbelianHotrgLabels, ASignThatFlipsNothingIsThePeriodicRing)
{
  using C = TypeParam;
  using R = typename C::real_type;
  // The XY vertex at T = 0.893 with the Fourier window 2.
  auto [t, log_prefactor] = xy_model::block_vertex(C::real(1000) / 893, 2);
  (void)hotrg::flow(t, log_prefactor, every_move({.total = 6}), 1);
  hotrg::charge_sign const nothing = [](QNum const&) { return false; };
  // The empty sign flips nothing either: `twisted` returns a copy of the tensor.
  EXPECT_TRUE(same_tensor(hotrg::twisted(t, {}), t));
  // Measured: 0 for every scalar, on macOS arm64 and on Linux x86-64, on every level of the one-tensor ring
  // and of the ring of two; on macOS arm64 also the same number of ring applications.
  R const bound = 8 * C::epsilon();

  auto const periodic = hotrg::ring_levels(t);
  auto const with_sign = hotrg::ring_levels(t, nothing);
  ASSERT_FALSE(periodic.eigenvalues.empty());
  ASSERT_EQ(with_sign.eigenvalues.size(), periodic.eigenvalues.size());
  for (auto const& [q, levels] : periodic.eigenvalues)
  {
    ASSERT_EQ(with_sign.eigenvalues.count(q), 1u);
    auto const& values = with_sign.eigenvalues.at(q);
    ASSERT_EQ(values.size(), levels.size());
    for (idx i = 0; i < levels.size(); ++i)
      EXPECT_TRUE(relatively_near(values[i], levels[i], bound))
          << "level " << i << ": " << format_scalar(values[i]) << " against " << format_scalar(levels[i]);
  }

  QNum const zero = QNum::identity(t.symmetry());
  for (auto momentum : {hotrg::ring_momentum::any, hotrg::ring_momentum::zero})
  {
    SCOPED_TRACE(momentum == hotrg::ring_momentum::zero ? "zero momentum" : "any momentum");
    hotrg::ring_options const options{.momentum = momentum};
    auto const empty_sign = hotrg::block_ring_levels(t, 2, zero, {}, options);
    auto const flips_nothing = hotrg::block_ring_levels(t, 2, zero, nothing, options);
    ASSERT_FALSE(empty_sign.eigenvalues.empty());
    ASSERT_EQ(flips_nothing.eigenvalues.size(), empty_sign.eigenvalues.size());
    for (idx i = 0; i < empty_sign.eigenvalues.size(); ++i)
      EXPECT_TRUE(relatively_near(flips_nothing.eigenvalues[i], empty_sign.eigenvalues[i], bound))
          << "level " << i << ": " << format_scalar(flips_nothing.eigenvalues[i]) << " against "
          << format_scalar(empty_sign.eigenvalues[i]);
  }
}

// A sign that is no symmetry of the tensor is refused by every reader that takes a tensor.
TEST(AbelianHotrgLabels, TwistMustBeASymmetryOfTheTensor)
{
  auto const t = xy_model::block_vertex<double>(1 / 0.893, 2).tensor;
  QNum const zero = QNum::identity(t.symmetry());
  // The first flips the neutral charge.  The second does not multiply: the block (l, d ; u, r) = (1, -1 ; 0, 0)
  // has the sign -1 on its outputs and +1 on its inputs.
  hotrg::charge_sign const everywhere = [](QNum const&) { return true; };
  hotrg::charge_sign const at_one_only = [one = charge_labels::charge_group::of(t.symmetry()).qnum(1)](QNum const& q) {
    return q == one;
  };
  for (auto const& sign : {everywhere, at_one_only})
  {
    EXPECT_EQ(refusal([&] { (void)hotrg::twisted(t, sign); }), "twisted: the sign must multiply as the charges add");
    EXPECT_EQ(refusal([&] { (void)hotrg::ring_levels(t, sign); }),
              "ring_levels: the sign must multiply as the charges add");
    EXPECT_EQ(refusal([&] { (void)hotrg::block_ring_levels(t, 2, zero, sign); }),
              "block_ring_levels: the sign must multiply as the charges add");
  }

  // The sign (-1)^k at odd N: on the Z(3) clock vertex the block (1, 2 ; 0, 0) breaks it.
  auto const clock = clock_model::block_vertex<double>(3, 0.9).tensor;
  hotrg::charge_sign const k_is_one = [one = charge_labels::charge_group::of(clock.symmetry()).qnum(1)](QNum const& q) {
    return q == one;
  };
  EXPECT_EQ(refusal([&] { (void)hotrg::ring_levels(clock, k_is_one); }),
            "ring_levels: the sign must multiply as the charges add");
}

// A ring charge of another symmetry, or no charge, is refused before it is compared with any other.
TEST(AbelianHotrgLabels, RingChargeOfAnotherSymmetryIsRefused)
{
  auto const t = xy_model::block_vertex(1.1, 1).tensor;
  QNum const stranger = QNum::identity(Symmetry{"Q:Z(3)"});
  char const* const message = "ring: the charge belongs to another symmetry";
  EXPECT_EQ(refusal([&] { (void)hotrg::block_ring_levels(t, 2, stranger); }), message);
  EXPECT_EQ(refusal([&] { (void)hotrg::block_ring_levels(t, 2, QNum{}); }), message);

  // With a twist the charge is refused before the sign is asked about it.
  auto const twist = charge_labels::charge_group::of(t.symmetry()).twist_sign();
  EXPECT_EQ(refusal([&] { (void)hotrg::block_ring_levels(t, 2, stranger, twist); }), message);
  EXPECT_EQ(refusal([&] { (void)hotrg::block_ring_levels(t, 2, QNum{}, twist); }), message);

  auto const& vertical = t.codomain().template space<1>();
  using State = hotrg::ring_state2<double>;
  EXPECT_EQ(refusal([&] { (void)hotrg::detail::make_state<State>(t, Domain{vertical, vertical}, stranger); }), message);
  EXPECT_EQ(refusal([&] { (void)hotrg::detail::make_state<State>(t, Domain{vertical, vertical}, QNum{}); }), message);
}

// The three rules of a twist on a space that holds a part of its group: Z(3) with the charges 0 and 1, and
// the sign that is -1 at k = 1.  On this tensor the sign is a symmetry, so one tensor reads it.  The ring of
// three in the sector of charge 0 holds (0, 0, 0) with the sign +1 and (1, 1, 1) with the sign -1, and is
// refused; the ring of two in the sector of charge 2 holds (1, 1) only, with the sign +1 of charge 2.
//
// The other half of rule 3, with the sign that is -1 at k = 2 only.  No leg of the tensor holds the charge 2,
// so the sign flips no block and rules 1 and 2 hold.  The ring of two in the sector of charge 2 holds (1, 1)
// only, with the product of signs +1, and the sign of the charge 2 is -1: one sign, but not the sector's.
TEST(AbelianHotrgLabels, TwistRulesOnATruncatedSpace)
{
  Symmetry const z3{"Q:Z(3)"};
  auto k = [&](int n) { return make_qnum(z3, {{"Q", Z(3)(n)}}); };
  auto const t = weights_vertex<double>(z3, {{k(0), 1.0}, {k(1), 0.5}}, native_precision<double>());
  char const* const not_a_symmetry = "block_ring_levels: the sign must multiply as the charges add";
  hotrg::charge_sign const k_is_one = [one = k(1)](QNum const& q) { return q == one; };
  EXPECT_EQ(refusal([&] { (void)hotrg::block_ring_levels(t, 3, k(0), k_is_one); }), not_a_symmetry);
  EXPECT_NO_THROW((void)hotrg::ring_levels(t, k_is_one));
  EXPECT_NO_THROW((void)hotrg::block_ring_levels(t, 2, k(2), k_is_one));

  hotrg::charge_sign const k_is_two = [two = k(2)](QNum const& q) { return q == two; };
  EXPECT_NO_THROW((void)hotrg::twisted(t, k_is_two));
  EXPECT_EQ(refusal([&] { (void)hotrg::block_ring_levels(t, 2, k(2), k_is_two); }), not_a_symmetry);
}

} // namespace
