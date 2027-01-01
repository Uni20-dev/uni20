#include "../../examples/models/abelian_hotrg.hpp"
#include "../../examples/models/abelian_hotrg_reference.hpp"
#include "../../examples/models/charge_labels.hpp"
#include "../../examples/models/xy_model.hpp"
#include "../numerics/precision_cases.hpp"
#include "../symmetry/block_tensor_test_indices.hpp"
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace
{
namespace charge_labels = uni20::examples::charge_labels;
namespace hotrg = uni20::examples::abelian_hotrg;
namespace reference = uni20::examples::abelian_hotrg::reference;
namespace xy_model = uni20::examples::xy_model;
using namespace uni20;
using namespace uni20::test;
using hotrg::idx;

// The element types uni20::block_svd has a provider for.
using Cases = testing::Types<PrecisionCase<PrecisionKind::float32, false>, PrecisionCase<PrecisionKind::float64, false>
#if UNI20_HAS_MPLAPACK_FLOAT128
                             ,
                             PrecisionCase<PrecisionKind::float128, false>
#endif
                             >;
template <class C> class U1Hotrg : public PrecisionTest<C> {};
TYPED_TEST_SUITE(U1Hotrg, Cases);

// The XY vertex at T = 0.893 with Fourier window M.
template <class C> auto vertex(int M) { return xy_model::block_vertex(C::real(1000) / 893, M); }

// The largest |a - b| over two dense arrays of one shape, over the largest |b|.
template <class R> R relative_distance(reference::dense_site<R> const& a, reference::dense_site<R> const& b)
{
  using math::abs;
  EXPECT_EQ(a.n, b.n);
  R worst = R(0), scale = R(0);
  for (idx i = 0; i < b.data.size(); ++i)
  {
    worst = std::max(worst, abs(a.data[i] - b.data[i]));
    scale = std::max(scale, abs(b.data[i]));
  }
  return worst / scale;
}

TYPED_TEST(U1Hotrg, VertexCarriesBesselWeights)
{
  using C = TypeParam;
  using R = typename C::real_type;
  int const M = 2;
  R const beta = C::real(1);
  auto const [t, log_prefactor] = xy_model::block_vertex(beta, M);
  expect_equal(log_prefactor, C::real(2));

  // Every block obeys q_u + q_l = q_r + q_d, and all 85 solutions with |q| <= 2 are stored.
  auto const charges = charge_labels::charges_of(t.domain().template space<0>());
  for (auto const& key : t.stored_keys())
    EXPECT_EQ(charges[key.coordinate(0)] + charges[key.coordinate(1)],
              charges[key.coordinate(2)] + charges[key.coordinate(3)]);
  EXPECT_EQ(t.stored_block_count(), 85u);

  // Square of the sum of the five Fourier coefficients. Reference coefficients were
  // integrated as exp(cos(theta)-1) cos(n theta) on [0, pi] at 90 decimal digits.
  R const expected = parse_real<R>("0.96325979022065837663059556556080604882817385127124403626522790678");
  expect_error_at_most(hotrg::torus_trace(t), expected, 16 * C::epsilon());
}

TYPED_TEST(U1Hotrg, ColdChargeZeroVertexKeepsPhysicalLogZAtEverySize)
{
  using C = TypeParam;
  using R = typename C::real_type;
  // M=0 gives Z^(1/N) = I_0(beta)^2. At beta=12000 even binary128 overflows
  // in I_0. Integrate exp(-2 beta sin^2(theta/2)) over [0, pi] / pi at 90
  // decimal digits, then square for the stored tensor and restore 2 beta in log Z/N.
  R const scaled = parse_real<R>("0.00001326318824938214127024334107933064900963301047594880576503912853");
  R const physical = parse_real<R>("23988.76948183902198140488674926808283309018753979809831689399723");
  auto [t, log_prefactor] = xy_model::block_vertex(C::real(12000), 0);
  expect_equal(log_prefactor, C::real(24000));
  expect_error_at_most(hotrg::torus_trace(t), scaled, 16 * C::epsilon() * scaled);
  auto record = hotrg::flow(t, log_prefactor, hotrg::cut_schedule{}, 3);
  expect_error_at_most(record.unit_lnz, physical, 2 * C::epsilon() * physical);
  for (auto const& lnz : record.lnz)
    expect_error_at_most(lnz, physical, 2 * C::epsilon() * physical);
}

TEST(U1HotrgNormalization, SubnormalVertexCanBeNormalized)
{
  // The scaled M=0 weight is about 1/(2 pi beta). Its reciprocal overflows
  // here even though the physical logarithm and normalized tensor are finite.
  double const beta = uni20::numeric_limits<double>::max() / 4;
  auto [t, log_prefactor] = xy_model::block_vertex(beta, 0);
  double const weight = hotrg::torus_trace(t);
  ASSERT_GT(weight, 0.);
  ASSERT_LT(weight, 1 / uni20::numeric_limits<double>::max());
  auto record = hotrg::flow(t, log_prefactor, hotrg::cut_schedule{}, 0);
  EXPECT_DOUBLE_EQ(record.unit_lnz, 2 * beta);
  EXPECT_DOUBLE_EQ(hotrg::torus_trace(t), 1.);
}

TYPED_TEST(U1Hotrg, PhysicalLogZMatchesEnumeratedChargeLoops)
{
  using C = TypeParam;
  using R = typename C::real_type;
  // Enumerating the 3^8 edge assignments of the 2x2 periodic lattice at M=1
  // gives 1,8,56,32,18 conserved configurations with 0,2,4,6,8 nonzero edges.
  // With k occupied edges the weight is I_0(1)^(8-k) I_1(1)^k. The reference
  // uses Fourier quadrature for both weights and is rounded only at the test precision.
  R const physical = parse_real<R>("0.87910054207714484292607581714483675630186535805946822294733609093");
  auto [t, log_prefactor] = xy_model::block_vertex(C::real(1), 1);
  auto record = hotrg::flow(t, log_prefactor, hotrg::cut_schedule{}, 1);
  expect_error_at_most(record.lnz.at(0), physical, 64 * C::epsilon());
  expect_error_at_most(uni20::norm_host(t), C::real(1), 16 * C::epsilon());
}

TYPED_TEST(U1Hotrg, GramMatchesItsDefinition)
{
  using C = TypeParam;
  using R = typename C::real_type;
  auto const t = vertex<C>(2).tensor;
  auto const theta = hotrg::gram_y(t);
  R const distance = relative_distance(reference::to_dense_reference(theta),
                                       reference::gram_reference(reference::to_dense_reference(t)));
  EXPECT_TRUE(distance <= 64 * C::epsilon()) << format_scalar(distance);

  // After one truncated step the tensor has sectors of more than one state and unequal faces.
  auto const coarse = hotrg::step_y(t, hotrg::cut_rule{.kind = hotrg::cut_kind::conjugate_pairs, .total = 9}).tensor;
  R const coarse_distance = relative_distance(reference::to_dense_reference(hotrg::gram_y(coarse)),
                                              reference::gram_reference(reference::to_dense_reference(coarse)));
  EXPECT_TRUE(coarse_distance <= 256 * C::epsilon()) << format_scalar(coarse_distance);
}

TYPED_TEST(U1Hotrg, GramEigensolversKeepTheSvdSubspace)
{
  using C = TypeParam;
  using R = typename C::real_type;
  auto const theta = hotrg::gram_y(vertex<C>(2).tensor);
  auto projection = [&](hotrg::cut_rule const& rule, hotrg::cut_record<R>& record) {
    auto const w = hotrg::detail::cut_isometry(theta, rule, record);
    // A projector is independent of eigenvector signs and rotations within a kept cluster.
    return reference::to_dense_reference(contract(w, adjoint(w)));
  };
  hotrg::cut_rule rule{.kind = hotrg::cut_kind::conjugate_pairs, .total = 3};
  hotrg::cut_record<R> expected;
  auto const reference_projector = projection(rule, expected);
  ASSERT_EQ(expected.kept,
            charge_labels::charge_group::of(theta.symmetry()).by_charge(std::map<int, idx>{{-1, 1}, {0, 1}, {1, 1}}));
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

TEST(U1HotrgGramCut, SelectedRangeSeesTiesAndIncludesTheOmittedTailInDiscardedWeight)
{
  symmetry::Symmetry const sym{"N:U(1)"};
  auto const q = symmetry::QNum::identity(sym);
  BlockSpace const a(sym, {{q, 2}}, "a"), b(sym, {{q, 2}}, "b");
  hotrg::site_tensor<double> theta(sym, Codomain{a, b}, Domain{a, b}, {BlockKey<4>{{0, 0, 0, 0}}});
  auto block = theta.block_by_ordinal(0);
  block[0, 0, 0, 0] = 9;
  block[1, 0, 1, 0] = 5;
  block[0, 1, 0, 1] = 5;
  block[1, 1, 1, 1] = 2;
  hotrg::cut_rule rule{.kind = hotrg::cut_kind::conjugate_pairs, .total = 2, .method = hotrg::gram_cut::selected_eigh};
  hotrg::cut_record<double> paired;
  (void)hotrg::detail::cut_isometry(theta, rule, paired);
  EXPECT_EQ(paired.spectrum.at(q).size(), 3u);
  EXPECT_EQ(paired.bond(), 1u);
  EXPECT_DOUBLE_EQ(paired.trace, 21);
  EXPECT_NEAR(paired.discarded, 12.0 / 21, 1e-14);

  rule.kind = hotrg::cut_kind::global;
  hotrg::cut_record<double> global;
  (void)hotrg::detail::cut_isometry(theta, rule, global);
  EXPECT_EQ(global.spectrum.at(q).size(), 3u);
  EXPECT_EQ(global.bond(), 3u);
  EXPECT_NEAR(global.discarded, 2.0 / 21, 1e-14);

  rule.clusters = linalg::ClusterMode::Drop;
  hotrg::cut_record<double> drop;
  (void)hotrg::detail::cut_isometry(theta, rule, drop);
  EXPECT_EQ(drop.bond(), 1u);
  EXPECT_NEAR(drop.discarded, 12.0 / 21, 1e-14);

  rule.clusters = linalg::ClusterMode::Split;
  hotrg::cut_record<double> split;
  (void)hotrg::detail::cut_isometry(theta, rule, split);
  EXPECT_EQ(split.spectrum.at(q).size(), 2u);
  EXPECT_EQ(split.bond(), 2u);
  EXPECT_NEAR(split.discarded, 7.0 / 21, 1e-14);

  rule.sector_counts = {{q, 3}};
  hotrg::cut_record<double> replay;
  (void)hotrg::detail::cut_isometry(theta, rule, replay);
  EXPECT_EQ(replay.kept, rule.sector_counts);
  EXPECT_NEAR(replay.discarded, 2.0 / 21, 1e-14);
}

TYPED_TEST(U1Hotrg, UntruncatedStepAndRoundKeepTheTorus)
{
  using C = TypeParam;
  using R = typename C::real_type;
  auto const t = vertex<C>(2).tensor;
  auto const d = reference::to_dense_reference(t);

  // A rule with no bound keeps every state, so the isometry is a change of basis.
  auto const full = hotrg::step_y(t, hotrg::cut_rule{});
  EXPECT_EQ(full.cut.bond(), d.n[1] * d.n[1]);
  EXPECT_TRUE(full.cut.discarded <= 64 * C::epsilon()) << format_scalar(full.cut.discarded);
  R const column = reference::column_torus_reference(d);
  expect_error_at_most(hotrg::torus_trace(full.tensor), column, 256 * C::epsilon() * column);

  auto [unit, log_prefactor] = vertex<C>(2);
  auto const record = hotrg::flow(unit, log_prefactor, hotrg::cut_schedule{}, 1);
  R const log_input_norm = math::log(uni20::norm_host(t));
  expect_error_at_most(record.initial_log_scale, log_prefactor + log_input_norm, 32 * C::epsilon());
  // The first half step contracts two normalized copies. A full cut changes
  // basis on the fused faces and preserves the Frobenius norm of that pair.
  R const log_y = math::log(uni20::norm_host(full.tensor)) - 2 * log_input_norm;
  expect_error_at_most(record.log_norm_y.at(0), log_y, 128 * C::epsilon());
  R const expected = log_prefactor + math::log(reference::square_torus_reference(d)) / 4;
  expect_error_at_most(record.lnz.back(), expected, 256 * C::epsilon());
  C::expect_precision(record.lnz.back());
}

TYPED_TEST(U1Hotrg, CutRulesChooseTheStatesTheyDescribe)
{
  using C = TypeParam;
  using R = typename C::real_type;
  auto const t = vertex<C>(2).tensor;
  auto const group = charge_labels::charge_group::of(t.symmetry());
  auto const full = hotrg::step_y(t, hotrg::cut_rule{});

  // Explicit D_q: the leading states of each listed sector and nothing else.
  std::map<int, idx> const listed{{0, 3}, {1, 2}, {-1, 2}, {2, 1}, {-2, 1}};
  hotrg::cut_rule counts;
  counts.sector_counts = group.by_charge(listed);
  auto const explicit_cut = hotrg::step_y(t, counts);
  EXPECT_EQ(explicit_cut.cut.kept, counts.sector_counts);
  R kept = C::real(0);
  for (auto const& [q, count] : listed)
    for (idx k = 0; k < count; ++k)
      kept += full.cut.spectrum.at(group.qnum(q))[k];
  expect_error_at_most(explicit_cut.cut.discarded, 1 - kept / full.cut.trace, 256 * C::epsilon());
  EXPECT_TRUE(hotrg::torus_trace(explicit_cut.tensor) < hotrg::torus_trace(full.tensor));

  // The pairs rule keeps D_q = D_-q and at most D states; the split rule exactly D.
  hotrg::cut_rule const pairs{.kind = hotrg::cut_kind::conjugate_pairs, .total = 9};
  hotrg::cut_rule const global{.kind = hotrg::cut_kind::global, .total = 9, .clusters = linalg::ClusterMode::Split};
  auto const first = hotrg::step_y(t, pairs);
  auto const second_pairs = hotrg::step_x(first.tensor, pairs);
  EXPECT_LE(second_pairs.cut.bond(), 9u);
  auto const paired = group.by_label(second_pairs.cut.kept);
  for (auto const& [q, count] : paired)
  {
    ASSERT_EQ(paired.count(-q), 1u);
    EXPECT_EQ(paired.at(-q), count);
  }
  EXPECT_EQ(hotrg::step_x(first.tensor, global).cut.bond(), 9u);

  // A largest charge.
  hotrg::cut_rule bounded = pairs;
  bounded.allowed = group.within_distance(1);
  for (auto const& [q, count] : group.by_label(hotrg::step_y(t, bounded).cut.kept))
  {
    EXPECT_TRUE(q >= -1 && q <= 1);
    EXPECT_GT(count, 0u);
  }
}

TYPED_TEST(U1Hotrg, DiscardedWeightIncludesTinyTailsAndOmittedSectors)
{
  using C = TypeParam;
  using R = typename C::real_type;
  R const tail = C::epsilon() * C::epsilon();
  auto const group = charge_labels::charge_group::of(symmetry::Symmetry{"N:U(1)"});
  hotrg::cut_record<R> cut;
  cut.spectrum = group.by_charge(std::map<int, std::vector<R>>{{0, {C::real(1), tail}}, {1, {tail}}});
  cut.trace = C::real(1) + 2 * tail;
  hotrg::detail::tally(cut, hotrg::cut_rule{.sector_counts = {{group.qnum(0), 1}}});
  expect_equal(cut.discarded, 2 * tail);
}

TYPED_TEST(U1Hotrg, ExplicitCountsReplayAFlow)
{
  using C = TypeParam;
  hotrg::cut_schedule pairs;
  pairs.rule = {.kind = hotrg::cut_kind::conjugate_pairs, .total = 9};
  auto [a, log_a] = vertex<C>(2);
  auto const first = hotrg::flow(a, log_a, pairs, 3);
  ASSERT_EQ(first.lnz.size(), 3u);

  // The D_q of every move, fed back as explicit counts under a rule that would keep one state.
  hotrg::cut_schedule replay;
  replay.rule = {.kind = hotrg::cut_kind::global, .total = 1};
  for (idx r = 0; r < first.lnz.size(); ++r)
  {
    replay.moves.push_back(first.cut_y[r].kept);
    replay.moves.push_back(first.cut_x[r].kept);
  }
  auto [b, log_b] = vertex<C>(2);
  auto const second = hotrg::flow(b, log_b, replay, 3);
  for (idx r = 0; r < first.lnz.size(); ++r)
  {
    EXPECT_EQ(second.cut_y[r].kept, first.cut_y[r].kept);
    EXPECT_EQ(second.cut_x[r].kept, first.cut_x[r].kept);
    expect_error_at_most(second.lnz[r], first.lnz[r], 16 * C::epsilon());
    // Kept +q and -q Gram eigenvalues are partners.
    EXPECT_TRUE(first.cut_y[r].conjugate_asymmetry <= math::sqrt(C::epsilon()));
    EXPECT_TRUE(first.cut_x[r].conjugate_asymmetry <= math::sqrt(C::epsilon()));
    EXPECT_TRUE(first.cut_x[r].discarded >= 0 && first.cut_x[r].discarded < 1);
  }
}

TYPED_TEST(U1Hotrg, OneTensorRingSumsToTheTrace)
{
  using C = TypeParam;
  using R = typename C::real_type;
  hotrg::cut_schedule pairs;
  pairs.rule = {.kind = hotrg::cut_kind::conjugate_pairs, .total = 7};
  auto [coarse, log_prefactor] = vertex<C>(2);
  (void)hotrg::flow(coarse, log_prefactor, pairs, 2);

  auto sum_of = [](hotrg::ring_result<R> const& ring) {
    R sum = R(0);
    for (auto const& [q, values] : ring.eigenvalues)
      for (auto const& value : values)
        sum += value;
    return sum;
  };
  auto const periodic = hotrg::ring_levels(coarse);
  R const trace = hotrg::torus_trace(coarse);
  expect_error_at_most(sum_of(periodic), trace, 256 * C::epsilon() * trace);
  EXPECT_TRUE(periodic.imaginary <= math::sqrt(C::epsilon()));

  // With (-1)^q on the closing bond the levels sum to the signed trace, and the twisted
  // charge-0 sector lies below the periodic vacuum.
  auto const group = charge_labels::charge_group::of(coarse.symmetry());
  auto const twisted = hotrg::ring_levels(coarse, group.twist_sign());
  expect_error_at_most(sum_of(twisted), reference::twisted_trace_reference(coarse), 256 * C::epsilon() * trace);
  EXPECT_TRUE(twisted.eigenvalues.at(group.qnum(0)).front() < periodic.eigenvalues.at(group.qnum(0)).front());
}

TYPED_TEST(U1Hotrg, BlockRingsMatchDenseReferenceSectors)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using math::abs;
  hotrg::cut_schedule pairs;
  pairs.rule = {.kind = hotrg::cut_kind::conjugate_pairs, .total = 7};
  auto [coarse, log_prefactor] = vertex<C>(2);
  (void)hotrg::flow(coarse, log_prefactor, pairs, 2);

  // Arnoldi stops at a residual of epsilon^(3/4); the levels are compared at epsilon^(1/2).
  R const tolerance = math::sqrt(C::epsilon());
  auto const group = charge_labels::charge_group::of(coarse.symmetry());
  for (int blocks : {2, 3})
    for (auto const& [charge, twist] :
         std::vector<std::pair<int, bool>>{{0, false}, {1, false}, {2, false}, {0, true}, {1, true}})
    {
      auto const dense = reference::ring_levels_reference(coarse, blocks, charge, twist);
      auto const ring =
          hotrg::block_ring_levels(coarse, blocks, group.qnum(charge),
                                   twist ? group.twist_sign() : hotrg::charge_sign{}, hotrg::ring_options{.count = 2});
      ASSERT_EQ(ring.eigenvalues.size(), 2u);
      ASSERT_GE(dense.size(), 2u);
      EXPECT_EQ(ring.dimension, dense.size());
      // A level whose translation eigenvalue is not real is an exactly degenerate pair: every
      // level of the pi-twisted odd-charge sectors on a ring of two.  The solver starts from
      // one vector and returns such a pair once or twice, so the second level read is the
      // second dense level or the first one that differs from the leading.
      idx next = 1;
      while (next + 1 < dense.size() && abs(dense[next] - dense[0]) <= tolerance * abs(dense[0]))
        ++next;
      R const scale = abs(dense[0]);
      EXPECT_TRUE(abs(ring.eigenvalues[0] - dense[0]) <= tolerance * scale)
          << "blocks " << blocks << " charge " << charge << " twist " << twist << ": "
          << format_scalar(ring.eigenvalues[0]) << " against " << format_scalar(dense[0]);
      EXPECT_TRUE(abs(ring.eigenvalues[1] - dense[1]) <= tolerance * scale ||
                  abs(ring.eigenvalues[1] - dense[next]) <= tolerance * scale)
          << "blocks " << blocks << " charge " << charge << " twist " << twist << ": "
          << format_scalar(ring.eigenvalues[1]) << " against " << format_scalar(dense[1]) << " or "
          << format_scalar(dense[next]);
      auto const residual = ring.max_residual();
      ASSERT_TRUE(residual);
      EXPECT_TRUE(*residual <= tolerance);
    }
}

// Fill a ring state with fixed pseudo-random numbers in (-1/2, 1/2).
template <class State> void fill(State& state, std::uint64_t seed)
{
  using R = typename State::value_type;
  auto const p = hotrg::detail::precision_of(state);
  for (auto const& key : state.stored_keys())
  {
    auto block = state.block(key);
    for_each_block_index(block, [&](auto... index) {
      seed = seed * 6364136223846793005ull + 1442695040888963407ull;
      double const sample = static_cast<double>(seed >> 11) * 0x1.0p-53 - 0.5;
      block[index...] = hotrg::detail::real<R>(assume_exact(sample), p);
    });
  }
}

// The largest |a - b| over the elements of two ring states of one boundary.
template <class State> auto distance(State const& a, State const& b)
{
  using R = typename State::value_type;
  using math::abs;
  R worst = R(0);
  for (auto const& key : a.stored_keys())
  {
    auto const x = a.block(key);
    auto const y = b.block(key);
    for_each_block_index(x, [&](auto... index) {
      R const difference = abs(x[index...] - y[index...]);
      if (difference > worst) worst = difference;
    });
  }
  return worst;
}

TYPED_TEST(U1Hotrg, TranslationCommutesWithTheRing)
{
  using C = TypeParam;
  using R = typename C::real_type;
  hotrg::cut_schedule pairs;
  pairs.rule = {.kind = hotrg::cut_kind::conjugate_pairs, .total = 7};
  auto [coarse, log_prefactor] = vertex<C>(2);
  (void)hotrg::flow(coarse, log_prefactor, pairs, 2);
  auto const p = hotrg::detail::precision_of(coarse);
  auto const& vertical = coarse.codomain().template space<1>();
  auto const group = charge_labels::charge_group::of(coarse.symmetry());

  auto check = [&](auto v, int charge, bool twist) {
    fill(v, 0x2545F4914F6CDD1Dull + static_cast<std::uint64_t>(charge));
    auto const sign = twist ? group.twist_sign() : hotrg::charge_sign{};
    auto const closing = twist ? hotrg::twisted(coarse, sign) : hotrg::owned(coarse, p);
    auto mv = hotrg::owned(v, p), smv = hotrg::owned(v, p), sv = hotrg::owned(v, p), msv = hotrg::owned(v, p);
    hotrg::ring_apply(mv, coarse, closing, v);
    hotrg::ring_translate(smv, mv, sign);
    hotrg::ring_translate(sv, v, sign);
    hotrg::ring_apply(msv, coarse, closing, sv);
    R const scale = uni20::norm_host(mv);
    EXPECT_TRUE(scale > R(0));
    EXPECT_TRUE(distance(smv, msv) <= 1024 * C::epsilon() * scale)
        << "charge " << charge << " twist " << twist << ": " << format_scalar(distance(smv, msv));

    // Where S^m = 1 the projection gives a state that the translation leaves alone.
    if (twist && charge % 2 != 0) return;
    auto projected = hotrg::owned(v, p), moved = hotrg::owned(v, p), again = hotrg::owned(v, p);
    hotrg::ring_project(projected, v, sign);
    hotrg::ring_translate(moved, projected, sign);
    hotrg::ring_project(again, projected, sign);
    R const size = uni20::norm_host(v);
    EXPECT_TRUE(distance(moved, projected) <= 64 * C::epsilon() * size);
    EXPECT_TRUE(distance(again, projected) <= 64 * C::epsilon() * size);
  };
  for (auto const& [charge, twist] : std::vector<std::pair<int, bool>>{{0, false}, {1, false}, {0, true}, {1, true}})
  {
    check(hotrg::detail::make_state<hotrg::ring_state2<R>>(coarse, Domain{vertical, vertical}, group.qnum(charge)),
          charge, twist);
    check(hotrg::detail::make_state<hotrg::ring_state3<R>>(coarse, Domain{vertical, vertical, vertical},
                                                           group.qnum(charge)),
          charge, twist);
  }
}

TYPED_TEST(U1Hotrg, ZeroMomentumLevelsMatchDenseReference)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using math::abs;
  hotrg::cut_schedule pairs;
  pairs.rule = {.kind = hotrg::cut_kind::conjugate_pairs, .total = 7};
  auto [coarse, log_prefactor] = vertex<C>(2);
  (void)hotrg::flow(coarse, log_prefactor, pairs, 2);

  // No level of the zero-momentum sector is doubled, so three levels are compared one by one.
  R const tolerance = math::sqrt(C::epsilon());
  hotrg::ring_options const zero{.count = 3, .momentum = hotrg::ring_momentum::zero};
  auto const group = charge_labels::charge_group::of(coarse.symmetry());
  for (int blocks : {2, 3})
    for (auto const& [charge, twist] : std::vector<std::pair<int, bool>>{{0, false}, {1, false}, {2, false}, {0, true}})
    {
      auto const dense = reference::ring_levels_reference(coarse, blocks, charge, twist, true);
      auto const ring = hotrg::block_ring_levels(coarse, blocks, group.qnum(charge),
                                                 twist ? group.twist_sign() : hotrg::charge_sign{}, zero);
      ASSERT_EQ(ring.eigenvalues.size(), 3u);
      ASSERT_GE(dense.size(), 3u);
      R const scale = abs(dense[0]);
      for (idx level = 0; level < 3; ++level)
        EXPECT_TRUE(abs(ring.eigenvalues[level] - dense[level]) <= tolerance * scale)
            << "blocks " << blocks << " charge " << charge << " twist " << twist << " level " << level << ": "
            << format_scalar(ring.eigenvalues[level]) << " against " << format_scalar(dense[level]);
      auto const residual = ring.max_residual();
      ASSERT_TRUE(residual);
      EXPECT_TRUE(*residual <= tolerance);
    }
  // With the twist a sector of odd charge has S^m = -1 and no zero-momentum levels.
  EXPECT_THROW((void)hotrg::block_ring_levels(coarse, 2, group.qnum(1), group.twist_sign(), zero),
               std::invalid_argument);
}

TYPED_TEST(U1Hotrg, RejectsInputsItCannotServe)
{
  using C = TypeParam;
  EXPECT_THROW((void)xy_model::block_vertex(C::real(1), -1), std::invalid_argument);

  auto [t, log_prefactor] = vertex<C>(1);
  auto const group = charge_labels::charge_group::of(t.symmetry());
  hotrg::cut_rule nothing;
  // No state of the fused pair carries charge 7.
  nothing.sector_counts = {{group.qnum(7), 1}};
  EXPECT_THROW((void)hotrg::step_y(t, nothing), std::invalid_argument);
  EXPECT_THROW((void)hotrg::flow(t, log_prefactor, hotrg::cut_schedule{}, -1), std::invalid_argument);
  EXPECT_THROW((void)hotrg::block_ring_levels(t, 4, group.qnum(0)), std::invalid_argument);
  uni20::scale(t, C::real(0));
  EXPECT_THROW((void)hotrg::flow(t, log_prefactor, hotrg::cut_schedule{}, 0), std::invalid_argument);
  t.block(t.stored_keys().front())[0, 0, 0, 0] = C::real(1) / C::real(0);
  EXPECT_THROW((void)hotrg::flow(t, log_prefactor, hotrg::cut_schedule{}, 0), std::invalid_argument);
}
} // namespace
