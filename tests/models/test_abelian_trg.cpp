// The TRG step on block tensors, abelian_trg.hpp, over Z(3), U(1) and no symmetry: the step against plain
// loops over the definition, the record of a cut, what a step refuses, and a round of a step and a step back against
// every charge sector of the tori it stands for.  The flow against the dense TRG, the small torus and Onsager, its
// schedule and observers, and what is left after a throw.
#include "../../examples/models/abelian_hotrg_reference.hpp"
#include "../../examples/models/abelian_trg.hpp"
#include "../../examples/models/clock_model.hpp"
#include "../../examples/models/dense_trg.hpp"
#include "../../examples/models/dense_trg_reference.hpp"
#include "../../examples/models/empty_symmetry.hpp"
#include "../../examples/models/xy_model.hpp"
#include "../numerics/precision_cases.hpp"
#include "../symmetry/block_tensor_test_indices.hpp"
#include "hotrg_test_support.hpp"
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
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
using namespace uni20::test::hotrg_support;
namespace hotrg = uni20::examples::abelian_hotrg;
namespace trg = uni20::examples::abelian_trg;
namespace dense = uni20::examples::dense_tensors;
namespace dense_trg = uni20::examples::dense_trg;
namespace dense_reference = uni20::examples::dense_trg::reference;
namespace clock_model = uni20::examples::clock_model;
namespace xy_model = uni20::examples::xy_model;
using trg::idx;

// The element types of abelian_hotrg::cut_scalar in a build.
using Cases = testing::Types<PrecisionCase<PrecisionKind::float32, false>, PrecisionCase<PrecisionKind::float64, false>
#if UNI20_HAS_MPLAPACK_FLOAT80
                             ,
                             PrecisionCase<PrecisionKind::float80, false>
#endif
#if UNI20_HAS_MPLAPACK_FLOAT128
                             ,
                             PrecisionCase<PrecisionKind::float128, false>
#endif
#if UNI20_HAS_MPLAPACK_MPREAL
                             ,
                             PrecisionCase<PrecisionKind::mp128, false>, PrecisionCase<PrecisionKind::mp256, false>
#endif
                             >;
template <class C> class AbelianTrg : public PrecisionTest<C> {};
TYPED_TEST_SUITE(AbelianTrg, Cases);

template <class R>
concept takes_a_step =
    requires(hotrg::site_tensor<R> const& t, trg::cut_rule const& rule) { trg::step(t, rule, rule); };
// A type the library has no factorization for is refused by the engine.
#if UNI20_HAS_FLOAT80 && !UNI20_HAS_MPLAPACK_FLOAT80
static_assert(!takes_a_step<uni20::float80>);
#endif
#if UNI20_HAS_MPREAL && !UNI20_HAS_MPLAPACK_MPREAL
static_assert(!takes_a_step<uni20::mpreal>);
#endif

TYPED_TEST(AbelianTrg, TakesTheTypesOfTheHotrg)
{
  using R = typename TypeParam::real_type;
  static_assert(hotrg::cut_scalar<R> && takes_a_step<R>);
}

// The spaces of the test tensors.  h1 and v1 are the axes of the uniform tensor; h1, v1, h2 and v2 are the
// four bonds of the pair.
struct spaces
{
    std::string name;
    BlockSpace h1, v1, h2, v2;
    // Of the dimensions of h1 and of v1, with other charges.  Without a symmetry there are none.
    std::optional<BlockSpace> h1_other, v1_other;
};

// A row of the table over one symmetry, each space a list of (charge, dimension) with the charge made by `charge`.
template <class Charge>
spaces charged_spaces(std::string name, Symmetry const& symmetry, Charge const& charge,
                      std::vector<std::vector<std::pair<int, std::size_t>>> const& table)
{
  auto const space = [&](std::size_t which, char const* label) {
    std::vector<BlockSector> sectors;
    for (auto const& [k, dim] : table.at(which))
      sectors.push_back({charge(symmetry, k), dim});
    return BlockSpace(symmetry, sectors, label);
  };
  return {std::move(name), space(0, "x"), space(1, "y"), space(2, "x"), space(3, "y"), space(4, "x"), space(5, "y")};
}

// A factorization in mpreal is slow, so some tests take smaller matrices there.
template <class C> constexpr bool small_matrices = has_runtime_precision_v<typename C::real_type>;

// Without a symmetry the second step of an untruncated round factors square matrices of the dimension (h1 v1)^2,
// which is 144, and 36 in mpreal.
template <class C> std::vector<spaces> const& all_spaces()
{
  static std::vector<spaces> const table = [] {
    Symmetry const none = Symmetry::trivial();
    auto const plain = [&](std::size_t dim, char const* label) {
      return BlockSpace(none, {{QNum::identity(none), dim}}, label);
    };
    auto const z3 = [](Symmetry const& symmetry, int k) { return make_qnum(symmetry, {{"Q", Z(3)(k)}}); };
    auto const u1 = [](Symmetry const& symmetry, int k) { return make_qnum(symmetry, {{"Q", U1{k}}}); };
    int const h1 = small_matrices<C> ? 3 : 4;
    int const v1 = small_matrices<C> ? 2 : 3;
    return std::vector<spaces>{
        charged_spaces("Z(3)", Symmetry{"Q:Z(3)"}, z3,
                       {{{0, 1}, {1, 2}, {2, 1}},
                        {{0, 1}, {1, 1}, {2, 1}},
                        {{0, 2}, {1, 1}},
                        {{1, 1}, {2, 2}},
                        {{0, 2}, {1, 1}, {2, 1}},
                        {{0, 2}, {1, 1}}}),
        charged_spaces("U(1)", Symmetry{"Q:U(1)"}, u1,
                       {{{-1, 1}, {0, 1}, {1, 2}},
                        {{-1, 1}, {0, 1}, {1, 1}},
                        {{0, 2}, {1, 1}},
                        {{-1, 1}, {0, 1}, {2, 1}},
                        {{-1, 2}, {0, 1}, {1, 1}},
                        {{-1, 1}, {0, 2}}}),
        {"none", plain(h1, "x"), plain(v1, "y"), plain(2, "x"), plain(5, "y"), std::nullopt, std::nullopt}};
  }();
  return table;
}

constexpr std::uint64_t seed_a = 20240917;
constexpr std::uint64_t seed_b = 20240918;

// A tensor (l, d) <- (u, r) with an entry in (-0.4, 1) in every allowed block, the same for a given seed: the
// sequence of dense_trg::reference::generic_tensor, block after block.
template <class C>
hotrg::site_tensor<typename C::real_type> generic_site(BlockSpace const& l, BlockSpace const& d, BlockSpace const& u,
                                                       BlockSpace const& r, std::uint64_t seed)
{
  using R = typename C::real_type;
  using Site = hotrg::site_tensor<R>;
  using Complete =
      BlockTensor<R, typename Site::codomain_type, typename Site::domain_type, PackedCompleteBlockStorage<>>;
  auto const p = C::precision();
  auto keys = Complete(l.symmetry(), Codomain{l, d}, Domain{u, r}, p).legal_block_keys();
  Site t(l.symmetry(), Codomain{l, d}, Domain{u, r}, std::move(keys), p);
  std::size_t const entries = t.storage().buffer().size();
  auto const values = dense_reference::generic_tensor<R>(entries, 1, 1, 1, seed, p);
  std::size_t next = 0;
  for (auto const& key : t.stored_keys())
  {
    auto block = t.block(key);
    for (index_type i = 0; i < block.extent(0); ++i)
      for (index_type j = 0; j < block.extent(1); ++j)
        for (index_type k = 0; k < block.extent(2); ++k)
          for (index_type m = 0; m < block.extent(3); ++m)
            block[i, j, k, m] = values[next++, 0, 0, 0];
  }
  return t;
}

// The uniform tensor of a row of the table, and its pair of a chessboard.
template <class C> auto uniform_site(spaces const& s) { return generic_site<C>(s.h1, s.v1, s.v1, s.h1, seed_a); }
template <class C> auto pair_a(spaces const& s) { return generic_site<C>(s.h2, s.v1, s.v2, s.h1, seed_a); }
template <class C> auto pair_b(spaces const& s) { return generic_site<C>(s.h1, s.v2, s.v1, s.h2, seed_b); }

// The site tensor as t[u, r, l, d], through to_dense_reference: the mirror image, whose tori are the same numbers.
template <class R> dense::tensor4<R> as_dense(hotrg::site_tensor<R> const& t)
{
  auto const full = hotrg::reference::to_dense_reference(t);
  dense::tensor4<R> out(full.n[0], full.n[1], full.n[2], full.n[3], hotrg::detail::precision_of(t));
  for (idx a = 0; a < full.n[0]; ++a)
    for (idx b = 0; b < full.n[1]; ++b)
      for (idx c = 0; c < full.n[2]; ++c)
        for (idx e = 0; e < full.n[3]; ++e)
          out[a, b, c, e] = full.at(a, b, c, e);
  return out;
}

// A rule that drops only the null space.
template <class C> trg::cut_rule untruncated() { return {.relative_cutoff = 512 * static_cast<double>(C::epsilon())}; }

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

// Whether two pieces of a cut have the same boundary, the same stored keys and the same elements.
template <class Piece> bool same_piece(Piece const& a, Piece const& b)
{
  return a.codomain() == b.codomain() && a.domain() == b.domain() &&
         std::ranges::equal(a.stored_keys(), b.stored_keys()) &&
         std::ranges::equal(a.storage().buffer(), b.storage().buffer());
}

TYPED_TEST(AbelianTrg, StepOfTwoTensorsKeepsTheChessboard)
{
  using C = TypeParam;
  using R = typename C::real_type;
  for (auto const& s : all_spaces<C>())
  {
    SCOPED_TRACE(s.name);
    auto const a = pair_a<C>(s);
    auto const b = pair_b<C>(s);
    auto const coarse = trg::step(a, b, untruncated<C>(), untruncated<C>()).tensor;
    R const want = dense_reference::torus_2x2(as_dense(a), as_dense(b));
    R const got = dense_reference::torus_of_two(as_dense(coarse));
    R const na = norm_host(a), nb = norm_host(b);
    // Largest measured, in epsilon |a|^2 |b|^2: 5.9 in fp32 and 4.1 in fp64, both without a symmetry.
    expect_error_at_most(got, want, 64 * C::epsilon() * na * na * nb * nb);
  }
}

TYPED_TEST(AbelianTrg, StepKeepsTheSpacesOfABond)
{
  using C = TypeParam;
  for (auto const& s : all_spaces<C>())
  {
    SCOPED_TRACE(s.name);
    auto const result = trg::step(pair_a<C>(s), pair_b<C>(s), untruncated<C>(), untruncated<C>());
    auto const& t = result.tensor;
    auto const& l = t.codomain().template space<0>();
    auto const& d = t.codomain().template space<1>();
    auto const& u = t.domain().template space<0>();
    auto const& r = t.domain().template space<1>();
    EXPECT_TRUE(l == r);
    EXPECT_TRUE(u == d);
    EXPECT_EQ(l.label(), "main");
    EXPECT_EQ(u.label(), "anti");
    EXPECT_EQ(l.total_dim(), result.main.cut.bond());
    EXPECT_EQ(u.total_dim(), result.anti.cut.bond());
  }
  auto const xy = xy_model::block_vertex(C::real(1000) / 893, 2).tensor;
  // This tensor has nine singular values above rounding, one for each charge.
  auto const result = trg::step(xy, trg::cut_rule{.total = 9}, trg::cut_rule{.total = 5});
  auto const& t = result.tensor;
  EXPECT_EQ(t.codomain().template space<0>().total_dim(), 9u);
  EXPECT_EQ(t.codomain().template space<1>().total_dim(), 5u);
  EXPECT_EQ(t.domain().template space<0>().total_dim(), 5u);
  EXPECT_EQ(t.domain().template space<1>().total_dim(), 9u);
}

TYPED_TEST(AbelianTrg, StepOfOneTensorIsTheStepOfTwoEqualOnes)
{
  using C = TypeParam;
  for (auto const& s : all_spaces<C>())
  {
    SCOPED_TRACE(s.name);
    auto const t = uniform_site<C>(s);
    trg::cut_rule const rule{.total = 6};
    auto const one = trg::step(t, rule, rule);
    auto const two = trg::step(t, t, rule, rule);
    EXPECT_TRUE(same_tensor(one.tensor, two.tensor));
    EXPECT_TRUE(one.main.cut.spectrum == two.main.cut.spectrum);
    EXPECT_TRUE(one.anti.cut.spectrum == two.anti.cut.spectrum);
    EXPECT_TRUE(same_piece(one.main.out, two.main.out));
    EXPECT_TRUE(same_piece(one.main.in, two.main.in));
    EXPECT_TRUE(same_piece(one.main.singular_values, two.main.singular_values));
    EXPECT_TRUE(same_piece(one.anti.out, two.anti.out));
    EXPECT_TRUE(same_piece(one.anti.in, two.anti.in));
    EXPECT_TRUE(same_piece(one.anti.singular_values, two.anti.singular_values));

    // The coarse tensor from the four pieces alone.  Of the wrong orders only this one has legs that would fit.
    EXPECT_TRUE(same_tensor(trg::glue(one.main.out, one.main.in, one.anti.in, one.anti.out), one.tensor));
    static_assert(!requires { trg::glue(one.main.out, one.main.in, one.anti.out, one.anti.in); });
  }
}

// The numbers of a record from its own spectrum and counts, and the singular values of the cut against both.
template <class C, class Split> void expect_record_of(Split const& split, typename C::real_type const& squared_norm)
{
  using R = typename C::real_type;
  auto const& cut = split.cut;
  // Largest measured, in epsilon, fp32 and fp64: squared_norm, relative, against the tensor 2.0 and 3.3, against the
  // spectrum 1.3 and 0.5; discarded 0.008 and 0.5; gap 0; conjugate_asymmetry 0.5 and 0.5.
  R const bound = 32 * C::epsilon();
  expect_error_at_most(cut.squared_norm, squared_norm, bound * squared_norm);

  R total = C::real(0), dropped = C::real(0);
  std::optional<R> smallest_kept, largest_dropped;
  idx bond = 0;
  for (auto const& [q, values] : cut.spectrum)
  {
    EXPECT_TRUE(std::is_sorted(values.rbegin(), values.rend()));
    auto const found = cut.kept.find(q);
    idx const kept = found == cut.kept.end() ? 0 : found->second;
    bond += kept;
    for (idx k = 0; k < values.size(); ++k)
    {
      total += values[k] * values[k];
      if (k >= kept) dropped += values[k] * values[k];
    }
    if (kept > 0) smallest_kept = std::min(smallest_kept.value_or(values[kept - 1]), values[kept - 1]);
    if (kept < values.size()) largest_dropped = std::max(largest_dropped.value_or(values[kept]), values[kept]);
  }
  EXPECT_EQ(cut.bond(), bond);
  expect_error_at_most(cut.squared_norm, total, bound * total);
  ASSERT_TRUE(smallest_kept.has_value());
  R const gap = largest_dropped ? R((*smallest_kept - *largest_dropped) / *smallest_kept) : C::real(1);
  expect_error_at_most(cut.discarded, R(dropped / total), bound);
  expect_error_at_most(cut.gap, gap, bound);

  // The kept values of a charge against those of its dual, state by state.
  R asymmetry = C::real(0);
  for (auto const& [q, count] : cut.kept)
  {
    auto const partner = cut.kept.find(dual(q));
    if (partner == cut.kept.end()) continue;
    for (idx k = 0; k < std::min(count, partner->second); ++k)
    {
      R const a = cut.spectrum.at(q).at(k), b = cut.spectrum.at(dual(q)).at(k);
      asymmetry = std::max(asymmetry, R(1 - std::min(a, b) / std::max(a, b)));
    }
  }
  expect_error_at_most(cut.conjugate_asymmetry, asymmetry, bound);

  // The record's values are the singular values themselves, not the roots that went onto the pieces.
  auto const& values = split.singular_values;
  std::map<QNum, idx> stored;
  for (auto const& key : values.stored_keys())
  {
    QNum const q = values.codomain().template space<0>()[key.coordinate(0)].q;
    auto const diagonal = values.diagonal_values(key);
    stored[q] += diagonal.size();
    for (std::size_t k = 0; k < diagonal.size(); ++k)
      expect_equal(diagonal[k], cut.spectrum.at(q).at(k));
  }
  EXPECT_EQ(stored, cut.kept);
}

TYPED_TEST(AbelianTrg, RecordFollowsItsDefinition)
{
  using C = TypeParam;
  using R = typename C::real_type;
  auto const xy = xy_model::block_vertex(C::real(1000) / 893, 2).tensor;
  R const norm = norm_host(xy);
  for (idx const states : {idx{5}, idx{7}, idx{9}})
  {
    SCOPED_TRACE(states);
    trg::cut_rule const rule{.total = states};
    auto const result = trg::step(xy, rule, rule);
    expect_record_of<C>(result.main, R(norm * norm));
    expect_record_of<C>(result.anti, R(norm * norm));
    if (states != 5) continue;

    // The two pieces multiplied back miss the tensor by what the cut dropped.
    auto const kept = as_dense(contract(result.anti.out, result.anti.in));
    auto const whole = as_dense(xy);
    R distance = C::real(0);
    auto other = kept.storage().begin();
    for (auto const& value : whole.storage())
    {
      R const difference = value - *other++;
      distance += difference * difference;
    }
    EXPECT_GT(result.anti.cut.discarded, C::real(1) / 1000);
    // Largest measured, in epsilon: 0.020 in fp32 and 0.036 in fp64.
    expect_error_at_most(R(distance / (norm * norm)), result.anti.cut.discarded, 8 * C::epsilon());
  }

  // A tensor without charge conjugation.
  auto const generic = uniform_site<C>(all_spaces<C>().at(1)); // U(1)
  R const generic_norm = norm_host(generic);
  auto const everything = trg::step(generic, trg::cut_rule{}, trg::cut_rule{});
  // These counts drop the charges -1 and 1, with larger values than the smallest kept one.
  trg::cut_rule outer;
  for (int const n : {-2, 0, 2})
    outer.sector_counts.emplace(make_qnum(generic.symmetry(), {{"Q", U1{n}}}), 1);
  auto const explicit_counts = trg::step(generic, outer, outer);
  auto const expect_record = [&](auto const& split) {
    expect_record_of<C>(split, R(generic_norm * generic_norm));
    EXPECT_GT(split.cut.conjugate_asymmetry, C::real(1) / 10);
  };
  {
    SCOPED_TRACE("nothing dropped");
    expect_record(everything.main);
    expect_record(everything.anti);
    for (auto const* cut : {&everything.main.cut, &everything.anti.cut})
    {
      EXPECT_EQ(cut->bond(), 12u);
      expect_equal(cut->gap, C::real(1));
      expect_equal(cut->discarded, C::real(0));
    }
  }
  {
    SCOPED_TRACE("explicit counts");
    expect_record(explicit_counts.main);
    expect_record(explicit_counts.anti);
    EXPECT_LT(explicit_counts.main.cut.gap, C::real(-1) / 2);
    EXPECT_LT(explicit_counts.anti.cut.gap, C::real(-1) / 2);
  }
  // A charge that keeps more states than its dual: only the states that both keep are compared.
  for (auto const& [minus, plus] : {std::pair<idx, idx>{2, 1}, std::pair<idx, idx>{1, 2}})
  {
    SCOPED_TRACE("-1 keeps " + std::to_string(minus) + ", 1 keeps " + std::to_string(plus));
    trg::cut_rule unequal;
    unequal.sector_counts = {{make_qnum(generic.symmetry(), {{"Q", U1{-1}}}), minus},
                             {make_qnum(generic.symmetry(), {{"Q", U1{1}}}), plus}};
    auto const result = trg::step(generic, unequal, unequal);
    EXPECT_EQ(result.main.cut.kept, unequal.sector_counts);
    EXPECT_EQ(result.anti.cut.kept, unequal.sector_counts);
    expect_record(result.main);
    expect_record(result.anti);
  }
}

TYPED_TEST(AbelianTrg, NullSpaceStatesGoWithACutoff)
{
  using C = TypeParam;
  using R = typename C::real_type;
  auto const ising = clock_model::block_vertex(2, C::real(2) / 5).tensor;

  auto const without = trg::step(ising, trg::cut_rule{.total = 8}, trg::cut_rule{.total = 8});
  trg::cut_rule rule = untruncated<C>();
  rule.total = 8;
  auto const with = trg::step(ising, rule, rule);
  for (auto const* cut : {&without.main.cut, &without.anti.cut})
  {
    // Two of the four values are zero up to rounding.  A library may return exact zeros, which no cut keeps.
    std::vector<R> values;
    for (auto const& [q, sector] : cut->spectrum)
      values.insert(values.end(), sector.begin(), sector.end());
    std::sort(values.begin(), values.end(), std::greater<R>());
    ASSERT_EQ(values.size(), 4u);
    EXPECT_LT(values[2], 32 * C::epsilon() * values[0]);
    auto const nonzero = std::count_if(values.begin(), values.end(), [](R const& value) { return value > 0; });
    EXPECT_EQ(cut->bond(), static_cast<idx>(nonzero));
    EXPECT_TRUE(math::isfinite(cut->squared_norm) && math::isfinite(cut->discarded) && math::isfinite(cut->gap) &&
                math::isfinite(cut->conjugate_asymmetry));
  }
  EXPECT_EQ(with.main.cut.bond(), 2u);
  EXPECT_EQ(with.anti.cut.bond(), 2u);
}

TYPED_TEST(AbelianTrg, StepRefusesWhatDoesNotFit)
{
  using C = TypeParam;
  trg::cut_rule const rule = untruncated<C>();
  for (auto const& s : all_spaces<C>())
  {
    SCOPED_TRACE(s.name);
    auto const a = uniform_site<C>(s);
    auto const refused = [&](auto const& b, trg::cut_rule const& main_rule, trg::cut_rule const& anti_rule) {
      return refusal([&] { (void)trg::step(a, b, main_rule, anti_rule); });
    };
    // One space of B changed at a time: l, d, u, r.
    auto const with_spaces = [&](BlockSpace const& l, BlockSpace const& d, BlockSpace const& u, BlockSpace const& r) {
      return refused(generic_site<C>(l, d, u, r, seed_b), rule, rule);
    };
    EXPECT_EQ(with_spaces(s.h2, s.v1, s.v1, s.h1), "step: A.r and B.l differ");
    EXPECT_EQ(with_spaces(s.h1, s.v1, s.v2, s.h1), "step: A.d and B.u differ");
    EXPECT_EQ(with_spaces(s.h1, s.v2, s.v1, s.h1), "step: B.d and A.u differ");
    EXPECT_EQ(with_spaces(s.h1, s.v1, s.v1, s.h2), "step: B.r and A.l differ");
    if (s.h1_other)
    {
      ASSERT_EQ(s.h1_other->total_dim(), s.h1.total_dim());
      ASSERT_EQ(s.v1_other->total_dim(), s.v1.total_dim());
      EXPECT_EQ(with_spaces(*s.h1_other, s.v1, s.v1, s.h1), "step: A.r and B.l differ");
      EXPECT_EQ(with_spaces(s.h1, s.v1, *s.v1_other, s.h1), "step: A.d and B.u differ");
      EXPECT_EQ(with_spaces(s.h1, *s.v1_other, s.v1, s.h1), "step: B.d and A.u differ");
      EXPECT_EQ(with_spaces(s.h1, s.v1, s.v1, *s.h1_other), "step: B.r and A.l differ");
    }

    for (auto const method : {hotrg::gram_cut::eigh, hotrg::gram_cut::selected_eigh})
    {
      trg::cut_rule other = rule;
      other.method = method;
      std::string const what = "step: a TRG cut is an SVD of the site tensor, so `method` must be svd";
      EXPECT_EQ(refused(a, other, rule), what);
      EXPECT_EQ(refused(a, rule, other), what);
    }

    Symmetry const foreign{"F:Z(2)"};
    trg::cut_rule keyed = rule;
    keyed.sector_counts = {{make_qnum(foreign, {{"F", Z(2)(1)}}), 1}};
    std::string const what = "cut: a sector count is keyed by a charge of another symmetry";
    EXPECT_EQ(refused(a, keyed, rule), what);
    EXPECT_EQ(refused(a, rule, keyed), what);

    auto zero = uniform_site<C>(s);
    for (auto& value : zero.storage().buffer())
      value = C::real(0);
    EXPECT_EQ(refusal([&] { (void)trg::step(zero, rule, rule); }), "cut: the rule keeps no state");
  }
}

#if UNI20_HAS_MPLAPACK_MPREAL
TEST(AbelianTrgPrecision, StepRefusesTensorsOfTwoPrecisions)
{
  using Low = PrecisionCase<PrecisionKind::mp128, false>;
  using High = PrecisionCase<PrecisionKind::mp256, false>;
  auto const& s = all_spaces<Low>().front(); // Z(3)
  auto const a = uniform_site<Low>(s);
  auto const b = uniform_site<High>(s);
  for (auto const& [first, second] : {std::pair{&a, &b}, std::pair{&b, &a}})
    EXPECT_EQ(refusal([&] { (void)trg::step(*first, *second, trg::cut_rule{}, trg::cut_rule{}); }),
              "step: the two tensors differ in precision");
}
#endif

// A step and a step back that drop only the null space.
template <class C, class Tensor> Tensor round_of(Tensor const& t)
{
  auto const first = trg::step(t, untruncated<C>(), untruncated<C>());
  return trg::step_back(first.tensor, untruncated<C>(), untruncated<C>()).tensor;
}

// The product of two n x n matrices stored row after row.
template <class R> std::vector<R> matrix_product(std::vector<R> const& a, std::vector<R> const& b, idx n)
{
  std::vector<R> out(n * n, R(0));
  for (idx i = 0; i < n; ++i)
    for (idx k = 0; k < n; ++k)
    {
      if (a[i * n + k] == R(0)) continue;
      for (idx j = 0; j < n; ++j)
        out[i * n + j] += a[i * n + k] * b[k * n + j];
    }
  return out;
}

// Per total charge q of a horizontal row: the trace over the states of charge q of M^height, with M the transfer
// matrix of `width` tensors on a ring, by loops over the dense array.  Charges add with QNum's operator+.
template <class R> std::map<QNum, R> sector_tori(hotrg::site_tensor<R> const& t, int width, int height)
{
  auto const full = hotrg::reference::to_dense_reference(t); // full.at(u, r, l, d)
  idx const nv = full.n[0], nh = full.n[1];
  std::vector<QNum> charge; // of each state of a vertical leg
  for (auto const& sector : t.domain().template space<0>().sectors())
    charge.insert(charge.end(), sector.dim, sector.q);
  idx states = 1; // of a row of vertical legs: its `width` states are the digits, in base nv
  for (int w = 0; w < width; ++w)
    states *= nv;

  std::vector<R> m(states * states);
  for (idx top = 0; top < states; ++top)
    for (idx bottom = 0; bottom < states; ++bottom)
    {
      std::vector<R> strip(nh * nh, R(0)); // from the leftmost l to the rightmost r
      for (idx i = 0; i < nh; ++i)
        strip[i * nh + i] = R(1);
      idx us = top, ds = bottom;
      for (int w = 0; w < width; ++w, us /= nv, ds /= nv)
      {
        std::vector<R> site(nh * nh);
        for (idx l = 0; l < nh; ++l)
          for (idx r = 0; r < nh; ++r)
            site[l * nh + r] = full.at(us % nv, r, l, ds % nv);
        if (w + 1 < width)
          strip = matrix_product(strip, site, nh);
        else // Only the trace of the last product is needed.
          for (idx l = 0; l < nh; ++l)
            for (idx r = 0; r < nh; ++r)
              m[top * states + bottom] += strip[l * nh + r] * site[r * nh + l];
      }
    }
  auto power = m;
  for (int h = 1; h < height; ++h)
    power = matrix_product(power, m, states);

  std::map<QNum, R> tori;
  for (idx a = 0; a < states; ++a)
  {
    QNum q = QNum::identity(t.symmetry());
    idx digits = a;
    for (int w = 0; w < width; ++w, digits /= nv)
      q = q + charge[digits % nv];
    tori[q] += power[a * states + a];
  }
  return tori;
}

// The largest modulus among the sectors, the scale of their errors.
template <class R> R largest_sector(std::map<QNum, R> const& tori)
{
  using math::abs;
  R largest = R(0);
  for (auto const& [q, z] : tori)
    largest = std::max(largest, R(abs(z)));
  return largest;
}

// The same charges, and each sector within `bound` times the largest one.
template <class R> void expect_sectors(std::map<QNum, R> const& got, std::map<QNum, R> const& want, R const& bound)
{
  R const scale = largest_sector(want);
  EXPECT_EQ(got.size(), want.size());
  for (auto const& [q, z] : want)
  {
    ASSERT_TRUE(got.contains(q));
    expect_error_at_most(got.at(q), z, bound * scale);
  }
}

// The sum over all sectors.
template <class R> R total_of(std::map<QNum, R> const& tori)
{
  R total = R(0);
  for (auto const& [q, z] : tori)
    total += z;
  return total;
}

TYPED_TEST(AbelianTrg, UntruncatedRoundKeepsEveryChargeSector)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using math::abs;
  for (auto const& s : all_spaces<C>())
  {
    SCOPED_TRACE(s.name);
    auto const t = uniform_site<C>(s);
    auto const two_by_two = sector_tori(t, 2, 2);
    auto const two_by_four = sector_tori(t, 2, 4);
    auto const four_by_two = sector_tori(t, 4, 2);

    // The input tells mistakes apart: width from height, and a charge from its dual, by more than 1 percent.
    EXPECT_GT(abs(total_of(two_by_four) - total_of(four_by_two)), abs(total_of(two_by_four)) / 100);
    for (auto const& [q, z] : two_by_two)
      if (dual(q) != q)
      {
        ASSERT_TRUE(two_by_two.contains(dual(q)));
        EXPECT_GT(abs(z - two_by_two.at(dual(q))), largest_sector(two_by_two) / 100);
      }

    auto const c = round_of<C>(t);
    // Largest measured, in epsilon of the largest sector: 25.2 in fp32 and 11.9 in fp64.
    R const bound = 256 * C::epsilon();
    {
      SCOPED_TRACE("2 wide, 2 tall");
      expect_sectors(sector_tori(c, 1, 1), two_by_two, bound);
    }
    {
      SCOPED_TRACE("2 wide, 4 tall");
      expect_sectors(sector_tori(c, 1, 2), two_by_four, bound);
    }
    {
      SCOPED_TRACE("4 wide, 2 tall");
      expect_sectors(sector_tori(c, 2, 1), four_by_two, bound);
    }
    {
      SCOPED_TRACE("axes exchanged");
      expect_sectors(sector_tori(hotrg::exchange_axes(c), 1, 1), sector_tori(hotrg::exchange_axes(t), 2, 2), bound);
    }
  }
}

TYPED_TEST(AbelianTrg, RoundLeavesRingLevelsPerCharge)
{
  using C = TypeParam;
  using R = typename C::real_type;
  for (auto const& s : all_spaces<C>())
  {
    SCOPED_TRACE(s.name);
    auto const t = uniform_site<C>(s);
    std::map<QNum, R> sums;
    for (auto const& [q, levels] : hotrg::ring_levels(round_of<C>(t)).eigenvalues)
      for (R const& level : levels)
        sums[q] += level;
    // Largest measured, in epsilon of the largest sector: 10.1 in fp32 and 7.2 in fp64.
    expect_sectors(sums, sector_tori(t, 2, 2), R(128 * C::epsilon()));
  }
}

TYPED_TEST(AbelianTrg, StepBackIsTheMirroredStep)
{
  using C = TypeParam;
  for (auto const& s : all_spaces<C>())
  {
    SCOPED_TRACE(s.name);
    // The tensor of a first step differs from its own mirror image by more than its norm, which shows a step back
    // without the first exchange of the axes.  The two rules keep different numbers of states, which shows one
    // without the second.
    auto const t = trg::step(uniform_site<C>(s), untruncated<C>(), untruncated<C>()).tensor;
    trg::cut_rule const main_rule{.total = 6}, anti_rule{.total = 5};
    auto const back = trg::step_back(t, main_rule, anti_rule);
    auto const mirrored = trg::step(hotrg::exchange_axes(t), main_rule, anti_rule);
    EXPECT_TRUE(same_tensor(back.tensor, hotrg::exchange_axes(mirrored.tensor)));
    EXPECT_TRUE(back.main.cut.spectrum == mirrored.main.cut.spectrum);
    EXPECT_TRUE(back.anti.cut.spectrum == mirrored.anti.cut.spectrum);
    EXPECT_TRUE(same_piece(back.main.out, mirrored.main.out));
    EXPECT_TRUE(same_piece(back.main.in, mirrored.main.in));
    EXPECT_TRUE(same_piece(back.anti.out, mirrored.anti.out));
    EXPECT_TRUE(same_piece(back.anti.in, mirrored.anti.in));
  }
}

TYPED_TEST(AbelianTrg, UnequalRanksGoThroughARound)
{
  using C = TypeParam;
  auto const xy = xy_model::block_vertex(C::real(1000) / 893, 2).tensor;
  auto const first = trg::step(xy, trg::cut_rule{.total = 12}, trg::cut_rule{.total = 9});
  auto const t = trg::step_back(first.tensor, trg::cut_rule{.total = 7}, trg::cut_rule{.total = 11}).tensor;
  auto const& l = t.codomain().template space<0>();
  auto const& d = t.codomain().template space<1>();
  EXPECT_TRUE(l == t.domain().template space<1>());
  EXPECT_TRUE(d == t.domain().template space<0>());
  // The main cut of the step back makes the vertical bond.  A cluster may exceed the target.
  EXPECT_EQ(d.label(), "main");
  EXPECT_EQ(l.label(), "anti");
  EXPECT_EQ(d.total_dim(), 7u);
  EXPECT_GE(l.total_dim(), 11u);
  EXPECT_LE(l.total_dim(), 12u);
}

// The parallel block storage against the serial one.  No scheduler is installed, so this compares the storages and
// not an execution on several threads.  The cuts drop the null space, whose singular vectors are arbitrary.
TYPED_TEST(AbelianTrg, ParallelStorageGivesTheSame)
{
  using C = TypeParam;
  using R = typename C::real_type;
  auto const run = []<class Storage>(Storage) {
    auto const unit = clock_model::block_vertex<R, Storage>(3, C::real(3) / 4).tensor;
    trg::cut_rule rule = untruncated<C>();
    rule.total = 6;
    return trg::step_back(trg::step(unit, rule, rule).tensor, rule, rule).tensor;
  };
  auto const serial = run(PackedSparseBlockStorage<>{});
  auto const parallel = run(ParallelPackedSparseBlockStorage<>{});
  ASSERT_EQ(parallel.codomain(), serial.codomain());
  ASSERT_EQ(parallel.domain(), serial.domain());
  ASSERT_TRUE(std::ranges::equal(parallel.stored_keys(), serial.stored_keys()));
  // Measured: 0, in fp32 and fp64.
  R const bound = 8 * C::epsilon() * norm_host(serial);
  for (auto const& key : serial.stored_keys())
  {
    auto const want = serial.block(key), got = parallel.block(key);
    for_each_block_index(want, [&](auto... i) { expect_error_at_most(got[i...], want[i...], bound); });
  }
}

// The cut rule of a flow: at most `states` states of a new bond, without the null space.
template <class C> hotrg::cut_schedule flow_schedule(idx states, hotrg::cut_kind kind = hotrg::cut_kind::global)
{
  trg::cut_rule rule = untruncated<C>();
  rule.kind = kind;
  rule.total = states;
  return every_move(rule);
}

// The largest errors of a block flow against the dense flow on the same model, with two dense steps to a round:
// ln Z / N of each round, relative, and the larger discarded weight of each step, absolute.
template <class C>
void expect_dense_flow(dense::scaled_tensor<typename C::real_type> const& unit,
                       hotrg::scaled_vertex<typename C::real_type> vertex, idx states, int rounds,
                       typename C::real_type const& lnz_bound, typename C::real_type const& discarded_bound)
{
  using R = typename C::real_type;
  using math::abs;
  auto const want = dense_trg::flow(unit, states, 2 * rounds);
  auto const got = trg::flow(vertex.tensor, vertex.log_prefactor, flow_schedule<C>(states), rounds);
  ASSERT_EQ(got.lnz.size(), static_cast<std::size_t>(rounds));
  for (std::size_t r = 0; r < got.lnz.size(); ++r)
  {
    SCOPED_TRACE("round " + std::to_string(r + 1));
    R const exact = want.lnz[2 * r + 1];
    expect_quantity_near("ln Z / N", got.lnz[r], exact, R(lnz_bound * abs(exact)));
    auto const& first = got.cut_first[r];
    auto const& second = got.cut_second[r];
    expect_quantity_near("discarded, first", R(std::max(first.main.discarded, first.anti.discarded)),
                         want.discarded[2 * r], discarded_bound);
    expect_quantity_near("discarded, second", R(std::max(second.main.discarded, second.anti.discarded)),
                         want.discarded[2 * r + 1], discarded_bound);
  }
}

TYPED_TEST(AbelianTrg, NoSymmetryMatchesTheDenseFlow)
{
  using C = TypeParam;
  using R = typename C::real_type;
  auto const run = [](int q, R const& K, R const& h, idx states, int rounds) {
    SCOPED_TRACE("q=" + std::to_string(q));
    auto const unit = clock_model::spin_vertex<R>(q, K, h);
    // Largest measured, in epsilon, fp32 and fp64: ln Z / N, relative, 2.0 and 1.8; discarded 0.019 and 0.030.
    expect_dense_flow<C>(unit, uni20::examples::with_empty_symmetry(unit), states, rounds, R(32 * C::epsilon()),
                         R(C::epsilon() / 4));
  };
  constexpr bool small = small_matrices<C>;
  run(2, C::real(1) / 2, C::real(-1) / 10, small ? 4 : 8, small ? 3 : 8);
  run(3, C::real(9) / 10, C::real(1) / 5, small ? 5 : 9, small ? 3 : 6);
}

TYPED_TEST(AbelianTrg, BlocksMatchTheDenseFlow)
{
  using C = TypeParam;
  using R = typename C::real_type;
  auto const run = [](int q, R const& K, idx states, int rounds) {
    SCOPED_TRACE("q=" + std::to_string(q));
    // Largest measured, in epsilon, fp32 and fp64: ln Z / N, relative, 2.8 and 3.8; discarded 0.17 and 0.35.
    expect_dense_flow<C>(clock_model::spin_vertex<R>(q, K), clock_model::block_vertex<R>(q, K), states, rounds,
                         R(32 * C::epsilon()), R(32 * C::epsilon()));
  };
  constexpr bool small = small_matrices<C>;
  run(2, C::real(2) / 5, small ? 4 : 8, small ? 3 : 6);
  run(3, C::real(3) / 5, small ? 5 : 9, small ? 3 : 6);
  // In a fifth round rounding errors change the discarded weight by more than a tenth in fp32.
  run(5, C::real(7) / 10, small ? 7 : 11, small ? 2 : 4);
}

TYPED_TEST(AbelianTrg, UntruncatedRoundGivesTheSmallTorus)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using math::abs;
  auto const run = [](hotrg::scaled_vertex<R> vertex) {
    R const exact =
        math::log(hotrg::reference::square_torus_reference(hotrg::reference::to_dense_reference(vertex.tensor)));
    R const unit = vertex.log_prefactor + math::log(hotrg::torus_trace(vertex.tensor));
    // No target bond dimension: only the null space is dropped.
    auto const record = trg::flow(vertex.tensor, vertex.log_prefactor, every_move(untruncated<C>()), 1);
    ASSERT_EQ(record.lnz.size(), 1u);
    R const got = 4 * (record.lnz[0] - vertex.log_prefactor);
    // Largest measured, in epsilon, relative: 7.8 in fp32 and 7.1 in fp64.
    expect_error_at_most(got, exact, R(64 * C::epsilon() * abs(exact)));
    // The input tensor alone.  Largest measured, in epsilon, relative: 0.7 in fp32 and fp64.
    expect_error_at_most(record.unit_lnz, unit, R(16 * C::epsilon() * abs(unit)));
  };
  {
    SCOPED_TRACE("clock q=3");
    run(clock_model::block_vertex<R>(3, C::real(7) / 10));
  }
  {
    SCOPED_TRACE("clock q=5");
    run(clock_model::block_vertex<R>(5, C::real(7) / 10));
  }
  {
    SCOPED_TRACE("XY");
    run(xy_model::block_vertex(C::real(4) / 5, 1));
  }
}

// Against exact results.  The bounds of these two tests bound the truncation, not the rounding.  Float32 gives the same
// errors to 1e-6, so it would add nothing here; its arithmetic is checked above, against the dense flow and the small
// torus.  The suite registers float64 and float128 only.
using IsingCases = testing::Types<PrecisionCase<PrecisionKind::float64, false>
#if UNI20_HAS_MPLAPACK_FLOAT128
                                  ,
                                  PrecisionCase<PrecisionKind::float128, false>
#endif
                                  >;
template <class C> class AbelianTrgIsing : public PrecisionTest<C> {};
TYPED_TEST_SUITE(AbelianTrgIsing, IsingCases);

TYPED_TEST(AbelianTrgIsing, IsingFlowMatchesOnsager)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using math::abs;
  auto const run = [](R const& K, R const& bound) {
    SCOPED_TRACE("K=" + format_scalar(K));
    auto [t, log_prefactor] = clock_model::block_vertex<R>(2, K);
    auto const record = trg::flow(t, log_prefactor, flow_schedule<C>(10), 12);
    // The quadrature error at this number of points is far below the bounds.
    R const exact = dense::onsager_lnz(K, 20000);
    expect_error_at_most(record.lnz.back(), exact, R(bound * abs(exact)));
  };
  // Measured in float64, relative: 5.2e-6 at K = 2/5 and 1.4e-5 at K_c.
  run(C::real(2) / 5, C::real(1) / 100000);
  run(clock_model::critical_coupling<R>(2, C::precision()), C::real(3) / 100000);
}

TYPED_TEST(AbelianTrgIsing, CriticalIsingLevels)
{
  using C = TypeParam;
  using R = typename C::real_type;
  auto [t, log_prefactor] = clock_model::block_vertex<R>(2, clock_model::critical_coupling<R>(2, C::precision()));
  Symmetry const symmetry = t.symmetry();
  (void)trg::flow(t, log_prefactor, flow_schedule<C>(12), 3);
  auto const levels = hotrg::ring_levels(t).eigenvalues;
  auto const& even = levels.at(QNum::identity(symmetry));
  auto const& odd = levels.at(make_qnum(symmetry, {{"Q", Z(2)(1)}}));
  ASSERT_GE(even.size(), 2u);
  ASSERT_GE(odd.size(), 1u);
  R const two_pi = 2 * dense::detail::pi_value<R>(C::precision());
  // The ring of one tensor.  Measured in float64: 0.1255 and 1.0043.
  expect_quantity_near("x_sigma", R(math::log(even[0] / odd[0]) / two_pi), R(C::real(1) / 8), C::real(2) / 1000);
  expect_quantity_near("x_epsilon", R(math::log(even[0] / even[1]) / two_pi), C::real(1), C::real(3) / 100);
}

// The four cuts of round r of a record, in the order of the moves of a schedule.
template <class R> std::array<trg::cut_record<R> const*, 4> cuts_of(trg::flow_record<R> const& record, std::size_t r)
{
  return {&record.cut_first[r].main, &record.cut_first[r].anti, &record.cut_second[r].main, &record.cut_second[r].anti};
}

TYPED_TEST(AbelianTrg, RulesKeepConjugatesTogether)
{
  using C = TypeParam;
  for (auto const kind : {hotrg::cut_kind::global, hotrg::cut_kind::conjugate_pairs})
  {
    SCOPED_TRACE("cut_kind " + std::to_string(static_cast<int>(kind)));
    auto [t, log_prefactor] = xy_model::block_vertex(C::real(1000) / 893, 2);
    auto const record = trg::flow(t, log_prefactor, flow_schedule<C>(12, kind), 3);
    ASSERT_EQ(record.cut_first.size(), 3u);
    ASSERT_EQ(record.cut_second.size(), 3u);
    for (std::size_t r = 0; r < 3; ++r)
      for (auto const* cut : cuts_of(record, r))
      {
        for (auto const& [q, count] : cut->kept)
        {
          ASSERT_TRUE(cut->kept.contains(dual(q)));
          EXPECT_EQ(cut->kept.at(dual(q)), count);
        }
        // Largest measured: 7.2e-7 in fp32 and 2.5e-15 in fp64.
        EXPECT_TRUE(cut->conjugate_asymmetry <= math::sqrt(C::epsilon()));
      }
  }
}

// One state for each XY charge from -largest to largest.
std::map<QNum, idx> one_of_each(Symmetry const& symmetry, int largest)
{
  std::map<QNum, idx> counts;
  for (int n = -largest; n <= largest; ++n)
    counts.emplace(make_qnum(symmetry, {{"N", U1{n}}}), 1);
  return counts;
}

TYPED_TEST(AbelianTrg, ExplicitCountsReplayAFlow)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using math::abs;
  auto const vertex = xy_model::block_vertex(C::real(1000) / 893, 2);
  auto const run = [&vertex](hotrg::cut_schedule const& schedule, int rounds) {
    auto t = vertex.tensor;
    return trg::flow(t, vertex.log_prefactor, schedule, rounds);
  };
  auto const first = run(flow_schedule<C>(9, hotrg::cut_kind::conjugate_pairs), 3);
  ASSERT_EQ(first.lnz.size(), 3u);

  // The D_q of every move, fed back as explicit counts under a rule that would keep one state.
  hotrg::cut_schedule replay = flow_schedule<C>(1);
  for (std::size_t r = 0; r < first.lnz.size(); ++r)
    for (auto const* cut : cuts_of(first, r))
      replay.moves.push_back(cut->kept);
  auto const second = run(replay, 3);
  for (std::size_t r = 0; r < first.lnz.size(); ++r)
  {
    for (std::size_t k = 0; k < 4; ++k)
      EXPECT_EQ(cuts_of(second, r)[k]->kept, cuts_of(first, r)[k]->kept);
    expect_error_at_most(second.lnz[r], first.lnz[r], R(16 * C::epsilon() * abs(first.lnz[r])));
  }

  // Four different tables in one round: each reaches its own cut.  A first cut of the vertex has one state per
  // charge above the null space.
  Symmetry const symmetry = vertex.tensor.symmetry();
  auto two_of_each = one_of_each(symmetry, 1);
  for (auto& [q, count] : two_of_each)
    count = 2;
  hotrg::cut_schedule four = flow_schedule<C>(1);
  four.moves = {one_of_each(symmetry, 1), one_of_each(symmetry, 2), one_of_each(symmetry, 3), two_of_each};
  auto const record = run(four, 1);
  for (std::size_t k = 0; k < 4; ++k)
    EXPECT_EQ(cuts_of(record, 0)[k]->kept, four.moves[k]) << "move " << k;
}

template <class R> void expect_all_equal(std::vector<R> const& actual, std::vector<R> const& expected)
{
  ASSERT_EQ(actual.size(), expected.size());
  for (std::size_t i = 0; i < actual.size(); ++i)
    expect_equal(actual[i], expected[i]);
}

// Every number of two records but the seconds, bit for bit.
template <class R> void expect_same_records(trg::flow_record<R> const& actual, trg::flow_record<R> const& expected)
{
  EXPECT_EQ(actual.log2_width, expected.log2_width);
  expect_all_equal(actual.lnz, expected.lnz);
  expect_all_equal(actual.log_norm_first, expected.log_norm_first);
  expect_all_equal(actual.log_norm_second, expected.log_norm_second);
  expect_equal(actual.initial_log_scale, expected.initial_log_scale);
  expect_equal(actual.unit_lnz, expected.unit_lnz);
  ASSERT_EQ(actual.cut_first.size(), expected.cut_first.size());
  ASSERT_EQ(actual.cut_second.size(), expected.cut_second.size());
  for (std::size_t r = 0; r < actual.cut_first.size(); ++r)
    for (std::size_t k = 0; k < 4; ++k)
    {
      auto const& a = *cuts_of(actual, r)[k];
      auto const& b = *cuts_of(expected, r)[k];
      EXPECT_EQ(a.kept, b.kept);
      EXPECT_TRUE(a.spectrum == b.spectrum);
      expect_equal(a.squared_norm, b.squared_norm);
      expect_equal(a.discarded, b.discarded);
      expect_equal(a.gap, b.gap);
      expect_equal(a.conjugate_asymmetry, b.conjugate_asymmetry);
    }
}

TYPED_TEST(AbelianTrg, ObserversSeeEveryStepAndChangeNothing)
{
  using C = TypeParam;
  using R = typename C::real_type;
  auto const vertex = xy_model::block_vertex(C::real(1000) / 893, 2);
  // Three states for each main cut and five for each anti cut, so that the legs of a coarse tensor differ.
  hotrg::cut_schedule schedule = flow_schedule<C>(1);
  for (int step = 0; step < 6; ++step)
  {
    schedule.moves.push_back(one_of_each(vertex.tensor.symmetry(), 1));
    schedule.moves.push_back(one_of_each(vertex.tensor.symmetry(), 2));
  }
  std::vector<std::string> events;
  std::vector<R> norms;
  std::vector<std::map<QNum, std::vector<R>>> spectra;
  std::size_t rounds_seen = 0;
  auto t = vertex.tensor;
  auto observe = [&](trg::flow_record<R> const& record, auto const& coarse) {
    events.push_back("round");
    EXPECT_EQ(record.lnz.size(), ++rounds_seen);
    EXPECT_EQ(&coarse, &t);
  };
  auto on_step = [&](trg::half which, auto& step, R const& norm) {
    static_assert(std::is_const_v<std::remove_reference_t<decltype(step)>>);
    bool const first = which == trg::half::first;
    events.push_back(first ? "first" : "second");
    norms.push_back(norm);
    spectra.push_back(step.main.cut.spectrum);
    spectra.push_back(step.anti.cut.spectrum);
    // Largest measured, in epsilon: 0.5 in fp32 and 1.5 in fp64.
    expect_error_at_most(norm_host(step.tensor), C::real(1), R(16 * C::epsilon()));
    // The main cut makes the horizontal bond of the first step and the vertical one of the second.
    idx const horizontal = step.tensor.codomain().template space<0>().total_dim();
    idx const vertical = step.tensor.codomain().template space<1>().total_dim();
    EXPECT_EQ(first ? horizontal : vertical, step.main.cut.bond());
    EXPECT_EQ(first ? vertical : horizontal, step.anti.cut.bond());
    // Where the two legs are equal, their dimensions cannot tell the two cuts apart.
    EXPECT_NE(horizontal, vertical);
  };
  auto const observed = trg::flow(t, vertex.log_prefactor, schedule, 3, observe, on_step);

  EXPECT_EQ(events, (std::vector<std::string>{"first", "second", "round", "first", "second", "round", "first", "second",
                                              "round"}));
  ASSERT_EQ(norms.size(), 6u);
  ASSERT_EQ(spectra.size(), 12u);
  for (std::size_t r = 0; r < 3; ++r)
  {
    expect_equal(math::log(norms[2 * r]), observed.log_norm_first[r]);
    expect_equal(math::log(norms[2 * r + 1]), observed.log_norm_second[r]);
    for (std::size_t k = 0; k < 4; ++k)
      EXPECT_TRUE(spectra[4 * r + k] == cuts_of(observed, r)[k]->spectrum) << "round " << r << " cut " << k;
  }

  auto plain_tensor = vertex.tensor;
  auto const plain = trg::flow(plain_tensor, vertex.log_prefactor, schedule, 3);
  expect_same_records(observed, plain);
  EXPECT_TRUE(same_tensor(t, plain_tensor));
  EXPECT_EQ(plain.log2_width, (std::vector<int>{1, 2, 3}));
  EXPECT_EQ(plain.seconds.size(), 3u);

  events.clear();
  auto untouched = vertex.tensor;
  auto const none = trg::flow(untouched, vertex.log_prefactor, schedule, 0, observe, on_step);
  EXPECT_TRUE(events.empty());
  EXPECT_TRUE(none.lnz.empty());
  expect_equal(none.initial_log_scale, plain.initial_log_scale);
  expect_equal(none.unit_lnz, plain.unit_lnz);
}

TYPED_TEST(AbelianTrg, AThrowLeavesTheLastRound)
{
  using C = TypeParam;
  using R = typename C::real_type;
  auto const vertex = xy_model::block_vertex(C::real(1000) / 893, 2);
  auto const schedule = flow_schedule<C>(5);
  auto normalized = vertex.tensor, one_round = vertex.tensor;
  (void)trg::flow(normalized, vertex.log_prefactor, schedule, 0);
  auto const record = trg::flow(one_round, vertex.log_prefactor, schedule, 1);
  EXPECT_FALSE(same_tensor(normalized, vertex.tensor));

  // Either step of the first two rounds, from the step observer.
  for (int const last : {1, 2, 3, 4})
  {
    SCOPED_TRACE("call " + std::to_string(last));
    auto interrupted = vertex.tensor;
    int calls = 0;
    auto throws = [&](trg::half, auto const&, R const&) {
      if (++calls == last) throw std::runtime_error("a step");
    };
    EXPECT_THROW((void)trg::flow(interrupted, vertex.log_prefactor, schedule, 3, nullptr, throws), std::runtime_error);
    EXPECT_EQ(calls, last);
    EXPECT_TRUE(same_tensor(interrupted, last <= 2 ? normalized : one_round));
  }

  // A cut of the second round that keeps no state: no state carries charge 99.
  auto const nothing = std::map<QNum, idx>{{make_qnum(vertex.tensor.symmetry(), {{"N", U1{99}}}), 1}};
  auto with_move = schedule;
  for (auto const* cut : cuts_of(record, 0))
    with_move.moves.push_back(cut->kept);
  with_move.moves.push_back(nothing);
  auto interrupted = vertex.tensor;
  EXPECT_EQ(refusal([&] { (void)trg::flow(interrupted, vertex.log_prefactor, with_move, 3); }),
            "cut: the rule keeps no state");
  EXPECT_TRUE(same_tensor(interrupted, one_round));

  // The round observer: its round is complete.
  auto two_rounds = vertex.tensor, observed = vertex.tensor;
  (void)trg::flow(two_rounds, vertex.log_prefactor, schedule, 2);
  auto throws = [](trg::flow_record<R> const& so_far, auto const&) {
    if (so_far.lnz.size() == 2) throw std::runtime_error("round 2");
  };
  EXPECT_THROW((void)trg::flow(observed, vertex.log_prefactor, schedule, 3, throws), std::runtime_error);
  EXPECT_TRUE(same_tensor(observed, two_rounds));
}

TYPED_TEST(AbelianTrg, FlowRefusesBadInput)
{
  using C = TypeParam;
  using R = typename C::real_type;
  spaces const& s = all_spaces<C>().front(); // Z(3)
  auto const good = uniform_site<C>(s);
  hotrg::cut_schedule const schedule = flow_schedule<C>(6);
  auto const refused = [&](auto const& input, R const& log_prefactor, hotrg::cut_schedule const& moves, int rounds) {
    auto t = input;
    std::string const what = refusal([&] { (void)trg::flow(t, log_prefactor, moves, rounds); });
    EXPECT_TRUE(same_tensor(t, input)) << what;
    return what;
  };

  EXPECT_EQ(refused(good, C::real(0), schedule, -1), "flow: a nonnegative number of rounds is required");
  R const infinity = C::real(1) / C::real(0);
  for (R const& prefactor : {infinity, R(infinity - infinity)})
    EXPECT_EQ(refused(good, prefactor, schedule, 1), "flow: a finite vertex log prefactor is required");
  for (auto const method : {hotrg::gram_cut::eigh, hotrg::gram_cut::selected_eigh})
  {
    auto other = schedule;
    other.rule.method = method;
    EXPECT_EQ(refused(good, C::real(0), other, 0),
              "flow: a TRG cut is an SVD of the site tensor, so `method` must be svd");
  }
  EXPECT_EQ(refused(generic_site<C>(s.h1, s.v1, s.v1, s.h2, seed_a), C::real(0), schedule, 0),
            "flow: the two horizontal faces differ");
  EXPECT_EQ(refused(generic_site<C>(s.h1, s.v1, s.v2, s.h1, seed_a), C::real(0), schedule, 0),
            "flow: the two vertical faces differ");

  Symmetry const foreign{"F:Z(2)"};
  std::map<QNum, idx> const keyed{{make_qnum(foreign, {{"F", Z(2)(1)}}), 1}};
  std::string const what = "cut: a sector count is keyed by a charge of another symmetry";
  auto in_rule = schedule, in_move = schedule;
  in_rule.rule.sector_counts = keyed;
  // A move of a round that is not run.
  in_move.moves.resize(8);
  in_move.moves.back() = keyed;
  EXPECT_EQ(refused(good, C::real(0), in_rule, 0), what);
  EXPECT_EQ(refused(good, C::real(0), in_move, 1), what);

  auto zero = good;
  for (auto& value : zero.storage().buffer())
    value = C::real(0);
  EXPECT_EQ(refused(zero, C::real(0), schedule, 0), "flow: each tensor must have a positive finite Frobenius norm");
}

#if UNI20_HAS_MPLAPACK_MPREAL
TEST(AbelianTrgPrecision, FlowRefusesAPrefactorOfAnotherPrecision)
{
  using Low = PrecisionCase<PrecisionKind::mp128, false>;
  using High = PrecisionCase<PrecisionKind::mp256, false>;
  auto const& s = all_spaces<Low>().front(); // Z(3)
  hotrg::cut_schedule const schedule = flow_schedule<Low>(6);
  auto const run = [&](auto const& input, uni20::mpreal const& log_prefactor) {
    auto t = input;
    std::string const what = refusal([&] { (void)trg::flow(t, log_prefactor, schedule, 0); });
    EXPECT_EQ(what, "flow: the vertex log prefactor and the tensor differ in precision");
    EXPECT_TRUE(same_tensor(t, input));
  };
  run(uniform_site<Low>(s), High::real(1));
  run(uniform_site<High>(s), Low::real(1));

  // An exact number has no precision of its own.
  auto t = uniform_site<High>(s);
  EXPECT_NO_THROW((void)trg::flow(t, uni20::mpreal(0), schedule, 0));
}
#endif

TYPED_TEST(AbelianTrg, ANegativeTraceCostsOneLogarithm)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using math::abs;
  auto const p = C::precision();
  auto const input =
      uni20::examples::with_empty_symmetry<R>(dense_reference::generic_tensor<R>(2, 2, 2, 2, 3322, p), p);
  // The partition function of four of these tensors, the block of round 1, is negative.
  EXPECT_LT(dense_reference::torus_2x2(as_dense(input), as_dense(input)), C::real(0));

  auto t = input;
  std::vector<R> traces;
  auto observe = [&](auto const&, auto const& coarse) { traces.push_back(hotrg::torus_trace(coarse)); };
  auto const record = trg::flow(t, C::real(0), flow_schedule<C>(8), 2, observe);
  ASSERT_EQ(traces.size(), 2u);
  ASSERT_EQ(record.lnz.size(), 2u);
  EXPECT_LT(traces[0], C::real(0));
  EXPECT_GT(traces[1], C::real(0));
  EXPECT_TRUE(math::isnan(record.lnz[0]));
  for (std::size_t r = 0; r < 2; ++r)
    EXPECT_TRUE(math::isfinite(record.log_norm_first[r]) && math::isfinite(record.log_norm_second[r]));
  R const want = record.initial_log_scale + (2 * record.log_norm_first[0] + record.log_norm_second[0]) / 4 +
                 (2 * record.log_norm_first[1] + record.log_norm_second[1]) / 16 + math::log(traces[1]) / 16;
  // Largest measured, in fp32 and fp64: 0, here and for the changed sign below.
  expect_error_at_most(record.lnz[1], want, R(8 * C::epsilon() * abs(want)));

  // The same for the input tensor itself: with its sign changed the 1 x 1 torus is negative, the blocks of an
  // even number of sites are what they were.
  auto positive = clock_model::block_vertex<R>(3, C::real(3) / 4).tensor;
  auto negated = positive;
  uni20::scale(negated, C::real(-1));
  auto const plain = trg::flow(positive, C::real(0), flow_schedule<C>(6), 1);
  auto const flipped = trg::flow(negated, C::real(0), flow_schedule<C>(6), 1);
  EXPECT_TRUE(math::isfinite(plain.unit_lnz));
  EXPECT_TRUE(math::isnan(flipped.unit_lnz));
  EXPECT_TRUE(math::isfinite(flipped.lnz[0]));
  expect_error_at_most(flipped.lnz[0], plain.lnz[0], R(8 * C::epsilon() * abs(plain.lnz[0])));
}
} // namespace
