// The isometry of a half step of the block HOTRG engine, the step observer of its flow, and the replay of
// saved half steps with impurities.
#include "../../examples/models/abelian_hotrg.hpp"
#include "../../examples/models/abelian_hotrg_replay.hpp"
#include "../../examples/models/charge_labels.hpp"
#include "../../examples/models/clock_model.hpp"
#include "../../examples/models/empty_symmetry.hpp"
#include "../../examples/models/potts_model.hpp"
#include "../../examples/models/xy_model.hpp"
#include "../../examples/models/zn_vertex.hpp"
#include "../numerics/precision_cases.hpp"
#include "hotrg_reference_values.hpp"
#include "hotrg_test_support.hpp"
#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace
{
using namespace uni20;
using namespace uni20::test;
using namespace uni20::test::hotrg_support;
namespace hotrg = uni20::examples::abelian_hotrg;
namespace charge_labels = uni20::examples::charge_labels;
namespace clock_model = uni20::examples::clock_model;
namespace potts_model = uni20::examples::potts_model;
namespace zn_vertex = uni20::examples::zn_vertex;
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
template <class C> class AbelianHotrgReplay : public PrecisionTest<C> {};
TYPED_TEST_SUITE(AbelianHotrgReplay, Cases);

// The vertex of a small truncating flow: the Ising model at K = 9/20, run with the pairs rule at bond 2.
template <class C> auto small_vertex()
{
  using R = typename C::real_type;
  return clock_model::block_vertex<R>(2, C::real(9) / 20);
}

// The clock model at q = 3 and K = 3/4 with the pairs rule at 5, whose upper and right legs differ in dimension.
TYPED_TEST(AbelianHotrgReplay, StepObserverSeesEachHalfStepInOrder)
{
  using C = TypeParam;
  using R = typename C::real_type;
  auto [t, log_prefactor] = clock_model::block_vertex<R>(3, C::real(3) / 4);
  std::vector<std::string> events;
  std::vector<R> norms;
  bool legs_differ_after_y = false, legs_differ_after_x = false;
  auto observe = [&](auto const&, auto const&) { events.push_back("round"); };
  auto on_step = [&](hotrg::axis along, auto& step, R const& norm) {
    static_assert(std::is_const_v<std::remove_reference_t<decltype(step)>>);
    bool const y = along == hotrg::axis::y;
    events.push_back(y ? "y" : "x");
    norms.push_back(norm);
    // Measured, in epsilon, float and double: at most 1.0 over the six half steps.
    expect_error_at_most(uni20::norm_host(step.tensor), C::real(1), 8 * C::epsilon());
    // The new bond is the right space of the coarse tensor after a y step, and the upper one after an x step.
    auto const& up = step.tensor.domain().template space<0>();
    auto const& right = step.tensor.domain().template space<1>();
    EXPECT_TRUE(step.isometry.domain().template space<0>() == (y ? right : up));
    if (up.total_dim() != right.total_dim()) (y ? legs_differ_after_y : legs_differ_after_x) = true;
  };
  auto const record = hotrg::flow(t, log_prefactor, every_move(pairs_rule(5)), 3, observe, on_step);
  EXPECT_EQ(events, (std::vector<std::string>{"y", "x", "round", "y", "x", "round", "y", "x", "round"}));
  // Where the two legs are equal, the check of the bond cannot tell them apart.
  EXPECT_TRUE(legs_differ_after_y);
  EXPECT_TRUE(legs_differ_after_x);
  ASSERT_EQ(norms.size(), 6u);
  for (std::size_t i = 0; i < 3; ++i)
  {
    expect_equal(math::log(norms[2 * i]), record.log_norm_y[i]);
    expect_equal(math::log(norms[2 * i + 1]), record.log_norm_x[i]);
  }

  events.clear();
  (void)hotrg::flow(t, log_prefactor, every_move(pairs_rule(5)), 0, observe, on_step);
  EXPECT_TRUE(events.empty());
}

TYPED_TEST(AbelianHotrgReplay, StepObserverLeavesTheFlowUnchanged)
{
  using C = TypeParam;
  using R = typename C::real_type;
  auto const unit = small_vertex<C>();
  auto plain_tensor = unit.tensor, observed_tensor = unit.tensor;
  auto const plain = hotrg::flow(plain_tensor, unit.log_prefactor, every_move(pairs_rule(2)), 3);
  auto const observed = hotrg::flow(observed_tensor, unit.log_prefactor, every_move(pairs_rule(2)), 3, nullptr,
                                    [](hotrg::axis, hotrg::step_result<R> const&, R const&) {});
  auto expect_all_equal = [](std::vector<R> const& actual, std::vector<R> const& expected) {
    ASSERT_EQ(actual.size(), expected.size());
    for (std::size_t i = 0; i < actual.size(); ++i)
      expect_equal(actual[i], expected[i]);
  };
  auto expect_same_cuts = [](std::vector<hotrg::cut_record<R>> const& actual,
                             std::vector<hotrg::cut_record<R>> const& expected) {
    ASSERT_EQ(actual.size(), expected.size());
    for (std::size_t i = 0; i < actual.size(); ++i)
    {
      EXPECT_EQ(actual[i].kept, expected[i].kept);
      expect_equal(actual[i].discarded, expected[i].discarded);
    }
  };
  EXPECT_EQ(observed.log2_width, plain.log2_width);
  expect_all_equal(observed.lnz, plain.lnz);
  expect_all_equal(observed.log_norm_y, plain.log_norm_y);
  expect_all_equal(observed.log_norm_x, plain.log_norm_x);
  expect_equal(observed.initial_log_scale, plain.initial_log_scale);
  expect_equal(observed.unit_lnz, plain.unit_lnz);
  expect_same_cuts(observed.cut_y, plain.cut_y);
  expect_same_cuts(observed.cut_x, plain.cut_x);
  EXPECT_TRUE(same_tensor(observed_tensor, plain_tensor));
}

TYPED_TEST(AbelianHotrgReplay, StepObserverThatThrowsLeavesTheLastRound)
{
  using C = TypeParam;
  using R = typename C::real_type;
  auto const unit = small_vertex<C>();
  auto interrupted = unit.tensor, one_round = unit.tensor;
  int calls = 0;
  auto third_call_throws = [&](hotrg::axis, hotrg::step_result<R> const&, R const&) {
    if (++calls == 3) throw std::runtime_error("the third half step");
  };
  EXPECT_THROW(
      (void)hotrg::flow(interrupted, unit.log_prefactor, every_move(pairs_rule(2)), 3, nullptr, third_call_throws),
      std::runtime_error);
  EXPECT_EQ(calls, 3);
  (void)hotrg::flow(one_round, unit.log_prefactor, every_move(pairs_rule(2)), 1);
  EXPECT_TRUE(same_tensor(interrupted, one_round));
}

// The largest |(W^T W - 1)[i, j]| over the stored blocks of W^T W, one of them for every charge of the bond.
template <class R, class Isometry> R distance_from_identity(Isometry const& w)
{
  auto const product = uni20::contract(uni20::adjoint(w), w);
  EXPECT_EQ(product.stored_keys().size(), w.domain().template space<0>().size());
  R worst = R(0);
  for (auto const& key : product.stored_keys())
  {
    auto const block = product.block(key);
    EXPECT_EQ(block.extent(0), block.extent(1));
    for (index_type i = 0; i < block.extent(0); ++i)
      for (index_type j = 0; j < block.extent(1); ++j)
        worst = std::max(worst, R(math::abs(block[i, j] - R(i == j ? 1 : 0))));
  }
  return worst;
}

// The clock model at q = 3 and K = 3/4, whose doubled bond of 9 states is cut to 4 at most.
TYPED_TEST(AbelianHotrgReplay, StepIsometryIsAnIsometry)
{
  using C = TypeParam;
  using R = typename C::real_type;
  auto const t = clock_model::block_vertex<R>(3, C::real(3) / 4).tensor;
  // Measured, in epsilon, the largest over both axes and the three methods:
  // macOS arm64: float32 3.0, float64 3.0.  Linux x86-64: float32 5.0, float64 5.0, float128 4.0.
  R const bound = 64 * C::epsilon();
  for (auto const method : {hotrg::gram_cut::svd, hotrg::gram_cut::eigh, hotrg::gram_cut::selected_eigh})
  {
    SCOPED_TRACE("gram_cut " + std::to_string(static_cast<int>(method)));
    auto rule = pairs_rule(4);
    rule.method = method;

    auto const along_y = hotrg::step_y(t, rule);
    EXPECT_LT(along_y.cut.bond(), 9u);
    expect_error_at_most(distance_from_identity<R>(along_y.isometry), C::real(0), bound);
    EXPECT_TRUE(same_tensor(hotrg::apply_isometry(t, t, along_y.isometry), along_y.tensor));

    auto const along_x = hotrg::step_x(t, rule);
    EXPECT_LT(along_x.cut.bond(), 9u);
    expect_error_at_most(distance_from_identity<R>(along_x.isometry), C::real(0), bound);
    auto const exchanged = hotrg::exchange_axes(t);
    EXPECT_TRUE(same_tensor(hotrg::exchange_axes(hotrg::apply_isometry(exchanged, exchanged, along_x.isometry)),
                            along_x.tensor));
  }
}

template <class R, class Storage = PackedSparseBlockStorage<>> struct saved_run
{
    hotrg::flow_record<R> record;
    hotrg::site_tensor<R, Storage> tensor;
    std::vector<hotrg::saved_step<R, Storage>> steps;
};

// A flow of `unit` with a step_saver; `tensor` is the flow's final tensor.
template <class R, class Storage>
saved_run<R, Storage> saved_flow(hotrg::scaled_vertex<R, Storage> const& unit, hotrg::cut_schedule const& schedule,
                                 int rounds)
{
  std::vector<hotrg::saved_step<R, Storage>> steps;
  auto t = unit.tensor;
  auto record = hotrg::flow(t, unit.log_prefactor, schedule, rounds, nullptr, hotrg::step_saver<R, Storage>{&steps});
  return {std::move(record), std::move(t), std::move(steps)};
}

// The global rule with a largest bond dimension.
hotrg::cut_rule global_rule(idx total) { return {.kind = hotrg::cut_kind::global, .total = total}; }

// Call f(key, element) for every stored element.
template <class Tensor, class F> void for_each_element(Tensor& t, F const& f)
{
  for (auto const& key : t.stored_keys())
  {
    auto block = t.block(key);
    for (index_type l = 0; l < block.extent(0); ++l)
      for (index_type d = 0; d < block.extent(1); ++d)
        for (index_type u = 0; u < block.extent(2); ++u)
          for (index_type r = 0; r < block.extent(3); ++r)
            f(key, block[l, d, u, r]);
  }
}

// The largest modulus of a - b over the union of the stored blocks, NaN once a difference is not finite.
template <class R> R largest_difference(hotrg::site_tensor<R> const& a, hotrg::site_tensor<R> const& b)
{
  auto minus_b = b;
  uni20::scale(minus_b, R(-1));
  auto const difference = uni20::add(a, minus_b);
  R worst = R(0);
  bool finite = true;
  for_each_element(difference, [&](auto const&, R const& value) {
    finite = finite && math::isfinite(value);
    worst = std::max(worst, R(math::abs(value)));
  });
  return finite ? worst : R(std::numeric_limits<double>::quiet_NaN());
}

template <class R> struct flow_case
{
    std::string name;
    hotrg::scaled_vertex<R> unit;
    hotrg::cut_rule rule;
    int rounds;
    bool keeps_past_the_total = false; // some isometry has a larger bond than the total of the rule
};

// A Z(3) vertex, a U(1) vertex and two vertices without symmetry, one of them with tied states at the cut.
TYPED_TEST(AbelianHotrgReplay, ReplayRebuildsTheFlowTensor)
{
  using C = TypeParam;
  using R = typename C::real_type;
  auto const spin = clock_model::spin_vertex<R>(2, C::real(1) / 2, -C::real(1) / 10);
  R const K = 9 * potts_model::critical_coupling<R>(3, C::precision()) / 10;
  auto pieces = global_rule(4);
  pieces.update_piece_size = 3;
  std::vector<flow_case<R>> const cases{
      {"clock q=3", clock_model::block_vertex<R>(3, C::real(3) / 4), pairs_rule(4), 3},
      {"XY window 2", xy_model::block_vertex<R>(C::real(11) / 10, 2), pairs_rule(9), 2},
      {"no symmetry", with_empty_symmetry(spin), global_rule(4), 3},
      {"no symmetry, in pieces", with_empty_symmetry(spin), pieces, 3},
      // In the charge basis the states of the charges 1 and 2 are tied, and a tie is kept together.
      {"no symmetry, tied states", with_empty_symmetry(potts_model::charge_vertex<R>(3, K)), global_rule(2), 2, true}};
  for (auto const& [name, unit, rule, rounds, keeps_past_the_total] : cases)
  {
    SCOPED_TRACE(name);
    auto const [record, tensor, steps] = saved_flow(unit, every_move(rule), rounds);
    ASSERT_EQ(steps.size(), 2 * static_cast<std::size_t>(rounds));
    for (std::size_t i = 0; i < steps.size(); ++i)
    {
      EXPECT_EQ(steps[i].along, i % 2 == 0 ? hotrg::axis::y : hotrg::axis::x);
      EXPECT_EQ(steps[i].update_piece_size, rule.update_piece_size);
    }
    if (keeps_past_the_total)
    {
      ASSERT_TRUE(std::ranges::any_of(steps, [&](auto const& step) {
        return step.isometry.domain().template space<0>().total_dim() > rule.total;
      }));
    }

    auto state = hotrg::start(unit);
    expect_equal(R(unit.log_prefactor + math::log(state.initial_norm)), record.initial_log_scale);
    for (auto const& step : steps)
      hotrg::advance(state, step);
    ASSERT_GT(tensor.stored_block_count(), 0u);
    // Measured, in epsilon: 0 for every vertex, float and double.
    expect_error_at_most(largest_difference(state.pure, tensor), C::real(0), R(8 * C::epsilon()));
  }
}

TYPED_TEST(AbelianHotrgReplay, VertexAsImpurityHasExpectationOne)
{
  using C = TypeParam;
  using R = typename C::real_type;
  auto const unit = small_vertex<C>();
  auto const steps = saved_flow(unit, every_move(pairs_rule(2)), 3).steps;
  ASSERT_EQ(steps.size(), 6u);
  auto tripled = unit.tensor;
  uni20::scale(tripled, C::real(3));
  std::vector<hotrg::site_tensor<R>> const impurities{unit.tensor, tripled};

  // Measured, in epsilon, float and double, with the steps and without: 0 for the vertex, 2.0 for three times
  // the vertex.
  auto expect_one_and_three = [](hotrg::carried<R> const& state) {
    expect_error_at_most(hotrg::expectation(state, 0), C::real(1), R(16 * C::epsilon()));
    expect_error_at_most(hotrg::expectation(state, 1), C::real(3), R(3 * 16 * C::epsilon()));
  };
  expect_one_and_three(hotrg::replay(unit, steps, impurities));
  expect_one_and_three(hotrg::replay(unit, {}, impurities));
}

// An impurity may store no block at all.
TYPED_TEST(AbelianHotrgReplay, EmptyImpurityHasExpectationZero)
{
  using C = TypeParam;
  using R = typename C::real_type;
  auto const unit = small_vertex<C>();
  auto const steps = saved_flow(unit, every_move(pairs_rule(2)), 3).steps;
  ASSERT_EQ(steps.size(), 6u);
  hotrg::site_tensor<R> const empty(unit.tensor.symmetry(), unit.tensor.codomain(), unit.tensor.domain(),
                                    std::vector<BlockKey<4>>{}, C::precision());
  ASSERT_EQ(empty.stored_block_count(), 0u);
  expect_equal(hotrg::expectation(hotrg::replay(unit, steps, {empty}), 0), C::real(0));
  expect_equal(hotrg::expectation(hotrg::replay(unit, {}, {empty}), 0), C::real(0));
}

TYPED_TEST(AbelianHotrgReplay, AdvanceInStepEqualsReplayLater)
{
  using C = TypeParam;
  using R = typename C::real_type;
  auto const unit = small_vertex<C>();
  // The vertex with the sign of every block of odd upper charge reversed.
  auto odd = unit.tensor;
  auto const up = charge_labels::charges_of(odd.domain().template space<0>());
  for_each_element(odd, [&](auto const& key, R& value) {
    if (up[key.coordinate(2)] % 2 != 0) value = -value;
  });
  ASSERT_FALSE(same_tensor(odd, unit.tensor));

  std::vector<hotrg::saved_step<R>> steps;
  auto state = hotrg::start(unit, {odd});
  auto t = unit.tensor;
  (void)hotrg::flow(t, unit.log_prefactor, every_move(pairs_rule(2)), 3, nullptr,
                    [&](hotrg::axis along, hotrg::step_result<R> const& step, R const& norm) {
                      steps.push_back({along, step.isometry, norm});
                      hotrg::advance(state, {along, step.isometry, norm});
                    });
  ASSERT_EQ(steps.size(), 6u);
  // The pure tensor carried in step is the one the flow leaves.  Measured, in epsilon: 0, float and double.
  expect_error_at_most(largest_difference(state.pure, t), C::real(0), R(8 * C::epsilon()));

  auto const later = hotrg::replay(unit, steps, {odd});
  ASSERT_EQ(state.impurities.size(), 1u);
  ASSERT_EQ(later.impurities.size(), 1u);
  // The same operations on the same numbers: exact equality.
  EXPECT_TRUE(same_tensor(state.impurities[0], later.impurities[0]));
  EXPECT_TRUE(uni20::norm_host(state.impurities[0]) > 0);
}

// One step of the carry against the two placements of the impurity written out, for an impurity on
// which they differ.
TYPED_TEST(AbelianHotrgReplay, AdvanceAveragesTheTwoPlacements)
{
  using C = TypeParam;
  using R = typename C::real_type;
  auto const unit = clock_model::block_vertex<R>(3, C::real(3) / 4);
  auto const [record, tensor, steps] = saved_flow(unit, every_move(pairs_rule(4)), 1);
  ASSERT_EQ(steps.size(), 2u);
  // Both cuts truncate the 9 states of the doubled bond.
  ASSERT_LT(record.cut_y[0].bond(), 9u);
  ASSERT_LT(record.cut_x[0].bond(), 9u);
  // The vertex times a different factor for each leg and each charge of it: no reflection symmetry.
  auto lopsided = unit.tensor;
  for_each_element(lopsided, [](auto const& key, R& value) {
    value *= C::real(static_cast<int>(1 + key.coordinate(0) + 2 * key.coordinate(1) + 3 * key.coordinate(2) +
                                      5 * key.coordinate(3))) /
             8;
  });

  auto state = hotrg::start(unit, {lopsided});
  for (auto const& step : steps)
  {
    bool const along_y = step.along == hotrg::axis::y;
    SCOPED_TRACE(along_y ? "y" : "x");
    // The first site is above the second in a y step and to the right of it in an x step.
    auto const place = [&](hotrg::site_tensor<R> const& first,
                           hotrg::site_tensor<R> const& second) -> hotrg::site_tensor<R> {
      if (along_y) return hotrg::apply_isometry(first, second, step.isometry);
      return hotrg::exchange_axes(
          hotrg::apply_isometry(hotrg::exchange_axes(first), hotrg::exchange_axes(second), step.isometry));
    };
    auto in_first = place(state.impurities[0], state.pure);
    auto in_second = place(state.pure, state.impurities[0]);
    auto average = uni20::add(in_first, in_second);
    auto const divide = [](hotrg::site_tensor<R>& t, R const& by) {
      for_each_element(t, [&](auto const&, R& value) { value /= by; });
    };
    divide(average, R(2 * step.norm));
    divide(in_first, step.norm);
    divide(in_second, step.norm);

    hotrg::advance(state, step);
    auto const& carried = state.impurities[0];
    // Measured, float and double: 0.13 epsilon in y and in x.  Either placement alone is off by 0.098 in y and
    // 0.049 in x, which are absolute and not in epsilon.
    R const bound = 8 * C::epsilon();
    expect_error_at_most(largest_difference(carried, average), C::real(0), bound);
    EXPECT_TRUE(largest_difference(carried, in_first) > bound);
    EXPECT_TRUE(largest_difference(carried, in_second) > bound);
  }
}

// The flow, the step observer and the replay with parallel packed blocks against the serial ones.
TYPED_TEST(AbelianHotrgReplay, ParallelStorageCarriesTheSame)
{
  using C = TypeParam;
  using R = typename C::real_type;
  auto const run = []<class Storage>(Storage) -> std::pair<R, R> {
    R const K = C::real(3) / 4;
    auto const unit = clock_model::block_vertex<R, Storage>(3, K);
    auto const [record, tensor, steps] = saved_flow(unit, every_move(pairs_rule(4)), 2);
    auto const state = hotrg::replay(unit, steps, {clock_model::block_energy<R, Storage>(3, K)});
    return {record.lnz.back(), hotrg::expectation(state, 0)};
  };
  auto const [serial_lnz, serial_u] = run(PackedSparseBlockStorage<>{});
  auto const [parallel_lnz, parallel_u] = run(ParallelPackedSparseBlockStorage<>{});
  // Measured, in epsilon: 0 for both quantities, float and double.
  R const bound = 8 * C::epsilon();
  expect_quantity_near("ln Z / N", parallel_lnz, serial_lnz, bound);
  expect_quantity_near("u", parallel_u, serial_u, bound);
}

TYPED_TEST(AbelianHotrgReplay, ReplayRefusesBadInput)
{
  using C = TypeParam;
  using R = typename C::real_type;
  auto const unit = small_vertex<C>();
  auto const three_states = clock_model::block_vertex<R>(3, C::real(3) / 4);
  R const infinite = uni20::numeric_limits<R>::infinity(C::precision());
  R const nan = uni20::numeric_limits<R>::quiet_NaN(C::precision());

  // An impurity of another symmetry, and two of the same symmetry with a wider horizontal or vertical bond.
  EXPECT_THROW((void)hotrg::start(unit, {three_states.tensor}), std::invalid_argument);
  auto const wider = hotrg::step_y(unit.tensor, hotrg::cut_rule{}).tensor;
  EXPECT_THROW((void)hotrg::start(unit, {unit.tensor, wider}), std::invalid_argument);
  auto const taller = hotrg::step_x(unit.tensor, hotrg::cut_rule{}).tensor;
  EXPECT_THROW((void)hotrg::start(unit, {taller}), std::invalid_argument);
  // The vertex built again with a given label on its upper leg.
  auto const with_upper_label = [&t = unit.tensor](std::string const& label) {
    auto const& up = t.domain().template space<0>();
    hotrg::site_tensor<R> out(t.symmetry(), t.codomain(),
                              Domain{BlockSpace(up.symmetry(), up.sectors(), label), t.domain().template space<1>()},
                              std::vector<BlockKey<4>>(t.stored_keys().begin(), t.stored_keys().end()), C::precision());
    for (auto const& key : t.stored_keys())
      out.block(key)[0, 0, 0, 0] = t.block(key)[0, 0, 0, 0];
    return out;
  };
  EXPECT_NO_THROW((void)hotrg::start(unit, {with_upper_label("y")}));
  EXPECT_THROW((void)hotrg::start(unit, {with_upper_label("z")}), std::invalid_argument);
  auto zero = unit;
  uni20::scale(zero.tensor, C::real(0));
  EXPECT_THROW((void)hotrg::start(zero), std::invalid_argument);
  for (R const& value : {nan, infinite})
  {
    auto undefined = unit;
    undefined.tensor.block(undefined.tensor.stored_keys().back())[0, 0, 0, 0] = value;
    EXPECT_THROW((void)hotrg::start(undefined), std::invalid_argument);
  }

  // A step that is refused leaves the state as it was.
  auto const expect_refused = [](hotrg::carried<R> state, hotrg::saved_step<R> const& step) {
    auto const before = state;
    ASSERT_GT(before.pure.stored_block_count(), 0u);
    ASSERT_FALSE(before.impurities.empty());
    for (auto const& impurity : before.impurities)
      ASSERT_GT(impurity.stored_block_count(), 0u);
    EXPECT_THROW(hotrg::advance(state, step), std::invalid_argument);
    EXPECT_TRUE(same_tensor(state.pure, before.pure));
    ASSERT_EQ(state.impurities.size(), before.impurities.size());
    for (std::size_t i = 0; i < before.impurities.size(); ++i)
      EXPECT_TRUE(same_tensor(state.impurities[i], before.impurities[i])) << "impurity " << i;
  };
  auto const state = hotrg::start(unit, {unit.tensor});
  auto const steps = saved_flow(unit, every_move(hotrg::cut_rule{}), 2).steps;
  ASSERT_EQ(steps.size(), 4u);
  for (R const& norm : {C::real(0), C::real(-1), nan, infinite})
  {
    SCOPED_TRACE("norm " + format_scalar(norm));
    auto step = steps[0];
    step.norm = norm;
    expect_refused(state, step);
  }
  {
    SCOPED_TRACE("a step of another symmetry");
    expect_refused(hotrg::start(three_states, {three_states.tensor}), steps[0]);
  }
  {
    SCOPED_TRACE("a step of the second round");
    expect_refused(state, steps[2]);
  }
  {
    SCOPED_TRACE("a step that fits the first impurity and not the second");
    auto fitting = state;
    EXPECT_NO_THROW(hotrg::advance(fitting, steps[0]));
    auto second_unfit = state;
    second_unfit.impurities.push_back(wider);
    expect_refused(second_unfit, steps[0]);
  }

  EXPECT_THROW((void)hotrg::expectation(state, 1), std::invalid_argument);
  for (R const& factor : {C::real(0), nan, infinite})
  {
    auto scaled = state;
    uni20::scale(scaled.pure, factor);
    EXPECT_THROW((void)hotrg::expectation(scaled, 0), std::invalid_argument);
  }
  {
    SCOPED_TRACE("a pure trace that is subnormal and not zero");
    auto scaled = state;
    uni20::scale(scaled.pure, R(numeric_limits<R>::min() / 16));
    R const pure = hotrg::torus_trace(scaled.pure);
    ASSERT_TRUE(pure != 0 && math::abs(pure) < numeric_limits<R>::min()) << format_scalar(pure);
    EXPECT_THROW((void)hotrg::expectation(scaled, 0), std::invalid_argument);
  }
  {
    SCOPED_TRACE("two finite traces whose quotient overflows");
    auto scaled = state;
    uni20::scale(scaled.impurities[0], R(numeric_limits<R>::max() / 4));
    uni20::scale(scaled.pure, R(C::real(1) / 64));
    ASSERT_TRUE(math::isfinite(hotrg::torus_trace(scaled.impurities[0])));
    R const pure = hotrg::torus_trace(scaled.pure);
    ASSERT_TRUE(math::isfinite(pure) && math::abs(pure) >= numeric_limits<R>::min()) << format_scalar(pure);
    EXPECT_THROW((void)hotrg::expectation(scaled, 0), std::invalid_argument);
  }
}

// Whether a cut of the flow discards a state.
template <class R> bool truncates(hotrg::flow_record<R> const& record)
{
  auto const discards = [](hotrg::cut_record<R> const& cut) {
    idx states = 0;
    for (auto const& [q, values] : cut.spectrum)
      states += values.size();
    return cut.bond() < states;
  };
  return std::ranges::any_of(record.cut_y, discards) || std::ranges::any_of(record.cut_x, discards);
}

// Without truncation the flow is the partition function of the torus, and the carried energy is its average.
TYPED_TEST(AbelianHotrgReplay, ExactToriAtZeroField)
{
  using C = TypeParam;
  using R = typename C::real_type;
  auto const check = [](model which, int q, R const& K, int rounds) {
    field_point<R> const at{which, q, K, C::real(0)};
    SCOPED_TRACE(trace_name(at) + " rounds " + std::to_string(rounds));
    auto const unit = block_vertex_of(which, q, K);
    auto const [record, tensor, steps] = saved_flow(unit, every_move(hotrg::cut_rule{}), rounds);
    ASSERT_EQ(record.lnz.size(), static_cast<std::size_t>(rounds));
    ASSERT_FALSE(truncates(record));
    R const u = hotrg::expectation(hotrg::replay(unit, steps, {block_energy_of(which, q, K)}), 0);

    auto const expected = enumerate_torus<C>(at, 1 << rounds);
    // Measured, in epsilon, over these cases: ln Z / N 1.5 (float32) and 1.0 (float64), u 4.0 and 7.0.
    expect_quantity_near("ln Z / N", record.lnz.back(), expected.lnz, R(64 * C::epsilon()));
    expect_quantity_near("u", u, expected.u, R(256 * C::epsilon()));
  };
  check(model::clock, 2, C::real(9) / 20, 1);
  // Bond 16 is not light in a multiprecision scalar.
  if constexpr (C::digits() <= 53) check(model::clock, 2, C::real(9) / 20, 2);
  check(model::clock, 3, C::real(3) / 4, 1);
  check(model::potts, 3, C::real(1), 1);
}

enum class basis
{
  spin,
  charge
};

// The vertex of a model in a field, without symmetry, in one of the two bases.  In the charge basis it is not
// symmetric under the exchanges of its legs.
template <class R> hotrg::scaled_vertex<R> vertex_in_field(field_point<R> const& at, basis in)
{
  auto const& [which, q, K, h] = at;
  if (which == model::potts)
    return with_empty_symmetry(in == basis::spin ? potts_model::spin_vertex<R>(q, K, h)
                                                 : potts_model::charge_vertex<R>(q, K, h));
  return with_empty_symmetry(in == basis::spin ? clock_model::spin_vertex<R>(q, K, h)
                                               : clock_model::charge_vertex<R>(q, K, h));
}

// The impurities of m and of u, in this order.
template <class R> std::vector<hotrg::site_tensor<R>> impurities_in_field(field_point<R> const& at, basis in)
{
  auto const& [which, q, K, h] = at;
  bool const potts = which == model::potts, spin = in == basis::spin;
  auto const m =
      potts ? (spin ? potts_model::spin_magnetization<R>(q, K, h) : potts_model::charge_magnetization<R>(q, K, h))
            : (spin ? clock_model::spin_magnetization<R>(q, K, h) : clock_model::charge_magnetization<R>(q, K, h));
  auto const u = potts ? (spin ? potts_model::spin_energy<R>(q, K, h) : potts_model::charge_energy<R>(q, K, h))
                       : (spin ? clock_model::spin_energy<R>(q, K, h) : clock_model::charge_energy<R>(q, K, h));
  return {with_empty_symmetry(m, precision_of(K)), with_empty_symmetry(u, precision_of(K))};
}

// The spin-basis impurity of c(s), what the field multiplies.
template <class R> hotrg::site_tensor<R> coupling_impurity(field_point<R> const& at)
{
  auto const& [which, q, K, h] = at;
  bool const potts = which == model::potts;
  auto const p = precision_of(K);
  auto const c = potts ? potts_model::field_coupling<R>(q, p) : clock_model::field_coupling<R>(q, p);
  auto const lambda = potts ? potts_model::bond_weights<R>(q, K) : clock_model::bond_weights<R>(q, K);
  return with_empty_symmetry(zn_vertex::spin_site_impurity<R>(q, lambda, c, c, K, h), p);
}

template <class R> struct measured_flow
{
    hotrg::flow_record<R> record;
    observables<R> values;
};

// A flow of the vertex in the field, and m and u carried through its steps.
template <class R>
measured_flow<R> measure_flow(field_point<R> const& at, basis in, hotrg::cut_rule const& rule, int rounds)
{
  auto const unit = vertex_in_field(at, in);
  auto const [record, tensor, steps] = saved_flow(unit, every_move(rule), rounds);
  auto const state = hotrg::replay(unit, steps, impurities_in_field(at, in));
  return {record, {record.lnz.back(), hotrg::expectation(state, 0), hotrg::expectation(state, 1)}};
}

// Whether a cut of the flow discards a state of positive weight.  A rule without a total still drops a state
// whose eigenvalue of the Gram is exactly zero, as the SVD of the cut leaves some in float32 in the charge
// basis at K = 20.
template <class R> bool discards_weight(hotrg::flow_record<R> const& record)
{
  auto const discards = [](hotrg::cut_record<R> const& cut) {
    return std::ranges::any_of(cut.spectrum, [&](auto const& sector) {
      auto const& [q, values] = sector; // in descending order
      auto const found = cut.kept.find(q);
      idx const kept = found == cut.kept.end() ? 0 : found->second;
      return kept < values.size() && values[kept] > R(0);
    });
  };
  return std::ranges::any_of(record.cut_y, discards) || std::ranges::any_of(record.cut_x, discards);
}

// Without truncation the flow is the partition function of the torus, and the carried impurities give its
// averages.
TYPED_TEST(AbelianHotrgReplay, ExactToriWithAField)
{
  using C = TypeParam;
  using R = typename C::real_type;
  auto const clock = model::clock, potts = model::potts;
  auto const check = [](field_point<R> const& at, int rounds, auto const& bound_for) {
    auto const expected = enumerate_torus<C>(at, 1 << rounds);
    ASSERT_TRUE(math::isfinite(expected.lnz) && math::isfinite(expected.m) && math::isfinite(expected.u));
    for (basis const in : {basis::spin, basis::charge})
    {
      SCOPED_TRACE(trace_name(at) + (in == basis::spin ? " spin" : " charge") + " rounds " + std::to_string(rounds));
      auto const [record, values] = measure_flow(at, in, hotrg::cut_rule{}, rounds);
      ASSERT_FALSE(discards_weight(record));
      expect_observables_near(values, expected, bound_for(expected));
    }
  };

  R const eps = C::epsilon();
  // Measured, in epsilon, over these cases and both bases, for quantities of order one, the largest over
  // Linux x86-64 and macOS arm64 (float128 on Linux only):
  //   float32:   ln Z / N 4.0;  m 12;   u 12
  //   float64:   ln Z / N 4.0;  m 11;   u 12
  //   float128:  ln Z / N 2.0;  m 4.8;  u 7.0
  auto const absolute = [&](observables<R> const&) -> observables<R> {
    return {R(64 * eps), R(64 * eps), R(256 * eps)};
  };
  std::vector<field_point<R>> const ising{{clock, 2, C::real(9) / 20, C::real(1) / 10},
                                          {clock, 2, C::real(9) / 20, C::real(-1) / 10}};
  for (auto const& at : ising)
  {
    check(at, 1, absolute);
    // Bond 16 is not light in a multiprecision scalar.
    if constexpr (C::digits() <= 53) check(at, 2, absolute);
  }
  for (auto const& at : std::vector<field_point<R>>{{clock, 3, C::real(3) / 4, C::real(1) / 5},
                                                    {clock, 3, C::real(3) / 4, C::real(-3) / 10},
                                                    {potts, 3, C::real(1), C::real(1) / 10},
                                                    {potts, 3, C::real(1), C::real(-1) / 5}})
    check(at, 1, absolute);

  auto const relative = [](R const& lnz, R const& m, R const& u) {
    return [=](observables<R> const& expected) -> observables<R> {
      return {lnz * math::abs(expected.lnz), m * math::abs(expected.m), u * math::abs(expected.u)};
    };
  };
  // Measured, in epsilon, relative to the exact value, over both bases and the same systems:
  //   float32:   ln Z / N 0;    m 1.0;  u 1.8
  //   float64:   ln Z / N 0.7;  m 3.0;  u 0.9
  //   float128:  ln Z / N 0;    m 0.5;  u 1.8
  check({clock, 3, C::real(20), C::real(1) / 5}, 1, relative(R(16 * eps), R(64 * eps), R(64 * eps)));
  // Measured the same way:
  //   float32:   ln Z / N 2.7;  m 610;  u 284
  //   float64:   ln Z / N 3.6;  m 455;  u 601
  //   float128:  ln Z / N 1.8;  m 534;  u 152
  // The exact m = 0.0010 and u = -0.020 are what is left of terms of order one that cancel, so rounding errors
  // of 0.6 and 12 epsilon in the sums are this large relative to them.
  check({clock, 3, C::real(1) / 100, C::real(1) / 5}, 1, relative(R(32 * eps), R(8192 * eps), R(8192 * eps)));
}

// With the steps held fixed the truncated ln Z / N is a function of the vertex alone,
//   F(K) = ln of the prefactor and of the initial norm of the vertex + ln tTr(replayed vertex) / N + a constant,
// and the carried energy is its exact derivative: dF/dK = -u.  At float32 the error of the quotient can hide
// a small error of the carry; the sharp check at that precision is AdvanceAveragesTheTwoPlacements.
TYPED_TEST(AbelianHotrgReplay, FrozenIsometryDerivative)
{
  using C = TypeParam;
  using R = typename C::real_type;
  int const rounds = 3;
  R const N = C::real(1 << (2 * rounds));
  auto const check = [&](model which, int q, R const& K, idx bond) {
    SCOPED_TRACE(trace_name(field_point<R>{which, q, K, C::real(0)}));
    auto const unit = block_vertex_of(which, q, K);
    auto const [record, tensor, steps] = saved_flow(unit, every_move(pairs_rule(bond)), rounds);
    ASSERT_TRUE(truncates(record));
    auto const F = [&](R const& near) -> R {
      auto const vertex = block_vertex_of(which, q, near);
      auto const state = hotrg::replay(vertex, steps);
      return vertex.log_prefactor + math::log(state.initial_norm) + math::log(hotrg::torus_trace(state.pure)) / N;
    };
    auto const at_K = hotrg::replay(unit, steps, {block_energy_of(which, q, K)});
    // Measured, E(d) / d^2: clock 1.38 (float32) and 1.28 (float64), Potts 0.70 and 0.72; against 2.  This is
    // the truncation error of the quotient, one sixth of the third derivative of F, and not a rounding error,
    // so the bound keeps less than a factor of two.  E(d) / E(d / 2): 3.9 to 4.2 (float32), 4.0 (float64).
    expect_central_difference<C>(F, K, R(-hotrg::expectation(at_K, 0)), C::real(2));
  };
  check(model::clock, 3, C::real(3) / 4, 4);
  check(model::potts, 3, C::real(1), 5);
}

struct truncated_flow_size
{
    idx D;
    int rounds;
};

// The same in a field, with F a function of h and of K: dF/dh = K <c> and dF/dK = -u.  A site carried in one
// place only, or with a wrong weight, breaks this at the size of the truncation error.  At float32 the error of
// the quotient hides most of that: with one place only, the Potts model in h alone fails.  The sharp check at
// that precision is AdvanceAveragesTheTwoPlacements.
TYPED_TEST(AbelianHotrgReplay, FrozenIsometryDerivativeWithAField)
{
  using C = TypeParam;
  using R = typename C::real_type;
  std::vector<std::pair<field_point<R>, truncated_flow_size>> const cases{
      {{model::clock, 3, C::real(3) / 4, C::real(1) / 5}, {4, 3}},
      {{model::potts, 3, C::real(1), C::real(1) / 10}, {5, 3}}};
  for (auto const& [at, size] : cases)
  {
    SCOPED_TRACE(trace_name(at));
    auto const unit = vertex_in_field(at, basis::spin);
    auto const [record, tensor, steps] = saved_flow(unit, every_move(global_rule(size.D)), size.rounds);
    ASSERT_TRUE(truncates(record));
    R const N = C::real(1 << (2 * size.rounds));
    auto const F = [&](field_point<R> const& near) -> R {
      auto const vertex = vertex_in_field(near, basis::spin);
      auto const state = hotrg::replay(vertex, steps);
      return vertex.log_prefactor + math::log(state.initial_norm) + math::log(hotrg::torus_trace(state.pure)) / N;
    };
    // Measured, E(d) / d^2 in h and in K: clock 0.022 and 0.60 (float32), 0.021 and 0.59 (float64); Potts
    // 0.47 and 0.79 (float32), 0.41 and 0.78 (float64); against 2.  This is the truncation error of the
    // quotient, one sixth of the third derivative of F, and not a rounding error, so the bound keeps a
    // factor of two only.  E(d) / E(d / 2): 4.0 to 4.5 (float32), 4.0 (float64).
    auto impurities = impurities_in_field(at, basis::spin);
    impurities.push_back(coupling_impurity(at));
    auto const state = hotrg::replay(unit, steps, std::move(impurities));
    // The Potts order parameter is m = (q <delta(s, 0)> - 1) / (q - 1) of the same state, truncated or not.
    // Measured, in epsilon: 0.5 (float32) and 4.5 (float64), against 64.
    if (at.which == model::potts)
      expect_error_at_most(hotrg::expectation(state, 0),
                           R((at.q * hotrg::expectation(state, 2) - 1) / C::real(at.q - 1)), R(64 * C::epsilon()));
    {
      SCOPED_TRACE("in h");
      auto const along_h = [&](R const& h) { return F({at.which, at.q, at.K, h}); };
      expect_central_difference<C>(along_h, at.h, R(at.K * hotrg::expectation(state, 2)), C::real(2));
    }
    {
      SCOPED_TRACE("in K");
      auto const along_K = [&](R const& K) { return F({at.which, at.q, K, at.h}); };
      expect_central_difference<C>(along_K, at.K, R(-hotrg::expectation(state, 1)), C::real(2));
    }
  }
}

// The charge basis is a unitary transform of the spin basis, so a truncated flow keeps the same spaces.
TYPED_TEST(AbelianHotrgReplay, SpinAndChargeBasesAgreeWithAField)
{
  using C = TypeParam;
  using R = typename C::real_type;
  std::vector<std::pair<field_point<R>, truncated_flow_size>> const cases{
      {{model::clock, 3, C::real(3) / 4, C::real(1) / 5}, {4, 3}},
      {{model::potts, 3, C::real(1), C::real(1) / 10}, {5, 3}},
      {{model::clock, 5, C::real(11) / 10, C::real(3) / 20}, {7, 2}}};
  for (auto const& [at, size] : cases)
  {
    SCOPED_TRACE(trace_name(at));
    auto const spin = measure_flow(at, basis::spin, global_rule(size.D), size.rounds);
    auto const charge = measure_flow(at, basis::charge, global_rule(size.D), size.rounds);
    ASSERT_TRUE(truncates(spin.record));
    ASSERT_EQ(spin.record.cut_y.size(), charge.record.cut_y.size());
    for (std::size_t r = 0; r < spin.record.cut_y.size(); ++r)
    {
      EXPECT_EQ(spin.record.cut_y[r].bond(), charge.record.cut_y[r].bond()) << "y step of round " << r;
      EXPECT_EQ(spin.record.cut_x[r].bond(), charge.record.cut_x[r].bond()) << "x step of round " << r;
    }
    // Measured, in epsilon, over the three cases, the largest over Linux x86-64 and macOS arm64 (float128 on
    // Linux only):
    //   float32:   ln Z / N 4.0;  m 7.0;   u 12
    //   float64:   ln Z / N 5.0;  m 5.5;   u 12
    //   float128:  ln Z / N 4.0;  m 10.5;  u 6.0
    R const eps = C::epsilon();
    expect_observables_near(charge.values, spin.values, {R(64 * eps), R(128 * eps), R(128 * eps)});
  }
}

// Without symmetry the block engine against stored flows (hotrg_reference_values.hpp).  The field makes m
// nonzero.
TYPED_TEST(AbelianHotrgReplay, NoSymmetryMatchesTheStoredFlow)
{
  using C = TypeParam;
  using R = typename C::real_type;
  // What a flow reads after each round from the state its step observer carries.
  auto const read_into = [](std::vector<observables<R>>& values, auto const& state) {
    return [&](auto const& record, auto const&) {
      values.push_back({record.lnz.back(), expectation(state, 0), expectation(state, 1)});
    };
  };
  auto const check = [&](int q, R const& K, R const& h, idx bond, std::span<reference_round const> expected) {
    SCOPED_TRACE(trace_name(field_point<R>{model::clock, q, K, h}));
    auto const spin = clock_model::spin_vertex<R>(q, K, h);
    auto const magnetization = clock_model::spin_magnetization<R>(q, K, h);
    auto const energy = clock_model::spin_energy<R>(q, K, h);

    // The dense engine that computed the stored values takes its isometry from the other pair of legs.  Each
    // of these tensors is symmetric under every exchange of its legs, so it is the same under that exchange.
    auto const unit = with_empty_symmetry(spin);
    std::vector<observables<R>> actual;
    auto state = hotrg::start(
        unit, {with_empty_symmetry(magnetization, C::precision()), with_empty_symmetry(energy, C::precision())});
    auto t = unit.tensor;
    auto const record =
        hotrg::flow(t, unit.log_prefactor, every_move(global_rule(bond)), static_cast<int>(expected.size()),
                    read_into(actual, state), [&](hotrg::axis along, auto const& step, R const& norm) {
                      hotrg::advance(state, {along, step.isometry, norm});
                    });

    ASSERT_EQ(actual.size(), expected.size());
    // Without a gap at the cut, rounding decides which states are kept.  The flow at q = 2 and its gaps are those
    // of NoSymmetryMatchesTheStoredFlow in test_abelian_hotrg_labels.cpp.  The library ties two values
    // (spectral_clusters.hpp) if their gap is at most eps^(3/8) of the larger (2.5e-3 in float32, 1.3e-6 in
    // float64) or at most 32 eps of the largest value, but never if one is at most 32 eps of the largest.  Every
    // gap here is at least 0.055 of the smallest kept value, so only the 32 eps could tie, and only in float32.
    // In float32 eps of the largest value:
    // - q = 3, y cut of the third round: the smallest gap, 21 (2.5e-6 of the largest value, in float64 too), but the
    //   largest discarded value is 13: no tie.
    // - q = 3, x cut of the second round: the gap 33.7 is just over the 32, and the largest discarded value is
    //   67.  Rounding moves this gap by less than 0.001 (float32 against float64).
    // The asserted 1e-6 is 8.4 eps in float32, so it does not exclude a tie by itself.  A tie would change the
    // states kept, and the comparison with the stored flow would show that.
    R const no_tie = C::real(1) / 1000000;
    // Measured against the stored values, in epsilon, the largest over the rounds, each pair being q = 2 and q = 3:
    //   macOS arm64    float32:   ln Z / N 1.9, 3.0;  m 7.0, 6.5;    u 10, 28
    //   macOS arm64    float64:   ln Z / N 0.9, 2.5;  m 14.5, 25.5;  u 18, 12
    //   Linux x86-64   float32:   ln Z / N 1.9, 3.0;  m 8.0, 6.5;    u 18, 44
    //   Linux x86-64   float64:   ln Z / N 1.9, 3.0;  m 15.5, 21;    u 23, 24
    //   Linux x86-64   float128:  ln Z / N 1.9, 2.0;  m 18.5, 8.5;   u 15, 20
    R const lnz_bound = 32 * C::epsilon(), m_bound = 512 * C::epsilon(), u_bound = 1024 * C::epsilon();
    for (std::size_t r = 0; r < expected.size(); ++r)
    {
      SCOPED_TRACE("round " + std::to_string(r));
      ASSERT_GT(gap_over_largest(record.cut_y[r]), no_tie);
      ASSERT_GT(gap_over_largest(record.cut_x[r]), no_tie);
      EXPECT_EQ(record.cut_y[r].bond(), expected[r].kept_y);
      EXPECT_EQ(record.cut_x[r].bond(), expected[r].kept_x);
      R const lnz = parse_real<R>(expected[r].lnz);
      R const m = parse_real<R>(expected[r].m);
      R const u = parse_real<R>(expected[r].u);
      EXPECT_TRUE(relatively_near(actual[r].lnz, lnz, lnz_bound))
          << format_scalar(actual[r].lnz) << " against " << format_scalar(lnz);
      expect_quantity_near("m", actual[r].m, m, m_bound);
      expect_quantity_near("u", actual[r].u, u, u_bound);
    }
  };
  check(2, C::real(1) / 2, -C::real(1) / 10, 8, ising_in_field);
  check(3, C::real(9) / 10, C::real(1) / 5, 9, clock_three_in_field);
}
} // namespace
