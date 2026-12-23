#include "../../examples/models/dense_hotrg.hpp"
#include "../../examples/models/dense_hotrg_replay.hpp"
#include "../numerics/precision_cases.hpp"
#include <algorithm>
#include <gtest/gtest.h>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
namespace hotrg = uni20::examples::dense_hotrg;
using namespace uni20;
using namespace uni20::test;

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
template <class C> class DenseHotrgReplay : public PrecisionTest<C> {};
TYPED_TEST_SUITE(DenseHotrgReplay, Cases);

// A small truncating flow: the charge-basis Ising vertex at K = 9/20, bond 2, 3 rounds.
TYPED_TEST(DenseHotrgReplay, StepObserverSeesEachHalfStepInOrder)
{
  using C = TypeParam;
  using R = typename C::real_type;
  auto const unit = hotrg::vertex<R>(hotrg::model::clock, 2, C::real(9) / 20);
  std::vector<std::string> events;
  std::vector<R> norms;
  auto const record = hotrg::flow(
      unit, 2, 3, [&](auto const&, auto const&) { events.push_back("round"); }, hotrg::cut_method::svd, {},
      linalg::ClusterMode::Keep,
      [&](hotrg::axis along, hotrg::step_result<R> const& step) {
        events.push_back(along == hotrg::axis::y ? "y" : "x");
        norms.push_back(step.norm);
        EXPECT_EQ(step.U.extent(0), step.U.extent(1));
        EXPECT_EQ(step.T.extent(along == hotrg::axis::y ? 1 : 0), step.U.extent(2));
      });
  EXPECT_EQ(events, (std::vector<std::string>{"y", "x", "round", "y", "x", "round", "y", "x", "round"}));
  ASSERT_EQ(norms.size(), 6u);
  for (std::size_t i = 0; i < 3; ++i)
  {
    expect_equal(math::log(norms[2 * i]), record.log_norm_y[i]);
    expect_equal(math::log(norms[2 * i + 1]), record.log_norm_x[i]);
  }
}

TYPED_TEST(DenseHotrgReplay, StepObserverLeavesTheFlowUnchanged)
{
  using C = TypeParam;
  using R = typename C::real_type;
  auto const unit = hotrg::vertex<R>(hotrg::model::clock, 2, C::real(9) / 20);
  auto const plain = hotrg::flow(unit, 2, 3);
  auto const observed = hotrg::flow(unit, 2, 3, nullptr, hotrg::cut_method::svd, {}, linalg::ClusterMode::Keep,
                                    [](hotrg::axis, hotrg::step_result<R> const&) {});
  auto expect_all_equal = [](std::vector<R> const& actual, std::vector<R> const& expected) {
    ASSERT_EQ(actual.size(), expected.size());
    for (std::size_t i = 0; i < actual.size(); ++i)
      expect_equal(actual[i], expected[i]);
  };
  EXPECT_EQ(observed.log2_width, plain.log2_width);
  expect_all_equal(observed.lnz, plain.lnz);
  expect_all_equal(observed.log_norm_y, plain.log_norm_y);
  expect_all_equal(observed.log_norm_x, plain.log_norm_x);
  expect_all_equal(observed.discarded_y, plain.discarded_y);
  expect_all_equal(observed.discarded_x, plain.discarded_x);
  expect_all_equal(observed.gap_y, plain.gap_y);
  expect_all_equal(observed.gap_x, plain.gap_x);
  expect_equal(observed.initial_log_scale, plain.initial_log_scale);
  expect_equal(observed.unit_lnz, plain.unit_lnz);
  auto const actual = observed.T0.storage();
  auto const expected = plain.T0.storage();
  ASSERT_EQ(actual.size(), expected.size());
  auto other = expected.begin();
  for (auto const& value : actual)
    expect_equal(value, *other++);
}

template <class R> struct saved_run
{
    hotrg::flow_record<R> record;
    std::vector<hotrg::saved_step<R>> steps;
};

template <class R> saved_run<R> saved_flow(hotrg::scaled_tensor<R> const& unit, std::size_t D, int rounds)
{
  std::vector<hotrg::saved_step<R>> steps;
  auto record = hotrg::flow(unit, D, rounds, nullptr, hotrg::cut_method::svd, {}, linalg::ClusterMode::Keep,
                            hotrg::step_saver<R>{&steps});
  return {std::move(record), std::move(steps)};
}

// Every element of `actual` against `expected`, within `bound`.
template <class R>
void expect_tensors_near(hotrg::tensor4<R> const& actual, hotrg::tensor4<R> const& expected, R const& bound)
{
  for (std::size_t axis = 0; axis < 4; ++axis)
    ASSERT_EQ(actual.extent(axis), expected.extent(axis));
  auto other = expected.storage().begin();
  for (auto const& value : actual.storage())
    expect_error_at_most(R(value), R(*other++), bound);
}

TYPED_TEST(DenseHotrgReplay, ReplayRebuildsTheFlowTensor)
{
  using C = TypeParam;
  using R = typename C::real_type;
  auto const unit = hotrg::vertex<R>(hotrg::model::clock, 2, C::real(9) / 20);
  auto const [record, steps] = saved_flow(unit, 2, 3);
  ASSERT_EQ(steps.size(), 6u);
  for (std::size_t i = 0; i < steps.size(); ++i)
    EXPECT_EQ(steps[i].along, i % 2 == 0 ? hotrg::axis::y : hotrg::axis::x);

  auto state = hotrg::start(unit);
  expect_equal(R(unit.log_scale + math::log(state.initial_norm)), record.initial_log_scale);
  // Measured, in epsilon, float and double: the largest entry differs from 1 by at most 0.5 over the steps,
  // and every element from the flow's by 0.
  R const bound = 8 * C::epsilon();
  for (auto const& step : steps)
  {
    hotrg::advance(state, step);
    expect_error_at_most(hotrg::max_element(state.pure), C::real(1), bound);
  }
  expect_tensors_near(state.pure, record.T0, bound);
}

TYPED_TEST(DenseHotrgReplay, ReplayKeepsABondLargerThanRequested)
{
  using C = TypeParam;
  using R = typename C::real_type;
  R const K = 9 * hotrg::critical_coupling<R>(hotrg::model::potts, 3, C::precision()) / 10;
  auto const unit = hotrg::vertex<R>(hotrg::model::potts, 3, K);
  auto const [record, steps] = saved_flow(unit, 2, 2);
  // The tied charges 1 and 2 are kept together, past the requested bond 2.
  ASSERT_TRUE(std::ranges::any_of(steps, [](auto const& step) { return step.U.extent(2) > 2; }));

  auto const state = hotrg::replay(unit, steps);
  // Measured, in epsilon: 0 for every element, float and double.
  expect_tensors_near(state.pure, record.T0, R(8 * C::epsilon()));
}

TYPED_TEST(DenseHotrgReplay, VertexAsImpurityHasExpectationOne)
{
  using C = TypeParam;
  using R = typename C::real_type;
  auto const unit = hotrg::vertex<R>(hotrg::model::clock, 2, C::real(9) / 20);
  auto const steps = saved_flow(unit, 2, 3).steps;
  ASSERT_EQ(steps.size(), 6u);
  auto tripled = unit.tensor;
  hotrg::scale(tripled, C::real(3));
  std::vector<hotrg::tensor4<R>> const impurities{unit.tensor, tripled};

  // Measured, in epsilon, relative to the expected value, float and double: 0 for the vertex, at most 1.34
  // for three times the vertex.
  auto expect_one_and_three = [](hotrg::carried<R> const& state) {
    expect_error_at_most(hotrg::expectation(state, 0), C::real(1), R(16 * C::epsilon()));
    expect_error_at_most(hotrg::expectation(state, 1), C::real(3), R(3 * 16 * C::epsilon()));
  };
  expect_one_and_three(hotrg::replay(unit, steps, impurities));
  expect_one_and_three(hotrg::replay(unit, {}, impurities));
}

TYPED_TEST(DenseHotrgReplay, AdvanceInStepEqualsReplayLater)
{
  using C = TypeParam;
  using R = typename C::real_type;
  auto const unit = hotrg::vertex<R>(hotrg::model::clock, 2, C::real(9) / 20);
  auto odd = unit.tensor;
  for (hotrg::idx l = 0; l < 2; ++l)
    for (hotrg::idx r = 0; r < 2; ++r)
      for (hotrg::idx d = 0; d < 2; ++d)
        odd[1, l, r, d] = -R(odd[1, l, r, d]);

  std::vector<hotrg::saved_step<R>> steps;
  auto state = hotrg::start(unit, {odd});
  std::size_t done = 0;
  auto const record = hotrg::flow(
      unit, 2, 3,
      [&](auto const&, auto const&) {
        EXPECT_EQ(steps.size(), done + 2);
        for (; done < steps.size(); ++done)
          hotrg::advance(state, steps[done]);
      },
      hotrg::cut_method::svd, {}, linalg::ClusterMode::Keep, hotrg::step_saver<R>{&steps});
  ASSERT_EQ(done, 6u);

  auto const later = hotrg::replay(unit, steps, {odd});
  ASSERT_EQ(state.impurities.size(), 1u);
  ASSERT_EQ(later.impurities.size(), 1u);
  // The same operations on the same numbers: exact equality.
  auto other = later.impurities[0].storage().begin();
  bool nonzero = false;
  for (auto const& value : state.impurities[0].storage())
  {
    expect_equal(R(value), R(*other++));
    nonzero = nonzero || R(value) != 0;
  }
  EXPECT_TRUE(nonzero);
}

TYPED_TEST(DenseHotrgReplay, ReplayRefusesBadInput)
{
  using C = TypeParam;
  using R = typename C::real_type;
  auto const unit = hotrg::vertex<R>(hotrg::model::clock, 2, C::real(9) / 20);
  hotrg::tensor4<R> const larger(3, 3, 3, 3, C::precision());
  EXPECT_THROW((void)hotrg::start(unit, {larger}), std::invalid_argument);
  hotrg::tensor4<R> const last_axis(2, 2, 2, 3, C::precision());
  EXPECT_THROW((void)hotrg::start(unit, {unit.tensor, last_axis}), std::invalid_argument);

  auto const steps = saved_flow(unit, 2, 1).steps;
  ASSERT_EQ(steps.size(), 2u);
  auto state = hotrg::start(unit, {unit.tensor});
  R const infinite = scalar_at_precision<R>(std::numeric_limits<double>::infinity(), C::precision());
  R const nan = scalar_at_precision<R>(std::numeric_limits<double>::quiet_NaN(), C::precision());
  for (R const& norm : {C::real(0), C::real(-1), nan, infinite})
  {
    auto step = steps[0];
    step.norm = norm;
    EXPECT_THROW(hotrg::advance(state, step), std::invalid_argument);
  }

  EXPECT_THROW((void)hotrg::expectation(state, 1), std::invalid_argument);
  for (auto& value : state.pure.storage())
    value = C::real(0);
  EXPECT_THROW((void)hotrg::expectation(state, 0), std::invalid_argument);
}
} // namespace
