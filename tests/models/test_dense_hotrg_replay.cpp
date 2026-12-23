#include "../../examples/models/dense_hotrg.hpp"
#include "../numerics/precision_cases.hpp"
#include <gtest/gtest.h>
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
} // namespace
