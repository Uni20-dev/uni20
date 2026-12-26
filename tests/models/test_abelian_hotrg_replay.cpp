// The isometry of a half step of the block HOTRG engine, and the step observer of its flow.
#include "../../examples/models/abelian_hotrg.hpp"
#include "../../examples/models/clock_model.hpp"
#include "../numerics/precision_cases.hpp"
#include "hotrg_test_support.hpp"
#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace
{
using namespace uni20;
using namespace uni20::test;
using namespace uni20::test::hotrg_support;
namespace hotrg = uni20::examples::abelian_hotrg;
namespace clock_model = uni20::examples::clock_model;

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
  // Measured, in epsilon, the largest over both axes: float 3.0 (svd) and 2.0 (eigh, selected_eigh),
  // double 2.5 (svd) and 3.0 (eigh, selected_eigh).
  R const bound = 32 * C::epsilon();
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
} // namespace
