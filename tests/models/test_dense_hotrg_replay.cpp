#include "../../examples/models/clock_model.hpp"
#include "../../examples/models/dense_hotrg.hpp"
#include "../../examples/models/dense_hotrg_replay.hpp"
#include "../../examples/models/potts_model.hpp"
#include "../../examples/models/zn_vertex.hpp"
#include "../numerics/precision_cases.hpp"
#include <algorithm>
#include <cstddef>
#include <gtest/gtest.h>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace
{
namespace hotrg = uni20::examples::dense_hotrg;
namespace clock_model = uni20::examples::clock_model;
namespace potts_model = uni20::examples::potts_model;
namespace zn_vertex = uni20::examples::zn_vertex;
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
      [&](hotrg::axis along, auto& step) {
        static_assert(std::is_const_v<std::remove_reference_t<decltype(step)>>);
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
  R const infinite = scalar_at_precision<R>(std::numeric_limits<double>::infinity(), C::precision());
  R const nan = scalar_at_precision<R>(std::numeric_limits<double>::quiet_NaN(), C::precision());
  auto zero = unit;
  hotrg::scale(zero.tensor, C::real(0));
  EXPECT_THROW((void)hotrg::start(zero), std::invalid_argument);
  for (R const& value : {nan, infinite})
  {
    auto undefined = unit;
    undefined.tensor[1, 1, 1, 1] = value;
    EXPECT_THROW((void)hotrg::start(undefined), std::invalid_argument);
  }

  auto const steps = saved_flow(unit, 2, 1).steps;
  ASSERT_EQ(steps.size(), 2u);
  auto state = hotrg::start(unit, {unit.tensor});
  for (R const& norm : {C::real(0), C::real(-1), nan, infinite})
  {
    auto step = steps[0];
    step.norm = norm;
    EXPECT_THROW(hotrg::advance(state, step), std::invalid_argument);
  }

  EXPECT_THROW((void)hotrg::expectation(state, 1), std::invalid_argument);
  for (R const& bad : {C::real(0), nan, infinite})
  {
    for (auto& value : state.pure.storage())
      value = bad;
    EXPECT_THROW((void)hotrg::expectation(state, 0), std::invalid_argument);
  }
}

// A model in a field: K = J / T, and h in units of J.
template <class R> struct field_point
{
    hotrg::model which;
    int q;
    R K;
    R h;
};

template <class R> std::string trace_name(field_point<R> const& at)
{
  return std::string(at.which == hotrg::model::potts ? "potts" : "clock") + " q=" + std::to_string(at.q) +
         " K=" + format_scalar(at.K) + " h=" + format_scalar(at.h);
}

enum class basis
{
  spin,
  charge
};

template <class R> hotrg::scaled_tensor<R> vertex_of(field_point<R> const& at, basis in)
{
  auto const& [which, q, K, h] = at;
  if (which == hotrg::model::potts)
    return in == basis::spin ? potts_model::spin_vertex<R>(q, K, h) : potts_model::charge_vertex<R>(q, K, h);
  return in == basis::spin ? clock_model::spin_vertex<R>(q, K, h) : clock_model::charge_vertex<R>(q, K, h);
}

// The impurities of m and of u, in this order.
template <class R> std::vector<hotrg::tensor4<R>> impurities_of(field_point<R> const& at, basis in)
{
  auto const& [which, q, K, h] = at;
  if (which == hotrg::model::potts)
  {
    if (in == basis::spin) return {potts_model::spin_magnetization<R>(q, K, h), potts_model::spin_energy<R>(q, K, h)};
    return {potts_model::charge_magnetization<R>(q, K, h), potts_model::charge_energy<R>(q, K, h)};
  }
  if (in == basis::spin) return {clock_model::spin_magnetization<R>(q, K, h), clock_model::spin_energy<R>(q, K, h)};
  return {clock_model::charge_magnetization<R>(q, K, h), clock_model::charge_energy<R>(q, K, h)};
}

// The spin-basis impurity of c(s), what the field multiplies.
template <class R> hotrg::tensor4<R> coupling_impurity_of(field_point<R> const& at)
{
  auto const& [which, q, K, h] = at;
  bool const potts = which == hotrg::model::potts;
  auto const p = precision_of(K);
  auto const c = potts ? potts_model::field_coupling<R>(q, p) : clock_model::field_coupling<R>(q, p);
  auto const lambda = potts ? potts_model::bond_weights<R>(q, K) : clock_model::bond_weights<R>(q, K);
  return zn_vertex::spin_site_impurity<R>(q, lambda, c, c, K, h);
}

// ln Z / N, the order parameter m and the energy per site u in units of J.
template <class R> struct observables
{
    R lnz;
    R m;
    R u;
};

// A compensated sum.  A plain sum over the 65536 configurations of the 4 x 4 torus loses thousands of
// epsilon, more than the flow it is the reference for.
template <class R> struct compensated_sum
{
    R total;
    R excess; // what the additions so far put into `total` beyond the terms

    void add(R const& term)
    {
      R const corrected = term - excess;
      R const next = total + corrected;
      excess = (next - total) - corrected;
      total = next;
    }
};

// The sum over every configuration of the periodic L x L square, with two bonds per site:
//   -E / J = sum over bonds of e(s - s') + h sum over sites of c(s).
// e, c and the order parameter o are written from their definitions, not taken from the model modules.
template <class C, class R> observables<R> enumerate_torus(field_point<R> const& at, int L)
{
  auto const& [which, q, K, h] = at;
  std::vector<R> e, c, o;
  for (int s = 0; s < q; ++s)
  {
    if (which == hotrg::model::potts)
    {
      e.push_back(C::real(s == 0 ? 1 : 0));
      c.push_back(e.back());
      o.push_back(C::real(s == 0 ? q - 1 : -1) / C::real(q - 1));
    }
    else
    {
      e.push_back(math::cospi(C::real(2 * s) / C::real(q)));
      c.push_back(e.back());
      o.push_back(e.back());
    }
  }
  int const sites = L * L;
  std::vector<R> minus_energy, order;
  std::vector<int> spin(static_cast<std::size_t>(sites), 0);
  auto const spin_at = [&](int row, int column) { return spin[static_cast<std::size_t>((row % L) * L + column % L)]; };
  for (bool more = true; more;)
  {
    R bonds = C::real(0), field = C::real(0), moment = C::real(0);
    for (int row = 0; row < L; ++row)
      for (int column = 0; column < L; ++column)
      {
        int const s = spin_at(row, column);
        for (int const neighbour : {spin_at(row + 1, column), spin_at(row, column + 1)})
          bonds += e[static_cast<std::size_t>((s - neighbour + q) % q)];
        field += c[static_cast<std::size_t>(s)];
        moment += o[static_cast<std::size_t>(s)];
      }
    minus_energy.push_back(bonds + h * field);
    order.push_back(moment);
    // The next configuration, counting in base q.
    more = false;
    for (int& s : spin)
    {
      if (++s < q)
      {
        more = true;
        break;
      }
      s = 0;
    }
  }
  R const largest = *std::max_element(minus_energy.begin(), minus_energy.end());
  compensated_sum<R> Z{C::real(0), C::real(0)}, moment = Z, energy = Z;
  for (std::size_t i = 0; i < order.size(); ++i)
  {
    R const weight = math::exp(K * (minus_energy[i] - largest));
    Z.add(weight);
    moment.add(R(weight * order[i]));
    energy.add(R(-weight * minus_energy[i]));
  }
  R const N = C::real(sites);
  return {(K * largest + math::log(Z.total)) / N, moment.total / Z.total / N, energy.total / Z.total / N};
}

template <class R> struct measured_flow
{
    std::vector<hotrg::saved_step<R>> steps;
    observables<R> values;
};

// A flow of the vertex in the field, and m and u carried through its steps.
template <class R> measured_flow<R> measure_flow(field_point<R> const& at, basis in, std::size_t D, int rounds)
{
  auto const unit = vertex_of(at, in);
  auto run = saved_flow(unit, D, rounds);
  auto const state = hotrg::replay(unit, run.steps, impurities_of(at, in));
  return {std::move(run.steps), {run.record.lnz.back(), hotrg::expectation(state, 0), hotrg::expectation(state, 1)}};
}

// The size of the pair of legs a step fuses, and the bond it keeps of it.
template <class R> std::pair<hotrg::idx, hotrg::idx> fused_and_kept(hotrg::saved_step<R> const& step)
{
  return {step.U.extent(0) * step.U.extent(1), step.U.extent(2)};
}

template <class R> bool truncates(std::vector<hotrg::saved_step<R>> const& steps)
{
  return std::ranges::any_of(steps, [](auto const& step) {
    auto const [fused, kept] = fused_and_kept(step);
    return kept < fused;
  });
}

template <class R>
void expect_observables_near(observables<R> const& actual, observables<R> const& expected, observables<R> const& bound)
{
  {
    SCOPED_TRACE("ln Z / N");
    expect_error_at_most(actual.lnz, expected.lnz, bound.lnz);
  }
  {
    SCOPED_TRACE("m");
    expect_error_at_most(actual.m, expected.m, bound.m);
  }
  {
    SCOPED_TRACE("u");
    expect_error_at_most(actual.u, expected.u, bound.u);
  }
}

// Without truncation the flow is the partition function of the torus, and the carried impurities give its
// averages.
TYPED_TEST(DenseHotrgReplay, ExactToriWithAField)
{
  using C = TypeParam;
  using R = typename C::real_type;
  auto const clock = hotrg::model::clock, potts = hotrg::model::potts;
  auto const check = [](field_point<R> const& at, std::size_t D, int rounds, auto const& bound_for) {
    auto const expected = enumerate_torus<C>(at, 1 << rounds);
    ASSERT_TRUE(math::isfinite(expected.lnz) && math::isfinite(expected.m) && math::isfinite(expected.u));
    for (basis const in : {basis::spin, basis::charge})
    {
      SCOPED_TRACE(trace_name(at) + (in == basis::spin ? " spin" : " charge") + " rounds " + std::to_string(rounds));
      auto const [steps, values] = measure_flow(at, in, D, rounds);
      ASSERT_FALSE(truncates(steps));
      expect_observables_near(values, expected, bound_for(expected));
    }
  };

  R const eps = C::epsilon();
  // Measured, in epsilon, over these cases and both bases, for quantities of order one: ln Z / N 5.0
  // (float32) and 4.0 (float64), m 4.0 and 5.5, u 18 and 12.
  auto const absolute = [&](observables<R> const&) -> observables<R> {
    return {R(64 * eps), R(64 * eps), R(256 * eps)};
  };
  std::vector<field_point<R>> const ising{{clock, 2, C::real(9) / 20, C::real(1) / 10},
                                          {clock, 2, C::real(9) / 20, C::real(-1) / 10}};
  for (auto const& at : ising)
  {
    check(at, 4, 1, absolute);
    // Bond 16 is not light in a multiprecision scalar.
    if constexpr (C::digits() <= 53) check(at, 16, 2, absolute);
  }
  for (auto const& at : std::vector<field_point<R>>{{clock, 3, C::real(3) / 4, C::real(1) / 5},
                                                    {clock, 3, C::real(3) / 4, C::real(-3) / 10},
                                                    {potts, 3, C::real(1), C::real(1) / 10},
                                                    {potts, 3, C::real(1), C::real(-1) / 5}})
    check(at, 9, 1, absolute);

  auto const relative = [](R const& lnz, R const& m, R const& u) {
    return [=](observables<R> const& expected) -> observables<R> {
      return {lnz * math::abs(expected.lnz), m * math::abs(expected.m), u * math::abs(expected.u)};
    };
  };
  // Measured, in epsilon, relative to the exact value, on macOS arm64: ln Z / N 0 (float32) and 0.73
  // (float64), m 0 and 4.0, u 1.8 and 1.8.  The largest over every scalar on Linux x86-64: about 4.5 for m and u.
  check({clock, 3, C::real(20), C::real(1) / 5}, 9, 1, relative(R(16 * eps), R(64 * eps), R(64 * eps)));
  // Measured the same way, on macOS arm64: ln Z / N 0.91 (float32) and 1.8 (float64), m 481 and 459, u 297
  // and 599.  The largest over every scalar on Linux x86-64: ln Z / N 3.6, m about 635.  The exact m = 0.0010 and
  // u = -0.020 are what is left of terms of order one that cancel, so rounding errors of 0.5 and 12 epsilon
  // in the sums are this large relative to them.
  check({clock, 3, C::real(1) / 100, C::real(1) / 5}, 9, 1, relative(R(32 * eps), R(8192 * eps), R(8192 * eps)));
}

// The central-difference rule of test_model_vertices.cpp for a number, S = max(1, |f(x)|).
template <class C, class R, class F>
void expect_central_difference(F const& f, R const& x, R const& analytic, R const& factor)
{
  auto const error = [&](R const& d) { return R(math::abs((f(R(x + d)) - f(R(x - d))) / (2 * d) - analytic)); };
  R const d = math::pow(C::epsilon(), C::real(1) / C::real(6));
  R const full = error(d), half = error(d / 2);
  R const size = std::max(C::real(1), R(math::abs(f(x))));
  R const floor = 64 * C::epsilon() * size / d;
  EXPECT_TRUE(math::isfinite(full) && math::isfinite(half));
  EXPECT_TRUE(full <= factor * d * d) << format_scalar(full) << " at step " << format_scalar(d);
  EXPECT_TRUE(half <= full / 3 || full < floor)
      << format_scalar(half) << " after " << format_scalar(full) << ", rounding floor " << format_scalar(floor);
}

struct truncated_flow_size
{
    std::size_t D;
    int rounds;
};

// With the steps held fixed the truncated ln Z / N is a function of the vertex alone,
//   F(X) = ln of the prefactor and of the initial norm of X + ln tTr(replayed X) / N + a constant,
// and the carried impurities are its exact derivatives: dF/dh = K <c> and dF/dK = -u.  A site carried in
// one place only, or with a wrong weight, breaks this at the size of the truncation error.  At float32 the
// error of the quotient hides most of that: with one place only, the Potts model in h alone fails.  The sharp
// check at that precision is AdvanceAveragesTheTwoPlacements.
TYPED_TEST(DenseHotrgReplay, FrozenIsometryDerivative)
{
  using C = TypeParam;
  using R = typename C::real_type;
  std::vector<std::pair<field_point<R>, truncated_flow_size>> const cases{
      {{hotrg::model::clock, 3, C::real(3) / 4, C::real(1) / 5}, {4, 3}},
      {{hotrg::model::potts, 3, C::real(1), C::real(1) / 10}, {5, 3}}};
  for (auto const& [at, size] : cases)
  {
    SCOPED_TRACE(trace_name(at));
    auto const unit = vertex_of(at, basis::spin);
    auto const steps = saved_flow(unit, size.D, size.rounds).steps;
    ASSERT_TRUE(truncates(steps));
    R const N = C::real(1 << (2 * size.rounds));
    auto const F = [&](field_point<R> const& near) -> R {
      auto const vertex = vertex_of(near, basis::spin);
      auto const state = hotrg::replay(vertex, steps);
      return vertex.log_scale + math::log(state.initial_norm) + math::log(hotrg::torus_trace(state.pure)) / N;
    };
    // Measured, E(d) / d^2 in h and in K: clock 0.022 and 0.60 (float32), 0.021 and 0.59 (float64); Potts
    // 0.47 and 0.79 (float32), 0.41 and 0.78 (float64); against 2.  This is the truncation error of the
    // quotient, one sixth of the third derivative of F, and not a rounding error, so the bound keeps a
    // factor of two only.  E(d) / E(d / 2): 3.9 to 4.5 (float32), 4.0 (float64).
    auto impurities = impurities_of(at, basis::spin);
    impurities.push_back(coupling_impurity_of(at));
    auto const state = hotrg::replay(unit, steps, std::move(impurities));
    // The Potts order parameter is m = (q <delta(s, 0)> - 1) / (q - 1) of the same state, truncated or not.
    // Measured, in epsilon: 5.0 (float32) and 0 (float64), against 64.
    if (at.which == hotrg::model::potts)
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
TYPED_TEST(DenseHotrgReplay, SpinAndChargeBasesAgreeWithAField)
{
  using C = TypeParam;
  using R = typename C::real_type;
  std::vector<std::pair<field_point<R>, truncated_flow_size>> const cases{
      {{hotrg::model::clock, 3, C::real(3) / 4, C::real(1) / 5}, {4, 3}},
      {{hotrg::model::potts, 3, C::real(1), C::real(1) / 10}, {5, 3}},
      {{hotrg::model::clock, 5, C::real(11) / 10, C::real(3) / 20}, {7, 2}}};
  for (auto const& [at, size] : cases)
  {
    SCOPED_TRACE(trace_name(at));
    auto const spin = measure_flow(at, basis::spin, size.D, size.rounds);
    auto const charge = measure_flow(at, basis::charge, size.D, size.rounds);
    ASSERT_TRUE(truncates(spin.steps));
    ASSERT_EQ(spin.steps.size(), charge.steps.size());
    for (std::size_t i = 0; i < spin.steps.size(); ++i)
      EXPECT_EQ(fused_and_kept(spin.steps[i]), fused_and_kept(charge.steps[i])) << "step " << i;
    // Measured, in epsilon, over the three cases: ln Z / N 2.0 (float32) and 7.0 (float64), m 9.0 and 5.5,
    // u 15 and 11.
    R const eps = C::epsilon();
    expect_observables_near(charge.values, spin.values, {R(64 * eps), R(128 * eps), R(128 * eps)});
  }
}

// The largest modulus of a - b over the elements, NaN once a difference is not finite.
template <class R> R largest_difference(hotrg::tensor4<R> const& a, hotrg::tensor4<R> const& b)
{
  auto const p = precision_of(a);
  R worst = scalar_at_precision<R>(0, p);
  auto other = b.storage().begin();
  for (auto const& value : a.storage())
  {
    R const difference = math::abs(R(R(value) - R(*other++)));
    if (!math::isfinite(difference)) return scalar_at_precision<R>(std::numeric_limits<double>::quiet_NaN(), p);
    worst = std::max(worst, difference);
  }
  return worst;
}

// One step of the carry against the two placements of the impurity written out, for an impurity on
// which they differ.
TYPED_TEST(DenseHotrgReplay, AdvanceAveragesTheTwoPlacements)
{
  using C = TypeParam;
  using R = typename C::real_type;
  field_point<R> const at{hotrg::model::clock, 3, C::real(3) / 4, C::real(1) / 5};
  auto const unit = vertex_of(at, basis::spin);
  auto const steps = saved_flow(unit, 4, 1).steps;
  ASSERT_EQ(steps.size(), 2u);
  ASSERT_TRUE(truncates(steps));
  // The vertex times a different factor for each leg and each value of it: no reflection symmetry.
  auto lopsided = unit.tensor;
  for (hotrg::idx u = 0; u < 3; ++u)
    for (hotrg::idx l = 0; l < 3; ++l)
      for (hotrg::idx r = 0; r < 3; ++r)
        for (hotrg::idx d = 0; d < 3; ++d)
          lopsided[u, l, r, d] *= C::real(static_cast<int>(1 + u + 2 * l + 3 * r + 5 * d)) / 8;

  auto state = hotrg::start(unit, {lopsided});
  for (auto const& step : steps)
  {
    bool const along_y = step.along == hotrg::axis::y;
    SCOPED_TRACE(along_y ? "y" : "x");
    auto const place = [&](hotrg::tensor4<R> const& first, hotrg::tensor4<R> const& second) -> hotrg::tensor4<R> {
      if (along_y) return hotrg::apply_isometry(first, second, step.U, hotrg::axis::y);
      return hotrg::apply_isometry(hotrg::exchange_axes(first), hotrg::exchange_axes(second), step.U, hotrg::axis::x);
    };
    auto in_first = place(state.impurities[0], state.pure);
    auto in_second = place(state.pure, state.impurities[0]);
    auto average = in_first;
    auto other = in_second.storage().begin();
    for (auto& value : average.storage())
      value = (R(value) + R(*other++)) / (2 * step.norm);
    hotrg::scale(in_first, R(1 / step.norm));
    hotrg::scale(in_second, R(1 / step.norm));

    hotrg::advance(state, step);
    auto const& carried = state.impurities[0];
    // Measured, in epsilon, float32 and float64: 0.5 in y and 0.25 in x.  Either placement alone is off by
    // 0.14 in y and 0.12 in x.
    R const bound = 8 * C::epsilon();
    expect_tensors_near(carried, average, bound);
    EXPECT_TRUE(largest_difference(carried, in_first) > bound);
    EXPECT_TRUE(largest_difference(carried, in_second) > bound);
  }
}
} // namespace
