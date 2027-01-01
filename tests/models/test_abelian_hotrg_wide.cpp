// The block HOTRG engine, its replay and the clock and Potts readers in fp80 and mpreal.  fp64 runs beside
// them, so that the file has tests in every build.
#include "../../examples/models/abelian_hotrg.hpp"
#include "../../examples/models/abelian_hotrg_replay.hpp"
#include "../../examples/models/clock_potts_hotrg.hpp"
#include "../../examples/models/dense_hotrg.hpp"
#include "../../examples/models/empty_symmetry.hpp"
#include "../../examples/models/xy_model.hpp"
#include "../numerics/precision_cases.hpp"
#include "hotrg_test_support.hpp"
#include <gtest/gtest.h>

#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
using namespace uni20;
using namespace uni20::test;
using namespace uni20::test::hotrg_support;
namespace hotrg = uni20::examples::abelian_hotrg;
namespace clock_potts = uni20::examples::clock_potts_hotrg;
namespace clock_model = uni20::examples::clock_model;
namespace potts_model = uni20::examples::potts_model;
namespace xy_model = uni20::examples::xy_model;
namespace dense_hotrg = uni20::examples::dense_hotrg;
using hotrg::idx;
using uni20::examples::with_empty_symmetry;

using Cases = testing::Types<PrecisionCase<PrecisionKind::float64, false>
#if UNI20_HAS_MPLAPACK_FLOAT80
                             ,
                             PrecisionCase<PrecisionKind::float80, false>
#endif
#if UNI20_HAS_MPLAPACK_MPREAL
                             ,
                             PrecisionCase<PrecisionKind::mp128, false>, PrecisionCase<PrecisionKind::mp256, false>
#endif
                             >;
template <class C> class AbelianHotrgWide : public PrecisionTest<C> {};
TYPED_TEST_SUITE(AbelianHotrgWide, Cases);

// A type the library has no factorization for is refused by the engine.
#if UNI20_HAS_FLOAT80 && !UNI20_HAS_MPLAPACK_FLOAT80
static_assert(!hotrg::cut_scalar<uni20::float80>);
#endif
#if UNI20_HAS_MPREAL && !UNI20_HAS_MPLAPACK_MPREAL
static_assert(!hotrg::cut_scalar<uni20::mpreal>);
#endif

TYPED_TEST(AbelianHotrgWide, TakesTheTypesTheLibraryCuts)
{
  static_assert(hotrg::cut_scalar<typename TypeParam::real_type>);
}

// The block flow of `unit` against the dense flow of `dense`, for each way to cut.
template <class C, class R>
void expect_flow_of_the_dense_engine(hotrg::scaled_vertex<R> const& unit,
                                     uni20::examples::dense_tensors::scaled_tensor<R> const& dense, idx bond,
                                     int rounds)
{
  std::vector<idx> bonds_y, bonds_x;
  auto const reference =
      dense_hotrg::flow(dense, bond, rounds, [&](auto const&, dense_hotrg::tensor4<R> const& coarse) {
        // The layout is [u, l, r, d]: the y step cuts l and r, the x step u and d.
        bonds_y.push_back(static_cast<idx>(coarse.extent(1)));
        bonds_x.push_back(static_cast<idx>(coarse.extent(0)));
      });
  for (auto const method : {hotrg::gram_cut::svd, hotrg::gram_cut::eigh, hotrg::gram_cut::selected_eigh})
  {
    SCOPED_TRACE("gram_cut " + std::to_string(static_cast<int>(method)));
    auto t = unit.tensor;
    auto const record = hotrg::flow(
        t, unit.log_prefactor, {.rule = {.kind = hotrg::cut_kind::global, .total = bond, .method = method}}, rounds);
    ASSERT_EQ(record.lnz.size(), static_cast<std::size_t>(rounds));
    ASSERT_EQ(reference.lnz.size(), record.lnz.size());
    for (std::size_t r = 0; r < record.lnz.size(); ++r)
    {
      EXPECT_EQ(record.cut_y[r].bond(), bonds_y[r]) << "round " << r;
      EXPECT_EQ(record.cut_x[r].bond(), bonds_x[r]) << "round " << r;
      EXPECT_TRUE(relatively_near(record.lnz[r], reference.lnz[r], R(64 * C::epsilon())))
          << "round " << r << ": " << format_scalar(record.lnz[r]) << " against " << format_scalar(reference.lnz[r]);
    }
  }
}

TYPED_TEST(AbelianHotrgWide, FlowMatchesTheDenseEngine)
{
  using C = TypeParam;
  using R = typename C::real_type;
  {
    SCOPED_TRACE("clock q=2, no symmetry");
    auto const spin = clock_model::spin_vertex<R>(2, C::real(9) / 20);
    expect_flow_of_the_dense_engine<C>(with_empty_symmetry(spin), spin, 4, 3);
  }
  {
    SCOPED_TRACE("potts q=3, Z(3)");
    R const K = C::real(1);
    expect_flow_of_the_dense_engine<C>(potts_model::block_vertex<R>(3, K), potts_model::charge_vertex<R>(3, K), 5, 2);
  }
}

// The clock model at q = 3 in a field, untruncated: one round is the periodic 2 x 2 square.
template <class C> struct torus_case
{
    using R = typename C::real_type;
    R const K = C::real(3) / 4, h = C::real(1) / 5;
    hotrg::scaled_vertex<R> const vertex = with_empty_symmetry(clock_model::spin_vertex<R>(3, K, h));
    hotrg::site_tensor<R> const magnetization =
        with_empty_symmetry(clock_model::spin_magnetization<R>(3, K, h), C::precision());
    hotrg::site_tensor<R> const energy = with_empty_symmetry(clock_model::spin_energy<R>(3, K, h), C::precision());

    void expect_exact(observables<R> const& actual) const
    {
      auto const exact = enumerate_torus<C>(field_point<R>{model::clock, 3, K, h}, 2);
      expect_observables_near(actual, exact, {R(64 * C::epsilon()), R(64 * C::epsilon()), R(128 * C::epsilon())});
    }
};

TYPED_TEST(AbelianHotrgWide, ReplayMatchesTheExactTorus)
{
  using C = TypeParam;
  using R = typename C::real_type;
  torus_case<C> const at;
  std::vector<hotrg::saved_step<R>> steps;
  auto t = at.vertex.tensor;
  auto const record = hotrg::flow(t, at.vertex.log_prefactor, {}, 1, nullptr, hotrg::step_saver<R>{&steps});
  auto const state = hotrg::replay(at.vertex, steps, {at.magnetization, at.energy});
  at.expect_exact({record.lnz.back(), hotrg::expectation(state, 0), hotrg::expectation(state, 1)});
}

TYPED_TEST(AbelianHotrgWide, MeasuredRunMatchesTheExactTorus)
{
  using C = TypeParam;
  using R = typename C::real_type;
  torus_case<C> const at;
  std::vector<clock_potts::measured_round<R>> rows;
  (void)clock_potts::measured_run(at.vertex, at.magnetization, at.energy, {}, 1,
                                  [&](clock_potts::measured_round<R> const& row) { rows.push_back(row); });
  ASSERT_EQ(rows.size(), 1u);
  at.expect_exact({rows[0].lnz, rows[0].magnetization, rows[0].energy});
}

TYPED_TEST(AbelianHotrgWide, ParallelStorageMatchesSerial)
{
  using C = TypeParam;
  using R = typename C::real_type;
  R const K = C::real(11) / 10;
  auto const serial = xy_model::block_vertex<R>(K, 1);
  auto const parallel = xy_model::block_vertex<R, ParallelPackedSparseBlockStorage<>>(K, 1);
  auto const rule = pairs_rule(5);
  auto pieces = rule;
  pieces.update_piece_size = 1;
  for (auto const& cut : {rule, pieces})
  {
    auto a = serial.tensor;
    auto b = parallel.tensor;
    auto const expected = hotrg::flow(a, serial.log_prefactor, every_move(cut), 2);
    auto const actual = hotrg::flow(b, parallel.log_prefactor, every_move(cut), 2);
    ASSERT_EQ(expected.lnz.size(), 2u);
    ASSERT_EQ(actual.lnz.size(), 2u);
    for (std::size_t r = 0; r < actual.lnz.size(); ++r)
      expect_equal(actual.lnz[r], expected.lnz[r]);
  }
}

TYPED_TEST(AbelianHotrgWide, OneTensorRingSumsToTheTrace)
{
  using C = TypeParam;
  using R = typename C::real_type;
  auto [t, log_prefactor] = clock_model::block_vertex<R>(2, C::real(9) / 20);
  (void)hotrg::flow(t, log_prefactor, {.rule = {.kind = hotrg::cut_kind::global, .total = 4}}, 2);
  R sum = C::real(0);
  for (auto const& [q, values] : hotrg::ring_levels(t).eigenvalues)
    for (R const& value : values)
      sum += value;
  R const trace = hotrg::torus_trace(t);
  EXPECT_TRUE(relatively_near(sum, trace, R(256 * C::epsilon())))
      << format_scalar(sum) << " against " << format_scalar(trace);
}

TYPED_TEST(AbelianHotrgWide, ScalingDimensionKeepsThePrecision)
{
  using C = TypeParam;
  using R = typename C::real_type;
  R const x = C::real(1) / 8;
  R const pi = math::acos(C::real(-1));
  auto const found = clock_potts::scaling_dimension<R>(C::real(1), math::exp(R(-2 * pi * x)), 1);
  ASSERT_TRUE(found.has_value());
  expect_error_at_most(*found, x, R(64 * C::epsilon()));
}

TYPED_TEST(AbelianHotrgWide, ReadsOnlyTheRingOfOneTensor)
{
  using C = TypeParam;
  using R = typename C::real_type;
  auto const t = potts_model::block_vertex<R>(3, C::real(1)).tensor;
  auto const levels = clock_potts::read_ring_levels(t, 1, 3, 2, 0);
  ASSERT_EQ(levels.size(), 3u);
  for (auto const& sector : levels)
    EXPECT_EQ(sector.eigenvalues.size(), 1u);
  if constexpr (!uni20::LapackReal<R>)
  {
    for (int const blocks : {2, 3})
      EXPECT_THROW((void)clock_potts::read_ring_levels(t, blocks, 3, 2, 0), std::invalid_argument);
  }
}

TYPED_TEST(AbelianHotrgWide, ExpectationRefusesATraceWithoutDigits)
{
  using C = TypeParam;
  using R = typename C::real_type;
  R const K = C::real(3) / 4;
  auto const vertex = clock_model::block_vertex<R>(3, K);
  auto const fresh = [&] { return hotrg::start(vertex, {clock_model::block_energy<R>(3, K)}); };
  R const ratio = hotrg::expectation(fresh(), 0);

  auto zero = fresh();
  uni20::scale(zero.pure, C::real(0));
  EXPECT_THROW((void)hotrg::expectation(zero, 0), std::invalid_argument);

  auto small = fresh();
  if constexpr (requires { uni20::numeric_limits<R>::min(); })
  {
    uni20::scale(small.pure, R(uni20::numeric_limits<R>::min() / C::real(16)));
    ASSERT_TRUE(hotrg::torus_trace(small.pure) != C::real(0));
    EXPECT_THROW((void)hotrg::expectation(small, 0), std::invalid_argument);
  }
  else
  {
    R const factor = math::scalbn(C::real(1), -20000);
    uni20::scale(small.pure, factor);
    uni20::scale(small.impurities[0], factor);
    expect_error_at_most(hotrg::expectation(small, 0), ratio, R(64 * C::epsilon()));
  }
}

#if UNI20_HAS_MPLAPACK_MPREAL
TEST(AbelianHotrgPrecision, FlowRefusesAPrefactorOfAnotherPrecision)
{
  using Low = PrecisionCase<PrecisionKind::mp128, false>;
  using High = PrecisionCase<PrecisionKind::mp256, false>;
  auto const low = clock_model::block_vertex<mpreal>(3, Low::real(3) / 4).tensor;
  auto const high = clock_model::block_vertex<mpreal>(3, High::real(3) / 4).tensor;
  auto const refused = [](auto const& input, mpreal const& log_prefactor) {
    auto t = input;
    std::string const what = refusal([&] { (void)hotrg::flow(t, log_prefactor, {}, 0); });
    EXPECT_EQ(what, "flow: the vertex log prefactor and the tensor differ in precision");
    EXPECT_TRUE(same_tensor(t, input));
  };
  refused(low, High::real(1));
  refused(high, Low::real(1));

  // An exact number has no precision of its own.
  auto t = high;
  EXPECT_NO_THROW((void)hotrg::flow(t, mpreal(0), {}, 0));
}
#endif
} // namespace
