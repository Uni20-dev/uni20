#include "../../examples/models/clock_model.hpp"
#include "../../examples/models/dense_hotrg.hpp"
#include "../../examples/models/potts_model.hpp"
#include "../../examples/models/u1_hotrg.hpp"
#include "../../examples/models/u1_hotrg_reference.hpp"
#include "../../examples/models/zn_vertex.hpp"
#include "../numerics/precision_cases.hpp"
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace
{
using namespace uni20;
using namespace uni20::test;
namespace hotrg = uni20::examples::u1_hotrg;
namespace dense = uni20::examples::dense_hotrg;
namespace clock_model = uni20::examples::clock_model;
namespace potts_model = uni20::examples::potts_model;
namespace zn_vertex = uni20::examples::zn_vertex;
using hotrg::idx;

// The element types uni20::block_svd has a provider for, as in test_u1_hotrg.cpp.
using Cases = testing::Types<PrecisionCase<PrecisionKind::float32, false>, PrecisionCase<PrecisionKind::float64, false>
#if UNI20_HAS_MPLAPACK_FLOAT128
                             ,
                             PrecisionCase<PrecisionKind::float128, false>
#endif
                             >;

// The block vertex of the module of a model.
template <class R> auto block_vertex_of(dense::model which, int q, R const& K)
{
  return which == dense::model::potts ? potts_model::block_vertex<R>(q, K) : clock_model::block_vertex<R>(q, K);
}

// The dense charge-basis vertex of the module of a model.
template <class R> auto charge_vertex_of(dense::model which, int q, R const& K)
{
  return which == dense::model::potts ? potts_model::charge_vertex<R>(q, K) : clock_model::charge_vertex<R>(q, K);
}

// The dense spin-basis vertex of the module of a model.
template <class R> auto spin_vertex_of(dense::model which, int q, R const& K)
{
  return which == dense::model::potts ? potts_model::spin_vertex<R>(q, K) : clock_model::spin_vertex<R>(q, K);
}

// The trace label of a model, as "clock q=3".
std::string trace_name(dense::model which, int q)
{
  return std::string(which == dense::model::potts ? "potts" : "clock") + " q=" + std::to_string(q);
}

// Whether |a - b| is at most `bound` times the larger of |a| and |b|.
template <class R> bool relatively_near(R const& a, R const& b, R const& bound)
{
  using math::abs;
  return abs(a - b) <= bound * std::max(abs(a), abs(b));
}

template <class C> class ModelVertices : public PrecisionTest<C> {};
TYPED_TEST_SUITE(ModelVertices, Cases);

TYPED_TEST(ModelVertices, DenseFormIsTheDenseVertex)
{
  using C = TypeParam;
  using R = typename C::real_type;
  R const K = C::real(1) / 2;
  for (auto const& [which, q] : std::vector<std::pair<dense::model, int>>{{dense::model::clock, 2},
                                                                          {dense::model::clock, 3},
                                                                          {dense::model::clock, 4},
                                                                          {dense::model::clock, 5},
                                                                          {dense::model::potts, 3},
                                                                          {dense::model::potts, 4}})
  {
    SCOPED_TRACE(trace_name(which, q));
    auto const block = block_vertex_of<R>(which, q, K);
    auto const reference = charge_vertex_of<R>(which, q, K);
    auto const mirrored = hotrg::reference::to_dense_reference(block.tensor);
    ASSERT_EQ(mirrored.n, (std::array<idx, 4>{idx(q), idx(q), idx(q), idx(q)}));
    // A BlockSpace keeps its sectors in the packed order of the charges, which for Z(4) is not the
    // residue order, so the dense index of the mirror image is looked up by its charge.
    auto const vertical = hotrg::reference::dense_charges(block.tensor.domain().template space<0>());
    auto const horizontal = hotrg::reference::dense_charges(block.tensor.domain().template space<1>());
    R largest = C::real(0);
    R worst = C::real(0);
    for (idx u = 0; u < idx(q); ++u)
      for (idx l = 0; l < idx(q); ++l)
        for (idx r = 0; r < idx(q); ++r)
          for (idx d = 0; d < idx(q); ++d)
          {
            R const expected = reference.tensor[vertical[u], horizontal[l], horizontal[r], vertical[d]];
            largest = std::max(largest, math::abs(expected));
            worst = std::max(worst, math::abs(mirrored.at(u, l, r, d) - expected));
          }
    EXPECT_LE(worst, 4 * C::epsilon() * largest) << "largest difference " << format_scalar(worst);
    expect_equal(block.log_prefactor, 2 * K);
  }
}

TYPED_TEST(ModelVertices, StoresEveryConservingKey)
{
  using C = TypeParam;
  using R = typename C::real_type;
  R const K = C::real(1) / 2;
  EXPECT_EQ(potts_model::block_vertex<R>(3, K).tensor.stored_block_count(), 27u);
  EXPECT_EQ(clock_model::block_vertex<R>(4, K).tensor.stored_block_count(), 64u);
}

TYPED_TEST(ModelVertices, BlockVertexTakesAStorageType)
{
  using C = TypeParam;
  using R = typename C::real_type;
  R const K = C::real(1) / 2;
  auto const serial = clock_model::block_vertex<R>(3, K);
  auto const parallel = clock_model::block_vertex<R, ParallelPackedSparseBlockStorage<>>(3, K);
  ASSERT_EQ(parallel.tensor.stored_block_count(), serial.tensor.stored_block_count());
  for (auto const& key : serial.tensor.stored_keys())
    expect_equal(parallel.tensor.block(key)[0, 0, 0, 0], serial.tensor.block(key)[0, 0, 0, 0]);
  expect_equal(parallel.log_prefactor, serial.log_prefactor);
}

TYPED_TEST(ModelVertices, ThreeStateClockIsPotts)
{
  using C = TypeParam;
  using R = typename C::real_type;
  R const K = C::real(1) / 2;
  R const lhs = math::exp(2 * K) * hotrg::torus_trace(clock_model::block_vertex<R>(3, K).tensor);
  R const potts_K = 3 * K / 2;
  R const rhs =
      math::exp(-K) * math::exp(2 * potts_K) * hotrg::torus_trace(potts_model::block_vertex<R>(3, potts_K).tensor);
  EXPECT_TRUE(relatively_near(lhs, rhs, 16 * C::epsilon())) << format_scalar(lhs) << " against " << format_scalar(rhs);
}

TYPED_TEST(ModelVertices, LowTemperatureVertexIsFinite)
{
  using C = TypeParam;
  using R = typename C::real_type;
  R const K = C::real(10000);
  for (auto const& [which, q] :
       std::vector<std::pair<dense::model, int>>{{dense::model::clock, 5}, {dense::model::potts, 3}})
  {
    SCOPED_TRACE(trace_name(which, q));
    auto const vertex = block_vertex_of<R>(which, q, K);
    for (auto const& key : vertex.tensor.stored_keys())
      EXPECT_TRUE(math::isfinite(vertex.tensor.block(key)[0, 0, 0, 0]));
    EXPECT_TRUE(math::isfinite(hotrg::torus_trace(vertex.tensor)));
    expect_equal(vertex.log_prefactor, 2 * K);
  }
}

// The unitary Fourier transform of the spin-basis vertex, on u and l and its conjugate on r and d,
// is the charge-basis vertex.
TYPED_TEST(ModelVertices, ChargeVertexIsTheFourierTransformOfTheSpinVertex)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using math::abs;
  R const K = C::real(9) / 10;
  for (auto const& [which, q] : std::vector<std::pair<dense::model, int>>{{dense::model::clock, 2},
                                                                          {dense::model::clock, 3},
                                                                          {dense::model::clock, 4},
                                                                          {dense::model::clock, 5},
                                                                          {dense::model::potts, 3},
                                                                          {dense::model::potts, 4}})
  {
    SCOPED_TRACE(trace_name(which, q));
    auto const spin = spin_vertex_of<R>(which, q, K);
    auto const charge = charge_vertex_of<R>(which, q, K);
    expect_equal(spin.log_scale, charge.log_scale);
    std::vector<R> cosine, sine;
    for (int k = 0; k < q; ++k)
    {
      cosine.push_back(math::cospi(C::real(2 * k) / C::real(q)));
      sine.push_back(math::sinpi(C::real(2 * k) / C::real(q)));
    }
    R worst_real = C::real(0);
    R worst_imaginary = C::real(0);
    for (int u = 0; u < q; ++u)
      for (int l = 0; l < q; ++l)
        for (int r = 0; r < q; ++r)
          for (int d = 0; d < q; ++d)
          {
            R real = C::real(0);
            R imaginary = C::real(0);
            for (int a = 0; a < q; ++a)
              for (int b = 0; b < q; ++b)
                for (int c = 0; c < q; ++c)
                  for (int e = 0; e < q; ++e)
                  {
                    auto const k = static_cast<std::size_t>(((a * u + b * l - c * r - e * d) % q + q) % q);
                    real += spin.tensor[a, b, c, e] * cosine[k];
                    imaginary += spin.tensor[a, b, c, e] * sine[k];
                  }
            worst_real = std::max(worst_real, abs(real / C::real(q * q) - charge.tensor[u, l, r, d]));
            worst_imaginary = std::max(worst_imaginary, abs(imaginary / C::real(q * q)));
          }
    // Measured, in epsilon: real part 32 (float32, clock 5) and 37 (float64, clock 5) against a
    // bound of 1600; imaginary part 2.3 (float32, clock 5) and 0.9 (float64, clock 5).
    R const bound = C::real(64 * q * q) * C::epsilon();
    EXPECT_TRUE(worst_real <= bound) << format_scalar(worst_real);
    EXPECT_TRUE(worst_imaginary <= bound) << format_scalar(worst_imaginary);
  }
}

TYPED_TEST(ModelVertices, SpinAndChargeFlowsAgree)
{
  using C = TypeParam;
  using R = typename C::real_type;
  for (auto const which : {dense::model::clock, dense::model::potts})
  {
    int const q = 3;
    SCOPED_TRACE(trace_name(which, q));
    R const critical = which == dense::model::potts ? potts_model::critical_coupling<R>(q, C::precision())
                                                    : clock_model::critical_coupling<R>(q, C::precision());
    R const K = critical * C::real(9) / C::real(10);
    auto const spin = dense::flow(spin_vertex_of<R>(which, q, K), q * q, 1);
    auto const charge = dense::flow(charge_vertex_of<R>(which, q, K), q * q, 1);
    R const a = spin.lnz.at(0), b = charge.lnz.at(0);
    // Measured, relative: 1.9 eps (float32, clock), 0.9 eps (float32, Potts), 0 (float64), against 512 eps.
    EXPECT_TRUE(relatively_near(a, b, 512 * C::epsilon())) << format_scalar(a) << " against " << format_scalar(b);
  }
}

// cos(pi (s - s')) = 2 delta(s, s') - 1, so the clock model at q = 2 and K is Potts at 2K.
TYPED_TEST(ModelVertices, TwoStateClockIsPottsAtTwiceTheCoupling)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using math::abs;
  R const K = C::real(1) / 2;

  auto const clock = clock_model::charge_vertex<R>(2, K);
  auto const potts = potts_model::charge_vertex<R>(2, 2 * K);
  R worst = C::real(0);
  for (index_type u = 0; u < 2; ++u)
    for (index_type l = 0; l < 2; ++l)
      for (index_type r = 0; r < 2; ++r)
        for (index_type d = 0; d < 2; ++d)
          worst = std::max(worst, abs(clock.tensor[u, l, r, d] - potts.tensor[u, l, r, d]));
  // Measured: 0 in the dense tensors and in the blocks (float32 and float64), against 4 eps.
  EXPECT_TRUE(worst <= 4 * C::epsilon()) << format_scalar(worst);
  expect_equal(potts.log_scale, clock.log_scale + 2 * K);

  auto const clock_block = clock_model::block_vertex<R>(2, K);
  auto const potts_block = potts_model::block_vertex<R>(2, 2 * K);
  ASSERT_EQ(clock_block.tensor.stored_block_count(), potts_block.tensor.stored_block_count());
  R worst_block = C::real(0);
  for (auto const& key : clock_block.tensor.stored_keys())
    worst_block = std::max(worst_block,
                           abs(clock_block.tensor.block(key)[0, 0, 0, 0] - potts_block.tensor.block(key)[0, 0, 0, 0]));
  EXPECT_TRUE(worst_block <= 4 * C::epsilon()) << format_scalar(worst_block);
  expect_equal(potts_block.log_prefactor, clock_block.log_prefactor + 2 * K);
}

TYPED_TEST(ModelVertices, SpinVertexIsSymmetricInItsLegs)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using math::abs;
  R const K = C::real(9) / 10;
  auto const vertex = clock_model::spin_vertex<R>(4, K);
  R worst = C::real(0);
  for (index_type a = 0; a < 4; ++a)
    for (index_type b = 0; b < 4; ++b)
      for (index_type c = 0; c < 4; ++c)
        for (index_type e = 0; e < 4; ++e)
        {
          std::array<index_type, 4> const at{a, b, c, e};
          for (std::size_t i = 0; i < 4; ++i)
            for (std::size_t j = i + 1; j < 4; ++j)
            {
              auto other = at;
              std::swap(other[i], other[j]);
              worst = std::max(worst,
                               abs(vertex.tensor[a, b, c, e] - vertex.tensor[other[0], other[1], other[2], other[3]]));
            }
        }
  // Measured: 0.008 eps (float32), 0.13 eps (float64), against 4 eps.
  EXPECT_TRUE(worst <= 4 * C::epsilon()) << format_scalar(worst);
}

TYPED_TEST(ModelVertices, ClockHasNoClosedFormBeyondFourStates)
{
  using C = TypeParam;
  using R = typename C::real_type;
  EXPECT_THROW(static_cast<void>(clock_model::critical_coupling<R>(5, C::precision())), std::invalid_argument);
  R const potts = potts_model::critical_coupling<R>(5, C::precision());
  R const expected = math::log1p(math::sqrt(C::real(5)));
  // Measured: 0 (float32 and float64), against 4 eps.
  EXPECT_TRUE(math::abs(potts - expected) <= 4 * C::epsilon()) << format_scalar(potts);
}

TYPED_TEST(ModelVertices, BuildersRefuseBadInput)
{
  using C = TypeParam;
  using R = typename C::real_type;
  R const one = C::real(1), zero = C::real(0);
  R const infinite = scalar_at_precision<R>(std::numeric_limits<double>::infinity(), C::precision());
  R const nan = scalar_at_precision<R>(std::numeric_limits<double>::quiet_NaN(), C::precision());
  std::vector<R> const single{one}, pair{one, one}, three{one, one, one}, negative{one, -one}, undefined{one, nan};

  EXPECT_THROW(static_cast<void>(zn_vertex::block_from_weights<R>(1, single, zero)), std::invalid_argument);
  EXPECT_THROW(static_cast<void>(zn_vertex::block_from_weights<R>(2, three, zero)), std::invalid_argument);
  EXPECT_THROW(static_cast<void>(zn_vertex::block_from_weights<R>(2, pair, infinite)), std::invalid_argument);
  EXPECT_THROW(static_cast<void>(zn_vertex::block_from_weights<R>(2, negative, zero)), std::invalid_argument);
  EXPECT_THROW(static_cast<void>(zn_vertex::block_from_weights<R>(2, undefined, zero)), std::invalid_argument);

  EXPECT_THROW(static_cast<void>(zn_vertex::spin_from_weights<R>(1, single, zero)), std::invalid_argument);
  EXPECT_THROW(static_cast<void>(zn_vertex::spin_from_weights<R>(2, three, zero)), std::invalid_argument);
  EXPECT_THROW(static_cast<void>(zn_vertex::spin_from_weights<R>(2, pair, infinite)), std::invalid_argument);
  EXPECT_THROW(static_cast<void>(zn_vertex::spin_from_weights<R>(2, negative, zero)), std::invalid_argument);
  EXPECT_THROW(static_cast<void>(zn_vertex::spin_from_weights<R>(2, undefined, zero)), std::invalid_argument);
}
} // namespace
