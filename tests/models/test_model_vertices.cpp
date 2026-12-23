#include "../../examples/models/clock_model.hpp"
#include "../../examples/models/dense_hotrg.hpp"
#include "../../examples/models/potts_model.hpp"
#include "../../examples/models/u1_hotrg.hpp"
#include "../../examples/models/u1_hotrg_reference.hpp"
#include "../../examples/models/zn_vertex.hpp"
#include "../numerics/precision_cases.hpp"
#include <gtest/gtest-spi.h>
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

// The dense spin-basis vertex in the field h, of the module of a model.
template <class R> auto spin_vertex_of(dense::model which, int q, R const& K, R const& h)
{
  return which == dense::model::potts ? potts_model::spin_vertex<R>(q, K, h) : clock_model::spin_vertex<R>(q, K, h);
}

// The dense charge-basis vertex in the field h, of the module of a model.
template <class R> auto charge_vertex_of(dense::model which, int q, R const& K, R const& h)
{
  return which == dense::model::potts ? potts_model::charge_vertex<R>(q, K, h) : clock_model::charge_vertex<R>(q, K, h);
}

// The spin-basis magnetization impurity of the module of a model.
template <class R> auto spin_magnetization_of(dense::model which, int q, R const& K, R const& h)
{
  return which == dense::model::potts ? potts_model::spin_magnetization<R>(q, K, h)
                                      : clock_model::spin_magnetization<R>(q, K, h);
}

// The charge-basis magnetization impurity of the module of a model.
template <class R> auto charge_magnetization_of(dense::model which, int q, R const& K, R const& h)
{
  return which == dense::model::potts ? potts_model::charge_magnetization<R>(q, K, h)
                                      : clock_model::charge_magnetization<R>(q, K, h);
}

// The bond weights of the module of a model.
template <class R> std::vector<R> bond_weights_of(dense::model which, int q, R const& K)
{
  return which == dense::model::potts ? potts_model::bond_weights<R>(q, K) : clock_model::bond_weights<R>(q, K);
}

// The models and state numbers of the field tests.
std::vector<std::pair<dense::model, int>> field_cases()
{
  return {{dense::model::clock, 2}, {dense::model::clock, 3}, {dense::model::clock, 4},
          {dense::model::clock, 5}, {dense::model::potts, 3}, {dense::model::potts, 4}};
}

// A positive and a negative field, 1/5 and -3/10.
template <class C> std::array<typename C::real_type, 2> field_values() { return {C::real(1) / 5, C::real(-3) / 10}; }

// What the field multiplies, c(s), written from its definition and not taken from the module.
template <class C> std::vector<typename C::real_type> expected_coupling(dense::model which, int q)
{
  std::vector<typename C::real_type> c;
  for (int s = 0; s < q; ++s)
    c.push_back(which == dense::model::potts ? C::real(s == 0 ? 1 : 0) : math::cospi(C::real(2 * s) / C::real(q)));
  return c;
}

// The site weights w(s) = exp(K (h c(s) - shift)) and their shift, the largest h c(s).
template <class C> struct ExpectedSite
{
    std::vector<typename C::real_type> weight;
    typename C::real_type shift;
};

template <class C, class R> ExpectedSite<C> expected_site(dense::model which, int q, R const& K, R const& h)
{
  std::vector<R> field;
  for (R const& value : expected_coupling<C>(which, q))
    field.push_back(h * value);
  R const shift = *std::max_element(field.begin(), field.end());
  std::vector<R> weight;
  for (R const& value : field)
    weight.push_back(math::exp(K * (value - shift)));
  return {std::move(weight), shift};
}

// The larger of two moduli, and NaN once either is not finite, so that every comparison with it fails.
// std::max(worst, NaN) is `worst`.
template <class C, class R> R larger_modulus(R const& worst, R const& value)
{
  if (!math::isfinite(worst) || !math::isfinite(value))
    return scalar_at_precision<R>(std::numeric_limits<double>::quiet_NaN(), C::precision());
  return std::max(worst, value);
}

// The largest modulus of the elements of a dense tensor.
template <class C, class R> R largest_modulus(dense::tensor4<R> const& t)
{
  R largest = C::real(0);
  for (R const& value : t.storage())
    largest = larger_modulus<C>(largest, R(math::abs(value)));
  return largest;
}

// The largest modulus of a - b over the elements.
template <class C, class R> R largest_difference(dense::tensor4<R> const& a, dense::tensor4<R> const& b)
{
  R worst = C::real(0);
  for (index_type i = 0; i < a.extent(0); ++i)
    for (index_type j = 0; j < a.extent(1); ++j)
      for (index_type k = 0; k < a.extent(2); ++k)
        for (index_type l = 0; l < a.extent(3); ++l)
          worst = larger_modulus<C>(worst, R(math::abs(a[i, j, k, l] - b[i, j, k, l])));
  return worst;
}

// alpha a + beta b.
template <class C, class R>
dense::tensor4<R> combination(R const& alpha, dense::tensor4<R> const& a, R const& beta, dense::tensor4<R> const& b)
{
  dense::tensor4<R> result(a.extent(0), a.extent(1), a.extent(2), a.extent(3), C::precision());
  for (index_type i = 0; i < a.extent(0); ++i)
    for (index_type j = 0; j < a.extent(1); ++j)
      for (index_type k = 0; k < a.extent(2); ++k)
        for (index_type l = 0; l < a.extent(3); ++l)
          result[i, j, k, l] = alpha * a[i, j, k, l] + beta * b[i, j, k, l];
  return result;
}

// The largest deviations of a charge-basis tensor from the unitary Fourier transform of a spin-basis
// tensor, on u and l and its conjugate on r and d: of the real part, and of the imaginary part from zero.
template <class R> struct FourierDeviation
{
    R real;
    R imaginary;
};

template <class C, class R>
FourierDeviation<R> fourier_deviation(dense::tensor4<R> const& spin, dense::tensor4<R> const& charge)
{
  using math::abs;
  int const q = static_cast<int>(spin.extent(0));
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
                  real += spin[a, b, c, e] * cosine[k];
                  imaginary += spin[a, b, c, e] * sine[k];
                }
          worst_real = larger_modulus<C>(worst_real, R(abs(real / C::real(q * q) - charge[u, l, r, d])));
          worst_imaginary = larger_modulus<C>(worst_imaginary, R(abs(imaginary / C::real(q * q))));
        }
  return {worst_real, worst_imaginary};
}

// The central-difference rule: E(d), the largest difference between (f(x + d) - f(x - d)) / (2 d) and
// the analytic derivative, is at most `factor` d^2 at d = eps^(1/6), and falls by at least 3 (4 for an
// exact d^2 law) when d is halved, unless it is at the rounding floor 64 eps S / d of the quotient,
// S being the largest modulus of f.
template <class C, class R, class F>
void expect_central_difference(F const& f, R const& x, dense::tensor4<R> const& analytic, R const& factor)
{
  R largest = C::real(0);
  auto const error = [&](R const& d) {
    auto const above = f(R(x + d)), below = f(R(x - d));
    largest = larger_modulus<C>(largest, larger_modulus<C>(largest_modulus<C>(above), largest_modulus<C>(below)));
    R const half_inverse = 1 / (2 * d);
    return largest_difference<C>(combination<C>(half_inverse, above, R(-half_inverse), below), analytic);
  };
  R const d = math::pow(C::epsilon(), C::real(1) / C::real(6));
  R const full = error(d), half = error(d / 2);
  R const floor = 64 * C::epsilon() * largest / d;
  EXPECT_TRUE(full <= factor * d * d) << format_scalar(full) << " at step " << format_scalar(d);
  EXPECT_TRUE(half <= full / 3 || full < floor)
      << format_scalar(half) << " after " << format_scalar(full) << ", rounding floor " << format_scalar(floor);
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
    auto const worst = fourier_deviation<C>(spin.tensor, charge.tensor);
    // Measured, in epsilon: real part 32 (float32, clock 5) and 37 (float64, clock 5) against a
    // bound of 1600; imaginary part 2.3 (float32, clock 5) and 0.9 (float64, clock 5).
    R const bound = C::real(64 * q * q) * C::epsilon();
    EXPECT_TRUE(worst.real <= bound) << format_scalar(worst.real);
    EXPECT_TRUE(worst.imaginary <= bound) << format_scalar(worst.imaginary);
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

// A comparison with a NaN is false, so a tensor with one element that is not finite must not reach a bound
// as a finite deviation.
TYPED_TEST(ModelVertices, ComparisonsSeeAValueThatIsNotFinite)
{
  using C = TypeParam;
  using R = typename C::real_type;
  R const infinite = scalar_at_precision<R>(std::numeric_limits<double>::infinity(), C::precision());
  R const nan = scalar_at_precision<R>(std::numeric_limits<double>::quiet_NaN(), C::precision());
  auto const passes = [&](R const& deviation) { return deviation <= infinite; };
  auto const good = clock_model::spin_vertex<R>(2, C::real(1)).tensor;
  EXPECT_TRUE(passes(largest_modulus<C>(good)));
  EXPECT_TRUE(passes(largest_difference<C>(good, good)));
  for (R const& value : {nan, infinite, R(-infinite)})
    for (index_type const at : {0, 1})
    {
      SCOPED_TRACE(format_scalar(value) + " at " + std::to_string(at));
      auto bad = good;
      bad[at, at, at, at] = value;
      EXPECT_FALSE(passes(largest_modulus<C>(bad)));
      EXPECT_FALSE(passes(largest_difference<C>(bad, good)));
      EXPECT_FALSE(passes(largest_difference<C>(good, bad)));
      EXPECT_FALSE(passes(fourier_deviation<C>(bad, good).real));
      EXPECT_FALSE(passes(fourier_deviation<C>(bad, good).imaginary));
      EXPECT_FALSE(passes(fourier_deviation<C>(good, bad).real));

      testing::TestPartResultArray failures;
      {
        testing::ScopedFakeTestPartResultReporter const reporter(
            testing::ScopedFakeTestPartResultReporter::INTERCEPT_ONLY_CURRENT_THREAD, &failures);
        expect_central_difference<C>([&](R const&) { return bad; }, C::real(1), good, C::real(1));
        expect_central_difference<C>([&](R const&) { return good; }, C::real(1), bad, C::real(1));
      }
      EXPECT_EQ(failures.size(), 4);
    }
}

TYPED_TEST(ModelVertices, FieldVertexAtZeroFieldIsTheVertex)
{
  using C = TypeParam;
  using R = typename C::real_type;
  R const K = C::real(9) / 10, zero = C::real(0);
  for (auto const& [which, q] : field_cases())
  {
    SCOPED_TRACE(trace_name(which, q));
    auto const spin = spin_vertex_of<R>(which, q, K), spin_field = spin_vertex_of<R>(which, q, K, zero);
    auto const charge = charge_vertex_of<R>(which, q, K), charge_field = charge_vertex_of<R>(which, q, K, zero);
    expect_equal(largest_difference<C>(spin_field.tensor, spin.tensor), zero);
    expect_equal(largest_difference<C>(charge_field.tensor, charge.tensor), zero);
    expect_equal(spin_field.log_scale, spin.log_scale);
    expect_equal(charge_field.log_scale, charge.log_scale);
  }
}

TYPED_TEST(ModelVertices, FieldVertexIsTheSumOverStates)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using math::abs;
  R const K = C::real(9) / 10;
  for (auto const& [which, q] : field_cases())
    for (R const& h : field_values<C>())
    {
      SCOPED_TRACE(trace_name(which, q) + " h=" + format_scalar(h));
      auto const lambda = bond_weights_of<R>(which, q, K);
      auto const site = expected_site<C>(which, q, K, h);
      auto const root_bond = [&](int difference) {
        R sum = C::real(0);
        for (int m = 0; m < q; ++m)
          sum += math::sqrt(math::sqrt(C::real(q)) * lambda[static_cast<std::size_t>(m)]) *
                 math::cospi(C::real(2 * m * difference) / C::real(q));
        return R(sum / C::real(q));
      };
      auto const vertex = spin_vertex_of<R>(which, q, K, h);
      R worst = C::real(0);
      for (int a = 0; a < q; ++a)
        for (int b = 0; b < q; ++b)
          for (int c = 0; c < q; ++c)
            for (int e = 0; e < q; ++e)
            {
              R sum = C::real(0);
              for (int s = 0; s < q; ++s)
                sum += site.weight[static_cast<std::size_t>(s)] * root_bond(s - a) * root_bond(s - b) *
                       root_bond(s - c) * root_bond(s - e);
              worst = std::max(worst, R(abs(vertex.tensor[a, b, c, e] - sum)));
            }
      // Measured, in epsilon times the largest element: 1.4 (float32, clock 5) and 0.7 (float64, clock 5),
      // against 32.  The prefactor: 0 (float32 and float64), against 8 eps.
      R const bound = 32 * C::epsilon() * largest_modulus<C>(vertex.tensor);
      EXPECT_TRUE(worst <= bound) << format_scalar(worst);
      R const log_scale = 2 * K + K * site.shift;
      EXPECT_TRUE(relatively_near(vertex.log_scale, log_scale, 8 * C::epsilon())) << format_scalar(vertex.log_scale);
    }
}

TYPED_TEST(ModelVertices, ChargeFieldFormsAreTheFourierTransforms)
{
  using C = TypeParam;
  using R = typename C::real_type;
  R const K = C::real(9) / 10;
  for (auto const& [which, q] : field_cases())
    for (R const& h : field_values<C>())
    {
      SCOPED_TRACE(trace_name(which, q) + " h=" + format_scalar(h));
      auto const spin = spin_vertex_of<R>(which, q, K, h);
      auto const charge = charge_vertex_of<R>(which, q, K, h);
      expect_equal(spin.log_scale, charge.log_scale);
      auto const vertex = fourier_deviation<C>(spin.tensor, charge.tensor);
      auto const impurity =
          fourier_deviation<C>(spin_magnetization_of<R>(which, q, K, h), charge_magnetization_of<R>(which, q, K, h));
      // Measured, in epsilon, against 64 q^2, the bound of the vertex without a field.  Vertex: real part
      // 11 (float32, clock 4) and 12 (float64, clock 5), imaginary part 0.9 (float32, Potts 4) and 1.1
      // (float64, clock 5).  Impurity: real part 4.0 (float32, clock 5) and 2.4 (float64, clock 5),
      // imaginary part 0.5 (float32 and float64, clock 5).
      R const bound = C::real(64 * q * q) * C::epsilon();
      EXPECT_TRUE(vertex.real <= bound) << format_scalar(vertex.real);
      EXPECT_TRUE(vertex.imaginary <= bound) << format_scalar(vertex.imaginary);
      EXPECT_TRUE(impurity.real <= bound) << format_scalar(impurity.real);
      EXPECT_TRUE(impurity.imaginary <= bound) << format_scalar(impurity.imaginary);
    }
}

// The field enters the physical vertex P(h) = exp(log_scale) T as exp(K h c(s)), so dP/dh is K times the
// impurity of c with the same prefactor.
TYPED_TEST(ModelVertices, MagnetizationIsTheFieldDerivative)
{
  using C = TypeParam;
  using R = typename C::real_type;
  R const K = C::real(9) / 10, zero = C::real(0);
  for (auto const& [which, q] : field_cases())
    for (R const& h : field_values<C>())
    {
      SCOPED_TRACE(trace_name(which, q) + " h=" + format_scalar(h));
      auto const c = expected_coupling<C>(which, q);
      auto const vertex = spin_vertex_of<R>(which, q, K, h);
      auto const coupling_impurity = zn_vertex::spin_site_impurity<R>(q, bond_weights_of<R>(which, q, K), c, c, K, h);
      auto const physical = [&](R const& field) {
        auto const v = spin_vertex_of<R>(which, q, K, field);
        return combination<C>(R(math::exp(v.log_scale)), v.tensor, zero, v.tensor);
      };
      auto const derivative =
          combination<C>(R(K * math::exp(vertex.log_scale)), coupling_impurity, zero, coupling_impurity);
      // Measured, E(d) / d^2: 0.95 (float32 and float64, clock 2 at h = -3/10), against 2.  This is the
      // truncation error of the quotient, max |P'''| / 6, and not a rounding error, so the bound keeps
      // a factor of two only.  E(d) / E(d / 2): 3.9 to 4.05 (float32), 4.0 (float64).
      expect_central_difference<C>(physical, h, derivative, C::real(2));

      auto const magnetization = spin_magnetization_of<R>(which, q, K, h);
      auto const expected = which == dense::model::potts
                                ? combination<C>(R(C::real(q) / C::real(q - 1)), coupling_impurity,
                                                 R(C::real(-1) / C::real(q - 1)), vertex.tensor)
                                : combination<C>(C::real(1), coupling_impurity, zero, coupling_impurity);
      R const worst = largest_difference<C>(magnetization, expected);
      // Measured, in epsilon times the largest element of the vertex: 1.6 (float32, clock 3) and 1.2
      // (float64, clock 5), against 32.
      EXPECT_TRUE(worst <= 32 * C::epsilon() * largest_modulus<C>(vertex.tensor)) << format_scalar(worst);
    }
}

// The bond matrix has 1 on its diagonal once exp(K) is factored out, so the one-site torus is sum_s w(s).
TYPED_TEST(ModelVertices, SiteWeightIsBoundedForEitherSign)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using math::abs;
  R const K = C::real(9) / 10;
  for (auto const& [which, q] : field_cases())
    for (R const& h : field_values<C>())
    {
      SCOPED_TRACE(trace_name(which, q) + " h=" + format_scalar(h));
      auto const weight = expected_site<C>(which, q, K, h).weight;
      R sum = C::real(0);
      for (R const& value : weight)
      {
        EXPECT_TRUE(value > 0 && value <= 1) << format_scalar(value);
        sum += value;
      }
      expect_equal(*std::max_element(weight.begin(), weight.end()), C::real(1));
      R const trace = dense::torus_trace(spin_vertex_of<R>(which, q, K, h).tensor);
      // Measured, relative: 1.7 eps (float32 and float64, Potts 4), against 32 eps.
      EXPECT_TRUE(relatively_near(trace, sum, 32 * C::epsilon()))
          << format_scalar(trace) << " against " << format_scalar(sum);
    }

  R const log_scale = clock_model::spin_vertex<R>(3, K, C::real(-3) / 10).log_scale;
  R const expected = 2 * K + K * (C::real(3) / 20);
  // Measured: 0 (float32 and float64), against 8 eps.
  EXPECT_TRUE(relatively_near(log_scale, expected, 8 * C::epsilon())) << format_scalar(log_scale);
}

// The state that takes the shift has the exponent 0, so its weight is 1 and not only near it.
TYPED_TEST(ModelVertices, LargestFieldWeightIsExactlyOne)
{
  using C = TypeParam;
  using R = typename C::real_type;
  R const K = C::real(9) / 10;
  auto cases = field_cases();
  cases.emplace_back(dense::model::clock, 7);
  for (auto const& [which, q] : cases)
  {
    SCOPED_TRACE(trace_name(which, q));
    auto const coupling = expected_coupling<C>(which, q);
    int not_one = 0;
    int above_one = 0;
    for (int quarter = -200; quarter <= 200; ++quarter)
    {
      auto const weight = zn_vertex::detail::weights_in_field<R>(q, coupling, K, C::real(quarter) / 4).weight;
      if (*std::max_element(weight.begin(), weight.end()) != 1) ++not_one;
      above_one += static_cast<int>(std::count_if(weight.begin(), weight.end(), [](R const& w) { return w > 1; }));
    }
    EXPECT_EQ(not_one, 0) << "fields of 401 whose largest weight is not 1";
    EXPECT_EQ(above_one, 0) << "weights above 1";
  }
}

// 2 delta(s, 0) = cos(pi s) + 1 and (3/2) delta(s, 0) = cos(2 pi s / 3) + 1/2: the same relation as for the
// bond, so the field h is the same in both models and only the prefactors differ.
TYPED_TEST(ModelVertices, TwoAndThreeStateClockAndPottsShareTheField)
{
  using C = TypeParam;
  using R = typename C::real_type;
  R const K = C::real(9) / 10;
  for (int const q : {2, 3})
    for (R const& h : field_values<C>())
    {
      SCOPED_TRACE("q=" + std::to_string(q) + " h=" + format_scalar(h));
      R const potts_K = q == 2 ? R(2 * K) : R(3 * K / 2);
      auto const clock = clock_model::spin_vertex<R>(q, K, h).tensor;
      auto const potts = potts_model::spin_vertex<R>(q, potts_K, h).tensor;
      R const worst = largest_difference<C>(clock, potts);
      R const worst_impurity = largest_difference<C>(clock_model::spin_magnetization<R>(q, K, h),
                                                     potts_model::spin_magnetization<R>(q, potts_K, h));
      // Measured, in epsilon times the largest element of the vertex: 0 for the vertices (float32 and
      // float64), 0.5 (float32, q = 3) and 0.8 (float64, q = 3) for the impurities, against 16.
      R const bound = 16 * C::epsilon() * largest_modulus<C>(clock);
      EXPECT_TRUE(worst <= bound) << format_scalar(worst);
      EXPECT_TRUE(worst_impurity <= bound) << format_scalar(worst_impurity);
    }
}

TYPED_TEST(ModelVertices, FieldBuildersRefuseBadInput)
{
  using C = TypeParam;
  using R = typename C::real_type;
  R const one = C::real(1), h = C::real(1) / 5;
  R const infinite = scalar_at_precision<R>(std::numeric_limits<double>::infinity(), C::precision());
  R const nan = scalar_at_precision<R>(std::numeric_limits<double>::quiet_NaN(), C::precision());
  for (auto const which : {dense::model::clock, dense::model::potts})
    for (R const& field : {nan, infinite, R(-infinite)})
    {
      SCOPED_TRACE(trace_name(which, 3) + " h=" + format_scalar(field));
      EXPECT_THROW(static_cast<void>(spin_vertex_of<R>(which, 3, one, field)), std::invalid_argument);
      EXPECT_THROW(static_cast<void>(charge_vertex_of<R>(which, 3, one, field)), std::invalid_argument);
      EXPECT_THROW(static_cast<void>(spin_magnetization_of<R>(which, 3, one, field)), std::invalid_argument);
      EXPECT_THROW(static_cast<void>(charge_magnetization_of<R>(which, 3, one, field)), std::invalid_argument);
    }

  std::vector<R> const pair{one, one};
  auto const expect_refused = [](int q, std::vector<R> const& lambda, std::vector<R> const& coupling,
                                 std::vector<R> const& observable, R const& K, R const& field) {
    EXPECT_THROW(static_cast<void>(zn_vertex::spin_site_impurity<R>(q, lambda, coupling, observable, K, field)),
                 std::invalid_argument);
    EXPECT_THROW(static_cast<void>(zn_vertex::charge_site_impurity<R>(q, lambda, coupling, observable, K, field)),
                 std::invalid_argument);
  };
  auto const expect_vertex_refused = [](int q, std::vector<R> const& lambda, std::vector<R> const& coupling, R const& K,
                                        R const& field) {
    EXPECT_THROW(static_cast<void>(zn_vertex::spin_in_field<R>(q, lambda, coupling, K, field)), std::invalid_argument);
    EXPECT_THROW(static_cast<void>(zn_vertex::charge_in_field<R>(q, lambda, coupling, K, field)),
                 std::invalid_argument);
  };
  for (std::vector<R> const& wrong : {std::vector<R>{}, std::vector<R>{one}, std::vector<R>{one, one, one}})
  {
    SCOPED_TRACE("a list of " + std::to_string(wrong.size()) + " entries");
    expect_vertex_refused(2, wrong, pair, one, h);
    expect_vertex_refused(2, pair, wrong, one, h);
    expect_refused(2, wrong, pair, pair, one, h);
    expect_refused(2, pair, wrong, pair, one, h);
    expect_refused(2, pair, pair, wrong, one, h);
  }
  for (R const& value : {nan, infinite, R(-infinite)})
    for (std::vector<R> const& undefined : {std::vector<R>{value, one}, std::vector<R>{one, value}})
    {
      SCOPED_TRACE("a list with the entries " + format_scalar(undefined[0]) + ", " + format_scalar(undefined[1]));
      expect_vertex_refused(2, pair, undefined, one, h);
      expect_refused(2, pair, undefined, pair, one, h);
      expect_refused(2, pair, pair, undefined, one, h);
    }
  {
    SCOPED_TRACE("a prefactor out of range");
    // The largest power of two of the scalar: finite, and 4 times it is not.
    R large = one;
    while (math::isfinite(R(2 * large)))
      large = 2 * large;
    R const K = C::real(4);
    ASSERT_TRUE(math::isfinite(large));
    expect_vertex_refused(2, pair, pair, K, large);
    expect_refused(2, pair, pair, pair, K, large);
    for (auto const which : {dense::model::clock, dense::model::potts})
    {
      EXPECT_THROW(static_cast<void>(spin_vertex_of<R>(which, 3, K, large)), std::invalid_argument);
      EXPECT_THROW(static_cast<void>(charge_vertex_of<R>(which, 3, K, large)), std::invalid_argument);
      EXPECT_THROW(static_cast<void>(spin_magnetization_of<R>(which, 3, K, large)), std::invalid_argument);
      EXPECT_THROW(static_cast<void>(charge_magnetization_of<R>(which, 3, K, large)), std::invalid_argument);
    }
  }
  {
    SCOPED_TRACE("a coupling K that is not positive");
    expect_vertex_refused(2, pair, pair, C::real(0), h);
    expect_refused(2, pair, pair, pair, C::real(-1), h);
  }

  EXPECT_THROW(static_cast<void>(clock_model::field_coupling<R>(1, C::precision())), std::invalid_argument);
  EXPECT_THROW(static_cast<void>(clock_model::order_parameter<R>(1, C::precision())), std::invalid_argument);
  EXPECT_THROW(static_cast<void>(potts_model::field_coupling<R>(1, C::precision())), std::invalid_argument);
  EXPECT_THROW(static_cast<void>(potts_model::order_parameter<R>(1, C::precision())), std::invalid_argument);
}
} // namespace
