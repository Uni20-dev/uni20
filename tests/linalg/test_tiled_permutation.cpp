#include "../numerics/scalar_precision_context.hpp"
#include <uni20/async/debug_scheduler.hpp>
#include <uni20/async/tbb_scheduler.hpp>
#include <uni20/linalg/dispatch_diagnostics.hpp>
#include <uni20/mdspan/layout_signed_stride.hpp>
#include <uni20/tensor/copy.hpp>
#include <uni20/tensor/permute.hpp>
#include <uni20/tensor/transform.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace
{
using namespace uni20;
using namespace uni20::linalg;

template <std::size_t Rank> using Shape = dextents<index_type, Rank>;
template <std::size_t Rank> using Map = layout_signed_stride::mapping<Shape<Rank>>;

template <std::size_t Rank> auto permutation_map(std::mt19937& rng, std::array<index_type, Rank> const& extents)
{
  std::array<std::size_t, Rank> order;
  std::iota(order.begin(), order.end(), 0);
  std::shuffle(order.begin(), order.end(), rng);
  std::array<index_type, Rank> strides;
  index_type step = 1;
  for (auto axis : order)
  {
    strides[axis] = rng() % 2 ? step : -step;
    step = step * extents[axis] + rng() % 3;
  }
  return Map<Rank>{Shape<Rank>(extents), strides};
}

template <std::size_t Rank> void compare_permutations(std::mt19937& rng)
{
  for (int sample = 0; sample < 8; ++sample)
  {
    std::array<index_type, Rank> extents;
    for (auto& extent : extents)
      extent = 1 + 2 * (rng() % 4);
    auto a = permutation_map(rng, extents);
    auto b = permutation_map(rng, extents);
    std::vector<double> src(a.required_span_size() + 5), dst(b.required_span_size() + 7, -0.5), ref = dst;
    std::iota(src.begin(), src.end(), -17.0);
    mdspan<double const, Shape<Rank>, layout_signed_stride> in(src.data() + 2, a);
    mdspan<double, Shape<Rank>, layout_signed_stride> out(dst.data() + 3, b), expected(ref.data() + 3, b);
    copy(CpuTilingBackend{}, out, in);
    copy(CpuReferenceBackend{}, expected, in);
    EXPECT_EQ(dst, ref);
    for (double beta : {0., 1., -3.})
    {
      transform_inplace(CpuTilingBackend{}, out, axpby{2., beta}, in);
      transform_inplace(CpuReferenceBackend{}, expected, axpby{2., beta}, in);
      EXPECT_EQ(dst, ref);
    }
  }
}

TEST(TiledPermutation, MatchesReferenceForSignedOffsetPermutations)
{
  std::mt19937 rng{268};
  compare_permutations<1>(rng);
  compare_permutations<2>(rng);
  compare_permutations<3>(rng);
  compare_permutations<4>(rng);
  compare_permutations<5>(rng);
  compare_permutations<6>(rng);
}

TEST(TiledPermutation, ShortCommonRunsAndDefaultPackingCrossover)
{
  Tensor<double, 3> input(7, 11, 137);
  std::iota(&input[0, 0, 0], &input[0, 0, 0] + input.size(), 1.);
  auto view = permute<0, 2, 1>(input);
  Tensor<double, 3> got(uninitialized, view.extents()), expected(uninitialized, view.extents());
  copy(CpuReferenceBackend{}, expected, view);
  copy(CpuTilingBackend{}, got, view);
  EXPECT_EQ(std::memcmp(&got[0, 0, 0], &expected[0, 0, 0], got.size() * sizeof(double)), 0);
  Tensor<double, 3> small(2, 8, 128), output(2, 128, 8);
  auto skinny = permute<0, 2, 1>(small);
  std::vector<dispatch_diagnostics::event> events;
  dispatch_diagnostics::scoped_sink capture([&](auto const& e) { events.push_back(e); });
  copy(output, skinny);
  copy(CpuTilingBackend{}, output, skinny);
#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS
  ASSERT_EQ(events.size(), 2U);
  EXPECT_EQ(events[0].selected_backend(), CpuReferenceBackend::name);
  EXPECT_EQ(events[1].selected_backend(), CpuTilingBackend::name);
#endif
}

TEST(TiledPermutation, RankFiveTransposePreservesEveryBitAcrossPartialTiles)
{
  // Coalescing the first two input axes gives 323 rows. Copy 35 elements
  // per row, including the last three rows after ten full tiles.
  Tensor<double, 5> src(uninitialized, 17, 19, 35, 2, 9);
  for (index_type i = 0; i < src.size(); ++i)
  {
    // Distinct signaling NaN payloads expose both a wrong index and arithmetic.
    std::uint64_t const bits = i == 0 ? 0x8000000000000000ULL : 0x7ff0000000000000ULL + i;
    std::memcpy(src.data() + i, &bits, sizeof(bits));
  }
  auto view = permute<2, 4, 0, 1, 3>(src);
  Tensor<double, 5> dst(view.extents());
  copy(CpuTilingBackend{}, dst, view);
  for (int concurrency : {1, 4})
  {
    SCOPED_TRACE(concurrency);
    async::TbbScheduler scheduler(concurrency);
    async::ScopedScheduler scope(&scheduler);
    Tensor<double, 5> parallel(view.extents()), restored(src.extents());
    auto output = permute<2, 4, 0, 1, 3>(restored);
    copy(CpuTilingBackend{}, parallel, view);
    copy(CpuTilingBackend{}, output, parallel);
    EXPECT_EQ(std::memcmp(parallel.data(), dst.data(), dst.size() * sizeof(double)), 0);
    EXPECT_EQ(std::memcmp(restored.data(), src.data(), src.size() * sizeof(double)), 0);
  }
  for (index_type r = 0; r < 2; ++r)
    for (index_type j = 0; j < 19; ++j)
      for (index_type i = 0; i < 17; ++i)
        for (index_type d = 0; d < 9; ++d)
          for (index_type k = 0; k < 35; ++k)
            ASSERT_EQ(std::memcmp(&dst[k, d, i, j, r], &src[i, j, k, r, d], sizeof(double)), 0);
}

TEST(TiledPermutation, ShortRunsMatchReferenceInReversedPaddedView)
{
  // The first seven elements are contiguous. Leave two sentinels between runs.
  Tensor<double, 3> src(7, 131, 73);
  std::iota(src.data(), src.data() + src.size(), 1.);
  mdspan<double const, Shape<3>, layout_left> input(src.data(), 7, 131, 73);
  Map<3> const mapping(Shape<3>(7, 131, 73), std::array<index_type, 3>{1, -9 * 73, 9});
  std::vector<double> actual(mapping.required_span_size() + 2, -1.), reference = actual;
  mdspan<double, Shape<3>, layout_signed_stride> dst(actual.data() + 1, mapping);
  mdspan<double, Shape<3>, layout_signed_stride> expected(reference.data() + 1, mapping);
  copy(CpuReferenceBackend{}, expected, input);

  async::TbbScheduler scheduler(4);
  async::ScopedScheduler scope(&scheduler);
  copy(CpuTilingBackend{}, dst, input);
  EXPECT_EQ(actual, reference);
}

TEST(TiledPermutation, ScalarEmptyAndParallelTileEdges)
{
  double src = 23, dst = 7;
  mdspan<double, Shape<0>> scalar_out(&dst);
  mdspan<double const, Shape<0>> scalar_in(&src);
  copy(CpuTilingBackend{}, scalar_out, scalar_in);
  EXPECT_EQ(dst, 23);
  mdspan<double, Shape<2>> empty_out(nullptr, 0, 9);
  mdspan<double const, Shape<2>> empty_in(nullptr, 0, 9);
  copy(CpuTilingBackend{}, empty_out, empty_in);

  async::TbbScheduler scheduler(3);
  async::ScopedScheduler scope(&scheduler);
  DenseMatrix<double> a(257, 131), expected(131, 257), b(131, 257);
  for (index_type j = 0; j < 131; ++j)
    for (index_type i = 0; i < 257; ++i)
      a[i, j] = double(i - 2 * j);
  auto view = permute<1, 0>(a);
  copy(CpuReferenceBackend{}, expected, view);
  copy(CpuTilingBackend{}, b, view);
  for (index_type j = 0; j < 257; ++j)
    for (index_type i = 0; i < 131; ++i)
      ASSERT_EQ((b[i, j]), (expected[i, j]));
}

template <class T> class TiledRepresentation : public testing::Test {};
using IeeeTypes = testing::Types<float, double, cfloat, cdouble>;
TYPED_TEST_SUITE(TiledRepresentation, IeeeTypes);

TYPED_TEST(TiledRepresentation, CopyUnitScaleAndZeroBetaPreserveBits)
{
  using T = TypeParam;
  using R = make_real_t<T>;
  using Word = std::conditional_t<sizeof(R) == 4, std::uint32_t, std::uint64_t>;
  auto const bits = [](std::size_t i) {
    constexpr std::array<Word, 4> patterns{
        Word(sizeof(R) == 4 ? 0x7f80007bULL : 0x7ff000000000007bULL), std::bit_cast<Word>(R(-0.0)),
        std::bit_cast<Word>(std::numeric_limits<R>::infinity()), std::bit_cast<Word>(R(-5))};
    return patterns[i % patterns.size()];
  };
  DenseMatrix<T> a(19, 23), b(23, 19);
  for (index_type j = 0; j < 23; ++j)
    for (index_type i = 0; i < 19; ++i)
    {
      std::array<Word, sizeof(T) / sizeof(Word)> repr{};
      repr[0] = bits(i + j);
      if constexpr (is_complex_v<T>) repr[1] = bits(i + 2 * j + 1);
      std::memcpy(static_cast<void*>(&a[i, j]), repr.data(), sizeof(T));
    }
  auto view = permute<1, 0>(a);
  auto check = [&](auto operation) {
    for (index_type j = 0; j < 19; ++j)
      for (index_type i = 0; i < 23; ++i)
        b[i, j] = T{9};
    operation();
    for (index_type j = 0; j < 19; ++j)
      for (index_type i = 0; i < 23; ++i)
        ASSERT_EQ(std::memcmp(&a[j, i], &b[i, j], sizeof(T)), 0);
  };
  check([&] { copy(CpuTilingBackend{}, b, view); });
  check([&] { assign_transform(CpuTilingBackend{}, b, scale{T{1}}, view); });
  check([&] { transform_inplace(CpuTilingBackend{}, b, axpby{T{1}, T{0}}, view); });
  check([&] { transform_inplace(CpuReferenceBackend{}, b, axpby{T{1}, T{0}}, view); });
}

using test::ScalarPrecisionContext;
template <class Context> class TiledPrecision : public testing::Test {};
using Scalars = testing::Types<ScalarPrecisionContext<float, false>, ScalarPrecisionContext<float, true>,
                               ScalarPrecisionContext<double, false>, ScalarPrecisionContext<double, true>,
                               ScalarPrecisionContext<long double, false>, ScalarPrecisionContext<long double, true>
#if UNI20_HAS_FLOAT128
                               ,
                               ScalarPrecisionContext<float128, false>, ScalarPrecisionContext<float128, true>
#endif
#if UNI20_HAS_MPREAL
                               ,
                               ScalarPrecisionContext<mpreal, false, 192>, ScalarPrecisionContext<mpreal, true, 192>
#endif
                               >;
TYPED_TEST_SUITE(TiledPrecision, Scalars);

TYPED_TEST(TiledPrecision, CopyAndArithmeticAtOperandPrecision)
{
  using C = TypeParam;
  using S = typename C::scalar_type;
  DenseMatrix<S> a(3, 5, C::precision()), b(5, 3, C::precision()), expected(5, 3, C::precision());
  for (index_type j = 0; j < 5; ++j)
    for (index_type i = 0; i < 3; ++i)
      a[i, j] = C::scalar(C::real(i + 2 * j + 1) + C::gap(), C::real(j) - C::gap());
  auto view = permute<1, 0>(a);
  auto compare = [&] {
    for (index_type j = 0; j < 3; ++j)
      for (index_type i = 0; i < 5; ++i)
      {
        ASSERT_TRUE((b[i, j] == expected[i, j]));
        C::expect_precision(b[i, j]);
      }
  };
  copy(CpuReferenceBackend{}, expected, view);
  copy(CpuTilingBackend{}, b, view);
  compare();
  auto alpha = C::scalar(2, -1);
  assign_transform(CpuReferenceBackend{}, expected, scale{alpha}, view);
  assign_transform(CpuTilingBackend{}, b, scale{alpha}, view);
  compare();
  auto accumulate = axpby{C::real(2), C::real(1)};
  transform_inplace(CpuReferenceBackend{}, expected, accumulate, view);
  transform_inplace(CpuTilingBackend{}, b, accumulate, view);
  compare();
  transform_inplace(CpuReferenceBackend{}, expected, add_scaled{alpha}, view);
  transform_inplace(CpuTilingBackend{}, b, add_scaled{alpha}, view);
  compare();
  auto op = axpby{alpha, C::scalar(-3, 2)};
  transform_inplace(CpuReferenceBackend{}, expected, op, view);
  transform_inplace(CpuTilingBackend{}, b, op, view);
  compare();
}

TEST(TiledPermutation, UsesMoveOnlyCoefficientsForScaleAndAxpby)
{
  struct Factor
  {
      int value;
      explicit Factor(int n) : value(n) {}
      Factor(Factor&&) = default;
      bool operator==(Factor const&) const = default;
      double operator*(double element) const { return value * element; }
  };
  DenseMatrix<double> a(2, 3), b(3, 2);
  a[1, 2] = 5;
  auto view = permute<1, 0>(a);
  auto check = [&](auto... backend) {
    assign_transform(backend..., b, scale{Factor{3}}, view);
    EXPECT_EQ((b[2, 1]), 15);
    b[2, 1] = std::numeric_limits<double>::quiet_NaN();
    transform_inplace(backend..., b, axpby{Factor{2}, Factor{0}}, view);
    EXPECT_EQ((b[2, 1]), 10);
    transform_inplace(backend..., b, axpby{Factor{3}, Factor{1}}, view);
    EXPECT_EQ((b[2, 1]), 25);
    transform_inplace(backend..., b, axpby{Factor{-1}, Factor{3}}, view);
    EXPECT_EQ((b[2, 1]), 70);
  };
  check();
  check(CpuReferenceBackend{});
  check(CpuTilingBackend{});
}

TEST(TiledPermutation, ZeroBetaOverwritesNaNsAndComplexProductsMatchHost)
{
  using T = cdouble;
  auto const inf = std::numeric_limits<double>::infinity();
  auto const nan = std::numeric_limits<double>::quiet_NaN();
  DenseMatrix<T> a(3, 5), b(5, 3), expected(5, 3);
  a[1, 2] = T{4, -5};
  b[2, 1] = T{nan, nan};
  auto view = permute<1, 0>(a);
  transform_inplace(CpuTilingBackend{}, b, axpby{2., 0.}, view);
  EXPECT_EQ((b[2, 1]), T(8, -10));
  a[1, 2] = T{inf, nan};
  assign_transform(CpuReferenceBackend{}, expected, scale{T{2, 1}}, view);
  assign_transform(CpuTilingBackend{}, b, scale{T{2, 1}}, view);
  EXPECT_EQ((b[2, 1].real()), (expected[2, 1].real()));
  EXPECT_EQ((b[2, 1].imag()), (expected[2, 1].imag()));
}

TEST(TiledPermutation, RealFactorsAndUnitBetaOnComplexData)
{
  using T = cdouble;
  DenseMatrix<T> a(3, 5), b(5, 3), expected(5, 3);
  a[1, 2] = T{std::numeric_limits<double>::infinity(), 4};
  b[2, 1] = expected[2, 1] = T{2, std::numeric_limits<double>::infinity()};
  auto view = permute<1, 0>(a);
  transform_inplace(CpuReferenceBackend{}, expected, axpby{2., 1.}, view);
  std::vector<dispatch_diagnostics::event> events;
  dispatch_diagnostics::scoped_sink capture([&](auto const& e) { events.push_back(e); });
  transform_inplace(b, axpby{2., 1.}, view);
#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS
  ASSERT_EQ(events.size(), 1U);
  EXPECT_EQ(events.front().selected_backend(), CpuTilingBackend::name);
#endif
  EXPECT_EQ((b[2, 1]), (expected[2, 1]));
  EXPECT_EQ((b[2, 1]), T(std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity()));
  auto conjugated = conj(a.mdspan());
  using Out = decltype(b.mdspan());
  static_assert(probe_dispatch_kernel_types<CpuTilingBackend, copy_op, Out, decltype(conjugated)>() ==
                KernelTypeAcceptance::no);
}
TEST(TiledElementwise, WidestMismatchedInputSelectsRowAndStableTiesChooseFirst)
{
  static_vector<extent_strides<4>, 3> axes;
  axes.emplace_back(3, std::array<std::ptrdiff_t, 4>{24, 1, 9, 24});
  axes.emplace_back(4, std::array<std::ptrdiff_t, 4>{6, 3, 1, 6});
  axes.emplace_back(6, std::array<std::ptrdiff_t, 4>{1, 12, 4, 1});
  auto choose = [&](std::array<std::size_t, 3> bytes) {
    auto remaining = axes;
    auto result = uni20::detail::take_elementwise_axes(remaining, bytes);
    EXPECT_EQ(remaining.size(), 1U);
    EXPECT_EQ(result.column.extent, 6);
    return result;
  };
  auto second = choose({4, 8, 16});
  EXPECT_EQ(second.input, 1U);
  EXPECT_EQ(second.row.extent, 4);
  auto tie = choose({8, 8, 16});
  EXPECT_EQ(tie.input, 0U);
  EXPECT_EQ(tie.row.extent, 3);
  auto aligned = axes;
  for (auto& axis : aligned)
    axis.strides.fill(axis.strides[0]);
  EXPECT_EQ(uni20::detail::take_elementwise_axes(aligned, std::array<std::size_t, 3>{4, 8, 16}).row.extent, 1);
}

TEST(TiledElementwise, MultiplyAddMapsAllInputsOnPartialTiles)
{
  constexpr index_type n = 37;
  Tensor<double, 3> x(n, n, n), y(n, n, n), out(n, n, n);
  for (index_type i = 0; i < n; ++i)
    for (index_type j = 0; j < n; ++j)
      for (index_type k = 0; k < n; ++k)
      {
        x[i, j, k] = i - 3 * j + 5 * k;
        y[i, j, k] = 7 * i + 2 * j - k;
      }
  assign_transform(CpuTilingBackend{}, out, multiply_add{}, x, permute<1, 2, 0>(y), permute<2, 0, 1>(x));
  for (index_type i = 0; i < n; ++i)
    for (index_type j = 0; j < n; ++j)
      for (index_type k = 0; k < n; ++k)
        ASSERT_EQ((out[i, j, k]), (x[i, j, k] * y[k, i, j] + x[j, k, i]));
}
} // namespace
