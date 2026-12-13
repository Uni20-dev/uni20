#include <uni20/async/debug_scheduler.hpp>
#include <uni20/mdspan/layout_signed_stride.hpp>
#include <uni20/tensor/copy.hpp>
#include <uni20/tensor/transform.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory_resource>
#include <numeric>
#include <string>
#include <vector>

namespace
{
using namespace uni20;
using namespace uni20::linalg;

template <class T> using VectorSpan = mdspan<T, dextents<index_type, 1>>;

// Count submissions deterministically, even on machines with only one worker.
class BatchCounter : public async::DebugScheduler {
  public:
    std::size_t submissions = 0;
    std::size_t items = 0;

  private:
    void execute_batch_impl(async::LightweightTaskBatch const& batch) override
    {
      ++submissions;
      items += batch.size();
      for (std::size_t i = 0; i < batch.size(); ++i)
        batch(i);
    }
};

TEST(TiledPermutation, CopyThresholdUsesPayloadBytesAndHonorsInstalledScheduler)
{
  constexpr index_type limit = tiled_detail::parallel_copy_threshold / sizeof(double);
  std::vector<double> source(limit, 1.), output(limit);
  BatchCounter scheduler;
  async::ScopedScheduler scope(&scheduler);
  for (auto count : {limit - 1, limit})
  {
    VectorSpan<double const> src(source.data(), count);
    VectorSpan<double> dst(output.data(), count);
    copy(CpuTilingBackend{}, dst, src);
    EXPECT_EQ(scheduler.submissions, count == limit ? 1U : 0U);
  }
  EXPECT_EQ(source, output);
}

TEST(TiledPermutation, CopyAssignsOverlappingEmptyMember)
{
  struct Tag
  {};
  struct Record
  {
      [[no_unique_address]] Tag tag;
      unsigned char marker;
  };
  Record input{{}, 17}, output{{}, 34};
  mdspan<Tag const, dextents<index_type, 0>> src(&input.tag);
  mdspan<Tag, dextents<index_type, 0>> dst(&output.tag);
  copy(CpuTilingBackend{}, dst, src);
  EXPECT_EQ(output.marker, 34);
}

void check_transpose_tiles(index_type magnitude, std::size_t expected_items, index_type planes = 1)
{
  using Shape = dextents<index_type, 3>;
  Shape const shape(48, 1024 / planes, planes);
  for (index_type stride : {magnitude, -magnitude})
  {
    SCOPED_TRACE(stride);
    layout_signed_stride::mapping<Shape> const mapping(shape, std::array<index_type, 3>{stride, 1, 48 * magnitude});
    std::vector<double> source(mapping.required_span_size()), output(48 * 1024);
    std::iota(source.begin(), source.end(), 1.);
    mdspan<double const, Shape, layout_signed_stride> input(source.data(), mapping);
    mdspan<double, Shape, layout_left> dst(output.data(), shape);
    BatchCounter scheduler;
    async::ScopedScheduler scope(&scheduler);
    copy(CpuTilingBackend{}, dst, input);

    // 192 square 16x16 tiles in groups of 16, or 32 whole 48x32 tiles in pairs.
    EXPECT_EQ(scheduler.items, expected_items);
    for (index_type k = 0; k < planes; ++k)
      for (index_type j = 0; j < 1024 / planes; ++j)
        for (index_type i = 0; i < 48; ++i)
          ASSERT_EQ((dst[i, j, k]), (input[i, j, k]));
  }
}

TEST(TiledPermutation, PowerOfTwoSourceStrideUsesSquareTiles)
{
  check_transpose_tiles(256, 12, 4); // 2 KiB is a power of two below one page.
  check_transpose_tiles(1024, 12);
  check_transpose_tiles(1032, 16);
}

TEST(TiledPermutation, FourKiBMultipleSourceStrideUsesSquareTiles)
{
  check_transpose_tiles(1536, 12);
  check_transpose_tiles(1544, 16);
  check_transpose_tiles(2304, 16); // HOTRG D=48 has an 18 KiB stride.
}

TEST(TiledPermutation, FloatingUnitRoundsIntegerInput)
{
  std::int64_t const rounded = std::int64_t{1} << 53;
  std::int64_t input = rounded + 1, output = 0;
  VectorSpan<std::int64_t const> src(&input, 1);
  VectorSpan<std::int64_t> dst(&output, 1);
  assign_transform(CpuTilingBackend{}, dst, scale{1.0}, src);
  EXPECT_EQ(output, rounded);
  output = 0;
  transform_inplace(CpuTilingBackend{}, dst, axpby{1.0, 0.0}, src);
  EXPECT_EQ(output, rounded);
}

TEST(TiledPermutation, FractionalCoefficientConvertsAfterAccumulation)
{
  int const input = 3;
  int output = 0;
  VectorSpan<int const> src(&input, 1);
  VectorSpan<int> dst(&output, 1);
  using Out = decltype(dst);
  using In = decltype(src);
  static_assert(probe_dispatch_kernel_types<CpuTilingBackend, transform_op<scale<double>>, Out, In>() ==
                KernelTypeAcceptance::maybe);
  static_assert(probe_dispatch_kernel_types<CpuTilingBackend, transform_inplace_op<axpby<double>>, Out, In>() ==
                KernelTypeAcceptance::maybe);
  using RealOut = VectorSpan<double>;
  using RealIn = VectorSpan<double const>;
  static_assert(probe_dispatch_kernel_types<CpuTilingBackend, transform_op<scale<cdouble>>, RealOut, RealIn>() ==
                KernelTypeAcceptance::no);
  static_assert(probe_dispatch_kernel_types<CpuTilingBackend, transform_inplace_op<add_scaled<cdouble>>, RealOut,
                                            RealIn>() == KernelTypeAcceptance::no);
  static_assert(probe_dispatch_kernel_types<CpuTilingBackend, transform_inplace_op<axpby<cdouble>>, RealOut, RealIn>() ==
                KernelTypeAcceptance::no);

  assign_transform(CpuTilingBackend{}, dst, scale{0.5}, src);
  EXPECT_EQ(output, 1);
  output = -2;
  transform_inplace(CpuTilingBackend{}, dst, axpby{0.5, 1.0}, src);
  EXPECT_EQ(output, 0);
  output = -2;
  transform_inplace(CpuTilingBackend{}, dst, add_scaled{0.5}, src);
  EXPECT_EQ(output, 0);
}

TEST(TiledPermutation, AllocatorAwareAssignmentStaysOnCaller)
{
  BatchCounter scheduler;
  async::ScopedScheduler scope(&scheduler);
  std::pmr::unsynchronized_pool_resource pool;
  std::pmr::vector<std::pmr::string> outputs(&pool);
  std::size_t const count = 4097;
  outputs.resize(count);
  std::vector<std::pmr::string> inputs(count, std::pmr::string(80, 'x'));
  VectorSpan<std::pmr::string const> src(inputs.data(), count);
  VectorSpan<std::pmr::string> dst(outputs.data(), count);
  copy(CpuTilingBackend{}, dst, src);
  EXPECT_EQ(scheduler.submissions, 0u);
  EXPECT_TRUE(std::equal(outputs.begin(), outputs.end(), inputs.begin()));
}

TEST(TiledPermutation, CustomCoefficientStaysOnCallerForNativeElements)
{
  struct Factor
  {
      double value;
      bool operator==(Factor const&) const = default;
      double operator*(double x) const { return value * x; }
  };
  BatchCounter scheduler;
  async::ScopedScheduler scope(&scheduler);
  std::vector<double> inputs(20001, 4.), outputs(inputs.size());
  VectorSpan<double const> src(inputs.data(), inputs.size());
  VectorSpan<double> dst(outputs.data(), outputs.size());
  assign_transform(CpuTilingBackend{}, dst, scale{2.}, src);
  EXPECT_EQ(scheduler.submissions, 1u);
  assign_transform(CpuTilingBackend{}, dst, scale{Factor{3.}}, src);
  EXPECT_EQ(scheduler.submissions, 1u);
  EXPECT_TRUE(std::ranges::all_of(outputs, [](double x) { return x == 12.; }));
}

// Even a trivially copyable value can overload the arithmetic used by a named operation.
struct Element
{
    int value;
    Element operator+(Element other) const { return {value + other.value}; }
    Element operator*(Element other) const { return {value * other.value}; }
    bool operator==(Element const&) const = default;
};

template <class T> void check_named_operations(std::size_t expected_submissions)
{
  BatchCounter scheduler;
  async::ScopedScheduler scope(&scheduler);
  constexpr index_type count = 20001;
  std::vector<T> x(count, T{2}), y(count, T{3}), z(count, T{4}), output(count);
  VectorSpan<T const> a(x.data(), count), b(y.data(), count), c(z.data(), count);
  VectorSpan<T> dst(output.data(), count);
  auto check = [&](auto op, T expected, auto&... inputs) {
    scheduler.submissions = 0;
    assign_transform(CpuTilingBackend{}, dst, op, inputs...);
    EXPECT_EQ(scheduler.submissions, expected_submissions);
    EXPECT_TRUE(std::ranges::all_of(output, [&](T const& result) { return result == expected; }));
  };
  check(square{}, T{4}, a);
  check(add{}, T{5}, a, b);
  check(multiply_add{}, T{10}, a, b, c);
}

TEST(TiledElementwise, NativeArithmeticUsesWorkersForEveryArity) { check_named_operations<int>(1); }

TEST(TiledElementwise, OverloadedArithmeticStaysOnCallerForEveryArity) { check_named_operations<Element>(0); }

#if UNI20_HAS_MPREAL
TEST(TiledPermutation, FinitePrecisionUnitRoundsExactAndRejectsMixedPrecision)
{
  auto p = Precision::bits(80);
  auto one = mpreal(1, p);
  auto input = mpreal("1/3", Precision::exact());
  mpreal output;
  VectorSpan<mpreal const> src(&input, 1);
  VectorSpan<mpreal> dst(&output, 1);
  auto check = [&](auto operation) {
    input.reset(); // Both keep the precision of their last value otherwise.
    input = mpreal("1/3", Precision::exact());
    output.reset();
    output = mpreal{};
    operation();
    EXPECT_EQ(output.precision(), p);
    EXPECT_TRUE(output == mpreal("1/3", p));
    input = mpreal(1, Precision::bits(96));
    EXPECT_THROW(operation(), std::invalid_argument);
  };
  check([&] { assign_transform(CpuTilingBackend{}, dst, scale{one}, src); });
  check([&] { transform_inplace(CpuTilingBackend{}, dst, axpby{one, mpreal{0}}, src); });
}

TEST(TiledPermutation, ScalingUsesCallerMpfrExponentRangeForEveryTile)
{
  BatchCounter scheduler;
  async::ScopedScheduler scope(&scheduler);
  auto p = Precision::bits(80);
  std::vector<mpreal> inputs(4097, mpreal(8, p)), outputs(inputs.size());
  VectorSpan<mpreal const> src(inputs.data(), inputs.size());
  VectorSpan<mpreal> dst(outputs.data(), outputs.size());
  struct RestoreEnvironment
  {
      mpfr_exp_t emax = mpfr_get_emax();
      mpfr_flags_t flags = mpfr_flags_save();
      ~RestoreEnvironment()
      {
        mpfr_set_emax(emax);
        mpfr_flags_restore(flags, MPFR_FLAGS_ALL);
      }
  } restore;
  ASSERT_EQ(mpfr_set_emax(4), 0);
  auto check_overflow = [&] {
    EXPECT_EQ(scheduler.submissions, 0u);
    EXPECT_TRUE(std::ranges::all_of(outputs, [](auto const& x) { return mpfr_inf_p(x.native_handle()); }));
  };
  assign_transform(CpuTilingBackend{}, dst, scale{mpreal(4, p)}, src);
  check_overflow();
  std::ranges::fill(outputs, mpreal(0, p));
  assign_transform(CpuTilingBackend{}, dst, multiply_add{}, src, src, src);
  check_overflow();
}
#endif
} // namespace
