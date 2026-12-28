#include <uni20/async/debug_scheduler.hpp>
#include <uni20/async/tbb_scheduler.hpp>
#include <uni20/linalg/ops/gemm_batch.hpp>
#include <uni20/mdspan/transform_view.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <oneapi/tbb/global_control.h>
#include <vector>

namespace
{
using namespace uni20;
namespace host = uni20::linalg::blas;
using Shape = dextents<index_type, 2>;

struct RecordingScheduler : async::DebugScheduler
{
    std::size_t concurrency = 8;
    std::size_t batch_concurrency() const override { return concurrency; }
    std::vector<std::size_t> sizes;
    void execute_batch_impl(async::LightweightTaskBatch const& batch) override
    {
      EXPECT_EQ(batch.isolation(), async::BatchIsolation::isolated);
      sizes.push_back(batch.size());
      for (std::size_t i = batch.size(); i-- > 0;)
        batch(i);
    }
};

TEST(GemmTiles, WholeCallWithSerialExecutionOrOneTile)
{
  auto check_whole = [](int m, int n, int k) {
    int calls = 0;
    host::detail::for_each_gemm_tile<double>(m, n, k, [&](std::size_t i, std::size_t j, blas_int rows, blas_int cols) {
      ++calls;
      EXPECT_EQ(i, 0u);
      EXPECT_EQ(j, 0u);
      EXPECT_EQ(rows, m);
      EXPECT_EQ(cols, n);
    });
    EXPECT_EQ(calls, 1);
  };
  {
    async::ScopedScheduler none(nullptr);
    check_whole(576, 576, 13824);
    async::DebugScheduler debug;
    async::ScopedScheduler serial(&debug);
    check_whole(576, 576, 13824);
    async::TbbScheduler single(1);
    async::ScopedScheduler one(&single);
    check_whole(576, 576, 13824);
    async::TbbScheduler capped{8, {.maximum_concurrency = 1}};
    async::ScopedScheduler limited(&capped);
    check_whole(576, 576, 13824);
    async::TbbScheduler parallel(8);
    async::ScopedScheduler installed(&parallel);
    using Control = oneapi::tbb::global_control;
    Control const limit(Control::max_allowed_parallelism, 1);
    check_whole(576, 576, 13824);
  }
  RecordingScheduler scheduler;
  async::ScopedScheduler installed(&scheduler);
  check_whole(256, 256, 255);
  check_whole(16, 128, 8192);
  EXPECT_TRUE(scheduler.sizes.empty());
}

TEST(GemmTiles, SmallTeamsCoarsenOnlyGridsWithManySlicesOnBothAxes)
{
  RecordingScheduler scheduler;
  async::ScopedScheduler installed(&scheduler);
  auto check = [&](std::size_t concurrency, int m, int n, int rows, int cols) {
    SCOPED_TRACE(concurrency);
    scheduler.concurrency = concurrency;
    scheduler.sizes.clear();
    int row_slices = 0, col_slices = 0;
    host::detail::for_each_gemm_tile<double>(m, n, 13824, [&](std::size_t i, std::size_t j, blas_int, blas_int) {
      if (j == 0) ++row_slices;
      if (i == 0) ++col_slices;
    });
    EXPECT_EQ(row_slices, rows);
    EXPECT_EQ(col_slices, cols);
    EXPECT_EQ(scheduler.sizes, std::vector<std::size_t>{std::size_t(rows * cols)});
  };
  check(2, 576, 1024, 1, 2);
  check(3, 1024, 576, 3, 1);
  check(4, 576, 576, 2, 2);
  check(8, 576, 576, 5, 5);
  check(32, 1024, 1024, 5, 5);
  check(2, 128, 1024, 1, 5);
}

TEST(GemmTiles, ThresholdIncludesSingletonBatchButHonorsExclusiveArena)
{
  constexpr int n = 256;
  std::vector<double> a(n * n, 1.), b(n * n, 2.), c(n * n);
  mdspan<double const, Shape> lhs(a.data(), n, n), rhs(b.data(), n, n);
  mdspan<double, Shape> output(c.data(), n, n);
  RecordingScheduler scheduler;
  async::ScopedScheduler installed(&scheduler);
  linalg::dispatch_kernel(linalg::BlasBackend{}, linalg::gemm_batch_op{1, 0, 0, 0}, output, 1., lhs, rhs, 0.);
  ASSERT_EQ(scheduler.sizes, std::vector<std::size_t>{4});
  EXPECT_TRUE(std::ranges::all_of(c, [](double x) { return x == 2 * n; }));
  oneapi::tbb::task_arena arena(1);
  arena.execute([&] { host::gemm(output, 1., lhs, rhs, 1., {.exclusive_arena = true}); });
  EXPECT_EQ(scheduler.sizes.size(), 1u);
  EXPECT_TRUE(std::ranges::all_of(c, [](double x) { return x == 4 * n; }));
}

TEST(GemmTiles, ScheduledEntriesTileOnlyWhenFewerThanParticipants)
{
  constexpr int n = 256;
  std::vector<double> a(n * n, 1.), c(3 * n * n);
  mdspan<double const, Shape> lhs(a.data(), n, n);
  mdspan<double, Shape> output(c.data(), n, n);
  RecordingScheduler scheduler;
  async::ScopedScheduler installed(&scheduler);
  linalg::gemm_batch_op const batch{3, 0, 0, n * n};
  for (std::size_t concurrency : {2, 3, 4})
  {
    SCOPED_TRACE(concurrency);
    scheduler.concurrency = concurrency;
    scheduler.sizes.clear();
    std::ranges::fill(c, -1.);
    linalg::dispatch_kernel(linalg::BlasBackend{}, batch, output, 1., lhs, lhs, 0.);
    if (concurrency == 4)
      EXPECT_EQ(scheduler.sizes, (std::vector<std::size_t>{3, 4, 4, 4}));
    else
      EXPECT_EQ(scheduler.sizes, std::vector<std::size_t>{3});
    EXPECT_TRUE(std::ranges::all_of(c, [](double x) { return x == n; }));
  }

  scheduler.concurrency = 2;
  scheduler.sizes.clear();
  linalg::dispatch_kernel(linalg::PortableGemmBatchBackend{linalg::BlasBackend{}}, batch, output, 1., lhs, lhs, 1.);
  EXPECT_EQ(scheduler.sizes, (std::vector<std::size_t>{4, 4, 4}));
  EXPECT_TRUE(std::ranges::all_of(c, [](double x) { return x == 2 * n; }));
}

TEST(GemmTiles, TwoNonunitStridesPreserveGaps)
{
  constexpr index_type n = 256;
  std::vector<double> a(2 * n * n, -1.), b(a), c(a);
  layout_stride::mapping<Shape> const map(Shape{n, n}, std::array<index_type, 2>{2, 2 * n});
  mdspan<double const, Shape, layout_stride> lhs(a.data(), map), rhs(b.data(), map);
  mdspan<double, Shape, layout_stride> output(c.data(), map);
  for (index_type i = 0; i < n; ++i)
    for (index_type j = 0; j < n; ++j)
    {
      a[2 * (i + j * n)] = i + 1;
      b[2 * (i + j * n)] = j + 1;
    }
  auto check = [&](auto backend) {
    RecordingScheduler scheduler;
    async::ScopedScheduler installed(&scheduler);
    std::fill(c.begin(), c.end(), -1.);
    linalg::dispatch_kernel(backend, linalg::gemm_op{}, output, 1., lhs, rhs, 0.);
    ASSERT_EQ(scheduler.sizes, std::vector<std::size_t>{4});
    for (index_type i = 0; i < n; ++i)
      for (index_type j = 0; j < n; ++j)
      {
        ASSERT_EQ((output[i, j]), n * (i + 1) * (j + 1));
        ASSERT_EQ(c[2 * (i + j * n) + 1], -1.);
      }
  };
  check(linalg::LayoutRepair<linalg::BlasBackend>{});
#if UNI20_HAS_BLIS_GEMM
  check(linalg::BlasBackend{});
#endif
}

template <class S> void check_tiles()
{
  using R = make_real_t<S>;
  constexpr index_type m = 577, n = 601, k = 53;
  // Unequal, nonintegral data make a changed reduction order visible.
  auto value = [](int i) {
    R const x = R(i % 113 - 56) / R(111);
    if constexpr (Complex<S>)
      return S{x, R(i % 97 - 48) / R(89)};
    else
      return x;
  };
  std::vector<S> a(m * k), b(k * n);
  for (int i = 0; i < m * k; ++i)
    a[i] = value(i * 7);
  for (int i = 0; i < k * n; ++i)
    b[i] = value(i * 5 + 3);
  mdspan<S const, Shape, layout_left> lhs(a.data(), m, k), rhs(b.data(), k, n);
  for (bool row_major : {false, true})
  {
    SCOPED_TRACE(row_major);
    // The row-major plan computes B^T A^H. Both inputs in the column-major
    // plan are untransformed. Leave guard elements around every row or column.
    auto const inner = row_major ? n : m;
    auto const outer = row_major ? m : n;
    auto const ld = inner + 7;
    std::array<index_type, 2> const strides{row_major ? ld : 1, row_major ? 1 : ld};
    layout_stride::mapping<Shape> const mapping(Shape{m, n}, strides);
    S const alpha = value(62), beta = row_major ? value(37) : S{};
    auto run = [&] {
      std::vector<S> c(ld * outer, S{17});
      mdspan<S, Shape, layout_stride> output(c.data() + 3, mapping);
      for (index_type i = 0; i < m; ++i)
        for (index_type j = 0; j < n; ++j)
          output[i, j] = row_major ? value(i + j) : S{numeric_limits<R>::quiet_NaN()};
      if (row_major)
        host::gemm(output, alpha, uni20::conj(lhs), rhs, beta);
      else
        host::gemm(output, alpha, lhs, rhs, beta);
      return c;
    };

    async::ScopedScheduler none(nullptr);
    auto const whole = run();
    {
      async::DebugScheduler debug;
      async::ScopedScheduler serial(&debug);
      auto const actual = run();
      EXPECT_EQ(std::memcmp(actual.data(), whole.data(), whole.size() * sizeof(S)), 0);
    }
    for (int concurrency : {1, 2, 4, 8})
    {
      SCOPED_TRACE(concurrency);
      async::TbbScheduler scheduler(concurrency);
      async::ScopedScheduler installed(&scheduler);
      auto const actual = run();
      if (scheduler.batch_concurrency() == 1)
      {
        EXPECT_EQ(std::memcmp(actual.data(), whole.data(), whole.size() * sizeof(S)), 0);
        continue;
      }
      auto const repeated = run();
      EXPECT_EQ(std::memcmp(actual.data(), repeated.data(), actual.size() * sizeof(S)), 0);
      R const tolerance = R(8 * k) * numeric_limits<R>::epsilon();
      for (index_type i = 0; i < ld * outer; ++i)
      {
        if (i % ld < 3 || i % ld >= 3 + inner)
          ASSERT_EQ(actual[i], S{17});
        else
          ASSERT_LE(math::abs(actual[i] - whole[i]), tolerance * std::max(R{1}, math::abs(whole[i]))) << i;
      }
    }
  }
}

TEST(GemmTiles, Float) { check_tiles<float>(); }
TEST(GemmTiles, Double) { check_tiles<double>(); }
TEST(GemmTiles, ComplexFloat) { check_tiles<cfloat>(); }
TEST(GemmTiles, ComplexDouble) { check_tiles<cdouble>(); }
} // namespace
