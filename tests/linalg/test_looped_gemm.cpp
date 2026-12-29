#include <uni20/async/debug_scheduler.hpp>
#include <uni20/async/tbb_scheduler.hpp>
#include <uni20/core/math.hpp>
#include <uni20/linalg/ops/contract.hpp>
#include <uni20/mdspan/transform_view.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <vector>

namespace
{
using namespace uni20;
namespace la = uni20::linalg;
using Repair = la::LayoutRepair<la::BlasBackend>;
using Shape3 = dextents<index_type, 3>;
using Shape4 = dextents<index_type, 4>;

struct Recorder : async::DebugScheduler
{
    std::size_t concurrency = 4;
    std::vector<std::size_t> sizes;
    std::size_t batch_concurrency() const override { return concurrency; }
    void execute_batch_impl(async::LightweightTaskBatch const& batch) override
    {
      EXPECT_EQ(batch.isolation(), async::BatchIsolation::isolated);
      sizes.push_back(batch.size());
      for (std::size_t i = batch.size(); i-- > 0;)
        batch(i);
    }
};

// C[i,m,n,j] = alpha A[i,m,k] B[k,n,j] + beta C[i,m,n,j].
// Interleaving i and j keeps both residual axes separate. The eight batches
// of eight 64^3 products meet the work threshold only when taken together.
constexpr std::array<index_type, 3> direct_a{4096, 1, 64}, direct_b{1, 64, 4096};
constexpr std::array<index_type, 3> strided_a{2, 16, 1024}, strided_b{2, 128, 8192};
constexpr std::array<index_type, 4> column{64, 1, 4096, 512}, row{64, 4096, 1, 512}, padded{128, 2, 8192, 1024};
auto const axes = la::make_contraction_axes<3, 3>(std::array{std::pair<std::size_t, std::size_t>{2, 0}});

template <class S> auto values(std::size_t count)
{
  std::vector<S> data(count);
  for (std::size_t i = 0; i < count; ++i)
  {
    data[i] = (int(i % 31) - 15) / 17.;
    if constexpr (is_complex_v<S>) data[i].imag((int(i % 23) - 11) / 13.);
  }
  return data;
}

template <class Selector, class A, class B, class S>
void check(Selector selector, A a, B b, std::array<index_type, 4> strides, S beta, std::size_t groups = 4)
{
  layout_stride::mapping<Shape4> const map(Shape4{8, 64, 64, 8}, strides);
  auto initial = values<S>(map.required_span_size());
  if (beta == S{})
    for (std::size_t i = 0; i < initial.size(); i += strides == padded ? 2 : 1)
      initial[i] = S{numeric_limits<double>::quiet_NaN()};

  auto run = [&](auto& output) {
    output = initial;
    mdspan<S, Shape4, layout_stride> c(output.data(), map);
    auto const plan = la::try_make_looped_contraction_gemm_plan(c, a, b, axes);
    ASSERT_TRUE(plan);
    ASSERT_EQ(plan->batch_count, 8u);
    ASSERT_EQ(plan->batch.count, 8u);
    la::dispatch_kernel(la::LoopedGemmContractionBackend{selector}, la::contract_op<3, 3, 1>{.axes = axes}, c, S{1.25},
                        a, b, beta);
  };

  std::vector<S> serial, actual, repeated;
  async::ScopedScheduler none(nullptr);
  ASSERT_NO_FATAL_FAILURE(run(serial));
  // Check one dot product per slice independently of the BLAS/repair path.
  for (index_type i = 0; i < 8; ++i)
    for (index_type j = 0; j < 8; ++j)
    {
      auto const m = 8 * i + j, n = 8 * j + i;
      auto const offset = map(i, m, n, j);
      S sum{};
      for (index_type k = 0; k < a.extent(2); ++k)
        sum += static_cast<S>(a[i, m, k]) * static_cast<S>(b[k, n, j]);
      auto const expected = S{1.25} * sum + (beta == S{} ? S{} : beta * initial[offset]);
      ASSERT_LE(math::abs(serial[offset] - expected), 1e-12 * std::max(1., math::abs(expected)));
    }
  auto compare = [&] {
    for (std::size_t i = 0; i < actual.size(); ++i)
      if (strides == padded && i % 2)
        ASSERT_EQ(actual[i], initial[i]) << i;
      else
        ASSERT_LE(math::abs(actual[i] - serial[i]), 1e-12 * std::max(1., math::abs(serial[i]))) << i;
  };
  {
    Recorder scheduler;
    async::ScopedScheduler installed(&scheduler);
    scheduler.concurrency = 1;
    ASSERT_NO_FATAL_FAILURE(run(actual));
    EXPECT_TRUE(scheduler.sizes.empty());
    EXPECT_EQ(std::memcmp(actual.data(), serial.data(), serial.size() * sizeof(S)), 0);
    scheduler.concurrency = 4;
    ASSERT_NO_FATAL_FAILURE(run(actual));
    if (groups)
      EXPECT_EQ(scheduler.sizes, std::vector<std::size_t>{groups});
    else
      EXPECT_TRUE(scheduler.sizes.empty());
    compare();
  }
  for (auto threads : {2, 4})
  {
    async::TbbScheduler scheduler(threads);
    async::ScopedScheduler installed(&scheduler);
    ASSERT_NO_FATAL_FAILURE(run(actual));
    compare();
    ASSERT_NO_FATAL_FAILURE(run(repeated));
    EXPECT_EQ(std::memcmp(actual.data(), repeated.data(), actual.size() * sizeof(S)), 0);
  }
}

TEST(LoopedGemm, DirectProductsUseWholeContractionWork)
{
  auto data = values<double>(8 * 64 * 64);
  for (int k : {63, 64})
  {
    mdspan<double const, Shape3, layout_stride> a(data.data(), {Shape3{8, 64, k}, direct_a});
    mdspan<double const, Shape3, layout_stride> b(data.data(), {Shape3{k, 64, 8}, direct_b});
    check(la::BlasBackend{}, a, b, column, -0.75, k == 64 ? 4 : 0);
    check(la::BlasBackend{}, a, b, row, -0.75, k == 64 ? 4 : 0);
  }
}

#if UNI20_HAS_MPLAPACK_FLOAT128 && defined(MPLAPACK_BINARY128_MODE) &&                                                 \
    (MPLAPACK_BINARY128_MODE != MPLAPACK_BINARY128_MODE_LDBL)
template <class S> void check_binary128_repair()
{
  // The two non-unit matrix strides force a gather of A. At K = 8 only
  // the full loop reaches 32,768 multiply-adds. Each batch has 4,096.
  std::vector<S> left(2 * 512), right(512);
  for (int u = 0; u < 512; ++u)
  {
    left[2 * u] = S(1 + u % 64);
    right[u] = S(1 + u / 8);
  }
  for (int k : {7, 8})
  {
    mdspan<S const, Shape3, layout_stride> a(left.data(), {Shape3{8, 8, k}, std::array<index_type, 3>{2, 16, 128}});
    mdspan<S const, Shape3, layout_stride> b(right.data(), {Shape3{k, 8, 8}, std::array<index_type, 3>{1, 8, 64}});
    std::vector<S> output(4096, S(-1));
    mdspan<S, Shape4, layout_stride> c(output.data(), {Shape4{8, 8, 8, 8}, std::array<index_type, 4>{8, 1, 512, 64}});
    auto const plan = la::try_make_looped_contraction_gemm_plan(c, a, b, axes);
    ASSERT_TRUE(plan);
    ASSERT_EQ(plan->batch_count, 8u);
    ASSERT_EQ(plan->batch.count, 8u);

    Recorder scheduler;
    async::ScopedScheduler use(&scheduler);
    auto const kernels = la::backend_list{la::BlasBackend{}, Repair{.use_gemm_crossover = false}};
    la::dispatch_kernel(la::LoopedGemmContractionBackend{kernels}, la::contract_op<3, 3, 1>{.axes = axes}, c, S(1), a,
                        b, S(1));
    if (k == 8)
      EXPECT_EQ(scheduler.sizes, (std::vector<std::size_t>{4}));
    else
      EXPECT_TRUE(scheduler.sizes.empty());
    for (int i = 0; i < 8; ++i)
      for (int m = 0; m < 8; ++m)
        for (int n = 0; n < 8; ++n)
          for (int j = 0; j < 8; ++j)
            ASSERT_TRUE((c[i, m, n, j] == S(k * (1 + i + 8 * m) * (1 + n + 8 * j) - 1)));
  }
}

TEST(LoopedGemm, Binary128RepairUsesWholeContractionWork)
{
  check_binary128_repair<float128>();
  check_binary128_repair<complex<float128>>();
}
#endif

TEST(LoopedGemm, ConjugatedProductsWithTransposedOutput)
{
  using S = complex<double>;
  auto data = values<S>(8 * 64 * 64);
  mdspan<S const, Shape3, layout_stride> a(data.data(), {Shape3{8, 64, 64}, direct_a});
  mdspan<S const, Shape3, layout_stride> b(data.data(), {Shape3{64, 64, 8}, direct_b});
  check(la::BlasBackend{}, uni20::conj(a), b, row, S{-0.75, 0.25});
  // The same conjugated input needs a gather for column-major output.
  check(Repair{.use_native_conjugation = false}, uni20::conj(a), b, column, S{-0.75, 0.25});
#if UNI20_HAS_ZGEMM_CONJ_NO_TRANS
  check(la::BlasBackend{}, uni20::conj(a), b, column, S{-0.75, 0.25});
#endif
}

TEST(LoopedGemm, GeneralStridesAndRepairedConjugates)
{
  using S = complex<double>;
  auto data = values<S>(2 * 8 * 64 * 64);
  mdspan<S const, Shape3, layout_stride> a(data.data(), {Shape3{8, 64, 64}, strided_a});
  mdspan<S const, Shape3, layout_stride> b(data.data(), {Shape3{64, 64, 8}, strided_b});
  check(Repair{}, uni20::conj(a), uni20::conj(b), padded, S{});
  check(Repair{}, uni20::conj(a), b, padded, S{-0.75, 0.25});
#if UNI20_HAS_BLIS_GEMM
  check(la::BlasBackend{}, a, uni20::conj(b), padded, S{});
  check(la::BlasBackend{}, uni20::conj(a), b, padded, S{-0.75, 0.25});
#endif
}

TEST(LoopedGemm, ScratchBudgetLimitsParticipantsBeforeAnyWrite)
{
  auto data = values<double>(2 * 8 * 64 * 64);
  mdspan<double const, Shape3, layout_stride> a(data.data(), {Shape3{8, 64, 64}, strided_a});
  mdspan<double const, Shape3, layout_stride> b(data.data(), {Shape3{64, 64, 8}, direct_b});
  constexpr std::size_t bytes = 64 * 64 * sizeof(double);
  check(Repair{.scratch_limit_bytes = bytes}, a, b, column, -0.75, 0);
  check(Repair{.scratch_limit_bytes = 2 * bytes}, a, b, column, -0.75, 2);

  auto original = values<double>(8 * 64 * 64 * 8);
  auto output = original;
  mdspan<double, Shape4, layout_stride> c(output.data(), {Shape4{8, 64, 64, 8}, column});
  Recorder scheduler;
  async::ScopedScheduler installed(&scheduler);
  auto const backend = la::LoopedGemmContractionBackend{Repair{.scratch_limit_bytes = bytes - 1}};
  auto const op = la::contract_op<3, 3, 1>{.axes = axes};
  EXPECT_FALSE(la::try_dispatch_kernel(backend, op, c, 1., a, b, -0.75));
  EXPECT_TRUE(scheduler.sizes.empty());
  EXPECT_EQ(output, original);
}

TEST(LoopedGemm, LargeRepairedEntriesTileOnlyWhenFewerThanParticipants)
{
  constexpr index_type n = 256;
  std::vector<double> data(4 * n * n, 1.), output(2 * n * n);
  mdspan<double const, Shape3, layout_stride> a(data.data(), {Shape3{2, n, n}, std::array<index_type, 3>{2, 4, 4 * n}});
  mdspan<double const, dextents<index_type, 2>, layout_left> b(data.data(), n, n);
  mdspan<double, Shape3, layout_stride> c(output.data(), {Shape3{2, n, n}, std::array<index_type, 3>{n, 1, 2 * n}});
  auto const op = la::contract_op<3, 2, 1>{
      .axes = la::make_contraction_axes<3, 2>(std::array{std::pair<std::size_t, std::size_t>{2, 0}})};
  Recorder scheduler;
  async::ScopedScheduler installed(&scheduler);
  auto check_batches = [&](auto backend) {
    for (std::size_t concurrency : {2, 4})
    {
      scheduler.concurrency = concurrency;
      scheduler.sizes.clear();
      std::ranges::fill(output, -1.);
      la::dispatch_kernel(la::LoopedGemmContractionBackend{backend}, op, c, 1., a, b, 0.);
      if (concurrency == 2)
        EXPECT_EQ(scheduler.sizes, std::vector<std::size_t>{2});
      else
        EXPECT_EQ(scheduler.sizes, (std::vector<std::size_t>{2, 4, 4}));
      EXPECT_TRUE(std::ranges::all_of(output, [](double value) { return value == n; }));
    }
  };
  check_batches(Repair{});
#if UNI20_HAS_BLIS_GEMM
  check_batches(la::BlasBackend{});
#endif
}

TEST(LoopedGemm, LargeProductsTileWhenScratchLimitsTheNumberOfRanges)
{
  // Four products can fill four participants until repair caps the number
  // of ranges. Each product is exactly at the 2^24 tiling threshold.
  constexpr index_type n = 256;
  constexpr std::size_t bytes = n * n * sizeof(double);
  std::vector<double> data(8 * n * n, 1.), output(4 * n * n);
  mdspan<double const, Shape3, layout_stride> a(data.data(), {Shape3{4, n, n}, std::array<index_type, 3>{2, 8, 8 * n}});
  mdspan<double const, dextents<index_type, 2>, layout_left> b(data.data(), n, n);
  mdspan<double, Shape3, layout_stride> c(output.data(), {Shape3{4, n, n}, std::array<index_type, 3>{n, 1, 4 * n}});
  auto const op = la::contract_op<3, 2, 1>{
      .axes = la::make_contraction_axes<3, 2>(std::array{std::pair<std::size_t, std::size_t>{2, 0}})};
  Recorder scheduler;
  scheduler.concurrency = 4;
  async::ScopedScheduler installed(&scheduler);
  auto check_ranges = [&](std::size_t sets, std::vector<std::size_t> const& batches) {
    SCOPED_TRACE(sets);
    scheduler.sizes.clear();
    std::ranges::fill(output, -1.);
    auto const backend = la::LoopedGemmContractionBackend{Repair{.scratch_limit_bytes = sets * bytes}};
    la::dispatch_kernel(backend, op, c, 1., a, b, 0.5);
    EXPECT_EQ(scheduler.sizes, batches);
    EXPECT_TRUE(std::ranges::all_of(output, [](double value) { return value == n - 0.5; }));
  };
  check_ranges(1, {4, 4, 4, 4});
  check_ranges(2, {2, 4, 4, 4, 4});
  check_ranges(4, {4});
}

TEST(LoopedGemm, GroupAdjacentOutputsUnlessReusingAStagedInput)
{
  Recorder scheduler;
  async::ScopedScheduler installed(&scheduler);
  using la::detail::looped_gemm_contraction_backend::Schedule;
  std::array const outer{extent_strides<3>{2, 1, 1, 0}};
  la::gemm_batch_op const batch{.count = 2, .lhs_stride = 0, .rhs_stride = 1, .output_stride = 2};
  auto order = [&](std::size_t groups, std::size_t reuse) {
    Schedule schedule{outer, 4, groups};
    std::vector<index_type> offsets;
    schedule.run(batch, reuse, [&](auto, auto const& origin, bool, bool) { offsets.push_back(origin[0]); });
    return offsets;
  };
  // The recorder visits groups in reverse order.
  EXPECT_EQ(order(1, 0), (std::vector<index_type>{0, 2, 1, 3}));
  EXPECT_EQ(order(2, 0), (std::vector<index_type>{2, 3, 0, 1}));
  EXPECT_EQ(order(2, 1), (std::vector<index_type>{1, 3, 0, 2}));
}

TEST(LoopedGemm, GroupsReuseSharedMatricesAndCoverUnevenRanges)
{
  Recorder scheduler;
  async::ScopedScheduler installed(&scheduler);
  using la::detail::looped_gemm_contraction_backend::Schedule;
  std::array const outer{extent_strides<3>{5, 7, 0, 1}};
  la::gemm_batch_op const batch{.count = 7, .lhs_stride = 1, .rhs_stride = 0, .output_stride = 1};
  for (std::size_t groups : {3, 7})
  {
    Schedule schedule{outer, 35, groups};
    std::array<unsigned, 35> visits{};
    std::size_t gathers = 0;
    schedule.run(batch, 1, [&](auto, auto const& offsets, bool new_a, bool) {
      ASSERT_LT(offsets[0], 35);
      ++visits[offsets[0]];
      gathers += new_a;
    });
    EXPECT_TRUE(std::ranges::all_of(visits, [](auto count) { return count == 1; }));
    // Each of seven shared inputs is gathered once, plus one for each
    // group boundary that falls in the middle of a run of five products.
    EXPECT_EQ(gathers, groups == 7 ? 7u : 9u);
  }
}
} // namespace
