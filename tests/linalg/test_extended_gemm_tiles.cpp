#include "../numerics/precision_cases.hpp"
#include "gemm_batch_cases.hpp"

#include <uni20/async/debug_scheduler.hpp>
#include <uni20/async/tbb_scheduler.hpp>
#if UNI20_HAS_MPREAL
#include <uni20/core/detail/mpfr_exponent_range.hpp>
#endif
#include <uni20/linalg/backends/blas/packed_gemm.hpp>
#include <uni20/linalg/blas/gemm_tiles.hpp>
#include <uni20/mdspan/transform_view.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <optional>
#include <stdexcept>
#include <vector>

namespace
{
using namespace uni20;
using namespace uni20::linalg;
using test::PrecisionCase;
using test::PrecisionKind;
namespace batch = uni20::test::gemm_batch;
namespace tiles = uni20::linalg::blas::detail;

struct RecordingScheduler : async::DebugScheduler
{
    std::size_t participants = 8;
    std::vector<std::size_t> sizes;
    std::size_t batch_concurrency() const override { return participants; }
    void execute_batch_impl(async::LightweightTaskBatch const& tasks) override
    {
      EXPECT_EQ(tasks.isolation(), async::BatchIsolation::isolated);
      sizes.push_back(tasks.size());
      for (std::size_t i = tasks.size(); i-- > 0;)
        tasks(i);
    }
};

TEST(ExtendedGemmTiles, BalancedRectanglesCoverEveryElementOnce)
{
  RecordingScheduler scheduler;
  async::ScopedScheduler use(&scheduler);
  for (auto participants : {2u, 3u, 4u, 8u})
    for (auto [m, n] : {std::pair{32u, 32u}, std::pair{64u, 64u}, std::pair{137u, 99u}, std::pair{15u, 231u}})
    {
      scheduler.participants = participants;
      std::vector<int> hits(m * n);
      std::vector<std::size_t> areas;
      tiles::execute_extended_gemm(m, n, [&](auto i, auto j, auto rows, auto cols) {
        ASSERT_LE(i + rows, m);
        ASSERT_LE(j + cols, n);
        areas.push_back(rows * cols);
        for (auto u = i; u < i + rows; ++u)
          for (auto v = j; v < j + cols; ++v)
            ++hits[u * n + v];
      });
      EXPECT_TRUE(std::ranges::all_of(hits, [](int count) { return count == 1; }));
      EXPECT_EQ(areas.size() % participants, 0u);
      auto const [small, large] = std::ranges::minmax(areas);
      EXPECT_LE(large * 4, small * 5);
    }
}

TEST(ExtendedGemmTiles, WholeWithOneParticipantOrNoScheduler)
{
  EXPECT_EQ(tiles::extended_gemm_runner(32, 32, 31), nullptr);
  auto run = tiles::extended_gemm_runner(32, 32, 32);
  ASSERT_NE(run, nullptr);
  auto check = [&] {
    int calls = 0;
    run(32, 32, [&](auto i, auto j, auto m, auto n) {
      ++calls;
      EXPECT_EQ(i + j, 0u);
      EXPECT_EQ(m, 32u);
      EXPECT_EQ(n, 32u);
    });
    EXPECT_EQ(calls, 1);
  };
  async::ScopedScheduler none(nullptr);
  check();
  RecordingScheduler scheduler;
  scheduler.participants = 1;
  async::ScopedScheduler use(&scheduler);
  check();
  EXPECT_TRUE(scheduler.sizes.empty());
}

TEST(ExtendedGemmTiles, ExceptionFromOneTileReachesCaller)
{
  async::TbbScheduler scheduler(4);
  async::ScopedScheduler use(&scheduler);
  EXPECT_THROW(tiles::execute_extended_gemm(64, 64,
                                            [](auto i, auto j, auto, auto) {
                                              if (i == 0 && j == 0) throw std::runtime_error("tile failed");
                                            }),
               std::runtime_error);
}

template <class Case> auto unread()
{
  using S = typename Case::scalar_type;
  if constexpr (Case::runtime)
    return S(uninitialized, Case::precision());
  else
    return S(numeric_limits<typename Case::real_type>::quiet_NaN());
}

template <class Case> void check_product()
{
  using S = typename Case::scalar_type;
  constexpr index_type m = 49, n = 51, k = 14;
  // Padded row-major C lowers to B^T A^H for direct BLAS. The packed
  // adapters must instead observe the conjugation through the accessor.
  batch::Case const shape{"row major", {1, 0, 0, 0}, m, n, k, n + 3, true};
  std::vector<S> a(m * k), b(k * n);
  auto value = [](int i) { return Case::scalar(i % 23 + 1, i % 11 - 5) / Case::scalar(29); };
  for (int i = 0; i < m * k; ++i)
    a[i] = value(i * 7);
  for (int i = 0; i < k * n; ++i)
    b[i] = value(i * 5 + 3);
  mdspan<S const, batch::Extents, layout_left> left(a.data(), m, k), rhs(b.data(), k, n);
  auto lhs = uni20::conj(left);
  auto const guard = Case::scalar(17);
  auto run = [&](int alpha, int beta) {
    std::vector<S> result(m * shape.ldc, guard);
    auto out = batch::span(result.data(), shape.output());
    for (index_type i = 0; i < m; ++i)
      for (index_type j = 0; j < n; ++j)
        out[i, j] = beta ? value(i + j) : unread<Case>();
    linalg::detail::dispatch_at_precision<S>(BlasBackend{}, gemm_op{}, Case::precision(), out, Case::scalar(alpha), lhs,
                                             rhs, Case::scalar(beta));
    return result;
  };

  async::ScopedScheduler none(nullptr);
  auto const whole = run(2, -3);
  auto const overwrite = run(2, 0);
  RecordingScheduler recording;
  {
    async::ScopedScheduler use(&recording);
    EXPECT_TRUE(run(2, -3) == whole);
    ASSERT_EQ(recording.sizes.size(), 1u);
    EXPECT_GT(recording.sizes.front(), 1u);
  }
  for (int threads : {2, 8})
  {
    async::TbbScheduler scheduler(threads);
    async::ScopedScheduler use(&scheduler);
    // Exact component comparisons avoid x87 padding and MPFR object addresses.
    EXPECT_TRUE(run(2, -3) == whole);
    auto const actual = run(2, 0);
    EXPECT_TRUE(actual == overwrite);
    for (index_type i = 0; i < m; ++i)
      for (index_type j = 0; j < shape.ldc; ++j)
      {
        auto const& x = actual[i * shape.ldc + j];
        if (j >= n)
          ASSERT_TRUE(x == guard);
        else
        {
          ASSERT_TRUE(uni20::isfinite(x));
          Case::expect_precision(x);
        }
      }
  }
  if constexpr (Case::runtime || Case::binary80_provider)
  {
    // Both output strides are non-unit. Only the logical entries may change.
    constexpr index_type pitch = 2 * n + 1;
    std::vector<S> result(m * pitch, guard);
    batch::Mapping mapping(batch::Extents{m, n}, std::array<index_type, 2>{pitch, 2});
    auto out = batch::span(result.data(), mapping);
    async::ScopedScheduler use(&recording);
    linalg::detail::dispatch_at_precision<S>(BlasBackend{}, gemm_op{}, Case::precision(), out, Case::scalar(2), lhs,
                                             rhs, Case::scalar(0));
    for (index_type i = 0; i < m; ++i)
      for (index_type j = 0; j < pitch; ++j)
      {
        auto const& expected = (j % 2 || j == pitch - 1) ? guard : overwrite[i * shape.ldc + j / 2];
        ASSERT_TRUE(result[i * pitch + j] == expected);
      }
  }

  std::ranges::fill(a, unread<Case>());
  std::ranges::fill(b, unread<Case>());
  async::ScopedScheduler use(&recording);
  auto const scaled = run(0, -2);
  for (index_type i = 0; i < m; ++i)
    for (index_type j = 0; j < n; ++j)
      ASSERT_TRUE(scaled[i * shape.ldc + j] == Case::scalar(-2) * value(i + j));
}

template <class Case, class Selector>
void check_batch(RecordingScheduler& scheduler, Selector selector, index_type n = 16)
{
  using S = typename Case::scalar_type;
  // Eight shared-input products of order 16 reach the threshold together.
  // At order 32 each entry could tile on its own, but must not nest tasks.
  batch::Case const shape{"interleaved", {8, 0, 0, std::size_t(n)}, n, n, n, 8 * n};
  std::vector<S> const a(n * n, Case::scalar(3)), b(n * n, Case::scalar(5));
  std::vector<S> c(8 * n * n, Case::scalar(7));
  auto lhs = batch::span(a.data(), shape.lhs());
  auto rhs = batch::span(b.data(), shape.rhs());
  auto out = batch::span(c.data(), shape.output());
  scheduler.sizes.clear();
  async::ScopedScheduler use(&scheduler);
  linalg::detail::dispatch_at_precision<S>(selector, shape.batch, Case::precision(), out, Case::scalar(2), lhs, rhs,
                                           Case::scalar(-3));
  EXPECT_EQ(scheduler.sizes, (std::vector<std::size_t>{8}));
  auto const expected = Case::scalar(30 * n - 21);
  for (auto const& x : c)
    ASSERT_TRUE(x == expected);
}

template <class Case> void check_batch(RecordingScheduler& scheduler)
{
  check_batch<Case>(scheduler, backend_list{BlasBackend{}, PortableGemmBatchBackend{BlasBackend{}}});
}

#if UNI20_HAS_MPLAPACK_FLOAT80 || UNI20_HAS_MPLAPACK_MPREAL
template <class Case> void check_gemm_storage()
{
  using S = typename Case::scalar_type;
  using R = typename Case::real_type;
  auto const p = Case::precision();
  constexpr index_type n = 32;
  auto mapping = [](bool padded) {
    return batch::Mapping{batch::Extents{n, n}, std::array<index_type, 2>{1, n + padded}};
  };
  // Exact, matching and wider inputs all round once to the operation precision.
  std::array<S, 21> samples;
  for (int i = 0; i < 21; ++i)
  {
    auto x = Case::scalar(R(i + 1), R(i % 5 - 2)) / S(23);
    if constexpr (Case::runtime)
      if (i % 3) x = x.at(Precision::bits(i % 3 == 1 ? p.bit_count() : 301));
    samples[i] = x;
  }
  auto const guard = Case::scalar(-7);
  auto run = [&](bool pad_a, bool pad_b, bool pad_c) {
    std::vector<S> a(n * (n + 1)), b(n * (n + 1)), c(n * (n + 1), guard);
    auto lhs = batch::span(a.data(), mapping(pad_a));
    auto rhs = batch::span(b.data(), mapping(pad_b));
    auto out = batch::span(c.data(), mapping(pad_c));
    for (index_type j = 0; j < n; ++j)
      for (index_type i = 0; i < n; ++i)
      {
        lhs[i, j] = samples[(i + 5 * j) % samples.size()];
        rhs[i, j] = samples[(2 * i + j) % samples.size()];
        out[i, j] = Case::scalar(int(i - j), int(j));
      }
    auto left = make_const_mdspan(lhs), right = make_const_mdspan(rhs);
    linalg::detail::dispatch_at_precision<S>(BlasBackend{}, gemm_op{}, p, out, Case::scalar(2), left, right,
                                             Case::scalar(-3));
    std::vector<S> result;
    for (index_type j = 0; j < n; ++j)
    {
      if (pad_c)
      {
        EXPECT_TRUE(c[j * (n + 1) + n] == guard);
      }
      for (index_type i = 0; i < n; ++i)
      {
        Case::expect_precision(out[i, j]);
        result.push_back(out[i, j]);
      }
    }
    return result;
  };

  // Force all three logical copies for the reference. Compare components
  // exactly for every combination of borrowed and packed operands.
  async::ScopedScheduler none(nullptr);
  auto const reference = run(true, true, true);
  for (int threads : {1, 4})
  {
    async::TbbScheduler scheduler(threads);
    async::ScopedScheduler use(&scheduler);
    for (int mask = 0; mask < 8; ++mask)
    {
      SCOPED_TRACE(testing::Message() << threads << " participants, padding mask " << mask);
      EXPECT_TRUE(run(mask & 1, mask & 2, mask & 4) == reference);
    }
  }

  // Test the storage decision separately, since an unnecessary pack also
  // gives the correct product. A conjugating accessor changes logical values.
  std::vector<S> data(n * (n + 1), Case::scalar(3, 4));
  auto compact = batch::span(data.data(), mapping(false));
  std::optional<DenseMatrix<S>> scratch;
  auto direct = packed_detail::gemm_values<S const>(compact, p, true, scratch);
  EXPECT_EQ(direct.data(), data.data());
  EXPECT_EQ(direct.size(), n * n);
  EXPECT_EQ(packed_detail::gemm_values<S>(compact, p, false, scratch).data(), data.data());
  // A single column is compact even when its unused column stride is padded.
  auto column = batch::span(data.data(), batch::Mapping{batch::Extents{n, 1}, std::array<index_type, 2>{1, n + 1}});
  EXPECT_EQ(packed_detail::gemm_values<S const>(column, p, true, scratch).data(), data.data());
  EXPECT_FALSE(scratch);
  auto padded = batch::span(data.data(), mapping(true));
  EXPECT_NE(packed_detail::gemm_values<S const>(padded, p, true, scratch).data(), data.data());
  if constexpr (Case::is_complex)
  {
    auto conjugated = uni20::conj(compact);
    auto packed = packed_detail::gemm_values<S const>(conjugated, p, true, scratch);
    EXPECT_NE(packed.data(), data.data());
    EXPECT_TRUE(packed.front() == Case::scalar(3, -4));
  }
}

template <class Case> void check_compact_update()
{
  using S = typename Case::scalar_type;
  auto const p = Case::precision();
  auto a = Case::matrix(2, 2);
  auto c = Case::matrix(2, 2);
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 2; ++j)
    {
      a[i, j] = unread<Case>();
      c[i, j] = Case::scalar(3);
    }
  linalg::gemm(BlasBackend{}, c, 0, a, a, 2, p);
  for (auto const& x : c.storage())
    ASSERT_TRUE(x == Case::scalar(6));
  auto left = Case::matrix(2, 0), right = Case::matrix(0, 2);
  linalg::gemm(BlasBackend{}, c, 1, left, right, -1, p);
  for (auto const& x : c.storage())
    ASSERT_TRUE(x == Case::scalar(-6));

  // A late conversion failure must leave the prepared C untouched.
  a[0, 0] = a[1, 0] = a[0, 1] = Case::scalar(2);
  if constexpr (Case::runtime)
  {
    EXPECT_THROW(linalg::gemm(BlasBackend{}, c, 1, a, a, 1, p), std::logic_error);
    for (auto const& x : c.storage())
      ASSERT_TRUE(x == Case::scalar(-6));
  }
  a[1, 1] = Case::scalar(2);
  for (auto& x : c.storage())
    x = unread<Case>();
  // The two read-only operands may share storage.
  linalg::gemm(BlasBackend{}, c, 1, a, a, 0, p);
  for (auto const& x : c.storage())
  {
    ASSERT_TRUE(x == Case::scalar(8));
    Case::expect_precision(x);
  }
  if constexpr (Case::runtime)
  {
    // A single product isolates output rounding from the order of accumulation.
    auto one = Case::matrix(1, 1);
    one[0, 0] = Case::scalar(1);
    for (auto q : {Precision::bits(67), Precision::bits(301)})
    {
      DenseMatrix<S> other(1, 1, q);
      other[0, 0] = S(-1, q) / S(3, q);
      if (q.bit_count() < p.bit_count())
      {
        EXPECT_THROW(linalg::gemm(BlasBackend{}, other, 1, one, one, 1, p), std::invalid_argument);
        EXPECT_EQ(other.default_precision(), q);
        continue;
      }
      auto const expected = Case::scalar(1) + other[0, 0].at(p);
      linalg::gemm(BlasBackend{}, other, 1, one, one, 1, p);
      ASSERT_TRUE((other[0, 0] == expected));
      Case::expect_precision(other[0, 0]);
    }
  }
}
#endif

template <PrecisionKind Kind> void check_family()
{
  check_product<PrecisionCase<Kind, false>>();
  check_product<PrecisionCase<Kind, true>>();
  RecordingScheduler scheduler;
  check_batch<PrecisionCase<Kind, false>>(scheduler);
  check_batch<PrecisionCase<Kind, true>>(scheduler);
}

#if UNI20_HAS_MPLAPACK_FLOAT80
TEST(ExtendedGemmTiles, Binary80) { check_family<PrecisionKind::float80>(); }
TEST(ExtendedGemmTiles, Binary80CompactAndPadded)
{
  check_gemm_storage<PrecisionCase<PrecisionKind::float80, false>>();
  check_gemm_storage<PrecisionCase<PrecisionKind::float80, true>>();
  check_compact_update<PrecisionCase<PrecisionKind::float80, false>>();
  check_compact_update<PrecisionCase<PrecisionKind::float80, true>>();
}
#endif
#if UNI20_BACKEND_BLAS && UNI20_HAS_MPLAPACK_FLOAT128 && defined(MPLAPACK_BINARY128_MODE) &&                           \
    (MPLAPACK_BINARY128_MODE != MPLAPACK_BINARY128_MODE_LDBL)
TEST(ExtendedGemmTiles, Binary128) { check_family<PrecisionKind::float128>(); }
#endif
#if UNI20_HAS_MPREAL
// Simulate different worker defaults deterministically, including the
// participant that would otherwise execute with the caller's own defaults.
struct NarrowRangeScheduler : RecordingScheduler
{
    void execute_batch_impl(async::LightweightTaskBatch const& tasks) override
    {
      auto const bits = mpfr_get_default_prec();
      auto const emax = mpfr_get_emax();
      EXPECT_NE(bits, 173);
      EXPECT_GT(emax, 8);
      uni20::detail::ScopedExponentRange range(mpfr_get_emin(), 8);
      mpfr_set_default_prec(37);
      RecordingScheduler::execute_batch_impl(tasks);
      EXPECT_EQ(mpfr_get_emax(), 8);
      EXPECT_EQ(mpfr_get_default_prec(), 37);
      mpfr_set_default_prec(bits);
    }
};

TEST(ExtendedGemmTiles, DefaultMpfrBatchSchedulesWholeEntriesAtCallerRange)
{
  NarrowRangeScheduler scheduler;
  auto selector = select_backend_for_storage<HostStorage>(gemm_batch_op{});
  using Case = test::PrecisionContext<mpreal, false, 173>;
  check_batch<Case>(scheduler, selector);
  check_batch<Case>(scheduler, selector, 32);
  check_batch<test::PrecisionContext<mpreal, true, 173>>(scheduler, selector);
}
#endif

#if UNI20_HAS_MPLAPACK_MPREAL
TEST(ExtendedGemmTiles, EachTileAndWholeBatchEntryUsesCallerRange)
{
  NarrowRangeScheduler scheduler;
  using Case = test::PrecisionContext<mpreal, false, 173>;
  check_batch<Case>(scheduler);
  scheduler.sizes.clear();
  auto a = Case::matrix(32, 32);
  auto c = Case::matrix(32, 32);
  auto const x = Case::real(4) + Case::gap();
  for (int i = 0; i < 32; ++i)
    for (int j = 0; j < 32; ++j)
      a[i, j] = x;
  auto const expected = Case::real(32) * x * x;
  auto const bits = mpfr_get_default_prec();
  auto const emax = mpfr_get_emax();
  async::ScopedScheduler use(&scheduler);
  auto check = [&] {
    EXPECT_EQ(scheduler.sizes, (std::vector<std::size_t>{8}));
    EXPECT_EQ(mpfr_get_default_prec(), bits);
    EXPECT_EQ(mpfr_get_emax(), emax);
    for (int i = 0; i < 32; ++i)
      for (int j = 0; j < 32; ++j)
        ASSERT_EQ((c[i, j]), expected);
  };
  linalg::gemm(BlasBackend{}, c, 1, a, a, 0, Case::precision());
  check();
  scheduler.sizes.clear();
  c = Case::matrix(32, 32);
  linalg::gemm(c, 1, a, a, 0, Case::precision());
  check();
}

TEST(ExtendedGemmTiles, MpfrCompactAndPadded)
{
  check_gemm_storage<PrecisionCase<PrecisionKind::mp128, false>>();
  check_gemm_storage<PrecisionCase<PrecisionKind::mp128, true>>();
  check_compact_update<PrecisionCase<PrecisionKind::mp128, false>>();
  check_compact_update<PrecisionCase<PrecisionKind::mp128, true>>();
}
TEST(ExtendedGemmTiles, Mpfr) { check_family<PrecisionKind::mp128>(); }
TEST(ExtendedGemmTiles, Mpfr256) { check_family<PrecisionKind::mp256>(); }
#endif
} // namespace
