#include "gemm_batch_cases.hpp"
#if UNI20_HAS_MPLAPACK_MPREAL
#include "../numerics/precision_cases.hpp"
#endif

#include <cstring>
#include <gtest/gtest.h>
#if UNI20_BACKEND_BLAS
#include <atomic>
#include <oneapi/tbb/task_scheduler_observer.h>
#include <uni20/async/debug_scheduler.hpp>
#include <uni20/async/tbb_scheduler.hpp>
#endif
#include <optional>
#if UNI20_BACKEND_BLIS
#include <uni20/backend/blas/threading.hpp>
#endif
#include <uni20/mdspan/transform_view.hpp>
#include <uni20/storage/host_storage.hpp>

namespace
{
namespace batch = uni20::test::gemm_batch;
using namespace uni20::linalg;

using BatchCandidates = backend_list<BlasBackend, CublasBackend, PortableGemmBatchBackend<CpuReferenceBackend>>;
using Vector = uni20::mdspan<double, uni20::dextents<uni20::index_type, 1>>;
using Matrix = uni20::mdspan<double, batch::Extents>;
static_assert(probe_dispatch_kernel_types<BatchCandidates, gemm_batch_op, Vector, double, Matrix, Matrix, double>() ==
              KernelTypeAcceptance::no);
struct NonScalar {};
static_assert(probe_dispatch_kernel_types<BatchCandidates, gemm_batch_op, Matrix, NonScalar, Matrix, Matrix,
                                          NonScalar>() == KernelTypeAcceptance::no);

#if UNI20_BACKEND_BLAS
using FloatMatrix = uni20::mdspan<float, batch::Extents>;
using ReadMatrix = uni20::mdspan<double const, batch::Extents>;
using Repair = LayoutRepair<BlasBackend>;
static_assert(probe_dispatch_kernel_types<Repair, gemm_op, FloatMatrix, float, ReadMatrix, ReadMatrix, float>() ==
              KernelTypeAcceptance::maybe);
static_assert(probe_dispatch_kernel_types<PortableGemmBatchBackend<Repair>, gemm_batch_op, FloatMatrix, float,
                                          ReadMatrix, ReadMatrix, float>() == KernelTypeAcceptance::no);
#endif

template <class S> void check_host_candidates()
{
  for (auto const& test : batch::cases)
  {
    SCOPED_TRACE(test.name);
    auto a = batch::values<S>(test.lhs(), test.batch.count, test.batch.lhs_stride, 1);
    auto b = batch::values<S>(test.rhs(), test.batch.count, test.batch.rhs_stride, 2);
    auto c = batch::values<S>(test.output(), test.batch.count, test.batch.output_stride, 3);
    auto expected = batch::expected(test, a, b, c);
    auto lhs = batch::span(std::as_const(a).data(), test.lhs());
    auto rhs = batch::span(std::as_const(b).data(), test.rhs());
    auto check = [&](auto backend, bool supported) {
      auto result = c;
      auto output = batch::span(result.data(), test.output());
      EXPECT_EQ(try_dispatch_kernel(backend, test.batch, output, S(-2), lhs, rhs, S(test.beta)), supported);
      EXPECT_EQ(result, supported ? expected : c);
    };
    check(PortableGemmBatchBackend{CpuReferenceBackend{}}, true);
#if UNI20_BACKEND_BLAS
    check(BlasBackend{}, test.k != 0); // Ordinary host BLAS delegates beta-only scaling to the fallback.
    check(PortableGemmBatchBackend{BlasBackend{}}, test.k != 0);
#endif
    check(select_backend_for_storage<uni20::HostStorage>(test.batch), true);
  }
}

TEST(GemmBatchTest, HostCandidatesMatchIndependentGemms)
{
  check_host_candidates<float>();
  check_host_candidates<double>();
  check_host_candidates<uni20::cfloat>();
  check_host_candidates<uni20::cdouble>();
}

#if UNI20_BACKEND_BLAS
TEST(GemmBatchTest, ConjugationOnlyRepairsEverySliceOrDeclinesBeforeWriting)
{
  using S = uni20::complex<double>;
  constexpr std::size_t n = 8, size = n * n;
  gemm_batch_op const op{3, size, 0, size};
  std::vector<S> a(3 * size), b(size, S{1, -1}), c(3 * size, S{7});
  for (std::size_t i = 0; i < a.size(); ++i)
    a[i] = S(double(i / size), 2);
  using Input = uni20::mdspan<S const, batch::Extents, uni20::layout_left>;
  auto lhs = uni20::conj(Input(a.data(), n, n));
  Input rhs(b.data(), n, n);
  uni20::mdspan<S, batch::Extents, uni20::layout_left> output(c.data(), n, n);
  auto const repair = [](std::size_t bytes) {
    return PortableGemmBatchBackend{
        LayoutRepair<BlasBackend>{.scratch_limit_bytes = bytes, .use_native_conjugation = false}};
  };
  EXPECT_FALSE(try_dispatch_kernel(repair(size * sizeof(S) - 1), op, output, S{1}, lhs, rhs, S{2}));
  EXPECT_TRUE(std::ranges::all_of(c, [](S value) { return value == S{7}; }));
  ASSERT_TRUE(try_dispatch_kernel(repair(size * sizeof(S)), op, output, S{1}, lhs, rhs, S{2}));
  auto const repaired = c;
  std::ranges::fill(c, S{7});
  dispatch_kernel(select_backend_for_storage<uni20::HostStorage>(op), op, output, S{1}, lhs, rhs, S{2});
  EXPECT_EQ(c, repaired);
  for (std::size_t i = 0; i < c.size(); ++i)
    EXPECT_EQ(c[i], S{14} + S{n} * uni20::conj(a[i]) * b[0]);
}

#if UNI20_HAS_BLIS_GEMM && !UNI20_HAS_ZGEMM_CONJ_NO_TRANS
TEST(GemmBatchTest, TypedBlisConjugationMatchesTheSingleProductChoice)
{
  using S = uni20::cdouble;
  using Span = uni20::mdspan<S, batch::Extents, uni20::layout_left>;
  for (std::size_t n : {64, 256})
  {
    SCOPED_TRACE(n);
    constexpr std::size_t m = 256, k = 5;
    gemm_batch_op const op{2, m * k, 0, m * n};
    std::vector<S> a(2 * m * k, S{2, 3}), b(k * n, S{1, -1}), c(2 * m * n, S{7});
    a[m * k] = S{1, 1};
    auto lhs = uni20::conj(Span(a.data(), m, k));
    auto rhs = uni20::conj(Span(b.data(), k, n));
    Span output(c.data(), m, n);
    bool const direct = n == 256;
    EXPECT_EQ(try_dispatch_kernel(BlasBackend{}, gemm_op{}, output, S{1}, lhs, rhs, S{}), direct);
    EXPECT_EQ(c.front(), direct ? S(25, -5) : S{7});
    std::ranges::fill(c, S{7});
    EXPECT_EQ(try_dispatch_kernel(PortableGemmBatchBackend{BlasBackend{}}, op, output, S{1}, lhs, rhs, S{}), direct);
    EXPECT_EQ(c.front(), direct ? S(25, -5) : S{7});
    EXPECT_EQ(c[m * n], direct ? S(22, -4) : S{7});
    EXPECT_EQ(c.back(), direct ? S(25, -5) : S{7});
  }
}
#endif

TEST(GemmBatchTest, UniformLayoutRebindsRowMajorMatricesForEachOuterTuple)
{
  batch::Case test{"row-major shared rhs", {6, 6, 0, 8}, 2, 4, 3, 4, true};
  auto a = batch::values<double>(test.lhs(), 6, 6, 1);
  auto b = batch::values<double>(test.rhs(), 6, 0, 2);
  auto c = batch::values<double>(test.output(), 6, 8, 3);
  auto expected = batch::expected(test, a, b, c);

  std::optional<blas::detail::GemmMetadataPreparation> layout;
  detail::blas_backend::UniformBlasBackend backend{{}, layout};
  test.batch.count = 2;
  for (std::size_t i = 0; i < 6; i += test.batch.count)
  {
    auto lhs = batch::span(std::as_const(a).data(), test.lhs(), i * test.batch.lhs_stride);
    auto rhs = batch::span(std::as_const(b).data(), test.rhs());
    auto output = batch::span(c.data(), test.output(), i * test.batch.output_stride);
    dispatch_kernel(backend, test.batch, output, -2., lhs, rhs, test.beta);
    ASSERT_TRUE(layout.has_value());
  }
  EXPECT_EQ(c, expected);
}

template <class S = double>
void check_host_batch_order(batch::Case const& test, detail::blas_backend::GemmBatchCall expected_call)
{
  SCOPED_TRACE(test.name);
  auto const op = test.batch;
  auto a = batch::values<S>(test.lhs(), op.count, op.lhs_stride, 1);
  auto b = batch::values<S>(test.rhs(), op.count, op.rhs_stride, 2);
  auto const c = batch::values<S>(test.output(), op.count, op.output_stride, 3);
  // Non-dyadic inputs make changes to the accumulation order visible.
  for (auto& x : a)
    x /= S(7);
  for (auto& x : b)
    x /= S(11);
  auto expected = c;
  for (std::size_t i = 0; i < op.count; ++i)
  {
    auto lhs = batch::span(std::as_const(a).data(), test.lhs(), i * op.lhs_stride);
    auto rhs = batch::span(std::as_const(b).data(), test.rhs(), i * op.rhs_stride);
    auto output = batch::span(expected.data(), test.output(), i * op.output_stride);
    dispatch_kernel(BlasBackend{}, gemm_op{}, output, S(-2), lhs, rhs, S(test.beta));
  }

  auto lhs = batch::span(std::as_const(a).data(), test.lhs());
  auto rhs = batch::span(std::as_const(b).data(), test.rhs());
  for (int concurrency : {1, 4})
  {
    SCOPED_TRACE(concurrency);
    uni20::async::TbbScheduler scheduler(concurrency);
    uni20::async::ScopedScheduler installed(&scheduler);
    auto result = c;
    auto output = batch::span(result.data(), test.output());
    auto const plan = blas::detail::prepare_gemm<S>(output, lhs, rhs).plan;
    ASSERT_TRUE(plan.has_work);
    auto lowered = op;
    if (plan.swapped_inputs) std::swap(lowered.lhs_stride, lowered.rhs_stride);
    auto call = detail::blas_backend::run_prepared_batch(lowered, plan, S(-2), S(test.beta));
    EXPECT_EQ(call, expected_call);
    EXPECT_EQ(std::memcmp(result.data(), expected.data(), result.size() * sizeof(S)), 0);

    if (expected_call == detail::blas_backend::GemmBatchCall::scheduled)
    {
      auto dispatched = c;
      auto out = batch::span(dispatched.data(), test.output());
      dispatch_kernel(BlasBackend{}, op, out, S(-2), lhs, rhs, S(test.beta));
      EXPECT_EQ(std::memcmp(dispatched.data(), expected.data(), dispatched.size() * sizeof(S)), 0);
    }
  }
}

TEST(GemmBatchTest, ParallelHostBatchMatchesSerialBlasBitwise)
{
  using Call = detail::blas_backend::GemmBatchCall;
  // 8 * 128^3 is the inclusive work threshold. Each HOTRG slice owns
  // consecutive rows of every output column and shares the right input.
  batch::Case const hotrg{"HOTRG", {8, 128 * 128, 0, 128}, 128, 128, 128, 8 * 128};
  check_host_batch_order<float>(hotrg, Call::scheduled);
  check_host_batch_order<double>(hotrg, Call::scheduled);
  check_host_batch_order<uni20::cfloat>(hotrg, Call::scheduled);
  check_host_batch_order<uni20::cdouble>(hotrg, Call::scheduled);
  check_host_batch_order({"padded row-major", {4, 0, 512 * 64, 128 * 68}, 128, 64, 512, 68, true}, Call::scheduled);
  check_host_batch_order({"below threshold", {2, 256 * 127, 0, 256}, 256, 256, 127, 512}, Call::loop);
}

TEST(GemmBatchTest, HostBatchEntersInstalledOneParticipantArena)
{
  // Observe the scheduler's own arena. Merely checking the result would
  // miss a parallel_for in the application thread's implicit arena.
  struct Observer final : oneapi::tbb::task_scheduler_observer
  {
      std::atomic<int> entries{0};
      void on_scheduler_entry(bool) override { ++entries; }
      ~Observer() override { this->observe(false); }
  };
  uni20::async::TbbScheduler scheduler(1);
  uni20::async::ScopedScheduler installed(&scheduler);
  Observer observer;
  scheduler.execute_batch(1, [&](std::size_t) { observer.observe(true); });
  observer.entries = 0;

  batch::Case const test{"HOTRG", {8, 128 * 128, 0, 128}, 128, 128, 128, 8 * 128};
  std::vector<double> const a(8 * 128 * 128, 1), b(128 * 128, 2);
  std::vector<double> c(a.size());
  auto lhs = batch::span(a.data(), test.lhs());
  auto rhs = batch::span(b.data(), test.rhs());
  auto output = batch::span(c.data(), test.output());
  dispatch_kernel(BlasBackend{}, test.batch, output, 1.0, lhs, rhs, 0.0);

  EXPECT_EQ(observer.entries.load(), 1);
  EXPECT_TRUE(std::ranges::all_of(c, [](double x) { return x == 256; }));
}

TEST(GemmBatchTest, HostLoopKeepsOverlappingSlicesInOrder)
{
  using Call = detail::blas_backend::GemmBatchCall;
  // At this pitch the last slice aliases the first slice one column later.
  check_host_batch_order({"column overlap", {8, 128 * 128, 0, 128}, 128, 128, 128, 7 * 128}, Call::loop);
  // Below the parallel threshold these must also bypass grouped CBLAS.
  check_host_batch_order({"row overlap", {8, 64, 0, 7}, 8, 8, 8, 64}, Call::loop);
  check_host_batch_order({"same origin", {8, 64, 0, 0}, 8, 8, 8, 8}, Call::loop);
}
#endif

#if UNI20_USE_CBLAS_GEMM_BATCH || UNI20_USE_CBLAS_GEMM_BATCH_STRIDED
template <class S> void check_native_provider_calls()
{
  using Call = detail::blas_backend::GemmBatchCall;
#if UNI20_BACKEND_BLIS
  uni20::blas::detail::initialize_blas_threads();
#endif
  auto check = [&](batch::Case const& test, Call expected_call, std::optional<Call> requested = std::nullopt) {
    SCOPED_TRACE(test.name);
    auto a = batch::values<S>(test.lhs(), test.batch.count, test.batch.lhs_stride, 1);
    auto b = batch::values<S>(test.rhs(), test.batch.count, test.batch.rhs_stride, 2);
    auto c = batch::values<S>(test.output(), test.batch.count, test.batch.output_stride, 3);
    auto expected = expected_call == Call::loop ? c : batch::expected(test, a, b, c);
    auto lhs = batch::span(std::as_const(a).data(), test.lhs());
    auto rhs = batch::span(std::as_const(b).data(), test.rhs());
    auto output = batch::span(c.data(), test.output());
    auto preparation = blas::detail::prepare_gemm<S>(output, lhs, rhs);
    ASSERT_TRUE(preparation.plan.has_work);
    if constexpr (uni20::is_complex_v<S>)
    {
      // Even a forced batch must leave an R plan for the ordinary GEMM loop.
      for (bool left : {true, false})
      {
        auto plan = preparation.plan;
        (left ? plan.lhs : plan.rhs).transform = blas::MatrixTransform::conjugate;
        auto const before = c;
        EXPECT_EQ(detail::blas_backend::try_native_batch(test.batch, plan, S(-2), S(test.beta), requested), Call::loop);
        EXPECT_EQ(c, before);
      }
    }
    EXPECT_EQ(detail::blas_backend::try_native_batch(test.batch, preparation.plan, S(-2), S(test.beta), requested),
              expected_call);
    EXPECT_EQ(c, expected);
  };
  batch::Case const packed{"packed", {3, 6, 12, 8}, 2, 4, 3, 2};
  batch::Case const hotrg{"HOTRG", {3, 81, 0, 9}, 9, 9, 9, 27};
  constexpr Call grouped = UNI20_USE_CBLAS_GEMM_BATCH ? Call::grouped : Call::loop;
  constexpr Call strided = UNI20_USE_CBLAS_GEMM_BATCH_STRIDED ? Call::strided : Call::loop;
#if UNI20_BACKEND_MKL && UNI20_USE_CBLAS_GEMM_BATCH_STRIDED
  check(batch::packed_above_crossover, Call::strided);
#endif
  check(packed, strided, Call::strided);
  check(packed, grouped, Call::grouped);
  check(hotrg, Call::loop, Call::strided);
  check(hotrg, grouped, Call::grouped);
  // A direct grouped request must still decline before allocating pointer
  // arrays if the last slice overlaps the first slice one column later.
  check({"column overlap", {8, 64, 0, 8}, 8, 8, 8, 56}, Call::loop, Call::grouped);
  check({"single matrix", {1, 0, 0, 0}, 2, 4, 3, 2}, Call::loop);
#if UNI20_BACKEND_BLIS
  // One leaf of #262's 32-sector contraction on Fracton: eight interleaved
  // 8x8 products sharing B. The prepared loop must receive untouched output.
  check({"permuted block sector", {8, 64, 0, 8}, 8, 8, 8, 64}, Call::loop);
#endif
}

TEST(GemmBatchTest, NativeProviderReportsTheCallItSubmitted)
{
  check_native_provider_calls<float>();
  check_native_provider_calls<double>();
  check_native_provider_calls<uni20::cfloat>();
  check_native_provider_calls<uni20::cdouble>();
}

#if UNI20_BACKEND_MKL || (UNI20_BACKEND_BLIS && UNI20_USE_CBLAS_GEMM_BATCH)
TEST(GemmBatchTest, AutomaticDispatchAtProviderCrossover)
{
  using Call = detail::blas_backend::GemmBatchCall;
  auto check = []<class S>(int n, std::size_t count, bool hotrg, Call expected) {
    SCOPED_TRACE(testing::Message() << "n=" << n << " count=" << count << " hotrg=" << hotrg);
    std::size_t const entries = static_cast<std::size_t>(n) * n;
    gemm_batch_op const op{count, entries, hotrg ? 0 : entries, hotrg ? static_cast<std::size_t>(n) : entries};
    batch::Case const test{"crossover", op, n, n, n, hotrg ? static_cast<uni20::index_type>(count) * n : n};
    std::vector<S> a(count * entries, S(1)), b(hotrg ? entries : count * entries, S(2)), c(count * entries, S(3));
    auto lhs = batch::span(std::as_const(a).data(), test.lhs()), rhs = batch::span(std::as_const(b).data(), test.rhs());
    auto output = batch::span(c.data(), test.output());
    auto const plan = blas::detail::prepare_gemm<S>(output, lhs, rhs).plan;
    ASSERT_TRUE(plan.has_work);
    ASSERT_EQ(detail::blas_backend::try_native_batch(op, plan, S(1), S(1)), expected);
    auto const value = expected == Call::loop ? S(3) : S(2 * n + 3);
    EXPECT_TRUE(std::ranges::all_of(c, [&](S x) { return x == value; }));
  };
#if UNI20_BACKEND_MKL
#if UNI20_USE_CBLAS_GEMM_BATCH_STRIDED
  check.template operator()<double>(7, 6, false, Call::loop);
  check.template operator()<double>(8, 5, false, Call::loop);
  check.template operator()<double>(8, 6, false, Call::strided);
#endif
#if UNI20_USE_CBLAS_GEMM_BATCH
  check.template operator()<double>(3, 4, true, Call::loop);
  check.template operator()<double>(4, 3, true, Call::loop);
  check.template operator()<double>(4, 4, true, Call::grouped);
#endif
#else
  uni20::blas::detail::initialize_blas_threads();
  check.template operator()<double>(128, 8, true, Call::loop);
  check.template operator()<double>(319, 2, true, Call::loop);
  check.template operator()<double>(320, 2, true, Call::grouped);
  check.template operator()<float>(320, 2, true, Call::loop);
#endif
}
#endif
#endif

#if UNI20_HAS_MPLAPACK_MPREAL
TEST(GemmBatchTest, PortableBatchForwardsPrecisionToMplapack)
{
  using Case = uni20::test::PrecisionCase<uni20::test::PrecisionKind::mp128, false>;
  using S = Case::scalar_type;
  auto const p = Case::precision();
  S const one = Case::real(1), delta = Case::gap();
  S const a[] = {one + delta, one - delta}, b[] = {one};
  S out[2];
  batch::Case test{"mpfr", {2, 1, 0, 1}, 1, 1, 1, 1};
  auto lhs = batch::span(a, test.lhs()), rhs = batch::span(b, test.rhs());
  auto output = batch::span(out, test.output());
  dispatch_kernel(PortableGemmBatchBackend{BlasBackend{}}, test.batch, output, one, lhs, rhs, S{0}, p);
  for (int i = 0; i < 2; ++i)
  {
    EXPECT_EQ(out[i], a[i]);
    EXPECT_EQ(out[i].precision(), p);
  }
}
#endif

TEST(GemmBatchTest, CoefficientsMayAliasTheFirstOutput)
{
  double const one = 1;
  std::array<double, 2> data{2, 5};
  batch::Case test{"aliased coefficients", {2, 0, 0, 1}, 1, 1, 1, 1};
  auto input = batch::span(&one, test.lhs());
  auto output = batch::span(data.data(), test.output());
  dispatch_kernel(PortableGemmBatchBackend{CpuReferenceBackend{}}, test.batch, output, data[0], input, input, data[0]);
  EXPECT_EQ(data, (std::array<double, 2>{6, 12}));
}

TEST(GemmBatchTest, NonUnitStridesReachThePortableBackend)
{
  double const a[] = {1, 0, 2, 0, 0, 3, 0, 4, 5, 0, 6, 0, 0, 7, 0, 8};
  double const identity[] = {1, 0, 0, 1};
  std::array<double, 8> c{};
  batch::Case test{"strided lhs", {2, 8, 0, 4}, 2, 2, 2, 2};
  auto lhs = batch::span(a, batch::Mapping{batch::Extents{2, 2}, std::array<uni20::index_type, 2>{2, 5}});
  auto rhs = batch::span(identity, test.rhs());
  auto output = batch::span(c.data(), test.output());
#if UNI20_BACKEND_BLAS
  EXPECT_FALSE(try_dispatch_kernel(BlasBackend{}, test.batch, output, 1., lhs, rhs, 0.));
  EXPECT_EQ(c, (std::array<double, 8>{}));
#endif
  dispatch_kernel(select_backend_for_storage<uni20::HostStorage>(test.batch), test.batch, output, 1., lhs, rhs, 0.);
  EXPECT_EQ(c, (std::array<double, 8>{1, 2, 3, 4, 5, 6, 7, 8}));
}

struct Shift
{
    double shift;
    UNI20_HOST_DEVICE double operator()(double value) const { return value + shift; }
};

TEST(GemmBatchTest, StatefulAccessorSurvivesOriginChanges)
{
  auto const test = batch::cases[0];
  auto a = batch::values<double>(test.lhs(), test.batch.count, test.batch.lhs_stride, 1);
  auto b = batch::values<double>(test.rhs(), test.batch.count, test.batch.rhs_stride, 2);
  auto c = batch::values<double>(test.output(), test.batch.count, test.batch.output_stride, 3);
  auto lhs = uni20::transform_view(Shift{4.0}, batch::span(a.data(), test.lhs()));
  auto rhs = batch::span(std::as_const(b).data(), test.rhs());
  auto output = batch::span(c.data(), test.output());
  auto shifted = a;
  for (auto& v : shifted)
    v += 4.0;
  auto expected = batch::expected(test, shifted, b, c);
  dispatch_kernel(select_backend_for_storage<uni20::HostStorage>(test.batch), test.batch, output, -2.0, lhs, rhs,
                  test.beta);
  EXPECT_EQ(c, expected);
}

struct DeclineSecond
{
    static constexpr std::string_view name = "decline_second";
    int* calls;
};
template <class... Args> consteval auto kernel_accepts_types(DeclineSecond, gemm_op, Args&&...)
{
  return kernel_types_maybe;
}
template <class C, class... Args> KernelAttempt try_kernel(DeclineSecond backend, gemm_op, C& c, Args&&...)
{
  if (++*backend.calls == 2) return KernelAttempt::unsupported_instance;
  c[0, 0] += 10;
  return KernelAttempt::success;
}

TEST(GemmBatchTest, LaterDeclineIsTerminalAndDoesNotReplay)
{
  double c[] = {1, 2};
  double const x[] = {3};
  auto map = batch::Case{"scalar", {2, 0, 0, 1}, 1, 1, 1, 1};
  auto out = batch::span(c, map.output());
  auto input = batch::span(x, map.lhs());
  int calls = 0;
  auto backends =
      backend_list{PortableGemmBatchBackend{DeclineSecond{&calls}}, PortableGemmBatchBackend{CpuReferenceBackend{}}};
  auto& options = tracer::get_formatting_options();
  bool const abort = options.errors_abort();
  options.set_errors_abort(false);
  EXPECT_THROW(dispatch_kernel(backends, map.batch, out, 1.0, input, input, 1.0), KernelDispatchError);
  options.set_errors_abort(abort);
  EXPECT_EQ(calls, 2);
  EXPECT_EQ(c[0], 11);
  EXPECT_EQ(c[1], 2);
}
} // namespace
