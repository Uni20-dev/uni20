#include <uni20/async/debug_cuda_scheduler.hpp>
#include <uni20/linalg/async/contract.hpp>
#include <uni20/linalg/async/copy.hpp>
#include <uni20/linalg/async/matrix_product.hpp>
#include <uni20/tensor/async.hpp>
#include <uni20/tensor/copy.hpp>

#include <gtest/gtest.h>
#include <limits>

namespace
{
using namespace uni20;
using namespace uni20::linalg;

class CudaReferenceGemm : public testing::Test {
  protected:
    void SetUp() override
    {
      int count{};
      if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) GTEST_SKIP() << "requires a CUDA device";
    }
};

template <class Layout = layout_stride, class Tensor>
auto matrix_view(Tensor& tensor, std::size_t offset, index_type rows, index_type cols,
                 std::array<index_type, 2> strides)
{
  auto base = tensor.mdspec();
  using E = dextents<index_type, 2>;
  using M = mdspec<typename decltype(base)::element_type, E, Layout, typename decltype(base)::accessor_type,
                   typename decltype(base)::data_descriptor_type>;
  return M{base.data_descriptor().offset_by(offset), typename Layout::template mapping<E>(E(rows, cols), strides),
           base.accessor()};
}

#if UNI20_BACKEND_CUBLAS
TEST_F(CudaReferenceGemm, MarkedOperandsKeepCublasDispatch)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  DenseMatrix<double> host(2, 2);
  host[0, 1] = 2.;
  host[1, 0] = 3.;
  auto input = to_device(host, 0);
  auto output = to_device(host, 0);
  auto const marked = assume_exact(input);
  static_assert(!ImmediateTensorView<decltype(marked)>);
  auto const direct = DirectGemmContractionBackend{CublasBackend{}};
  constexpr std::array<std::pair<std::size_t, std::size_t>, 1> axes{{{1, 0}}};
  gemm(CublasBackend{}, output, 1., marked, marked, 0.);
  EXPECT_EQ((to_host(output)[0, 0]), 6.);
  assign_product(CublasBackend{}, output, marked, marked, 2.);
  EXPECT_EQ((to_host(output)[0, 0]), 12.);
  contract(direct, output, -1., marked, marked, axes, 0.);
  EXPECT_EQ((to_host(output)[0, 0]), -6.);
  uni20::copy(output, marked);
  EXPECT_EQ((to_host(output)[0, 1]), 2.);

  async::DebugCudaScheduler scheduler(uni20::cuda::Device::get(0));
  async::ScopedScheduler scoped(&scheduler);
  async::Async<CudaMatrix<double>> a = std::move(input), c = std::move(output);
  auto const x = assume_exact(a);
  gemm(CublasBackend{}, c, -1., x, x, 0.);
  EXPECT_EQ((to_host(c.get_wait(scheduler))[0, 0]), -6.);
  assign_product(CublasBackend{}, c, x, x, 2.);
  EXPECT_EQ((to_host(c.get_wait(scheduler))[0, 0]), 12.);
  contract(direct, c, 1., x, x, axes, 0.);
  EXPECT_EQ((to_host(c.get_wait(scheduler))[0, 0]), 6.);
  uni20::copy(c, x);
  EXPECT_EQ((to_host(c.get_wait(scheduler))[1, 0]), 3.);
}
#endif

TEST_F(CudaReferenceGemm, DefaultFallbackUsesOriginalStridesAndOffset)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  Tensor<double, 1> host(40);
  for (int i = 0; i < 40; ++i)
    host[i] = i - 12;
  auto input = to_device(host, 0);
  auto dest = to_device(host, 0);
  // Padded A and B share a read ledger. Neither axis of C has unit stride.
  auto a = matrix_view(std::as_const(input), 1, 2, 3, {2, 5});
  auto b = matrix_view(std::as_const(input), 4, 3, 2, {5, 2});
  auto c = matrix_view(dest, 3, 2, 2, {3, 8});
  auto selector = select_backend(gemm_op{}, dest, input, input);
#if UNI20_BACKEND_CUBLAS
  EXPECT_EQ(try_kernel(CublasBackend{}, gemm_op{}, c, 2., a, b, -3.), KernelAttempt::unsupported_layout);
  auto before = to_host(dest);
  for (int i = 0; i < 40; ++i)
    EXPECT_EQ(before[i], host[i]);
#endif
  std::vector<dispatch_diagnostics::event> events;
  dispatch_diagnostics::scoped_sink capture([&](auto const& e) { events.push_back(e); });
  dispatch_kernel(selector, gemm_op{}, c, 2., a, b, -3.);
#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS
  ASSERT_FALSE(events.empty());
  EXPECT_EQ(events.back().selected_backend(), "cuda_reference");
#endif
  auto got = to_host(dest);
  auto expected = host;
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 2; ++j)
    {
      double sum = 0;
      for (int k = 0; k < 3; ++k)
        sum += host[1 + 2 * i + 5 * k] * host[4 + 5 * k + 2 * j];
      auto p = 3 + 3 * i + 8 * j;
      expected[p] = 2 * sum - 3 * host[p];
    }
  for (int i = 0; i < 40; ++i)
    EXPECT_EQ(got[i], expected[i]);
}

template <class S> class CudaComplexGemm : public CudaReferenceGemm {};
using GemmComplexTypes = testing::Types<cfloat, cdouble>;
TYPED_TEST_SUITE(CudaComplexGemm, GemmComplexTypes);

TYPED_TEST(CudaComplexGemm, RecoversInfinitiesInComplexProduct)
{
  using S = TypeParam;
  using R = make_real_t<S>;
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  auto const inf = std::numeric_limits<R>::infinity();
  DenseMatrix<S> a(1, 1), b(1, 1);
  a[0, 0] = S{2, 1};
  b[0, 0] = S{inf, std::numeric_limits<R>::quiet_NaN()};
  CudaMatrix<S> out(1, 1);
  gemm(CudaReferenceBackend{}, out, S{1}, to_device(a, 0), to_device(b, 0), S{});
  EXPECT_EQ((to_host(out)[0, 0]), (S{inf, inf}));
}

TEST_F(CudaReferenceGemm, ConjugateOnlyAndDeferredAssignment)
{
  using S = cdouble;
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 1});
  Tensor<S, 2> a(2, 2), b(2, 3), expected(2, 3);
  for (int i = 0; i < 2; ++i)
  {
    for (int k = 0; k < 2; ++k)
      a[i, k] = S(i + k + 1, i - 2 * k);
    for (int j = 0; j < 3; ++j)
      b[i, j] = S(j - 2 * i, 2 + j);
  }
  auto ca = uni20::conj(a);
  gemm(CpuReferenceBackend{}, expected, S(2, -1), ca, b, S{});
  auto da = to_device(a, 0), db = to_device(b, 0);
  auto conjugated = uni20::conj(da);
  CudaMatrix<S> output(1, 1);
  assign_product(output, conjugated, db, S(2, -1));
  auto got = to_host(output);
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 3; ++j)
      EXPECT_EQ((got[i, j]), (expected[i, j]));
#if UNI20_BACKEND_CUBLAS
  auto c = mdspec_of(output);
  auto lhs = mdspec_of(std::as_const(conjugated));
  auto rhs = mdspec_of(std::as_const(db));
  EXPECT_EQ(try_kernel(CublasBackend{}, gemm_op{}, c, S{1}, lhs, rhs, S{}), KernelAttempt::unsupported_transform);
#endif
  async::DebugCudaScheduler scheduler(uni20::cuda::Device::get(0));
  async::ScopedScheduler scoped(&scheduler);
  async::Async<CudaMatrix<S>> async_input = std::move(da);
  auto async_lhs = async::conj(async_input);
  async::Async<CudaMatrix<S>> async_rhs = std::move(db), result;
  auto held = runtime.device_resources(0).streams().acquire();
  assign_product(result, async_lhs, async_rhs, S(2, -1));
  auto reader = result.read();
  scheduler.run_all(async::ExternalWaitPolicy::allow);
  EXPECT_FALSE(reader.await_ready());
  EXPECT_EQ(scheduler.external_waits(), 1U);
  held = {};
  auto resolved = to_host(reader.get_wait(scheduler));
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 3; ++j)
      EXPECT_EQ((resolved[i, j]), (expected[i, j]));
}

TEST_F(CudaReferenceGemm, ReversedOutputAndZeroCoefficients)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  Tensor<double, 1> host(20);
  for (int i = 0; i < 20; ++i)
    host[i] = i + 1;
  auto input = to_device(host, 0), dest = to_device(host, 0);
  auto a = matrix_view<layout_signed_stride>(std::as_const(input), 1, 2, 2, {-4, 1});
  auto b = matrix_view(std::as_const(input), 0, 2, 2, {1, 4});
  auto c = matrix_view<layout_signed_stride>(dest, 2, 2, 2, {2, -6});
  dispatch_kernel(CudaReferenceBackend{}, gemm_op{}, c, 1., a, b, 0.);
  auto got = to_host(dest);
  auto expected = host;
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 2; ++j)
      expected[2 + 2 * i + 6 * (1 - j)] = host[1 + 4 * (1 - i)] * host[4 * j] + host[2 + 4 * (1 - i)] * host[1 + 4 * j];
  for (int i = 0; i < 20; ++i)
    EXPECT_EQ(got[i], expected[i]);
  // A NaN product must not participate at alpha=0. Fill must not read an old NaN.
  for (int i = 0; i < 20; ++i)
    host[i] = std::numeric_limits<double>::quiet_NaN();
  copy(input, to_device(host, 0));
  dispatch_kernel(CudaReferenceBackend{}, gemm_op{}, c, 0., a, b, -2.);
  dispatch_kernel(CudaReferenceBackend{}, gemm_op{}, c, 0., a, b, 1.);
  got = to_host(dest);
  EXPECT_EQ(got[8], -2. * expected[8]);
  copy(dest, to_device(host, 0));
  dispatch_kernel(CudaReferenceBackend{}, gemm_op{}, c, 0., a, b, 0.);
  got = to_host(dest);
  EXPECT_EQ(got[8], 0.);
  EXPECT_EQ(got[2], 0.);
  EXPECT_TRUE(std::isnan(got[0]));
}

TEST_F(CudaReferenceGemm, DisjointViewsInOneBufferAndBetaZero)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  Tensor<double, 1> host(14);
  for (int i = 0; i < 14; ++i)
    host[i] = i + 1;
  // A and C are adjacent two-row slices of the same padded columns.
  for (auto i : {2, 3, 8, 9})
    host[i] = std::numeric_limits<double>::quiet_NaN();
  auto buffer = to_device(host, 0);
  auto a = matrix_view(std::as_const(buffer), 0, 2, 2, {1, 6});
  auto c = matrix_view(buffer, 2, 2, 2, {1, 6});
  auto selector = select_backend(gemm_op{}, buffer, buffer, buffer);
  dispatch_kernel(selector, gemm_op{}, c, 1., a, a, 0.);
  auto got = to_host(buffer);
  EXPECT_EQ(got[2], 15.);
  EXPECT_EQ(got[3], 18.);
  EXPECT_EQ(got[8], 63.);
  EXPECT_EQ(got[9], 78.);
  for (auto i : {0, 1, 4, 5, 6, 7, 10, 11, 12, 13})
    EXPECT_EQ(got[i], host[i]);
}

TEST_F(CudaReferenceGemm, EmptyAndZeroInner)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 1});
  CudaMatrix<double> lhs(2, 0), rhs(0, 3);
  Tensor<double, 2> host(2, 3);
  host[1, 2] = 7.;
  auto output = to_device(host, 0);
  gemm(CudaReferenceBackend{}, output, std::numeric_limits<double>::quiet_NaN(), lhs, rhs, -2.);
  EXPECT_EQ((to_host(output)[1, 2]), -14.);
  CudaMatrix<double> empty(0, 3), a(0, 0);
  auto held = runtime.device_resources(0).streams().acquire();
  gemm(CudaReferenceBackend{}, empty, 1., a, rhs, 0.);
  gemm(CudaReferenceBackend{}, output, 1., lhs, rhs, 1.);
}

TEST_F(CudaReferenceGemm, RejectsCrossDeviceInputs)
{
  int count{};
  ASSERT_EQ(cudaGetDeviceCount(&count), cudaSuccess);
  if (count < 2) GTEST_SKIP() << "requires two CUDA devices";
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_DEATH(
      {
        auto runtime = uni20::cuda::initialize({.device_ordinals = {0, 1}});
        CudaMatrix<double> a(runtime.device_resources(0), 2, 2);
        CudaMatrix<double> b(runtime.device_resources(1), 2, 2);
        CudaMatrix<double> output(runtime.device_resources(0), 2, 2);
        gemm(CudaReferenceBackend{}, output, 1., a, b, 0.);
      },
      "operands must be on the same device");
}

TEST_F(CudaReferenceGemm, AsyncFixedGemmWaitsForItsStream)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 1});
  async::DebugCudaScheduler scheduler(uni20::cuda::Device::get(0));
  async::ScopedScheduler scoped(&scheduler);
  Tensor<double, 2> host(2, 2);
  host[0, 1] = 2;
  host[1, 0] = 3;
  async::Async<CudaMatrix<double>> a = to_device(host, 0), c = to_device(host, 0);
  auto held = runtime.device_resources(0).streams().acquire();
  gemm(CudaReferenceBackend{}, c, 1., a, a, 0.);
  auto reader = c.read();
  scheduler.run_all(async::ExternalWaitPolicy::allow);
  EXPECT_FALSE(reader.await_ready());
  EXPECT_EQ(scheduler.external_waits(), 1U);
  held = {};
  auto got = to_host(reader.get_wait(scheduler));
  EXPECT_EQ((got[0, 0]), 6.);
  EXPECT_EQ((got[1, 1]), 6.);
}
} // namespace
