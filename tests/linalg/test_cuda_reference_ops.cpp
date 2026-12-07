#include <bit>
#include <gtest/gtest.h>
#include <limits>
#include <uni20/async/debug_cuda_scheduler.hpp>
#include <uni20/linalg/async/contract.hpp>
#include <uni20/linalg/async/gemv.hpp>
#include <uni20/linalg/async/matrix_norm.hpp>
#include <uni20/linalg/async/matrix_set.hpp>
#include <uni20/linalg/ops/scale_columns.hpp>
#include <uni20/linalg/ops/svd.hpp>
#include <uni20/tensor/copy.hpp>

namespace
{
using namespace uni20;
using namespace uni20::linalg;
class CudaReferenceOps : public testing::Test {
  protected:
    void SetUp() override
    {
      int devices{};
      if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) GTEST_SKIP() << "requires CUDA";
    }
};
template <class S> class CudaReferenceScalars : public CudaReferenceOps {};
using Scalars = testing::Types<float, double, cfloat, cdouble>;
TYPED_TEST_SUITE(CudaReferenceScalars, Scalars);

template <class S> S sample(int i)
{
  using R = make_real_t<S>;
  auto r = static_cast<R>(i % 9 - 4);
  if constexpr (Complex<S>)
    return S{r, static_cast<R>(i % 5 - 2)};
  else
    return r;
}

template <std::size_t N, class T>
auto signed_view(T& t, std::size_t offset, std::array<index_type, N> dims, std::array<index_type, N> strides)
{
  using E = dextents<index_type, N>;
  auto map = layout_signed_stride::mapping<E>(E(dims), strides);
  auto base = mdspec_of(t);
  using B = decltype(base);
  if constexpr (uni20::cuda::BufferMdspec<B>)
    return mdspec<typename B::element_type, E, layout_signed_stride, typename B::accessor_type,
                  typename B::data_descriptor_type>{base.data_descriptor().offset_by(offset), map, base.accessor()};
  else
    return mdspan<typename B::element_type, E, layout_signed_stride>{base.data_handle() + offset, map};
}

TYPED_TEST(CudaReferenceScalars, SignedOffsetContractionAndGemvMatchCpu)
{
  using S = TypeParam;
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  Tensor<S, 1> data(64), expected(32);
  for (int i = 0; i < 64; ++i)
    data[i] = sample<S>(i);
  for (int i = 0; i < 32; ++i)
    expected[i] = sample<S>(i + 2);
  auto input = to_device(data, 0), output = to_device(expected, 0);
  auto run = [&](auto backend, auto const& in, auto& out) {
    auto a = signed_view<3>(in, 3, {2, 3, 2}, {-9, 2, 1});
    auto b = signed_view<3>(in, 5, {2, 4, 2}, {-12, 3, 1});
    auto c = signed_view<2>(out, 2, {3, 4}, {1, -6});
    auto axes = make_contraction_axes<3, 3>(std::array<std::pair<std::size_t, std::size_t>, 2>{{{0, 2}, {2, 0}}});
    dispatch_kernel(backend, contract_op<3, 3, 2>{axes}, c, S{2}, a, b, S{-1});
    auto m = signed_view<2>(in, 4, {3, 2}, {-5, 2});
    auto x = signed_view<1>(in, 1, {2}, {-3});
    auto y = signed_view<1>(out, 25, {3}, {-2});
    dispatch_kernel(backend, gemv_op{}, y, S{-2}, m, x, S{});
  };
  run(CpuReferenceBackend{}, data, expected);
  run(CudaReferenceBackend{}, input, output);
  auto got = to_host(output);
  for (int i = 0; i < 32; ++i)
    EXPECT_EQ(got[i], expected[i]);
}
TYPED_TEST(CudaReferenceScalars, MatrixNormsRegionsAndColumnFactorsMatchCpu)
{
  using S = TypeParam;
  using R = make_real_t<S>;
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  Tensor<S, 1> host(32);
  Tensor<R, 1> weights(12);
  for (int i = 0; i < 32; ++i)
    host[i] = sample<S>(i);
  for (int i = 0; i < 12; ++i)
    weights[i] = static_cast<R>(i - 4);
  auto device = to_device(host, 0);
  auto factors = to_device(weights, 0);
  auto m = signed_view<2>(host, 3, {3, 4}, {2, -7});
  auto g = signed_view<2>(device, 3, {3, 4}, {2, -7});
  auto f = signed_view<1>(std::as_const(weights), 1, {4}, {-2});
  auto gf = signed_view<1>(std::as_const(factors), 1, {4}, {-2});
  for (auto kind : {MatrixNorm::One, MatrixNorm::Infinity, MatrixNorm::MaxAbs, MatrixNorm::Frobenius})
  {
    R ref{}, actual{};
    auto signed_read = signed_view<2>(std::as_const(host), 3, {3, 4}, {2, -7});
    auto read = signed_view<2>(std::as_const(device), 3, {3, 4}, {2, -7});
    dispatch_kernel(CpuReferenceBackend{}, matrix_norm_op{kind}, ref, signed_read);
    dispatch_kernel(CudaReferenceBackend{}, matrix_norm_op{kind}, actual, read);
    EXPECT_NEAR(actual, ref, 16 * std::numeric_limits<R>::epsilon() * ref);
  }
  dispatch_kernel(CpuReferenceBackend{}, scale_columns_op{}, m, f);
  dispatch_kernel(CudaReferenceBackend{}, scale_columns_op{}, g, gf);
  int marker = 3;
  for (auto region : {MatrixRegion::Upper, MatrixRegion::Lower, MatrixRegion::All})
  {
    auto got = to_host(device);
    for (int i = 0; i < 32; ++i)
      EXPECT_EQ(got[i], host[i]);
    auto diagonal = sample<S>(marker++);
    auto off_diagonal = sample<S>(marker++);
    dispatch_kernel(CpuReferenceBackend{}, matrix_set_op{region}, m, diagonal, off_diagonal);
    dispatch_kernel(CudaReferenceBackend{}, matrix_set_op{region}, g, diagonal, off_diagonal);
  }
  auto got = to_host(device);
  for (int i = 0; i < 32; ++i)
    EXPECT_EQ(got[i], host[i]);
}
template <class S> class CudaComplexReferenceOps : public CudaReferenceOps {};
using ComplexTypes = testing::Types<cfloat, cdouble>;
TYPED_TEST_SUITE(CudaComplexReferenceOps, ComplexTypes);

TYPED_TEST(CudaComplexReferenceOps, ContractionAndColumnScalingRecoverInfinities)
{
  using S = TypeParam;
  using R = make_real_t<S>;
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  auto const inf = std::numeric_limits<R>::infinity();
  DenseMatrix<S> matrix(2, 1);
  Tensor<S, 1> vector(1);
  matrix[0, 0] = S{2, -1};
  matrix[1, 0] = S{-2, 1};
  vector[0] = S{inf, std::numeric_limits<R>::quiet_NaN()};
  auto a = to_device(matrix, 0);
  auto x = to_device(vector, 0);
  CudaTensor<S, 1> y(2);
  auto axes = make_contraction_axes<2, 1>(std::array<std::pair<std::size_t, std::size_t>, 1>{{{1, 0}}});
  contract(CudaReferenceBackend{}, y, S{1}, a, x, axes, S{});
  EXPECT_EQ(to_host(y)[0], (S{inf, -inf}));

  // A signed mapping exercises the column kernel used for reversed views.
  auto reversed = signed_view<2>(a, 0, {2, 1}, {-1, 2});
  auto factors = mdspec_of(std::as_const(x));
  dispatch_kernel(CudaReferenceBackend{}, scale_columns_op{}, reversed, factors);
  auto scaled = to_host(a);
  EXPECT_EQ((scaled[0, 0]), (S{inf, -inf}));
  EXPECT_EQ((scaled[1, 0]), (S{-inf, inf}));
}

TEST_F(CudaReferenceOps, NonfiniteRealColumnFactorsAndBitExactSet)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  DenseMatrix<cdouble> host(2, 2);
  host[1, 0] = {std::numeric_limits<double>::infinity(), 7.};
  Tensor<double, 1> f(2);
  f[0] = 2.;
  f[1] = 3.;
  auto g = to_device(host, 0);
  scale_columns(g, to_device(f, 0));
  EXPECT_EQ((to_host(g)[1, 0]), (cdouble{std::numeric_limits<double>::infinity(), 14.}));
  using Bits = std::array<std::uint64_t, 2>;
  cdouble diagonal{std::bit_cast<double>(UINT64_C(0x7ff0000000000123)), -0.};
  cdouble off{-0., std::numeric_limits<double>::infinity()};
  set_matrix(g, diagonal, off);
  auto got = to_host(g);
  EXPECT_EQ((std::bit_cast<Bits>(got[0, 0])), std::bit_cast<Bits>(diagonal));
  EXPECT_EQ((std::bit_cast<Bits>(got[0, 1])), std::bit_cast<Bits>(off));
}
TEST_F(CudaReferenceOps, ConjugatedOuterProductAndFullContraction)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  using S = cdouble;
  Tensor<S, 1> lhs(3), rhs(3);
  for (int i = 0; i < 3; ++i)
  {
    lhs[i] = sample<S>(i + 1);
    rhs[i] = sample<S>(i + 6);
  }
  auto a = to_device(lhs, 0), b = to_device(rhs, 0);
  CudaMatrix<S> outer(3, 3);
  ScalarTensor<S, CudaStorage> inner(uninitialized);
  auto outer_axes = make_contraction_axes<1, 1>(std::array<std::pair<std::size_t, std::size_t>, 0>{});
  auto inner_axes = make_contraction_axes<1, 1>(std::array<std::pair<std::size_t, std::size_t>, 1>{{{0, 0}}});
  contract(CudaReferenceBackend{}, outer, S{1}, a, uni20::conj(b), outer_axes, S{});
  std::vector<dispatch_diagnostics::event> events;
  {
    dispatch_diagnostics::scoped_sink capture([&](auto const& event) { events.push_back(event); });
    contract(inner, S{1}, uni20::conj(a), b, inner_axes, S{});
  }
#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS && !UNI20_BACKEND_CUBLAS && !UNI20_BACKEND_CUTENSOR
  ASSERT_FALSE(events.empty());
  EXPECT_EQ(events.back().selected_backend(), "cuda_reference");
#endif
  auto result = to_host(outer);
  S expected{};
  for (int i = 0; i < 3; ++i)
  {
    for (int j = 0; j < 3; ++j)
      EXPECT_EQ((result[i, j]), lhs[i] * uni20::conj(rhs[j]));
    expected += uni20::conj(lhs[i]) * rhs[i];
  }
  EXPECT_EQ(to_host(inner)[], expected);
}

TEST_F(CudaReferenceOps, EmptyAxesAndZeroCoefficients)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  CudaMatrix<double> empty(2, 0);
  CudaTensor<double, 1> x(0);
  Tensor<double, 1> old(2);
  old[0] = 2.;
  old[1] = -3.;
  auto y = to_device(old, 0);
  gemv(CudaReferenceBackend{}, y, 1., empty, x, -2.);
  auto result = to_host(y);
  EXPECT_EQ(result[0], -4.);
  EXPECT_EQ(result[1], 6.);
  for (auto kind : {MatrixNorm::MaxAbs, MatrixNorm::One, MatrixNorm::Infinity, MatrixNorm::Frobenius})
  {
    EXPECT_EQ(matrix_norm_host(empty, kind), 0.);
    EXPECT_EQ(to_host(matrix_norm(empty, kind))[], 0.);
  }
  CudaMatrix<double> a(2, 2);
  auto const nan = std::numeric_limits<double>::quiet_NaN();
  set_matrix(a, nan, nan);
  old[0] = old[1] = nan;
  y = to_device(old, 0);
  auto v = to_device(old, 0);
  gemv(CudaReferenceBackend{}, y, 0., a, v, 0.);
  result = to_host(y);
  EXPECT_EQ(result[0], 0.);
  EXPECT_EQ(result[1], 0.);
}

TEST_F(CudaReferenceOps, FrobeniusNormAvoidsOverflowAndUnderflow)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  DenseMatrix<cdouble> matrix(1, 1);
  for (double scale : {0x1p+700, 0x1p-700})
  {
    matrix[0, 0] = cdouble{3 * scale, 4 * scale};
    auto gpu = to_device(matrix, 0);
    for (auto kind : {MatrixNorm::Frobenius, MatrixNorm::MaxAbs, MatrixNorm::One, MatrixNorm::Infinity})
      EXPECT_DOUBLE_EQ(matrix_norm_host(gpu, kind), 5 * scale);
  }
}

TEST_F(CudaReferenceOps, MixedDevicesDeclineAndNormRetainsInputDevice)
{
  int count{};
  ASSERT_EQ(cudaGetDeviceCount(&count), cudaSuccess);
  if (count < 2) GTEST_SKIP() << "requires two CUDA devices";
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0, 1}});
  DenseMatrix<double> host(2, 2);
  host[0, 0] = 3.;
  host[1, 1] = 4.;
  Tensor<double, 1> vector(2);
  auto a = to_device(host, 1);
  auto x = to_device(vector, 1), y = to_device(vector, 0);
  uni20::cuda::ScopedDevice current(0);
  auto result = matrix_norm(a, MatrixNorm::Frobenius);
  EXPECT_EQ(result.storage().device().ordinal(), 1);
  EXPECT_EQ(to_host(result)[], 5.);
  ScalarTensor<double, CudaStorage> wrong_device(uninitialized);
  auto scalar = mdspec_of(wrong_device);
  auto m = mdspec_of(a);
  auto input = mdspec_of(std::as_const(x));
  auto output = mdspec_of(y);
  auto factors = mdspec_of(std::as_const(y));
  auto axes = make_contraction_axes<2, 1>(std::array<std::pair<std::size_t, std::size_t>, 1>{{{1, 0}}});
  EXPECT_EQ(try_kernel(CudaReferenceBackend{}, contract_op<2, 1, 1>{axes}, output, 1., m, input, 0.),
            KernelAttempt::incompatible_devices);
  EXPECT_EQ(try_kernel(CudaReferenceBackend{}, gemv_op{}, output, 1., m, input, 0.),
            KernelAttempt::incompatible_devices);
  EXPECT_EQ(try_kernel(CudaReferenceBackend{}, matrix_norm_op{MatrixNorm::One}, scalar, m),
            KernelAttempt::incompatible_devices);
  EXPECT_EQ(try_kernel(CudaReferenceBackend{}, scale_columns_op{}, m, factors), KernelAttempt::incompatible_devices);
}
TEST_F(CudaReferenceOps, AsyncWaitsForStreamAndKeepsNormOnDevice)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 1});
  async::DebugCudaScheduler scheduler(uni20::cuda::Device::get(0));
  async::ScopedScheduler scoped(&scheduler);
  CudaMatrix<double> matrix(2, 3);
  async::Async<CudaMatrix<double>> m = std::move(matrix);
  Tensor<double, 1> hx(3);
  hx[0] = 1.;
  hx[1] = 2.;
  hx[2] = 3.;
  async::Async<CudaTensor<double, 1>> x = to_device(hx, 0), y = CudaTensor<double, 1>(2);
  async::Async<ScalarTensor<double, CudaStorage>> squared = ScalarTensor<double, CudaStorage>(uninitialized);
  auto axes = make_contraction_axes<1, 1>(std::array<std::pair<std::size_t, std::size_t>, 1>{{{0, 0}}});
  auto held = runtime.device_resources(0).streams().acquire();
  set_matrix(m, 2., 1.);
  gemv(y, 1., m, x, 0.);
  contract(CudaReferenceBackend{}, squared, 1., y, y, axes, 0.);
  auto host = matrix_norm_host(m, MatrixNorm::Infinity);
  auto device = matrix_norm(m, MatrixNorm::One);
  auto reader = y.read();
  scheduler.run_all(async::ExternalWaitPolicy::allow);
  EXPECT_FALSE(reader.await_ready());
  held = {};
  auto got = to_host(reader.get_wait(scheduler));
  EXPECT_EQ(got[0], 7.);
  EXPECT_EQ(got[1], 8.);
  EXPECT_EQ(to_host(squared.read().get_wait(scheduler))[], 113.);
  EXPECT_EQ(host.read().get_wait(scheduler), 4.);
  EXPECT_EQ(to_host(device.read().get_wait(scheduler))[], 3.);
}
TYPED_TEST(CudaReferenceScalars, EmptySvdCompletesRequestedBasesOnDevice)
{
  using S = TypeParam;
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  for (auto [m, n] : {std::pair{0, 3}, std::pair{3, 0}, std::pair{0, 0}})
  {
    for (auto extent : {SvdVectorExtent::Reduced, SvdVectorExtent::Full})
    {
      CudaMatrix<S> a(m, n), u(m, extent == SvdVectorExtent::Full ? m : 0),
          v(extent == SvdVectorExtent::Full ? n : 0, n);
      CudaTensor<make_real_t<S>, 1> s(0);
      auto check = [&](auto... selector) {
        fill(u, S{-3});
        fill(v, S{-4});
        singular_value_decomposition(selector..., s, u, v, a, {.left = extent, .right = extent});
        for (auto const* factor : {&u, &v})
        {
          auto x = to_host(*factor);
          for (index_type i = 0; i < x.extent(0); ++i)
            for (index_type j = 0; j < x.extent(1); ++j)
              EXPECT_EQ((x[i, j]), S(i == j));
        }
      };
      check(CudaReferenceBackend{});
      check();
    }
  }
}
} // namespace
