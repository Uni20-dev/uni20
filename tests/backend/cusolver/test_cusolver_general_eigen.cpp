#include "padded_matrix.hpp"
#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <memory>
#include <uni20/linalg/ops/nonsymmetric_eigen.hpp>
#include <uni20/linalg/ops/tridiagonal_eigen.hpp>
#include <uni20/tensor/copy.hpp>
#include <uni20/tensor/mdspec_tensor_view.hpp>

namespace
{
using namespace uni20;
using namespace uni20::linalg;
template <class S> class CusolverGeneralEigen : public testing::Test {};
using Scalars = testing::Types<float, double, uni20::complex<float>, uni20::complex<double>>;
TYPED_TEST_SUITE(CusolverGeneralEigen, Scalars);
using Reals = testing::Types<float, double>;

TYPED_TEST(CusolverGeneralEigen, RealPairsAndComplexRightEigenvectors)
{
  using S = TypeParam;
  using R = make_real_t<S>;
  using C = uni20::complex<R>;
  int devices{};
  if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) GTEST_SKIP() << "CUDA device unavailable";
  auto runtime = uni20::cuda::initialize({.device_ordinals = {devices - 1}, .streams_per_device = 1});
  auto& resources = runtime.device_resources(devices - 1);
  DenseMatrix<S> a(3, 3);
  a[0, 1] = -2;
  a[1, 0] = 2;
  a[0, 2] = 1;
  a[2, 2] = 3;
  if constexpr (Complex<S>) a[1, 1] = S{1, 2};
  for (bool vectors : {true, false})
  {
    auto work = to_device(a, resources);
    DenseMatrix<C> initial(vectors ? 3 : 1, vectors ? 3 : 1);
    initial[0, 0] = C{9, 4};
    auto z = to_device(initial, resources);
    std::vector<C> values(3);
#if UNI20_CUSOLVER_HAS_XGEEV
    nonsymmetric_eigen(work, std::span(values), z, vectors);
    auto v = to_host(z);
    if constexpr (!Complex<S>)
    {
      auto pos = std::find_if(values.begin(), values.end(), [](C w) { return w.imag() > 0; });
      ASSERT_NE(pos, values.end());
      ASSERT_NE(pos + 1, values.end());
      EXPECT_NEAR(std::abs(*pos - C(0, 2)), 0, R(1e-4));
      EXPECT_NEAR(std::abs(*(pos + 1) - std::conj(*pos)), 0, R(1e-4));
    }
    EXPECT_TRUE(std::any_of(values.begin(), values.end(), [](C w) { return std::abs(w - C{3}) < R(1e-4); }));
    if (!vectors)
    {
      EXPECT_EQ((v[0, 0]), (initial[0, 0]));
      continue;
    }
    for (int j = 0; j < 3; ++j)
    {
      R norm = 0;
      for (int i = 0; i < 3; ++i)
      {
        C av{};
        for (int k = 0; k < 3; ++k)
          av += a[i, k] * v[k, j];
        EXPECT_LT(std::abs(av - values[j] * v[i, j]), R(64) * numeric_limits<R>::epsilon());
        norm += std::norm(v[i, j]);
      }
      EXPECT_NEAR(norm, 1, R(64) * numeric_limits<R>::epsilon());
    }
#else
    auto wd = mdspec_of(work);
    auto zd = mdspec_of(z);
    EXPECT_EQ(try_kernel(CusolverBackend{}, nonsymmetric_eigen_op{vectors}, wd, std::span(values), zd),
              KernelAttempt::api_version_too_old);
#endif
  }
}

#if UNI20_CUSOLVER_HAS_XGEEV
template <class R> class CusolverComplexGeneralEigen : public testing::Test {};
TYPED_TEST_SUITE(CusolverComplexGeneralEigen, Reals);

TYPED_TEST(CusolverComplexGeneralEigen, RightEigenvectorsInDisjointViewsOfOneBuffer)
{
  using R = TypeParam;
  using C = uni20::complex<R>;
  int devices{};
  if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) GTEST_SKIP() << "CUDA device unavailable";
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  constexpr int n = 3, ld = 2 * n;
  // Interleaved row blocks in both orders, then adjacent full-column footprints.
  for (auto [a_offset, v_offset] : {std::pair{0, n}, {n, 0}, {0, ld * n}})
  {
    SCOPED_TRACE(testing::Message() << "A offset " << a_offset << ", V offset " << v_offset);
    Tensor<C, 1> host(std::max(a_offset, v_offset) + ld * n);
    std::fill_n(host.storage().data(), host.size(), C{7, -9});
    R norm_squared{};
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < n; ++i)
      {
        C value{R(i == j ? 3 * i + 1 : i - j), R(i + 2 * j - i * j)};
        host[a_offset + j * ld + i] = value;
        norm_squared += std::norm(value);
      }
    auto buffer = to_device(host, runtime.device_resources(0));
    auto view = [&](int offset) {
      auto written = cusolver_test::padded_square(buffer, ld, offset);
      auto read = cusolver_test::padded_square(std::as_const(buffer), ld, offset);
      return MdspecTensorView<decltype(written), decltype(read), CudaStorage>{written, read};
    };
    auto a = view(a_offset), v = view(v_offset);
    std::array<C, n> values{};
    nonsymmetric_eigen(CusolverBackend{}, a, std::span<C>{values}, v, true);
    auto result = to_host(buffer);
    for (int j = 0; j < n; ++j)
    {
      R residual_squared{}, length_squared{};
      for (int i = 0; i < n; ++i)
      {
        C av{};
        for (int k = 0; k < n; ++k)
          av += host[a_offset + k * ld + i] * result[v_offset + j * ld + k];
        auto vi = result[v_offset + j * ld + i];
        residual_squared += std::norm(av - values[j] * vi);
        length_squared += std::norm(vi);
      }
      EXPECT_NEAR(length_squared, R{1}, R{64} * numeric_limits<R>::epsilon());
      EXPECT_LT(std::sqrt(residual_squared / norm_squared), R{64} * numeric_limits<R>::epsilon());
    }
  }
}

template <class R> class CusolverRealGeneralEigen : public testing::Test {};
TYPED_TEST_SUITE(CusolverRealGeneralEigen, Reals);

TYPED_TEST(CusolverRealGeneralEigen, PreservesPackedPairWhenItsImaginaryPartsUnderflow)
{
  using R = TypeParam;
  using C = uni20::complex<R>;
  int devices{};
  if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) GTEST_SKIP() << "CUDA device unavailable";
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  auto& resources = runtime.device_resources(0);
  // Before scaling the spectrum is near 1 +/- 0.1i and 100. Scaling preserves its eigenvectors.
  for (R scale : {R{1}, numeric_limits<R>::denorm_min()})
  {
    SCOPED_TRACE(scale);
    DenseMatrix<R> a(3, 3);
    a[1, 0] = scale;
    a[2, 1] = scale;
    a[0, 2] = R{101} * scale;
    a[1, 2] = R{-201} * scale;
    a[2, 2] = R{102} * scale;
    auto work = to_device(a, resources);
    auto vectors = to_device(DenseMatrix<C>(3, 3), resources);
    std::array<C, 3> values;
    nonsymmetric_eigen(CusolverBackend{}, work, std::span<C>{values}, vectors, true);
    auto v = to_host(vectors);
    int const first = values[0].real() > R{50} * scale ? 1 : 0;
    auto const positive = values[first].imag();
    auto const negative = values[first + 1].imag();
    if (scale == R{1})
    {
      EXPECT_GT(positive, R{0});
    }
    else
    {
      EXPECT_EQ(positive, R{0});
    }
    EXPECT_FALSE(std::signbit(positive));
    EXPECT_TRUE(std::signbit(negative));
    EXPECT_EQ(values[first + 1], uni20::conj(values[first]));
    R imaginary_norm_squared{};
    for (int i = 0; i < 3; ++i)
    {
      EXPECT_EQ((v[i, first + 1]), uni20::conj(v[i, first]));
      imaginary_norm_squared += v[i, first].imag() * v[i, first].imag();
    }
    EXPECT_GT(imaginary_norm_squared, R(0.001));
    for (int j = 0; j < 3; ++j)
    {
      R norm_squared{};
      for (int i = 0; i < 3; ++i)
        norm_squared += std::norm(v[i, j]);
      EXPECT_NEAR(norm_squared, R{1}, R{64} * numeric_limits<R>::epsilon());
    }
  }
}

TYPED_TEST(CusolverRealGeneralEigen, KeepsRepeatedRealRootsInSeparateColumns)
{
  using R = TypeParam;
  using C = uni20::complex<R>;
  int devices{};
  if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) GTEST_SKIP() << "CUDA device unavailable";
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  auto& resources = runtime.device_resources(0);
  DenseMatrix<R> identity(2, 2);
  identity[0, 0] = identity[1, 1] = R{1};
  auto work = to_device(identity, resources);
  auto vectors = to_device(DenseMatrix<C>(2, 2), resources);
  std::array<C, 2> values;
  nonsymmetric_eigen(CusolverBackend{}, work, std::span<C>{values}, vectors, true);
  auto v = to_host(vectors);
  for (int j = 0; j < 2; ++j)
  {
    EXPECT_EQ(values[j], C{1});
    EXPECT_EQ((v[0, j].imag()), R{0});
    EXPECT_EQ((v[1, j].imag()), R{0});
    EXPECT_NEAR((std::norm(v[0, j]) + std::norm(v[1, j])), R{1}, R{8} * numeric_limits<R>::epsilon());
  }
}

TYPED_TEST(CusolverGeneralEigen, PaddedMatricesMayEndAtTheirLastLogicalElement)
{
  using S = TypeParam;
  using R = make_real_t<S>;
  using C = uni20::complex<R>;
  int devices{};
  if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) GTEST_SKIP() << "CUDA device unavailable";
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  auto& resources = runtime.device_resources(0);
  constexpr int offset = 2;
  for (int ld : {4, 5})
    for (bool full_a : {false, true})
      for (bool full_v : {false, true})
      {
        SCOPED_TRACE(testing::Message() << "ld=" << ld << ", full A=" << full_a << ", full VR=" << full_v);
        auto size = [&](bool full) { return offset + (full ? 3 * ld : 2 * ld + 3); };
        Tensor<S, 1> host(size(full_a));
        for (int i = 0; i < 3; ++i)
          host[offset + i * ld + i] = S(i + 1);
        host[offset + ld] = S{2};
        auto a = to_device(host, resources);
        Tensor<C, 1> initial(size(full_v));
        std::fill_n(initial.storage().data(), initial.size(), C{7, 4});
        auto v = to_device(initial, resources);
        auto ad = cusolver_test::padded_square(a, ld, offset);
        auto vd = cusolver_test::padded_square(v, ld, offset);
        std::array<C, 3> values;
        ASSERT_EQ(try_kernel(CusolverBackend{}, nonsymmetric_eigen_op{true}, ad, std::span<C>{values}, vd),
                  KernelAttempt::success);
        auto vectors = to_host(v);
        for (int j = 0; j < 3; ++j)
        {
          EXPECT_TRUE(std::any_of(values.begin(), values.end(), [j](C w) { return std::abs(w - C(j + 1)) < R(1e-5); }));
          R length{};
          for (int i = 0; i < 3; ++i)
          {
            C av{};
            for (int k = 0; k < 3; ++k)
              av += host[offset + k * ld + i] * vectors[offset + j * ld + k];
            C vi = vectors[offset + j * ld + i];
            EXPECT_LT(std::abs(av - values[j] * vi), R(64) * numeric_limits<R>::epsilon());
            length += std::norm(vi);
          }
          EXPECT_NEAR(length, R{1}, R(64) * numeric_limits<R>::epsilon());
        }
        for (int i = 0; i < size(full_v); ++i)
          if (i < offset || (i - offset) % ld >= 3)
          {
            EXPECT_EQ(vectors[i], (C{7, 4}));
          }
      }
}
#endif

template <class S> class CusolverTridiagonal : public testing::Test {};
TYPED_TEST_SUITE(CusolverTridiagonal, Reals);
TYPED_TEST(CusolverTridiagonal, AscendingEigenvaluesAndOrthonormalVectors)
{
  using R = TypeParam;
  int devices{};
  if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) GTEST_SKIP() << "CUDA device unavailable";
  auto runtime = uni20::cuda::initialize({.device_ordinals = {devices - 1}, .streams_per_device = 1});
  auto& resources = runtime.device_resources(devices - 1);
  for (bool vectors : {true, false})
    for (int n : {0, 1, 3})
    {
      std::vector<R> d(n, R{2}), e(n ? n - 1 : 0, R{-1});
      DenseMatrix<R> initial(vectors ? n : 1, vectors ? n : 1);
      if (!vectors) initial[0, 0] = 7;
      auto z = to_device(initial, resources);
#if UNI20_CUSOLVER_HAS_XSTEDC
      symmetric_tridiagonal_eigen(std::span(d), std::span(e), z, vectors);
      auto v = to_host(z);
      EXPECT_TRUE(std::is_sorted(d.begin(), d.end()));
      if (n == 3)
      {
        EXPECT_NEAR(d[0], 2 - std::sqrt(R(2)), R(16) * numeric_limits<R>::epsilon());
      }
      if (!vectors)
      {
        EXPECT_EQ((v[0, 0]), R{7});
        continue;
      }
      for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i)
        {
          auto av = 2 * v[i, j] - (i ? v[i - 1, j] : 0) - (i + 1 < n ? v[i + 1, j] : 0);
          EXPECT_NEAR(av, (d[j] * v[i, j]), R(32) * numeric_limits<R>::epsilon());
          R dot{};
          for (int k = 0; k < n; ++k)
            dot += v[k, i] * v[k, j];
          EXPECT_NEAR(dot, R(i == j), R(32) * numeric_limits<R>::epsilon());
        }
#else
      auto zd = mdspec_of(z);
      EXPECT_EQ(try_kernel(CusolverBackend{}, symmetric_tridiagonal_eigen_op{vectors}, std::span(d), std::span(e), zd),
                n ? KernelAttempt::api_version_too_old : KernelAttempt::success);
#endif
    }
}
#if UNI20_CUSOLVER_HAS_XSTEDC
TYPED_TEST(CusolverTridiagonal, CopiesVectorsIntoATightlyBoundedPaddedView)
{
  using R = TypeParam;
  int devices{};
  if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) GTEST_SKIP() << "CUDA device unavailable";
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  void* raw{};
  ASSERT_EQ(cudaMallocHost(&raw, 5 * sizeof(R)), cudaSuccess);
  std::unique_ptr<R, decltype(&cudaFreeHost)> pinned(static_cast<R*>(raw), cudaFreeHost);
  std::span<R> d(pinned.get(), 3), e(pinned.get() + 3, 2);
  std::ranges::copy(std::array<R, 3>{R{3}, R{1}, R{2}}, d.begin());
  std::ranges::fill(e, R{});
  Tensor<R, 1> initial(15);
  std::fill_n(initial.storage().data(), initial.size(), R{7});
  auto v = to_device(initial, runtime.device_resources(0));
  auto vd = cusolver_test::padded_square(v, 5, 2);
  ASSERT_EQ(try_kernel(CusolverBackend{}, symmetric_tridiagonal_eigen_op{true}, d, e, vd), KernelAttempt::success);
  EXPECT_TRUE(std::ranges::equal(d, std::array<R, 3>{R{1}, R{2}, R{3}}));
  auto out = to_host(v);
  std::array<int, 3> const expected_rows{1, 2, 0};
  for (int k = 0; k < 15; ++k)
    if (k < 2 || (k - 2) % 5 >= 3)
      EXPECT_EQ(out[k], R{7});
    else
      EXPECT_EQ(std::abs(out[k]), R((k - 2) % 5 == expected_rows[(k - 2) / 5]));
}
#endif
} // namespace
