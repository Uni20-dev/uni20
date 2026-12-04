#include <gtest/gtest.h>
#include <uni20/linalg/ops/nonsymmetric_eigen.hpp>
#include <uni20/linalg/ops/tridiagonal_eigen.hpp>
#include <uni20/tensor/copy.hpp>

namespace
{
using namespace uni20;
using namespace uni20::linalg;
template <class S> class CusolverGeneralEigen : public testing::Test {};
using Scalars = testing::Types<float, double, uni20::complex<float>, uni20::complex<double>>;
TYPED_TEST_SUITE(CusolverGeneralEigen, Scalars);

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
              KernelAttempt::unsupported_instance);
#endif
  }
}

template <class S> class CusolverTridiagonal : public testing::Test {};
using Reals = testing::Types<float, double>;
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
                n ? KernelAttempt::unsupported_instance : KernelAttempt::success);
#endif
    }
}
} // namespace
