#include "padded_matrix.hpp"
#include <gtest/gtest.h>
#include <uni20/linalg/ops/lq.hpp>
#include <uni20/linalg/ops/qr.hpp>

namespace
{
using namespace uni20;
template <class S> class CusolverLq : public testing::Test {};
using Scalars = testing::Types<float, double, uni20::complex<float>, uni20::complex<double>>;
TYPED_TEST_SUITE(CusolverLq, Scalars);

TEST(CusolverLqPlacement, ReplacesFactorsUsingIsolatedWorkspaceResources)
{
  int devices{};
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 2) GTEST_SKIP() << "Two CUDA devices required";
  uni20::cuda::DeviceResources factor_resources({.device = uni20::cuda::Device::get(0), .stream_count = 1});
  uni20::cuda::DeviceResources work_resources({.device = uni20::cuda::Device::get(1), .stream_count = 1});
  DenseMatrix<double> a(2, 3);
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 3; ++j)
      a[i, j] = 1 + 3 * i + j;
  auto work = to_device(a, work_resources);
  CudaMatrix<double> l(factor_resources, 0, 0), q(factor_resources, 0, 0);

  linalg::lq_factorization(linalg::CusolverBackend{}, l, q, work);

  ASSERT_EQ(&l.storage().resources(), &work_resources);
  ASSERT_EQ(&q.storage().resources(), &work_resources);
  ASSERT_EQ(l.rows(), 2);
  ASSERT_EQ(l.cols(), 2);
  ASSERT_EQ(q.rows(), 2);
  ASSERT_EQ(q.cols(), 3);
  auto lh = to_host(l), qh = to_host(q);
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 3; ++j)
      EXPECT_NEAR((lh[i, 0] * qh[0, j] + lh[i, 1] * qh[1, j]), (a[i, j]), 64 * numeric_limits<double>::epsilon());
}

TYPED_TEST(CusolverLq, RectangularFactorsReconstructAndHaveOrthonormalRows)
{
  int count{};
  if (cudaGetDeviceCount(&count) != cudaSuccess || !count) GTEST_SKIP() << "CUDA device unavailable";
  int device = count - 1;
  auto runtime = uni20::cuda::initialize({.device_ordinals = {device}, .streams_per_device = 1});
  auto& resources = runtime.device_resources(device);
  using S = TypeParam;
  using R = make_real_t<S>;
  for (auto [m, n] : {std::pair{2, 4}, {4, 2}, {1, 3}, {3, 1}, {0, 3}, {2, 0}})
  {
    SCOPED_TRACE(testing::Message() << m << " x " << n);
    DenseMatrix<S> a(m, n);
    for (int i = 0; i < m; ++i)
      for (int j = 0; j < n; ++j)
      {
        R re = R((i + 1) * (j + 2) + (i == j ? 5 : 0));
        if constexpr (Complex<S>)
          a[i, j] = S{re, R(i - 2 * j + 1)};
        else
          a[i, j] = re;
      }
    auto work = to_device(a, resources);
    auto result = linalg::lq(work);
    static_assert(std::same_as<decltype(result.l), CudaMatrix<S, ColumnMajor>>);
    auto l = to_host(result.l);
    auto q = to_host(result.q);
    auto original = to_host(work);
    auto k = std::min(m, n);
    ASSERT_EQ(l.extent(0), m);
    ASSERT_EQ(l.extent(1), k);
    ASSERT_EQ(q.extent(0), k);
    ASSERT_EQ(q.extent(1), n);
    R const tol = R(128) * numeric_limits<R>::epsilon();
    for (int i = 0; i < m; ++i)
      for (int j = 0; j < n; ++j)
      {
        S value{};
        for (int h = 0; h < k; ++h)
          value += l[i, h] * q[h, j];
        EXPECT_EQ((a[i, j]), (original[i, j]));
        EXPECT_LE(math::abs(value - a[i, j]), tol * R(32));
        if (j < k && j > i)
        {
          EXPECT_EQ((l[i, j]), S{});
        }
      }
    for (int i = 0; i < k; ++i)
      for (int j = 0; j < k; ++j)
      {
        S value{};
        for (int h = 0; h < n; ++h)
          value += q[i, h] * uni20::conj(q[j, h]);
        EXPECT_LE(math::abs(value - S(i == j)), tol);
      }
    if (m && n)
    {
      auto qr = linalg::qr(linalg::CusolverBackend{}, std::move(work));
      auto qt = to_host(qr.q), r = to_host(qr.r);
      for (int i = 0; i < m; ++i)
        for (int j = 0; j < n; ++j)
        {
          S value{};
          for (int h = 0; h < k; ++h)
            value += qt[i, h] * r[h, j];
          EXPECT_LE(math::abs(value - a[i, j]), tol * R(32));
        }
    }
  }
}
TYPED_TEST(CusolverLq, TransposeWorkspaceAcceptsTightlyBoundedMatrices)
{
  using S = TypeParam;
  using R = make_real_t<S>;
  int devices{};
  if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) GTEST_SKIP() << "CUDA device unavailable";
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  auto& resources = runtime.device_resources(0);
  Tensor<S, 1> host(15);
  for (int i = 0; i < 3; ++i)
    host[2 + 6 * i] = S(i + 1);
  host[7] = S{2};
  auto matrix = to_device(host, resources);
  auto lower = to_device(host, resources);
  auto basis = to_device(host, resources);
  auto a = cusolver_test::padded_square(matrix, 5, 2);
  auto l = cusolver_test::padded_square(lower, 5, 2);
  auto q = cusolver_test::padded_square(basis, 5, 2);
  ASSERT_EQ(try_kernel(linalg::CusolverBackend{}, linalg::lq_op{}, l, q, a), linalg::KernelAttempt::success);
  auto lh = to_host(lower), qh = to_host(basis);
  for (int j = 0; j < 3; ++j)
    for (int i = 0; i < 3; ++i)
    {
      S value{};
      for (int k = 0; k < 3; ++k)
        value += lh[2 + 5 * k + i] * qh[2 + 5 * j + k];
      EXPECT_LE(math::abs(value - host[2 + 5 * j + i]), R(64) * numeric_limits<R>::epsilon());
    }
}

} // namespace
