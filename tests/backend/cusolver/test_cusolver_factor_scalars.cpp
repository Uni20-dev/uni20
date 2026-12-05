#include "padded_matrix.hpp"
#include <gtest/gtest.h>
#include <uni20/async/debug_cuda_scheduler.hpp>
#include <uni20/linalg/async/svd.hpp>
#include <uni20/linalg/ops/cuda_gesvdr.hpp>
#include <uni20/linalg/ops/cuda_jacobi.hpp>

namespace
{
using namespace uni20;
using namespace uni20::linalg;

template <class S> class CusolverFactorScalars : public testing::Test {
  protected:
    void SetUp() override
    {
      int devices{};
      if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) GTEST_SKIP() << "CUDA device unavailable";
    }
};
using Scalars = testing::Types<float, double, cfloat, cdouble>;
TYPED_TEST_SUITE(CusolverFactorScalars, Scalars);

template <class S> S entry(int real, int imag)
{
  using R = make_real_t<S>;
  if constexpr (Complex<S>)
    return S(R(real), R(imag));
  else
    return S(real);
}

template <class S, class U, class V, class W>
void check_svd(DenseMatrix<S> const& a, U const& u, V const& s, W const& vh,
               make_real_t<S> relative_error = 192 * numeric_limits<make_real_t<S>>::epsilon())
{
  using R = make_real_t<S>;
  static_assert(std::same_as<tensor_element_t<V>, R>);
  R const tol = 192 * numeric_limits<R>::epsilon();
  auto const ref = svd(a);
  R const factor_tol = relative_error * ref.singular_values[0];
  ASSERT_EQ(u.rows(), a.rows());
  ASSERT_EQ(vh.cols(), a.cols());
  for (index_type j = 0; j < s.size(); ++j)
    EXPECT_NEAR(s[j], ref.singular_values[j], factor_tol);
  for (index_type i = 0; i < u.cols(); ++i)
    for (index_type j = 0; j < u.cols(); ++j)
    {
      S dot{};
      for (index_type k = 0; k < u.rows(); ++k)
        dot += uni20::conj(u[k, i]) * u[k, j];
      EXPECT_LE(std::abs(dot - S(i == j)), tol);
    }
  for (index_type i = 0; i < vh.rows(); ++i)
    for (index_type j = 0; j < vh.rows(); ++j)
    {
      S dot{};
      for (index_type k = 0; k < vh.cols(); ++k)
        dot += vh[i, k] * uni20::conj(vh[j, k]);
      EXPECT_LE(std::abs(dot - S(i == j)), tol);
    }
  for (index_type i = 0; i < a.rows(); ++i)
    for (index_type j = 0; j < a.cols(); ++j)
    {
      S reconstructed{};
      for (index_type k = 0; k < s.size(); ++k)
        reconstructed += u[i, k] * s[k] * vh[k, j];
      EXPECT_LE(std::abs(reconstructed - a[i, j]), factor_tol);
    }
}

TYPED_TEST(CusolverFactorScalars, ExactJacobiAndRandomizedReturnDeviceTriplets)
{
  using S = TypeParam;
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  for (bool wide : {false, true})
  {
    SCOPED_TRACE(wide ? "wide" : "tall");
    DenseMatrix<S> a(wide ? 5 : 7, wide ? 7 : 5);
    a[0, 0] = entry<S>(3, 2);
    a[0, 2] = entry<S>(2, -3);
    a[3, 0] = entry<S>(-1, 4);
    a[3, 2] = entry<S>(2, 1);
    auto d = to_device(a, 0);
    auto check = [&](auto const& factors) {
      check_svd(a, to_host(factors.left_singular_vectors), to_host(factors.singular_values),
                to_host(factors.right_singular_vectors_adjoint));
    };
    for (auto left : {SvdVectorExtent::Full, SvdVectorExtent::Reduced})
      for (auto right : {SvdVectorExtent::Full, SvdVectorExtent::Reduced})
      {
        SCOPED_TRACE("gesvd");
        auto result = svd(d, {.left = left, .right = right});
        EXPECT_EQ(result.left_singular_vectors.cols(), left == SvdVectorExtent::Full ? a.rows() : 5);
        EXPECT_EQ(result.right_singular_vectors_adjoint.rows(), right == SvdVectorExtent::Full ? a.cols() : 5);
        check(result);
      }
    {
      SCOPED_TRACE("gesvdj");
      auto jacobi = svd_jacobi(d);
      ASSERT_TRUE(jacobi.convergence.converged);
      check(jacobi.factors);
    }
    SCOPED_TRACE("Xgesvdr");
    auto [u, s, vh] = svd_gesvdr(d, {.rank = 2, .oversampling = 2});
    ASSERT_EQ(s.size(), 2);
    using R = make_real_t<S>;
    // Xgesvdr approximates the leading triplets. Keep the unitary checks at native precision.
    R const relative_error = std::same_as<R, float> ? R(1e-3) : 192 * numeric_limits<R>::epsilon();
    check_svd(a, to_host(u), to_host(s), to_host(vh), relative_error);
  }
}

TYPED_TEST(CusolverFactorScalars, EmptyShapesKeepRequestedBasesAndRealSpectra)
{
  using S = TypeParam;
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  for (auto [m, n] : {std::pair{0, 3}, std::pair{3, 0}, std::pair{0, 0}})
  {
    CudaMatrix<S> a(m, n);
    auto [u, s, vh] = svd(a, {.left = SvdVectorExtent::Full, .right = SvdVectorExtent::Full});
    ASSERT_EQ(s.size(), 0);
    for (auto const* basis : {&u, &vh})
    {
      auto b = to_host(*basis);
      for (index_type i = 0; i < b.rows(); ++i)
        for (index_type j = 0; j < b.cols(); ++j)
          EXPECT_EQ((b[i, j]), S(i == j));
    }
    EXPECT_EQ(svd_jacobi(a).factors.singular_values.size(), 0);
    EXPECT_EQ(svd_gesvdr(a, {.rank = 0}).singular_values.size(), 0);
    if (m == n)
    {
      EXPECT_EQ(eigh_jacobi(a).factors.eigenvalues.size(), 0);
      EXPECT_EQ(eigh(a, EigenvalueIndexRange{0, 0}).eigenvalues.size(), 0);
      EXPECT_EQ(eigh(std::move(a)).eigenvalues.size(), 0);
    }
  }
}

TYPED_TEST(CusolverFactorScalars, OneSidedReturnsOnlyTheRequestedDeviceBasis)
{
  using S = TypeParam;
  using R = make_real_t<S>;
  auto runtime = uni20::cuda::initialize();
  int devices = 0;
  ASSERT_EQ(cudaGetDeviceCount(&devices), cudaSuccess);
  int const device = devices - 1;
  for (auto [m, n] : {std::pair{3, 5}, {5, 3}, {1, 4}, {4, 1}, {0, 3}, {3, 0}, {0, 0}})
  {
    DenseMatrix<S> a(m, n);
    for (int i = 0; i < m; ++i)
      for (int j = 0; j < n; ++j)
        a[i, j] = entry<S>(i == j ? 6 - i : 1, 2 * i - j);
    auto const d = to_device(a, device);
    for (auto extent : {SvdVectorExtent::Reduced, SvdVectorExtent::Full})
    {
      auto [u, ls] = svd_left(d, extent);
      auto [rs, vh] = svd_right(d, extent);
      static_assert(std::same_as<decltype(ls), CudaTensor<R, 1>> && std::same_as<decltype(rs), CudaTensor<R, 1>>);
      for (auto const* f : {&u, &vh})
        EXPECT_EQ(f->storage().device().ordinal(), device);
      for (auto const* v : {&ls, &rs})
        EXPECT_EQ(v->storage().device().ordinal(), device);
      auto const k = std::min(m, n);
      ASSERT_EQ(u.cols(), extent == SvdVectorExtent::Full ? m : k);
      ASSERT_EQ(vh.rows(), extent == SvdVectorExtent::Full ? n : k);
      auto hu = to_host(u), hv = to_host(vh);
      auto sl = to_host(ls), sr = to_host(rs);
      auto ref = svd(a, {.left = extent, .right = extent});
      for (int j = 0; j < k; ++j)
      {
        R tol = 128 * numeric_limits<R>::epsilon();
        EXPECT_NEAR(sl[j], ref.singular_values[j], tol * ref.singular_values[0]);
        EXPECT_NEAR(sr[j], ref.singular_values[j], tol * ref.singular_values[0]);
        S dl{}, dr{};
        for (int i = 0; i < m; ++i)
          dl += uni20::conj(ref.left_singular_vectors[i, j]) * hu[i, j];
        for (int i = 0; i < n; ++i)
          dr += uni20::conj(ref.right_singular_vectors_adjoint[j, i]) * hv[j, i];
        EXPECT_NEAR(std::abs(dl), 1, tol);
        EXPECT_NEAR(std::abs(dr), 1, tol);
      }
      if (!k)
      {
        for (int i = 0; i < hu.rows(); ++i)
          for (int j = 0; j < hu.cols(); ++j)
            EXPECT_EQ((hu[i, j]), S(i == j));
        for (int i = 0; i < hv.rows(); ++i)
          for (int j = 0; j < hv.cols(); ++j)
            EXPECT_EQ((hv[i, j]), S(i == j));
      }
    }
  }
}

TEST(CusolverFactorScalarsAsync, DefaultSelectorUsesDeviceForPreservedAndConsumedInputs)
{
  int devices{};
  if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) GTEST_SKIP() << "CUDA device unavailable";
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  async::DebugCudaScheduler scheduler;
  async::ScopedScheduler scoped(&scheduler);
  DenseMatrix<cdouble> a(2, 3);
  a[0, 1] = cdouble{2, 1};
  a[1, 2] = cdouble{1, -3};
  for (bool consume : {false, true})
  {
    auto device = to_device(a, 0);
    async::Async<decltype(device)> matrix(std::move(device));
    auto l = consume ? svd_left(async::Async<decltype(device)>(to_device(a, 0))) : svd_left(matrix);
    auto r = consume ? svd_right(async::Async<decltype(device)>(to_device(a, 0))) : svd_right(matrix);
    auto ref = svd(a);
    EXPECT_NEAR(to_host(l.singular_values.get_wait(scheduler))[0], ref.singular_values[0], 1e-12);
    EXPECT_NEAR(to_host(r.singular_values.get_wait(scheduler))[0], ref.singular_values[0], 1e-12);
    auto [u, s, vh] = consume ? svd(std::move(matrix)) : svd(matrix);
    check_svd(a, to_host(u.get_wait(scheduler)), to_host(s.get_wait(scheduler)), to_host(vh.get_wait(scheduler)));
  }
}

TEST(CusolverFactorScalarsAsync, OneSidedEmptyMatrixReturnsFullIdentityBasis)
{
  int devices{};
  if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) GTEST_SKIP() << "CUDA device unavailable";
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  auto& resources = runtime.device_resources(0);
  async::DebugCudaScheduler scheduler;
  async::ScopedScheduler scoped(&scheduler);
  async::Async<CudaMatrix<double>> tall = CudaMatrix<double>(uninitialized, resources, 3, 0);
  async::Async<CudaMatrix<double>> wide = CudaMatrix<double>(uninitialized, resources, 0, 3);
  auto left = svd_left(tall, SvdVectorExtent::Full);
  auto right = svd_right(wide, SvdVectorExtent::Full);
  EXPECT_EQ(left.singular_values.get_wait(scheduler).size(), 0);
  EXPECT_EQ(right.singular_values.get_wait(scheduler).size(), 0);
  auto u = to_host(left.left_singular_vectors.get_wait(scheduler));
  auto vh = to_host(right.right_singular_vectors_adjoint.get_wait(scheduler));
  for (auto const* basis : {&u, &vh})
  {
    ASSERT_EQ(basis->rows(), 3);
    ASSERT_EQ(basis->cols(), 3);
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j)
        EXPECT_DOUBLE_EQ(((*basis)[i, j]), i == j ? 1. : 0.);
  }
}

TYPED_TEST(CusolverFactorScalars, TightBottomRightViewsProtectNeighbors)
{
  using S = TypeParam;
  using R = make_real_t<S>;
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  DenseMatrix<S> a(3, 3);
  a[0, 0] = 4;
  a[1, 1] = 3;
  a[2, 2] = 1;
  a[1, 0] = entry<S>(1, 1);
  a[0, 1] = uni20::conj(a[1, 0]);
  auto host_eig = eigh(a);
  Tensor<S, 1> seed(16);
  std::fill_n(seed.storage().data(), 16, entry<S>(29, -17));
  auto unpack = [&](auto const& device) {
    auto raw = to_host(device);
    DenseMatrix<S> logical(3, 3);
    for (int j = 0; j < 4; ++j)
      for (int i = 0; i < 4; ++i)
        if (i && j)
          logical[i - 1, j - 1] = raw[4 * j + i];
        else
          EXPECT_EQ(raw[4 * j + i], seed[4 * j + i]);
    return logical;
  };
  auto input = seed;
  for (int j = 0; j < 3; ++j)
    for (int i = 0; i < 3; ++i)
      input[5 + 4 * j + i] = a[i, j];
  auto matrix = to_device(input, 0), left = to_device(seed, 0), right = to_device(seed, 0);
  auto ad = cusolver_test::padded_square(matrix, 4, 5), ud = cusolver_test::padded_square(left, 4, 5),
       vd = cusolver_test::padded_square(right, 4, 5);
  CudaTensor<R, 1> values(3);
  auto w = values.mdspec();
  ASSERT_EQ(try_kernel(CusolverBackend{}, svd_op{}, w, ud, vd, ad), KernelAttempt::success);
  (void)unpack(matrix);
  check_svd(a, unpack(left), to_host(values), unpack(right));
  for (bool selected : {false, true})
  {
    copy(matrix, input);
    auto attempt = selected ? try_kernel(CusolverBackend{}, selected_self_adjoint_eigh_op{.indices = {0, 3}}, w, ud, ad)
                            : try_kernel(CusolverBackend{}, self_adjoint_eigh_op{}, w, ad);
    ASSERT_EQ(attempt, KernelAttempt::success);
    auto work = unpack(matrix);
    auto vectors = selected ? unpack(left) : work;
    auto spectrum = to_host(values);
    for (int j = 0; j < 3; ++j)
    {
      EXPECT_NEAR(spectrum[j], host_eig.eigenvalues[j], 64 * numeric_limits<R>::epsilon());
      S overlap{};
      for (int i = 0; i < 3; ++i)
        overlap += uni20::conj(host_eig.eigenvectors[i, j]) * vectors[i, j];
      EXPECT_NEAR(std::abs(overlap), R{1}, 64 * numeric_limits<R>::epsilon());
    }
  }
}
} // namespace
