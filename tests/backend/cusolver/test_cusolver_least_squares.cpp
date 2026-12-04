#include "padded_matrix.hpp"
#include <gtest/gtest.h>
#include <uni20/linalg/ops/least_squares.hpp>
#include <uni20/tensor/conjugate.hpp>
#include <uni20/tensor/copy.hpp>

namespace
{
using namespace uni20;
using namespace uni20::linalg;
template <class S> class CusolverLeastSquares : public testing::Test {};
using Scalars = testing::Types<float, double, uni20::cfloat, uni20::cdouble>;
TYPED_TEST_SUITE(CusolverLeastSquares, Scalars);

TYPED_TEST(CusolverLeastSquares, ProjectedComplexRhsAndRecomputedResiduals)
{
  int count{};
  if (cudaGetDeviceCount(&count) != cudaSuccess || !count) GTEST_SKIP() << "CUDA device unavailable";
  auto runtime = uni20::cuda::initialize({.device_ordinals = {count - 1}, .streams_per_device = 1});
  auto& resources = runtime.device_resources(count - 1);
  using S = TypeParam;
  using R = make_real_t<S>;
  S z = S{2};
  if constexpr (Complex<S>) z = S{1, 2};
  DenseMatrix<S, RowMajor> a(4, 2), b(4, 2);
  a[0, 0] = 1;
  a[1, 0] = z;
  a[1, 1] = 1;
  a[2, 1] = z;
  for (int j = 0; j < 2; ++j)
  {
    for (int i = 0; i < 4; ++i)
      b[i, j] = a[i, 0] * (z + S(j)) + a[i, 1] * (S(j) - z);
    b[3, j] = S(j + 1);
  }
  auto da = to_device(a, resources), db = to_device(b, resources);
  auto result = least_squares_with_info(conj(da), conj(db));
  static_assert(std::same_as<typename decltype(result.solution)::value_type, CudaMatrix<S>>);
  ASSERT_TRUE(result.info.succeeded());
  ASSERT_TRUE(result.solution);
  auto x = to_host(*result.solution);
  auto lhs = to_host(da), rhs = to_host(db);
  for (int j = 0; j < 2; ++j)
  {
    R tol = R(128) * numeric_limits<R>::epsilon();
    EXPECT_LT(math::abs(x[0, j] - uni20::conj(z + S(j))), tol);
    EXPECT_LT(math::abs(x[1, j] - uni20::conj(S(j) - z)), tol);
    EXPECT_NEAR(result.residual_norms[j], R(j + 1), tol);
    for (int i = 0; i < 4; ++i)
    {
      EXPECT_EQ((lhs[i, j]), (a[i, j]));
      EXPECT_EQ((rhs[i, j]), (b[i, j]));
    }
  }
}

TYPED_TEST(CusolverLeastSquares, RecoveryAndEmptyShapes)
{
  int count{};
  if (cudaGetDeviceCount(&count) != cudaSuccess || !count) GTEST_SKIP() << "CUDA device unavailable";
  auto runtime = uni20::cuda::initialize({.device_ordinals = {count - 1}, .streams_per_device = 1});
  auto& resources = runtime.device_resources(count - 1);
  using S = TypeParam;
  using R = make_real_t<S>;
  DenseMatrix<S> a(3, 2), b(3, 1);
  a[0, 0] = 1;
  b[0, 0] = 3;
  b[1, 0] = 4;
  auto db = to_device(b, resources);
  auto run = [&](R tol) {
    auto da = to_device(a, resources);
    return least_squares_with_info(CusolverBackend{}, da, db, LeastSquaresOptions<R>{tol});
  };
  auto zero = run(0);
  EXPECT_EQ(zero.info.status, LeastSquaresStatus::zero_diagonal);
  EXPECT_EQ(zero.info.column, 1);
  EXPECT_FALSE(zero.solution);
  a[1, 1] = S{R(0.125)};
  auto small = run(R(0.125));
  EXPECT_EQ(small.info.status, LeastSquaresStatus::small_diagonal);
  EXPECT_EQ(small.info.column, 1);
  EXPECT_TRUE(small.residual_norms.empty());
  a[0, 0] = numeric_limits<R>::infinity();
  EXPECT_EQ(run(0).info.status, LeastSquaresStatus::nonfinite_input);
  auto zero_cols = to_device(DenseMatrix<S>(3, 0), resources);
  auto none = least_squares_with_info(zero_cols, db);
  ASSERT_TRUE(none.solution);
  EXPECT_EQ(none.residual_norms, (std::vector<R>{5}));
  EXPECT_TRUE(least_squares_with_info(to_device(a, resources), zero_cols).info.succeeded());
  auto empty =
      least_squares_with_info(to_device(DenseMatrix<S>(0, 0), resources), to_device(DenseMatrix<S>(0, 2), resources));
  EXPECT_EQ(empty.residual_norms, (std::vector<R>{0, 0}));
}
TYPED_TEST(CusolverLeastSquares, CompactQrAcceptsPaddedInputsAndOutputsEndingAtTheLastElement)
{
  using S = TypeParam;
  using R = make_real_t<S>;
  int devices{};
  if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) GTEST_SKIP() << "CUDA device unavailable";
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  auto& resources = runtime.device_resources(0);
  Tensor<S, 1> diagonal(15), rhs(15), seed(15);
  std::fill_n(seed.storage().data(), seed.size(), S{7});
  for (int j = 0; j < 3; ++j)
  {
    diagonal[2 + 6 * j] = S(j + 1);
    for (int i = 0; i < 3; ++i)
      rhs[2 + 5 * j + i] = S((i + 1) * (j + 2));
  }
  auto a = to_device(diagonal, resources), b = to_device(rhs, resources), x = to_device(seed, resources);
  auto ad = cusolver_test::padded_square(std::as_const(a), 5, 2);
  auto bd = cusolver_test::padded_square(std::as_const(b), 5, 2);
  auto xd = cusolver_test::padded_square(x, 5, 2);
  std::array<R, 3> residuals;
  LeastSquaresInfo info;
  ASSERT_TRUE(try_dispatch_kernel(CusolverBackend{}, least_squares_op{}, xd, ad, bd, std::span<R>{residuals}, info,
                                  LeastSquaresOptions<R>{}));
  ASSERT_TRUE(info.succeeded());
  auto out = to_host(x);
  for (int j = 0; j < 3; ++j)
  {
    EXPECT_LE(residuals[j], R(64) * numeric_limits<R>::epsilon());
    for (int i = 0; i < 3; ++i)
      EXPECT_LE(math::abs(out[2 + 5 * j + i] - S(j + 2)), R(32) * numeric_limits<R>::epsilon());
  }
  for (int i : {0, 1, 5, 6, 10, 11})
    EXPECT_EQ(out[i], S{7});
}

TEST(CusolverLeastSquaresContract, RejectedDirectSolvePreservesBothOutputs)
{
  int count{};
  if (cudaGetDeviceCount(&count) != cudaSuccess || !count) GTEST_SKIP() << "CUDA device unavailable";
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 1});
  auto& resources = runtime.device_resources(0);
  DenseMatrix<double> host_a(2, 1), host_b(2, 1), host_x(1, 1);
  host_a[0, 0] = 0.5;
  host_b[0, 0] = numeric_limits<double>::max();
  host_x[0, 0] = 17;
  auto a = to_device(host_a, resources), b = to_device(host_b, resources), x = to_device(host_x, resources);
  auto ad = mdspec_of(std::as_const(a)), bd = mdspec_of(std::as_const(b));
  auto xd = mdspec_of(x);
  std::vector<double> residuals{23};
  LeastSquaresInfo info;
  ASSERT_TRUE(try_dispatch_kernel(CusolverBackend{}, least_squares_op{}, xd, ad, bd, std::span(residuals), info,
                                  LeastSquaresOptions<double>{}));
  EXPECT_EQ(info.status, LeastSquaresStatus::nonfinite_result);
  EXPECT_EQ((to_host(x)[0, 0]), 17);
  EXPECT_EQ(residuals[0], 23);
}
} // namespace
