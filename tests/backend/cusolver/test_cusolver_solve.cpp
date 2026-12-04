#include "../../numerics/lu_condition_case.hpp"
#include "padded_matrix.hpp"
#include <uni20/linalg/async/linear_solve.hpp>
#include <uni20/linalg/ops/lu.hpp>

#include <gtest/gtest.h>

namespace
{
using namespace uni20;
using namespace uni20::linalg;
template <class S> class CusolverSolve : public testing::Test {
  protected:
    void SetUp() override
    {
      int count{};
      if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) GTEST_SKIP() << "requires CUDA";
    }
};
using Scalars = testing::Types<float, double, cfloat, cdouble>;
TYPED_TEST_SUITE(CusolverSolve, Scalars);

TYPED_TEST(CusolverSolve, EstimatesBothNormsWithDeviceResidentProbes)
{
  int count{};
  ASSERT_EQ(cudaGetDeviceCount(&count), cudaSuccess);
  auto runtime = uni20::cuda::initialize({.device_ordinals = {count - 1}, .streams_per_device = 1});
  test::compare_condition_to_gecon<TypeParam>(
      CusolverBackend{}, [&](auto const& a) { return to_device(a, runtime.device_resources(count - 1)); });
}
TYPED_TEST(CusolverSolve, PreservesInputsAndSolvesTwoRightHandSidesWithPivoting)
{
  using S = TypeParam;
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 1});
  DenseMatrix<S, RowMajor> a(2, 2), b(2, 2);
  S z{2};
  if constexpr (Complex<S>) z = S{0, 2};
  a[0, 1] = z;
  a[1, 0] = 1;
  a[1, 1] = 3;
  b[0, 0] = z * S{3};
  b[1, 0] = 11;
  b[0, 1] = -z;
  b[1, 1] = 1;
  auto da = to_device(a, 0), db = to_device(b, 0);
  auto out = solve(da, db);
  static_assert(std::same_as<decltype(out), CudaMatrix<S>>);
  auto x = to_host(out);
  EXPECT_EQ((x[0, 0]), S{2});
  EXPECT_EQ((x[1, 0]), S{3});
  EXPECT_EQ((x[0, 1]), S{4});
  EXPECT_EQ((x[1, 1]), S{-1});
  EXPECT_EQ((to_host(da)[0, 0]), S{});
  EXPECT_EQ((to_host(db)[0, 0]), (b[0, 0]));
}

TYPED_TEST(CusolverSolve, ReusesDeviceFactorsAndCopiesPivotsExplicitly)
{
  using S = TypeParam;
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 1});
  DenseMatrix<S> a(2, 2), b(2, 1);
  a[0, 1] = 2;
  a[1, 0] = 1;
  a[1, 1] = 3;
  b[0, 0] = 4;
  b[1, 0] = 7;
  auto db = to_device(b, 0);
  auto factor = lu_factor(to_device(a, 0));
  EXPECT_EQ(factor.order(), 2U);
  ASSERT_TRUE(factor.norms());
  EXPECT_EQ(factor.norms()->one, 5);
  EXPECT_EQ(factor.norms()->infinity, 4);
  EXPECT_EQ(factor.pivots_host(), (std::vector<std::size_t>{1, 1}));
  for (int repeat = 0; repeat < 2; ++repeat)
  {
    auto x = to_host(lu_solve(factor, db));
    EXPECT_EQ((x[0, 0]), S{1});
    EXPECT_EQ((x[1, 0]), S{2});
  }
  b[1, 0] = std::numeric_limits<make_real_t<S>>::quiet_NaN();
  auto bad = to_device(b, 0);
  EXPECT_EQ(lu_solve_inplace_with_info(factor, bad).status, SolveStatus::nonfinite_input);
  EXPECT_TRUE(lu_solve_inplace_with_info(factor, db).succeeded());
  CudaMatrix<S> empty(0, 0);
  auto zero = lu_factor(empty);
  EXPECT_TRUE(zero.pivots_host().empty());
  EXPECT_EQ(zero.norms()->one, 0);
}

TYPED_TEST(CusolverSolve, ReportsRejectedPivotsAndPreservesNonfiniteInputs)
{
  using S = TypeParam;
  using R = make_real_t<S>;
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 1});
  DenseMatrix<S> a(2, 2), b(2, 1);
  a[0, 0] = 1;
  b[0, 0] = 2;
  auto da = to_device(a, 0), db = to_device(b, 0);
  auto result = solve_inplace_with_info(CusolverBackend{}, da, db);
  EXPECT_EQ(result.status, SolveStatus::singular);
  EXPECT_EQ(result.pivot, 1U);
  a[1, 1] = R{0.125};
  da = to_device(a, 0);
  result = solve_inplace_with_info(da, db, SolveOptions<R>{.relative_pivot_tolerance = R{0.125}});
  EXPECT_EQ(result.status, SolveStatus::small_pivot);
  EXPECT_EQ(result.pivot, 1U);
  a[0, 1] = 3;
  b[1, 0] = std::numeric_limits<R>::infinity();
  da = to_device(a, 0);
  db = to_device(b, 0);
  result = solve_inplace_with_info(da, db);
  EXPECT_EQ(result.status, SolveStatus::nonfinite_input);
  EXPECT_EQ((to_host(da)[0, 1]), S{3});
  EXPECT_EQ((to_host(db)[1, 0]), (b[1, 0]));
  CudaMatrix<S> empty(2, 0);
  EXPECT_TRUE(solve_inplace_with_info(da, empty).succeeded());
}
TYPED_TEST(CusolverSolve, BottomRightSubviewFactorsAndSolvesPreserveSurroundingStorage)
{
  using S = TypeParam;
  using R = make_real_t<S>;
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  auto& resources = runtime.device_resources(0);
  // Rows and columns 1 through 3 of a 4-by-4 column-major allocation.
  Tensor<S, 1> initial(16), rhs(16);
  std::fill_n(initial.storage().data(), 16, S{17});
  std::fill_n(rhs.storage().data(), 16, S{19});
  for (int j = 0; j < 3; ++j)
    for (int i = 0; i < 3; ++i)
    {
      initial[5 + i + j * 4] = S(i == j ? i + 1 : 0);
      rhs[5 + i + j * 4] = S((i + 1) * (j + 2));
    }
  // A pivot distinguishes the packed factors from the input.
  std::swap(initial[5], initial[6]);
  std::swap(initial[9], initial[10]);
  for (int j = 0; j < 3; ++j)
    std::swap(rhs[5 + 4 * j], rhs[6 + 4 * j]);
  auto const backend = CusolverBackend{};
  for (bool reuse : {true, false})
  {
    auto a = to_device(initial, resources), b = to_device(rhs, resources);
    auto ad = cusolver_test::padded_square(a, 4, 5);
    auto bd = cusolver_test::padded_square(b, 4, 5);
    SolveInfo info;
    if (reuse)
    {
      CudaTensor<std::int64_t, 1> pivots(resources, 3);
      auto pd = pivots.mdspec();
      LuNorms<R> norms{};
      ASSERT_EQ(try_kernel(backend, lu_factor_op{}, ad, pd, &norms, info, SolveOptions<R>{}), KernelAttempt::success);
      ASSERT_TRUE(info.succeeded());
      EXPECT_EQ(norms.one, R{3});
      auto ac = cusolver_test::padded_square(std::as_const(a), 4, 5);
      auto pc = std::as_const(pivots).mdspec();
      ASSERT_EQ(try_kernel(backend, lu_solve_op{}, ac, pc, bd, info), KernelAttempt::success);
    }
    else
    {
      ASSERT_EQ(try_kernel(backend, linear_solve_op{}, ad, bd, info, SolveOptions<R>{}), KernelAttempt::success);
    }
    ASSERT_TRUE(info.succeeded());
    auto packed = to_host(a), x = to_host(b);
    for (int k = 0; k < 16; ++k)
    {
      int i = k % 4, j = k / 4;
      EXPECT_EQ(packed[k], i && j ? S(i == j ? i : 0) : S{17});
      EXPECT_EQ(x[k], i && j ? S(j + 1) : S{19});
    }
  }
}

TEST(CusolverSolvePlacement, SolvesWithFactorsAndRightHandSidesInDisjointRowBlocks)
{
  int devices{};
  if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) GTEST_SKIP() << "requires CUDA";
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  auto& resources = runtime.device_resources(0);
  constexpr int n = 3, ld = 6;
  Tensor<double, 1> host(ld * (n + 1));
  // The coefficient matrix swaps the first two rows and scales the last row.
  host[1] = 1;
  host[ld] = 1;
  host[2 * ld + 2] = 2;
  for (int j = 0; j < n; ++j)
  {
    host[n + ld * j] = 2 + j;
    host[n + ld * j + 1] = 1 + j;
    host[n + ld * j + 2] = 2 * (3 + j);
  }
  for (bool reuse : {false, true})
  {
    SCOPED_TRACE(reuse);
    auto buffer = to_device(host, resources);
    auto a = cusolver_test::padded_square(buffer, ld, 0);
    auto b = cusolver_test::padded_square(buffer, ld, n);
    SolveInfo info;
    if (reuse)
    {
      CudaTensor<std::int64_t, 1> pivots(resources, n);
      auto pd = pivots.mdspec();
      ASSERT_EQ(try_kernel(CusolverBackend{}, lu_factor_op{}, a, pd, nullptr, info, SolveOptions<double>{}),
                KernelAttempt::success);
      ASSERT_TRUE(info.succeeded());
      auto factors = cusolver_test::padded_square(std::as_const(buffer), ld, 0);
      auto pc = std::as_const(pivots).mdspec();
      ASSERT_EQ(try_kernel(CusolverBackend{}, lu_solve_op{}, factors, pc, b, info), KernelAttempt::success);
    }
    else
      ASSERT_EQ(try_kernel(CusolverBackend{}, linear_solve_op{}, a, b, info, SolveOptions<double>{}),
                KernelAttempt::success);
    ASSERT_TRUE(info.succeeded());
    auto result = to_host(buffer);
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < n; ++i)
      {
        EXPECT_EQ(result[ld * j + i], i == j ? (i == 2 ? 2 : 1) : 0);
        EXPECT_EQ(result[n + ld * j + i], 1 + i + j);
      }
  }
}

TEST(CusolverCondition, OverflowingProbeAndNonfiniteInputsAreDistinct)
{
  int count{};
  if (cudaGetDeviceCount(&count) != cudaSuccess || !count) GTEST_SKIP() << "CUDA device unavailable";
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  test::check_condition_probe_overflow(CusolverBackend{},
                                       [&](auto const& a) { return to_device(a, runtime.device_resources(0)); });
}

TEST(CusolverSolvePlacement, RejectsMixedDevicesAndSolvesOnANoncurrentDevice)
{
  int count{};
  if (cudaGetDeviceCount(&count) != cudaSuccess || count < 2) GTEST_SKIP() << "requires two CUDA devices";
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0, 1}, .streams_per_device = 1});
  DenseMatrix<double> a(18, 18), b(18, 1);
  for (int i = 0; i < 18; ++i)
    a[i, i] = 2;
  b[17, 0] = 6;
  auto da = to_device(a, 1);
  auto db = to_device(b, 0);
  auto ad = mdspec_of(da), bd = mdspec_of(db);
  SolveInfo info{.status = SolveStatus::singular, .pivot = 9};
  EXPECT_EQ(try_kernel(CusolverBackend{}, linear_solve_op{}, ad, bd, info, SolveOptions<double>{}),
            KernelAttempt::incompatible_devices);
  EXPECT_EQ(info.pivot, 9U);
  uni20::cuda::ScopedDevice current(0);
  db = to_device(b, 1);
  auto factors = lu_factor(da, LuOptions<double>{.retain_norms = false});
  EXPECT_FALSE(factors.norms());
  auto x = lu_solve(factors, db);
  EXPECT_EQ(x.storage().device().ordinal(), 1);
  EXPECT_DOUBLE_EQ((to_host(x)[17, 0]), 3);
}

TEST(CusolverSolveDiagnostics, FindsNonfiniteValueOutsideTheFirstReductionBlock)
{
  int count{};
  if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) GTEST_SKIP() << "requires CUDA";
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  DenseMatrix<double> a(32, 32);
  a[31, 31] = std::numeric_limits<double>::infinity();
  auto result = lu_factor_with_info(to_device(a, 0));
  EXPECT_EQ(result.info.status, SolveStatus::nonfinite_input);
  EXPECT_FALSE(result.factor);
}
} // namespace
