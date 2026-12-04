#include "padded_matrix.hpp"
#include <gtest/gtest.h>
#include <uni20/linalg/backends/cusolver/qr.hpp>
#include <uni20/linalg/backends/cusolver/selected_eigh.hpp>
#include <uni20/linalg/backends/cusolver/svd.hpp>
#include <uni20/tensor/copy.hpp>

namespace
{
using namespace uni20;
using namespace uni20::linalg;

TEST(CusolverPaddedMatrices, DirectOperandsRequireTheLastColumnsPadding)
{
  int devices{};
  if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) GTEST_SKIP() << "CUDA device unavailable";
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  auto& resources = runtime.device_resources(0);
  Tensor<double, 1> seed(15);
  std::fill_n(seed.storage().data(), seed.size(), 7.0);
  auto storage = to_device(seed, resources);
  auto tight = cusolver_test::padded_square(storage, 5, 2);
  auto full = cusolver_test::padded_square(storage, 5, 0);
  CudaMatrix<double> a(resources, 3, 3), q(resources, 3, 3), r(resources, 3, 3);
  CudaTensor<double, 1> w(resources, 3);
  auto ad = a.mdspec(), qd = q.mdspec(), rd = r.mdspec();
  auto wd = w.mdspec();
  auto const backend = CusolverBackend{};
  auto const declined = KernelAttempt::unsupported_layout;

  EXPECT_EQ(try_kernel(backend, orthonormal_basis_op{}, tight), declined);
  EXPECT_EQ(try_kernel(backend, qr_op{}, qd, rd, tight), declined);
  EXPECT_EQ(try_kernel(backend, self_adjoint_eigh_op{}, wd, tight), declined);
  auto const selected = selected_self_adjoint_eigh_op{.indices = {0, 3}};
  EXPECT_EQ(try_kernel(backend, selected, wd, qd, tight), declined);
  EXPECT_EQ(try_kernel(backend, singular_values_op{}, wd, tight), declined);
  EXPECT_EQ(try_kernel(backend, svd_op{}, wd, qd, rd, tight), declined);
  EXPECT_EQ(try_kernel(backend, svd_op{}, wd, tight, rd, ad), declined);
  EXPECT_EQ(try_kernel(backend, svd_op{}, wd, qd, tight, ad), declined);
  auto unchanged = to_host(storage);
  for (index_type i = 0; i < seed.size(); ++i)
    EXPECT_EQ(unchanged[i], seed[i]);

  // The direct matrix has exactly ld * columns elements available.
  EXPECT_EQ(try_kernel(backend, singular_values_op{}, wd, full), KernelAttempt::success);
  // These outputs are populated from the provider workspace by logical copies.
  EXPECT_EQ(try_kernel(backend, qr_op{}, tight, rd, ad), KernelAttempt::success);
  EXPECT_EQ(try_kernel(backend, selected, wd, tight, ad), KernelAttempt::success);
}
} // namespace
