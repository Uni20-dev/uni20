#include <uni20/linalg/ops/self_adjoint_eigh.hpp>
#include <uni20/tensor/copy.hpp>
#include <uni20/tensor/tensor.hpp>

#include <cuda_runtime_api.h>
#include <gtest/gtest.h>

#include <array>
#include <limits>
#include <type_traits>

namespace
{

template <class Scalar> class CusolverEighTest : public testing::Test {};

using Scalars = testing::Types<float, double, uni20::cfloat, uni20::cdouble>;
TYPED_TEST_SUITE(CusolverEighTest, Scalars);

TYPED_TEST(CusolverEighTest, DeviceEigensystemReadsOnlyTheSelectedTriangle)
{
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) GTEST_SKIP() << "CUDA device unavailable";

  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 2});
  auto& resources = runtime.device_resources(0);
  using Scalar = TypeParam;
  using R = uni20::make_real_t<Scalar>;
  using uni20::linalg::MatrixTriangle;
  constexpr std::array<R, 3> expected{0, 2, 4};
  constexpr R tolerance = 64 * uni20::numeric_limits<R>::epsilon();

  uni20::Tensor<Scalar, 2> matrix(3, 3);
  matrix[0, 0] = 3;
  matrix[1, 1] = 3;
  if constexpr (uni20::Complex<Scalar>)
    matrix[1, 0] = Scalar{0, 1};
  else
    matrix[1, 0] = 1;
  matrix[0, 1] = uni20::conj(matrix[1, 0]);
  auto const host = uni20::linalg::eigh(matrix);
  for (auto triangle : {MatrixTriangle::Upper, MatrixTriangle::Lower})
  {
    auto input = matrix;
    if (triangle == MatrixTriangle::Upper)
      input[2, 0] = 17;
    else
      input[0, 2] = 17;

    auto device_input = uni20::to_device(input, resources);
    auto result = uni20::linalg::eigh(device_input, triangle);
    static_assert(std::is_same_v<decltype(result.eigenvalues), uni20::CudaTensor<R, 1>>);
    static_assert(std::is_same_v<decltype(result.eigenvectors), uni20::CudaMatrix<Scalar, uni20::ColumnMajor>>);
    auto values = uni20::to_host(result.eigenvalues);
    auto vectors = uni20::to_host(result.eigenvectors);
    auto preserved = uni20::to_host(device_input);

    for (uni20::index_type col = 0; col < 3; ++col)
    {
      EXPECT_NEAR(values[col], expected[static_cast<std::size_t>(col)], tolerance);
      Scalar overlap{};
      for (uni20::index_type k = 0; k < 3; ++k)
        overlap += uni20::conj(host.eigenvectors[k, col]) * vectors[k, col];
      EXPECT_NEAR(std::abs(overlap), R{1}, tolerance);
      for (uni20::index_type row = 0; row < 3; ++row)
      {
        EXPECT_EQ((preserved[row, col]), (input[row, col]));
        Scalar av = 0;
        Scalar norm = 0;
        for (uni20::index_type k = 0; k < 3; ++k)
        {
          av += matrix[row, k] * vectors[k, col];
          norm += uni20::conj(vectors[k, row]) * vectors[k, col];
        }
        EXPECT_LE(std::abs(av - values[col] * vectors[row, col]), tolerance);
        EXPECT_LE(std::abs(norm - Scalar(row == col)), tolerance);
      }
    }
  }

  auto device_input = uni20::to_device(matrix, resources);
  auto selected = uni20::linalg::eigh(device_input, uni20::linalg::EigenvalueIndexRange{2, 3});
  static_assert(std::is_same_v<decltype(selected.eigenvectors), uni20::CudaMatrix<Scalar, uni20::ColumnMajor>>);
  auto selected_values = uni20::to_host(selected.eigenvalues);
  auto selected_vectors = uni20::to_host(selected.eigenvectors);
  ASSERT_EQ(selected_values.size(), 1);
  ASSERT_EQ(selected_vectors.extent(0), 3);
  ASSERT_EQ(selected_vectors.extent(1), 1);
  EXPECT_NEAR(selected_values[0], expected[2], tolerance);
  for (uni20::index_type row = 0; row < 3; ++row)
  {
    Scalar av = 0;
    for (uni20::index_type k = 0; k < 3; ++k)
      av += matrix[row, k] * selected_vectors[k, 0];
    EXPECT_LE(std::abs(av - selected_values[0] * selected_vectors[row, 0]), tolerance);
  }

  uni20::Tensor<Scalar, 2, uni20::HostStorage, uni20::ColumnMajor> work_host(3, 3);
  uni20::copy(work_host, matrix);
  auto work = uni20::to_device(work_host, resources);
  uni20::CudaTensor<R, 1> device_values(uni20::uninitialized, resources, 3);
  uni20::linalg::self_adjoint_eigh(device_values, work, {.compute_vectors = false});
  auto values = uni20::to_host(device_values);
  for (uni20::index_type i = 0; i < 3; ++i)
    EXPECT_NEAR(values[i], expected[static_cast<std::size_t>(i)], tolerance);
}

} // namespace
