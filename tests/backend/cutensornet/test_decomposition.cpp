#include <gtest/gtest.h>
#include <uni20/linalg/ops/qr.hpp>
#include <uni20/linalg/ops/truncated_svd.hpp>

namespace
{
using namespace uni20;
using namespace uni20::linalg;

class CutensornetDecomposition : public testing::Test {
  protected:
    void SetUp() override
    {
      int count{};
      if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) GTEST_SKIP() << "no visible CUDA device";
    }
};

TEST_F(CutensornetDecomposition, OrderedTensorPartitionReconstructsComplexInput)
{
  auto runtime = uni20::cuda::initialize(
      {.device_ordinals = {0}, .streams_per_device = 1, .max_cutensornet_handles_per_device = 1});
  Tensor<cdouble, 3, HostStorage, RowMajor> host(2, 3, 4);
  for (index_type i = 0; i < 2; ++i)
    for (index_type j = 0; j < 3; ++j)
      for (index_type t = 0; t < 4; ++t)
        host[i, j, t] = cdouble{double(i + j + t + (j == t)), double(i - t)};
  auto a = to_device(host, 0);
  for (int repeat = 0; repeat < 2; ++repeat)
  {
    auto factors = qr(CutensornetBackend{}, a, std::array{2, 0}, std::array{1});
    auto q = to_host(factors.q);
    auto r = to_host(factors.r);
    ASSERT_EQ(q.extent(0), 4);
    ASSERT_EQ(q.extent(1), 2);
    ASSERT_EQ(q.extent(2), 3);
    for (index_type j = 0; j < 3; ++j)
      for (index_type k = 0; k < 3; ++k)
      {
        cdouble dot{};
        for (index_type t = 0; t < 4; ++t)
          for (index_type i = 0; i < 2; ++i)
            dot += std::conj(q[t, i, j]) * q[t, i, k];
        EXPECT_LT(std::abs(dot - double(j == k)), 1e-12);
        if (j > k)
        {
          EXPECT_LT(std::abs(r[j, k]), 1e-12);
        }
      }
    for (index_type i = 0; i < 2; ++i)
      for (index_type j = 0; j < 3; ++j)
        for (index_type t = 0; t < 4; ++t)
        {
          cdouble value{};
          for (index_type k = 0; k < 3; ++k)
            value += q[t, i, k] * r[k, j];
          EXPECT_LT(std::abs(value - host[i, j, t]), 1e-11);
        }
  }
  EXPECT_THROW((void)qr(CutensornetBackend{}, a, std::array{0, 1}, std::array{0}), std::invalid_argument);
}

TEST_F(CutensornetDecomposition, PartitionedSvdPreservesModesPlacementAndTail)
{
  int devices = 0;
  ASSERT_EQ(cudaGetDeviceCount(&devices), cudaSuccess);
  int const device = devices - 1;
  auto runtime = uni20::cuda::initialize(
      {.device_ordinals = device == 0 ? std::vector{0} : std::vector{0, device}, .streams_per_device = 1});
  Tensor<cdouble, 3, HostStorage, RowMajor> host(2, 3, 4);
  DenseMatrix<cdouble> matrix(8, 3);
  for (index_type i = 0; i < 2; ++i)
    for (index_type j = 0; j < 3; ++j)
      for (index_type t = 0; t < 4; ++t)
      {
        auto z = cdouble{double(i + j + (j == t)), double(i - t + (i == j))};
        host[i, j, t] = matrix[t + 4 * i, j] = z;
      }
  auto input = to_device(host, device);
  for (std::size_t rank : {0, 1, 3})
  {
    SvdTruncationPolicy<double> policy{.maximum_retained_extent = rank};
    auto ref = truncated_svd(matrix, policy);
    auto result = truncated_svd(CutensornetBackend{}, input, std::array{2, 0}, std::array{1}, policy);
    EXPECT_EQ(mdspec_of(result.singular_values).data_descriptor().buffer().device().ordinal(), device);
    EXPECT_EQ(mdspec_of(result.left_singular_vectors).data_descriptor().buffer().device().ordinal(), device);
    EXPECT_EQ(mdspec_of(result.right_singular_vectors_adjoint).data_descriptor().buffer().device().ordinal(), device);
    auto u = to_host(result.left_singular_vectors);
    auto s = to_host(result.singular_values);
    auto vh = to_host(result.right_singular_vectors_adjoint);
    ASSERT_EQ(u.extent(0), 4);
    ASSERT_EQ(u.extent(1), 2);
    ASSERT_EQ(u.extent(2), rank);
    ASSERT_EQ(vh.extent(0), rank);
    ASSERT_EQ(vh.extent(1), 3);
    ASSERT_EQ(s.extent(0), rank);
    ASSERT_EQ(result.truncation.available_rank, 3);
    ASSERT_EQ(result.truncation.retained_rank, rank);
    EXPECT_NEAR(result.truncation.discarded_weight, ref.truncation.discarded_weight, 1e-12);
    for (index_type i = 0; i < 2; ++i)
      for (index_type j = 0; j < 3; ++j)
        for (index_type t = 0; t < 4; ++t)
        {
          cdouble value{}, expected{};
          for (index_type k = 0; k < s.extent(0); ++k)
          {
            value += u[t, i, k] * s[k] * vh[k, j];
            expected += ref.left_singular_vectors[t + 4 * i, k] * ref.singular_values[k] *
                        ref.right_singular_vectors_adjoint[k, j];
          }
          EXPECT_LT(std::abs(value - expected), 1e-11);
        }
  }
}

template <class Scalar> class CutensornetSinglePrecision : public CutensornetDecomposition {};
using SinglePrecisionTypes = testing::Types<float, cfloat>;
TYPED_TEST_SUITE(CutensornetSinglePrecision, SinglePrecisionTypes);

TYPED_TEST(CutensornetSinglePrecision, WideMatrixQrAndFullSpectrumIncludeNullSpace)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 1});
  DenseMatrix<TypeParam> matrix(2, 3);
  matrix[0, 1] = TypeParam{3};
  matrix[0, 2] = TypeParam{4};
  auto input = to_device(matrix, 0);
  auto [dq, dr] = qr(CutensornetBackend{}, input);
  auto q = to_host(dq);
  auto r = to_host(dr);
  for (index_type i = 0; i < 2; ++i)
    for (index_type j = 0; j < 3; ++j)
      EXPECT_LT(std::abs(q[i, 0] * r[0, j] + q[i, 1] * r[1, j] - matrix[i, j]), 1e-5f);
  auto result = truncated_svd(CutensornetBackend{}, input);
  auto s = to_host(result.singular_values);
  ASSERT_EQ(result.truncation.retained_rank, 2);
  ASSERT_EQ(s.extent(0), 2);
  EXPECT_NEAR(s[0], 5.f, 1e-5f);
  EXPECT_NEAR(s[1], 0.f, 1e-5f);
}

class CutensornetExactDriver : public CutensornetDecomposition,
                               public testing::WithParamInterface<cutensornet::SvdAlgorithm> {};
TEST_P(CutensornetExactDriver, UsesUni20CutoffsAndFullTailStatistics)
{
  auto runtime = uni20::cuda::initialize(
      {.device_ordinals = {0}, .streams_per_device = 1, .max_cutensornet_handles_per_device = 1});
  DenseMatrix<cdouble> host(3, 4);
  host[0, 1] = cdouble{0., 4.};
  host[2, 0] = cdouble{0.6, -0.8};
  host[1, 3] = cdouble{-0.125, 0.};
  auto a = to_device(host, 0);
  for (auto policy : {SvdTruncationPolicy<double>{.normalized_squared_singular_value_cutoff = .1},
                      SvdTruncationPolicy<double>{.maximum_retained_extent = 2,
                                                  .normalized_squared_singular_value_cutoff = .1,
                                                  .maximum_discarded_weight = 1e-6}})
  {
    auto ref = truncated_svd(host, policy);
    auto result = truncated_svd(CutensornetBackend{GetParam()}, a, policy);
    auto u = to_host(result.left_singular_vectors);
    auto s = to_host(result.singular_values);
    auto vh = to_host(result.right_singular_vectors_adjoint);
    ASSERT_EQ(result.truncation.retained_rank, ref.truncation.retained_rank);
    ASSERT_EQ(s.extent(0), ref.singular_values.extent(0));
    EXPECT_NEAR(result.truncation.original_squared_norm, ref.truncation.original_squared_norm, 1e-12);
    EXPECT_NEAR(result.truncation.discarded_weight, ref.truncation.discarded_weight, 1e-12);
    ASSERT_TRUE(result.truncation.largest_discarded_singular_value);
    EXPECT_NEAR(*result.truncation.largest_discarded_singular_value, *ref.truncation.largest_discarded_singular_value,
                1e-12);
    for (index_type i = 0; i < 3; ++i)
      for (index_type j = 0; j < 4; ++j)
      {
        cdouble value{}, expected{};
        for (index_type k = 0; k < s.extent(0); ++k)
        {
          value += u[i, k] * s[k] * vh[k, j];
          expected +=
              ref.left_singular_vectors[i, k] * ref.singular_values[k] * ref.right_singular_vectors_adjoint[k, j];
        }
        EXPECT_LT(std::abs(value - expected), 1e-12);
      }
  }
}
constexpr std::array driver_names{"Gesvd", "Gesvdj", "Gesvdp"};
INSTANTIATE_TEST_SUITE_P(Drivers, CutensornetExactDriver,
                         testing::Values(cutensornet::SvdAlgorithm::gesvd, cutensornet::SvdAlgorithm::gesvdj,
                                         cutensornet::SvdAlgorithm::gesvdp),
                         [](auto const& param) { return driver_names.at(static_cast<std::size_t>(param.param)); });
} // namespace
