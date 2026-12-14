#include <gtest/gtest.h>
#include <uni20/symmetry/block_tensor_linear.hpp>

#include <cmath>
#include <limits>
#include <vector>

namespace
{
using namespace uni20;
using namespace uni20::symmetry;

class BlockTensorCudaPadding : public ::testing::Test {
  protected:
    void SetUp() override
    {
      int count = 0;
      if (cudaGetDeviceCount(&count) != cudaSuccess || !count) GTEST_SKIP() << "CUDA device unavailable";
    }
};

using Matrix = BlockTensor<double, Codomain<BlockSpace>, Domain<BlockSpace>, PackedSparseBlockStorage<CudaStorage, 64>>;

Matrix make_matrix(uni20::cuda::DeviceResources& resources)
{
  Symmetry const sym{"N:U(1)"};
  BlockSpace leg(sym, {{QNum::identity(sym), 1}, {make_qnum(sym, {{"N", 1}}), 2}, {make_qnum(sym, {{"N", 2}}), 1}},
                 "leg");
  using Key = BlockKey<2>;
  Matrix result(uninitialized, sym, Codomain{leg}, Domain{leg}, {Key{{0, 0}}, Key{{1, 1}}, Key{{2, 2}}}, resources);
  for (std::size_t i = 0; i < result.stored_block_count(); ++i)
    fill(result.block_by_ordinal(i), 1.0);
  return result;
}

// Transfers of logical blocks omit padding. Inspect the actual gaps independently of the debug check.
void expect_matrix(Matrix const& matrix, double value)
{
  auto const& storage = matrix.storage();
  ASSERT_TRUE(storage.has_padding());
  for (std::size_t i = 0; i < matrix.stored_block_count(); ++i)
  {
    SCOPED_TRACE(i);
    auto access = storage.buffer().buffer(i).blocking_read_access();
    auto const payload = storage.block_ends()[i] - storage.offsets()[i];
    std::vector<double> gap(storage.offsets()[i + 1] - storage.block_ends()[i]);
    if (!gap.empty())
    {
      ASSERT_EQ(cudaMemcpy(gap.data(), access.data() + payload, gap.size() * sizeof(double), cudaMemcpyDeviceToHost),
                cudaSuccess);
      for (auto x : gap)
        EXPECT_EQ(x, 0.0);
    }
    double first{};
    ASSERT_EQ(cudaMemcpy(&first, access.data(), sizeof(first), cudaMemcpyDeviceToHost), cudaSuccess);
    if (std::isnan(value))
      EXPECT_TRUE(std::isnan(first));
    else
      EXPECT_EQ(first, value);
  }
}

TEST_F(BlockTensorCudaPadding, LinearOperationsPreserveZeroGaps)
{
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(0), .stream_count = 2});
  auto const input = make_matrix(resources);
  auto output = make_matrix(resources);
  scale(output, -2.0);
  expect_matrix(output, -2.0);
  assign_scale(output, -3.0, input);
  expect_matrix(output, -3.0);
  axpy(output, -2.0, input);
  expect_matrix(output, -5.0);
  set_zero(output);
  expect_matrix(output, 0.0);

  for (double factor : {std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
  {
    SCOPED_TRACE(factor);
    assign_scale(output, 2.0, input);
    scale(output, factor);
    expect_matrix(output, factor);
    set_zero(output);
    assign_scale(output, factor, input);
    expect_matrix(output, factor);
    set_zero(output);
    axpy(output, factor, input);
    expect_matrix(output, factor);
    set_zero(output);
    expect_matrix(output, 0.0);
  }
}

#if UNI20_BACKEND_CUBLAS
TEST_F(BlockTensorCudaPadding, ReductionsIncludeOnlyStoredValues)
{
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(0), .stream_count = 2});
  auto a = make_matrix(resources);
  auto b = make_matrix(resources);
  scale(a, -2.0);
  fill(b.block_by_ordinal(1), 3.0);
  // The three payloads have 1, 4 and 1 elements. Both gaps can contain negative zero.
  ASSERT_TRUE(a.storage().has_padding());
  EXPECT_DOUBLE_EQ(norm_host(a), std::sqrt(4.0 + 16.0 + 4.0));
  EXPECT_DOUBLE_EQ(inner_product_host(a, b), -2.0 * (1.0 + 4.0 * 3.0 + 1.0));
}

TEST_F(BlockTensorCudaPadding, RejectsNonzeroPaddingBeforeNorm)
{
#ifdef NDEBUG
  GTEST_SKIP() << "Debug checks disabled";
#else
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(0), .stream_count = 2});
  auto a = make_matrix(resources);
  {
    auto write = a.storage().buffer().buffer(1).blocking_write_access();
    double const nonzero = std::numeric_limits<double>::denorm_min();
    ASSERT_EQ(cudaMemcpy(write.data() + write.size() - 1, &nonzero, sizeof(nonzero), cudaMemcpyHostToDevice),
              cudaSuccess);
  }
  EXPECT_DEATH((void)norm_host(a), "packed_padding_is_zero");
#endif
}

TEST_F(BlockTensorCudaPadding, ChecksBothInnerProductOperandsAndBothComponents)
{
#ifdef NDEBUG
  GTEST_SKIP() << "Debug checks disabled";
#else
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(0), .stream_count = 2});
  Symmetry const sym{"N:U(1)"};
  // Enough gaps to require a second launch. Corrupt only the imaginary part of the final gap.
  LocalSpace leg(sym, std::vector<QNum>(130, QNum::identity(sym)), "leg");
  using Vector = BlockTensor<cfloat, Codomain<LocalSpace>, Domain<>, PackedCompleteBlockStorage<CudaStorage, 16>>;
  Vector a(sym, Codomain{leg}, Domain{}, resources);
  Vector b(sym, Codomain{leg}, Domain{}, resources);
  auto write_gap = [&](cfloat value) {
    auto write = b.storage().buffer().buffer(128).blocking_write_access();
    ASSERT_EQ(write.size(), 2U);
    ASSERT_EQ(cudaMemcpy(write.data() + 1, &value, sizeof(value), cudaMemcpyHostToDevice), cudaSuccess);
  };
  write_gap({-0.0f, -0.0f});
  EXPECT_EQ(inner_product_host(a, b), cfloat{});
  write_gap({0.0f, std::numeric_limits<float>::quiet_NaN()});
  EXPECT_DEATH((void)inner_product_host(a, b), "packed_padding_is_zero");
  EXPECT_DEATH((void)inner_product_host(b, a), "packed_padding_is_zero");
#endif
}
#endif
} // namespace
