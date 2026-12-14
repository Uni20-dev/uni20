#include "block_tensor_test_indices.hpp"
#include <gtest/gtest.h>
#include <uni20/symmetry/block_tensor_adjoint.hpp>
#include <uni20/symmetry/block_tensor_pairs.hpp>
#include <uni20/symmetry/block_tensor_transfer.hpp>
#include <uni20/tensor/copy.hpp>
#include <uni20/tensor/cuda_access.hpp>

namespace
{
using namespace uni20;
using namespace uni20::symmetry;
using DeviceStorage = PackedSparseBlockStorage<CudaStorage>;
using K = BlockKey<4>;
class BlockTensorCudaPairs : public ::testing::Test {
  protected:
    void SetUp() override
    {
      int count = 0;
      if (cudaGetDeviceCount(&count) != cudaSuccess || !count) GTEST_SKIP() << "CUDA device unavailable";
    }
};

TEST_F(BlockTensorCudaPairs, GeneralGramPairsStayOnInputDevice)
{
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(0), .stream_count = 2});
  Symmetry sym{"N:U(1)"};
  BlockSpace leg(sym, {{QNum::identity(sym), 2}}, "leg");
  auto d = dual(leg);
  using Upper = BlockTensor<double, decltype(Codomain{leg, d}), decltype(Domain{leg, d}), PackedSparseBlockStorage<>>;
  using Lower =
      BlockTensor<double, decltype(Codomain{leg, leg}), decltype(Domain{leg, leg}), PackedSparseBlockStorage<>>;
  Upper upper(sym, Codomain{leg, d}, Domain{leg, d}, {K{}});
  Lower lower(sym, Codomain{leg, leg}, Domain{leg, leg}, {K{}});
  auto a = upper.block(K{}), b = lower.block(K{});
  test::for_each_block_index(a, [&](auto i, auto j, auto k, auto l) {
    a[i, j, k, l] = 2 + i - 3 * j + 4 * k + l;
    b[i, j, k, l] = 1 - 2 * i + j + 3 * k - 4 * l;
  });
  auto left = to_device(upper, resources);
  auto right = to_device(lower, resources);
  auto out = contract_pairs<AxisPair{1, 0}, AxisPair{3, 2}>(left, right);
  static_assert(std::same_as<typename decltype(out)::storage_policy, DeviceStorage>);
  EXPECT_EQ(&out.allocation_context(), &resources);
  auto check = [&] {
    auto got = to_host(out.block(K{}));
    test::for_each_block_index(got, [&](auto i, auto j, auto k, auto l) {
      double expected = 0;
      for (int m = 0; m < 2; ++m)
        for (int n = 0; n < 2; ++n)
          expected += a[i, m, k, n] * b[m, j, n, l];
      EXPECT_EQ((got[i, j, k, l]), expected);
    });
  };
  check();
  fill(out.block(K{}), -999.0);
  contract_pairs<AxisPair{1, 0}, AxisPair{3, 2}>(out, left, right);
  check();
}

TEST_F(BlockTensorCudaPairs, FullyClosedTraceReturnsDeviceScalar)
{
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(0), .stream_count = 2});
  Symmetry sym{"N:U(1)"};
  BlockSpace leg(sym, {{QNum::identity(sym), 2}, {make_qnum(sym, {{"N", 1}}), 3}}, "leg");
  using Matrix = BlockTensor<cdouble, Codomain<BlockSpace>, Domain<BlockSpace>, PackedSparseBlockStorage<>>;
  using Key = BlockKey<2>;
  Matrix host(sym, Codomain{leg}, Domain{leg}, {Key{{0, 0}}, Key{{1, 1}}});
  cdouble expected{};
  for (auto key : host.stored_keys())
  {
    auto block = host.block(key);
    test::for_each_block_index(block, [&](auto i, auto j) {
      block[i, j] = cdouble(i == j ? 1 + i : 20, 2 * i - j);
      if (i == j) expected += block[i, j];
    });
  }
  auto input = to_device(host, resources);
  auto out = partial_trace<AxisPair{0, 1}>(input);
  EXPECT_EQ(&out.allocation_context(), &resources);
  EXPECT_EQ((to_host(out.block(BlockKey<0>{}))[]), expected);
}

TEST_F(BlockTensorCudaPairs, HotrgStripTraceSumsOnlyMatchedBonds)
{
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(0), .stream_count = 2});
  Symmetry sym{"N:U(1)"};
  BlockSpace leg(sym, {{QNum::identity(sym), 2}, {make_qnum(sym, {{"N", 1}}), 3}}, "leg");
  using Host = BlockTensor<cdouble, Codomain<BlockSpace, BlockSpace>, Domain<BlockSpace, BlockSpace>,
                           PackedSparseBlockStorage<>>;
  Host host(sym, Codomain{leg, leg}, Domain{leg, leg},
            {K{{0, 0, 0, 0}}, K{{0, 1, 1, 0}}, K{{1, 1, 1, 1}}, K{{0, 1, 0, 1}}});
  for (auto key : host.stored_keys())
  {
    auto b = host.block(key);
    test::for_each_block_index(b, [&](auto u, auto x, auto y, auto d) {
      b[u, x, y, d] = cdouble(1 + 3 * u + x + 4 * y + 2 * d + key.coordinate(1), 2 + u + 2 * x + y + d);
    });
  }
  auto device = to_device(host, resources);
  auto result = partial_trace<AxisPair{1, 2}>(device);
  static_assert(std::same_as<typename decltype(result)::storage_policy, DeviceStorage>);
  EXPECT_EQ(&result.allocation_context(), &resources);
  ASSERT_EQ(result.stored_block_count(), 2U);
  auto conjugated = partial_trace<AxisPair{0, 3}>(adjoint(device));
  EXPECT_EQ(&conjugated.allocation_context(), &resources);
  auto adj = to_host(conjugated);
  for (auto key : result.stored_keys())
  {
    auto u = key.coordinate(0), d = key.coordinate(1);
    ASSERT_EQ(u, d);
    auto got = to_host(result.block(key));
    auto transposed = adj.block(key);
    test::for_each_block_index(got, [&](auto i, auto j) {
      cdouble expected{};
      for (std::size_t x = 0; x < leg.size(); ++x)
        if (auto block = host.find_block(K{{u, x, x, d}}))
          for (index_type m = 0; m < block->extent(1); ++m)
            expected += (*block)[i, m, m, j];
      EXPECT_EQ((got[i, j]), expected);
      EXPECT_EQ((transposed[j, i]), uni20::conj(expected));
    });
  }
}
TEST_F(BlockTensorCudaPairs, InteriorTraceHandlesSingletonAndUnalignedBlocks)
{
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(0), .stream_count = 2});
  Symmetry sym{"N:U(1)"};
  BlockSpace leg(sym, {{QNum::identity(sym), 1}, {make_qnum(sym, {{"N", 1}}), 2}}, "leg");
  using Site =
      BlockTensor<double, Codomain<BlockSpace, BlockSpace>, Domain<BlockSpace, BlockSpace>, PackedSparseBlockStorage<>>;
  // The first block has a singleton diagonal. The second begins one double into the buffer.
  Site host(sym, Codomain{leg, leg}, Domain{leg, leg}, {K{}, K{{1, 1, 1, 1}}});
  for (auto key : host.stored_keys())
  {
    auto block = host.block(key);
    test::for_each_block_index(
        block, [&](auto x, auto d, auto u, auto y) { block[x, d, u, y] = 1 + 2 * x + 3 * d + 5 * u + 7 * y; });
  }
  auto input = to_device(host, resources);
  auto strip = partial_trace<AxisPair{0, 3}>(input);
  auto scalar = partial_trace<AxisPair{0, 3}, AxisPair{1, 2}>(input);
  EXPECT_EQ(&strip.allocation_context(), &resources);
  EXPECT_EQ(&scalar.allocation_context(), &resources);
  auto got = to_host(strip);
  ASSERT_EQ(got.stored_block_count(), 2u);
  double total = 0;
  for (auto key : host.stored_keys())
  {
    auto b = host.block(key);
    auto m = got.block(BlockKey<2>{{key.coordinate(1), key.coordinate(2)}});
    test::for_each_block_index(m, [&](auto d, auto u) {
      double expected = 0;
      for (index_type x = 0; x < b.extent(0); ++x)
        expected += b[x, d, u, x];
      EXPECT_EQ((m[d, u]), expected);
      if (d == u) total += expected;
    });
  }
  EXPECT_EQ((to_host(scalar.block(BlockKey<0>{}))[]), total);
}
} // namespace
