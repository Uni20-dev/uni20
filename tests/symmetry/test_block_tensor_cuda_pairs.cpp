#include "block_tensor_test_indices.hpp"
#include <gtest/gtest.h>
#include <uni20/symmetry/block_tensor_pairs.hpp>
#include <uni20/tensor/copy.hpp>

namespace
{
using namespace uni20;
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

// Transfer just the test input. All contractions and traces operate on packed CUDA blocks.
template <class Tensor> auto upload(Tensor const& host, uni20::cuda::DeviceResources& resources)
{
  using Result = BlockTensor<typename Tensor::value_type, typename Tensor::domain_type, typename Tensor::codomain_type,
                             DeviceStorage>;
  auto keys = host.stored_keys();
  Result out(uninitialized, host.symmetry(), host.domain(), host.codomain(), {keys.begin(), keys.end()}, resources);
  for (auto key : keys)
  {
    auto target = out.block(key);
    copy(target, host.block(key));
  }
  return out;
}

TEST_F(BlockTensorCudaPairs, GeneralGramPairsStayOnInputDevice)
{
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(0), .stream_count = 2});
  Symmetry sym{"N:U(1)"};
  BlockSpace leg(sym, {{QNum::identity(sym), 2}}, "leg");
  auto d = dual(leg);
  using Upper = BlockTensor<double, decltype(Domain{leg, d}), decltype(Codomain{leg, d}), PackedSparseBlockStorage<>>;
  using Lower =
      BlockTensor<double, decltype(Domain{leg, leg}), decltype(Codomain{leg, leg}), PackedSparseBlockStorage<>>;
  Upper upper(sym, Domain{leg, d}, Codomain{leg, d}, {K{}});
  Lower lower(sym, Domain{leg, leg}, Codomain{leg, leg}, {K{}});
  auto a = upper.block(K{}), b = lower.block(K{});
  test::for_each_block_index(a, [&](auto i, auto j, auto k, auto l) {
    a[i, j, k, l] = 2 + i - 3 * j + 4 * k + l;
    b[i, j, k, l] = 1 - 2 * i + j + 3 * k - 4 * l;
  });
  auto left = upload(upper, resources);
  auto right = upload(lower, resources);
  auto out = contract<AxisPair{1, 0}, AxisPair{3, 2}>(left, right);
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
  contract<AxisPair{1, 0}, AxisPair{3, 2}>(out, left, right);
  check();
}

TEST_F(BlockTensorCudaPairs, FullyClosedTraceReturnsDeviceScalar)
{
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(0), .stream_count = 2});
  Symmetry sym{"N:U(1)"};
  BlockSpace leg(sym, {{QNum::identity(sym), 2}, {make_qnum(sym, {{"N", 1}}), 3}}, "leg");
  using Matrix = BlockTensor<cdouble, Domain<BlockSpace>, Codomain<BlockSpace>, PackedSparseBlockStorage<>>;
  using Key = BlockKey<2>;
  Matrix host(sym, Domain{leg}, Codomain{leg}, {Key{{0, 0}}, Key{{1, 1}}});
  cdouble expected{};
  for (auto key : host.stored_keys())
  {
    auto block = host.block(key);
    test::for_each_block_index(block, [&](auto i, auto j) {
      block[i, j] = cdouble(i == j ? 1 + i : 20, 2 * i - j);
      if (i == j) expected += block[i, j];
    });
  }
  auto input = upload(host, resources);
  auto out = partial_trace<AxisPair{0, 1}>(input);
  EXPECT_EQ(&out.allocation_context(), &resources);
  EXPECT_EQ((to_host(out.block(BlockKey<0>{}))[]), expected);
}

#if UNI20_BACKEND_CUTENSOR
TEST_F(BlockTensorCudaPairs, HotrgStripTraceSumsOnlyMatchedBonds)
{
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(0), .stream_count = 2});
  Symmetry sym{"N:U(1)"};
  BlockSpace leg(sym, {{QNum::identity(sym), 2}, {make_qnum(sym, {{"N", 1}}), 3}}, "leg");
  using Host = BlockTensor<cdouble, Domain<BlockSpace, BlockSpace>, Codomain<BlockSpace, BlockSpace>,
                           PackedSparseBlockStorage<>>;
  Host host(sym, Domain{leg, leg}, Codomain{leg, leg},
            {K{{0, 0, 0, 0}}, K{{0, 1, 1, 0}}, K{{1, 1, 1, 1}}, K{{0, 1, 0, 1}}});
  for (auto key : host.stored_keys())
  {
    auto b = host.block(key);
    test::for_each_block_index(b, [&](auto u, auto x, auto y, auto d) {
      b[u, x, y, d] = cdouble(1 + 3 * u + x + 4 * y + 2 * d + key.coordinate(1), 2 + u + 2 * x + y + d);
    });
  }
  auto device = upload(host, resources);
  auto result = partial_trace<AxisPair{1, 2}>(device);
  static_assert(std::same_as<typename decltype(result)::storage_policy, DeviceStorage>);
  EXPECT_EQ(&result.allocation_context(), &resources);
  ASSERT_EQ(result.stored_block_count(), 2U);
  for (auto key : result.stored_keys())
  {
    auto u = key.coordinate(0), d = key.coordinate(1);
    ASSERT_EQ(u, d);
    auto got = to_host(result.block(key));
    test::for_each_block_index(got, [&](auto i, auto j) {
      cdouble expected{};
      for (std::size_t x = 0; x < leg.size(); ++x)
        if (auto block = host.find_block(K{{u, x, x, d}}))
          for (index_type m = 0; m < block->extent(1); ++m)
            expected += (*block)[i, m, m, j];
      EXPECT_EQ((got[i, j]), expected);
    });
  }
}
#endif
} // namespace
