#include "block_tensor_test_indices.hpp"
#include <gtest/gtest.h>
#include <uni20/symmetry/block_tensor_contract.hpp>
#include <uni20/symmetry/block_tensor_permute.hpp>
#include <uni20/symmetry/block_tensor_repartition.hpp>
#include <uni20/tensor/copy.hpp>

namespace
{
using namespace uni20;
using Storage = PackedSparseBlockStorage<CudaStorage>;
class BlockTensorCudaViews : public ::testing::Test {
  protected:
    void SetUp() override
    {
      int n = 0;
      if (cudaGetDeviceCount(&n) != cudaSuccess || !n) GTEST_SKIP() << "CUDA device unavailable";
    }
};

template <class D, class C>
auto seed(uni20::cuda::DeviceResources& resources, Symmetry sym, D codomain, C domain,
          std::vector<BlockKey<D::size() + C::size()>> keys, double next)
{
  using Host = BlockTensor<double, D, C, PackedSparseBlockStorage<>>;
  using Device = BlockTensor<double, D, C, Storage>;
  Host host(sym, codomain, domain, keys);
  Device device(uninitialized, sym, codomain, domain, std::move(keys), resources);
  for (auto key : host.stored_keys())
  {
    auto source = host.block(key);
    test::for_each_block_index(source, [&](auto... i) { source[i...] = ++next; });
    auto target = device.block(key);
    copy(target, source);
  }
  return device;
}

template <class View> auto materialize_on_device(View const& view)
{
  using Tensor = BlockTensor<double, typename View::codomain_type, typename View::domain_type, Storage>;
  auto keys = view.stored_keys();
  Tensor result(uninitialized, view.symmetry(), view.codomain(), view.domain(), {keys.begin(), keys.end()},
                view.allocation_context());
  for (auto key : keys)
  {
    auto target = result.block(key);
    auto source = view.block(key);
    copy(target, source);
  }
  return result;
}

void expect_device_alias(auto mapped, auto original)
{
  auto m = mdspec_of(mapped).data_descriptor();
  auto s = mdspec_of(original).data_descriptor();
  EXPECT_EQ(&m.buffer(), &s.buffer());
  EXPECT_EQ(m.element_offset(), s.element_offset());
}

void expect_device_result(auto const& result, auto const& reference)
{
  static_assert(std::same_as<typename std::remove_cvref_t<decltype(result)>::storage_policy, Storage>);
  EXPECT_EQ(&result.allocation_context(), &reference.allocation_context());
  EXPECT_EQ(result.codomain(), reference.codomain());
  EXPECT_EQ(result.domain(), reference.domain());
  ASSERT_TRUE(std::ranges::equal(result.stored_keys(), reference.stored_keys()));
  ASSERT_GT(result.stored_block_count(), 0U);
  for (auto key : reference.stored_keys())
  {
    auto out = to_host(result.block(key));
    auto ref = to_host(reference.block(key));
    ASSERT_EQ(out.extents(), ref.extents());
    test::for_each_block_index(ref, [&](auto... i) { EXPECT_EQ((out[i...]), (ref[i...])); });
  }
}

TEST_F(BlockTensorCudaViews, NoncontiguousPermutationsContractIntoReturningAndFixedOutputs)
{
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(0), .stream_count = 2});
  Symmetry sym{"N:U(1)"};
  BlockSpace leg(sym, {{QNum::identity(sym), 2}, {make_qnum(sym, {{"N", 1}}), 3}}, "leg");
  using K = BlockKey<3>;
  auto tree = seed(resources, sym, Codomain{leg}, Domain{leg, leg}, {K{{0, 0, 0}}, K{{1, 0, 1}}, K{{1, 1, 0}}}, 0);
  auto fork = seed(resources, sym, Codomain{leg, leg}, Domain{leg}, {K{{0, 0, 0}}, K{{0, 1, 1}}, K{{1, 0, 1}}}, 20);
  auto left = permute<0, 2, 1>(tree);
  auto right = permute<1, 0, 2>(fork);
  expect_device_alias(left.block(K{{1, 1, 0}}), tree.block(K{{1, 0, 1}}));
  expect_device_alias(right.block(K{{1, 0, 1}}), fork.block(K{{0, 1, 1}}));
  auto expected = contract<2, 0>(materialize_on_device(left), materialize_on_device(right));
  auto out = contract<2, 0>(left, right);
  expect_device_result(out, expected);
  for (auto key : out.stored_keys())
    fill(out.block(key), -123.0);
  contract<2, 0>(out, left, right);
  expect_device_result(out, expected);
}

TEST_F(BlockTensorCudaViews, HotrgGramContractsBothBendPermuteBendViews)
{
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(0), .stream_count = 2});
  Symmetry sym{"N:U(1)"};
  BlockSpace leg(sym, {{QNum::identity(sym), 2}, {make_qnum(sym, {{"N", 1}}), 3}}, "leg");
  auto d = dual(leg);
  using K = BlockKey<4>;
  auto upper =
      seed(resources, sym, Codomain{leg, d}, Domain{leg, d}, {K{{0, 0, 0, 0}}, K{{0, 1, 0, 1}}, K{{1, 1, 1, 1}}}, 0);
  auto lower = seed(resources, sym, Codomain{leg, leg}, Domain{leg, leg},
                    {K{{0, 0, 0, 0}}, K{{1, 0, 1, 0}}, K{{1, 1, 1, 1}}}, 10);
  auto bend = [](auto const& t) {
    auto first = repartition<MorphismSide::Codomain, BoundaryEnd::Right>(t);
    return repartition<MorphismSide::Domain, BoundaryEnd::Right>(permute<0, 3, 2, 1>(first));
  };
  auto left = bend(upper);
  auto right = bend(lower);
  expect_device_alias(left.block(K{{0, 0, 1, 1}}), upper.block(K{{0, 1, 0, 1}}));
  auto reference = contract_adjacent<2>(materialize_on_device(left), materialize_on_device(right));
  auto out = contract_adjacent<2>(left, right);
  expect_device_result(out, reference);
  for (auto key : out.stored_keys())
    fill(out.block(key), -123.0);
  contract_adjacent<2>(out, left, right);
  expect_device_result(out, reference);
}
} // namespace
