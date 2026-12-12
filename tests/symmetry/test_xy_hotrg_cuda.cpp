#include "../../examples/models/u1_hotrg.hpp"
#include "block_tensor_test_indices.hpp"
#include <gtest/gtest.h>
#include <uni20/symmetry/block_tensor_transfer.hpp>

namespace
{
using namespace uni20;
namespace hotrg = uni20::examples::u1_hotrg;

class XyHotrgCuda : public ::testing::Test {
  protected:
    void SetUp() override
    {
      int count = 0;
      if (cudaGetDeviceCount(&count) != cudaSuccess || !count) GTEST_SKIP() << "CUDA device unavailable";
    }
};

template <class Host, class Device>
void compare_blocks(Host const& host, Device const& device, uni20::cuda::DeviceResources& resources)
{
  EXPECT_EQ(&device.allocation_context(), &resources);
  auto const actual = to_host(device);
  ASSERT_EQ(actual.codomain(), host.codomain());
  ASSERT_EQ(actual.domain(), host.domain());
  ASSERT_TRUE(std::ranges::equal(actual.stored_keys(), host.stored_keys()));
  for (auto const& key : host.stored_keys())
  {
    auto const expected = host.block(key);
    auto const block = actual.block(key);
    test::for_each_block_index(expected, [&](auto... i) {
      EXPECT_NEAR((block[i...]), (expected[i...]), 2e-13);
    });
  }
}

TEST_F(XyHotrgCuda, VertexAdjointGramAndUpdateStayInDeviceContext)
{
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(0), .stream_count = 2});
  auto const t = hotrg::xy_vertex(1.1, 1).tensor;
  auto const device = to_device(t, resources);
  compare_blocks(t, device, resources);
  compare_blocks(hotrg::exchange_axes(t), hotrg::exchange_axes(device), resources);
  compare_blocks(contract(adjoint(t), t), contract(adjoint(device), device), resources);
  compare_blocks(hotrg::gram_y(t), hotrg::gram_y(device), resources);

  // Embed q as (0, q) so both paths use the very same isometry, independent of SVD conventions.
  auto const& x = t.domain().space<1>();
  auto const charges = hotrg::charges_of(x);
  BlockTensor<double, Codomain<BlockSpace, BlockSpace>, Domain<BlockSpace>, PackedCompleteBlockStorage<>>
      w(t.symmetry(), Codomain{x, x}, Domain{x});
  for (auto key : w.stored_keys())
    if (charges[key.coordinate(0)] == 0) w.block(key)[0, 0, 0] = 1;
  auto const dw = to_device(w, resources);
  compare_blocks(hotrg::apply_isometry(t, t, w), hotrg::apply_isometry(device, device, dw), resources);

  auto const& y = t.domain().space<0>();
  auto const state = hotrg::detail::make_state<hotrg::ring_state2<double, CudaStorage>>(device, Domain{y, y}, 0);
  EXPECT_EQ(&state.allocation_context(), &resources);
  EXPECT_EQ(state.stored_block_count(), 3U);
}
} // namespace
