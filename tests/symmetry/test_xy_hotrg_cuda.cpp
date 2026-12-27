#include "../../examples/models/abelian_hotrg.hpp"
#include "../../examples/models/charge_labels.hpp"
#include "../../examples/models/xy_model.hpp"
#include "block_tensor_test_indices.hpp"
#include <gtest/gtest.h>
#include <uni20/symmetry/block_tensor_transfer.hpp>

namespace
{
using namespace uni20;
namespace charge_labels = uni20::examples::charge_labels;
namespace hotrg = uni20::examples::abelian_hotrg;
namespace xy_model = uni20::examples::xy_model;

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
  auto const t = xy_model::block_vertex(1.1, 1).tensor;
  auto const device = to_device(t, resources);
  compare_blocks(t, device, resources);
  compare_blocks(hotrg::exchange_axes(t), hotrg::exchange_axes(device), resources);
  compare_blocks(contract(adjoint(t), t), contract(adjoint(device), device), resources);
  compare_blocks(hotrg::gram_y(t), hotrg::gram_y(device), resources);

  // Embed q as (0, q) so both paths use the very same isometry, independent of SVD conventions.
  auto const& x = t.domain().space<1>();
  auto const charges = charge_labels::charges_of(x);
  BlockTensor<double, Codomain<BlockSpace, BlockSpace>, Domain<BlockSpace>, PackedCompleteBlockStorage<>>
      w(t.symmetry(), Codomain{x, x}, Domain{x});
  for (auto key : w.stored_keys())
    if (charges[key.coordinate(0)] == 0) w.block(key)[0, 0, 0] = 1;
  auto const dw = to_device(w, resources);
  compare_blocks(hotrg::apply_isometry(t, t, w), hotrg::apply_isometry(device, device, dw), resources);

  auto const& y = t.domain().space<0>();
  auto const state = hotrg::detail::make_state<hotrg::ring_state2<double, typename decltype(device)::storage_policy>>(
      device, Domain{y, y}, charge_labels::charge_group::of(t.symmetry()).qnum(0));
  EXPECT_EQ(&state.allocation_context(), &resources);
  EXPECT_EQ(state.stored_block_count(), 3U);
}

TEST_F(XyHotrgCuda, TracesAndRestartedRingSpectraMatchHost)
{
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(0), .stream_count = 2});
  auto const t = xy_model::block_vertex(1.1, 1).tensor;
  auto const device = to_device(t, resources);
  EXPECT_NEAR(hotrg::torus_trace(device), hotrg::torus_trace(t), 2e-13);
  auto const group = charge_labels::charge_group::of(t.symmetry());
  compare_blocks(hotrg::twisted(t, group.twist_sign()), hotrg::twisted(device, group.twist_sign()), resources);
  for (bool twist : {false, true})
  {
    auto const sign = twist ? group.twist_sign() : hotrg::charge_sign{};
    auto const host = hotrg::ring_levels(t, sign);
    auto const actual = hotrg::ring_levels(device, sign);
    ASSERT_EQ(host.eigenvalues.size(), actual.eigenvalues.size());
    for (auto const& [charge, levels] : host.eigenvalues)
    {
      auto const& values = actual.eigenvalues.at(charge);
      ASSERT_EQ(values.size(), levels.size());
      for (std::size_t i = 0; i < values.size(); ++i) EXPECT_NEAR(values[i], levels[i], 2e-13);
    }
    for (int blocks : {2, 3})
    {
      hotrg::ring_options const opts{.count = 1, .krylov_dimension = 3, .tolerance = 1e-10,
                                     .momentum = twist ? hotrg::ring_momentum::zero : hotrg::ring_momentum::any};
      auto const reference = hotrg::block_ring_levels(t, blocks, group.qnum(0), sign, opts);
      auto const result = hotrg::block_ring_levels(device, blocks, group.qnum(0), sign, opts);
      ASSERT_TRUE(reference.converged);
      ASSERT_TRUE(result.converged);
      EXPECT_EQ(result.dimension, reference.dimension);
      EXPECT_LT(result.residual, 1e-9);
      ASSERT_EQ(result.eigenvalues.size(), 1U);
      EXPECT_NEAR(result.eigenvalues.front(), reference.eigenvalues.front(), 1e-10);
      if (!twist && blocks == 3)
      {
        EXPECT_GT(result.applications, opts.krylov_dimension);
      }
    }
  }
}

#if UNI20_BACKEND_CUSOLVER
// The number of listed states shows whether the selected eigensolver stopped at the same candidates.
TEST_F(XyHotrgCuda, EveryGramCutGivesTheHostFlow)
{
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(0), .stream_count = 2});
  auto const unit = xy_model::block_vertex(1.1, 2);
  for (auto kind : {hotrg::cut_kind::conjugate_pairs, hotrg::cut_kind::global})
    for (auto method : {hotrg::gram_cut::svd, hotrg::gram_cut::eigh, hotrg::gram_cut::selected_eigh})
    {
      SCOPED_TRACE(::testing::Message() << "rule " << static_cast<int>(kind) << ", cut " << static_cast<int>(method));
      hotrg::cut_schedule const schedule{.rule = {.kind = kind, .total = 9, .method = method}};
      auto t = unit.tensor;
      auto device = to_device(unit.tensor, resources);
      auto const expected = hotrg::flow(t, unit.log_prefactor, schedule, 3);
      auto const actual = hotrg::flow(device, unit.log_prefactor, schedule, 3);
      for (std::size_t round = 0; round < 3; ++round)
      {
        EXPECT_NEAR(actual.lnz[round], expected.lnz[round], 1e-12) << round;
        for (auto cuts : {&hotrg::flow_record<double>::cut_y, &hotrg::flow_record<double>::cut_x})
        {
          auto const& cut = (actual.*cuts)[round];
          auto const& reference = (expected.*cuts)[round];
          EXPECT_EQ(cut.kept, reference.kept) << round;
          EXPECT_NEAR(cut.trace, reference.trace, 1e-12) << round;
          EXPECT_NEAR(cut.discarded, reference.discarded, 1e-12) << round;
          ASSERT_EQ(cut.spectrum.size(), reference.spectrum.size());
          for (auto const& [charge, values] : reference.spectrum)
          {
            auto const& levels = cut.spectrum.at(charge);
            ASSERT_EQ(levels.size(), values.size()) << round;
            for (std::size_t i = 0; i < values.size(); ++i)
              EXPECT_NEAR(levels[i], values[i], 1e-12) << round;
          }
        }
      }
    }
}
#endif
} // namespace
