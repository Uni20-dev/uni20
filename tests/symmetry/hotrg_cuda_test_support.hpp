// hotrg_cuda_test_support.hpp -- what the device tests of the block HOTRG engine share.
#pragma once

#include "../../examples/models/abelian_hotrg.hpp"
#include "block_tensor_test_indices.hpp"
#include <gtest/gtest.h>
#include <uni20/core/scalar_io.hpp>
#include <uni20/symmetry/block_tensor_transfer.hpp>

#include <algorithm>
#include <cstddef>
#include <optional>
#include <string>

namespace uni20::test::hotrg_cuda
{
namespace hotrg = uni20::examples::abelian_hotrg;

class HotrgCudaTest : public ::testing::Test {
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
    for_each_block_index(expected, [&](auto... i) { EXPECT_NEAR((block[i...]), (expected[i...]), 2e-13); });
  }
}

// The weights on the two sides of a cut. If they are equal to rounding, rounding chose the states that stay.
template <class R> std::string gap_at_cut(hotrg::cut_record<R> const& cut)
{
  std::optional<R> kept, dropped;
  for (auto const& [charge, values] : cut.spectrum)
  {
    auto const found = cut.kept.find(charge);
    std::size_t const count = found == cut.kept.end() ? 0 : found->second;
    if (count > 0) kept = kept ? std::min(*kept, values[count - 1]) : values[count - 1];
    if (count < values.size()) dropped = dropped ? std::max(*dropped, values[count]) : values[count];
  }
  auto text = [&](std::optional<R> const& value) { return value ? format_scalar(*value / cut.trace) : "none"; };
  return "smallest kept weight " + text(kept) + ", largest dropped weight " + text(dropped);
}

// Every round of two flows: ln Z, and for both cuts the kept states, the weights and the listed spectrum.
// The number of listed states shows whether the selected eigensolver stopped at the same candidates.
template <class R>
void compare_flows(hotrg::flow_record<R> const& actual, hotrg::flow_record<R> const& expected, std::size_t rounds)
{
  ASSERT_EQ(actual.lnz.size(), rounds);
  ASSERT_EQ(expected.lnz.size(), rounds);
  for (std::size_t round = 0; round < rounds; ++round)
  {
    EXPECT_NEAR(actual.lnz[round], expected.lnz[round], 1e-12) << round;
    for (auto cuts : {&hotrg::flow_record<R>::cut_y, &hotrg::flow_record<R>::cut_x})
    {
      auto const& cut = (actual.*cuts)[round];
      auto const& reference = (expected.*cuts)[round];
      EXPECT_EQ(cut.kept, reference.kept) << round << ": " << gap_at_cut(reference);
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
} // namespace uni20::test::hotrg_cuda
