#include "../../examples/models/abelian_hotrg.hpp"
#include "../../examples/models/clock_potts_hotrg.hpp"
#include "../models/hotrg_test_support.hpp"
#include "hotrg_cuda_test_support.hpp"

#include <cstddef>

namespace
{
using namespace uni20;
namespace hotrg = uni20::examples::abelian_hotrg;
using uni20::examples::clock_potts_hotrg::read_ring_levels;
using uni20::test::hotrg_cuda::compare_blocks;
using uni20::test::hotrg_cuda::compare_flows;
using uni20::test::hotrg_support::block_vertex_of;
using uni20::test::hotrg_support::critical_coupling_of;
using uni20::test::hotrg_support::model;
using uni20::test::hotrg_support::trace_name;

struct critical_model
{
    model which;
    int q;

    auto vertex() const
    {
      return block_vertex_of<double>(which, q, critical_coupling_of<double>(which, q, native_precision<double>()));
    }
};

// The S_q symmetry of the Potts model and the two Ising copies of the 4-state clock model make multiplets that
// extend over several charges. At bond 12 every cut of three rounds that drops states lies in a gap: the kept
// weight is at least 1.8 times the dropped one.
constexpr critical_model models[] = {{model::potts, 3}, {model::clock, 4}};
constexpr std::size_t bond = 12;

class ZnHotrgCuda : public uni20::test::hotrg_cuda::HotrgCudaTest {};

// The host tensor after some rounds, with blocks larger than those of the vertex, which are 1 x 1 x 1 x 1.
auto coarse_tensor(critical_model const& at, int rounds)
{
  auto [t, log_prefactor] = at.vertex();
  static_cast<void>(hotrg::flow(t, log_prefactor, {.rule = {.total = bond}}, rounds));
  return t;
}

TEST_F(ZnHotrgCuda, GramAndUpdateStayInDeviceContext)
{
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(0), .stream_count = 2});
  for (auto const& at : models)
    for (int rounds : {0, 1})
    {
      SCOPED_TRACE(::testing::Message() << trace_name(at.which, at.q) << ", round " << rounds);
      auto const t = coarse_tensor(at, rounds);
      auto const device = to_device(t, resources);
      compare_blocks(t, device, resources);
      compare_blocks(hotrg::exchange_axes(t), hotrg::exchange_axes(device), resources);
      compare_blocks(contract(adjoint(t), t), contract(adjoint(device), device), resources);
      compare_blocks(hotrg::gram_y(t), hotrg::gram_y(device), resources);
      EXPECT_NEAR(hotrg::torus_trace(device), hotrg::torus_trace(t), 2e-13);

      // Both paths take the isometry of the host, so that the phases of its columns are the same.
      auto const w = hotrg::step_y(t, {.total = bond}).isometry;
      auto const device_w = to_device(w, resources);
      auto const expected = hotrg::apply_isometry(t, t, w);
      compare_blocks(expected, hotrg::apply_isometry(device, device, device_w), resources);
      compare_blocks(expected, hotrg::apply_isometry(device, device, device_w, 2), resources);
    }
}

TEST_F(ZnHotrgCuda, ProgramRingReaderMatchesHost)
{
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(0), .stream_count = 2});
  constexpr std::size_t count = 3; // Bond 12 has three states per charge of Z(4), all of which the ring of one gives.
  for (auto const& at : models)
  {
    auto const t = coarse_tensor(at, 2);
    auto const device = to_device(t, resources);
    for (int blocks : {1, 2, 3})
    {
      SCOPED_TRACE(::testing::Message() << trace_name(at.which, at.q) << ", ring of " << blocks);
      auto const expected = read_ring_levels(t, blocks, at.q, count, 0);
      auto const actual = read_ring_levels(device, blocks, at.q, count, 0);
      ASSERT_EQ(actual.size(), expected.size());
      for (std::size_t charge = 0; charge < expected.size(); ++charge)
      {
        auto const& levels = actual[charge].eigenvalues;
        auto const& reference = expected[charge].eigenvalues;
        ASSERT_EQ(reference.size(), count) << charge;
        ASSERT_EQ(levels.size(), reference.size()) << charge;
        EXPECT_TRUE(expected[charge].all_converged()) << charge;
        EXPECT_TRUE(actual[charge].all_converged()) << charge;
        for (std::size_t k = 0; k < reference.size(); ++k)
          EXPECT_NEAR(levels[k], reference[k], 1e-10) << charge << ", level " << k;
      }
    }
  }
}

#if UNI20_BACKEND_CUSOLVER
TEST_F(ZnHotrgCuda, EveryGramCutGivesTheHostFlow)
{
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(0), .stream_count = 2});
  for (auto const& at : models)
    for (auto kind : {hotrg::cut_kind::conjugate_pairs, hotrg::cut_kind::global})
      for (auto method : {hotrg::gram_cut::svd, hotrg::gram_cut::eigh, hotrg::gram_cut::selected_eigh})
      {
        SCOPED_TRACE(::testing::Message() << trace_name(at.which, at.q) << ", rule " << static_cast<int>(kind)
                                          << ", cut " << static_cast<int>(method));
        hotrg::cut_schedule const schedule{.rule = {.kind = kind, .total = bond, .method = method}};
        auto [t, log_prefactor] = at.vertex();
        auto device = to_device(t, resources);
        auto const expected = hotrg::flow(t, log_prefactor, schedule, 3);
        auto const actual = hotrg::flow(device, log_prefactor, schedule, 3);
        compare_flows(actual, expected, 3);
      }
}
#endif
} // namespace
