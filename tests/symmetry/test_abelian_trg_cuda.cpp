// The block TRG engine, abelian_trg.hpp, on a CUDA device against the host.  LAPACK and cuSOLVER choose the signs of
// singular vectors differently.  So the tests compare what no sign changes: the numbers of a cut and of a flow, the
// product of the two pieces of a cut, and the tensor glued from the host's own pieces.
#include "../../examples/models/abelian_trg.hpp"
#include "../../examples/models/xy_model.hpp"
#include "../models/hotrg_test_support.hpp"
#include "hotrg_cuda_test_support.hpp"

#include <array>
#include <cstddef>
#include <string>

namespace
{
using namespace uni20;
namespace hotrg = uni20::examples::abelian_hotrg;
namespace trg = uni20::examples::abelian_trg;
namespace xy_model = uni20::examples::xy_model;
using uni20::test::hotrg_cuda::compare_blocks;
using uni20::test::hotrg_support::block_vertex_of;
using uni20::test::hotrg_support::critical_coupling_of;
using uni20::test::hotrg_support::model;

struct test_model
{
    char const* name;
    hotrg::scaled_vertex<double> vertex;
    std::size_t states; // The bond dimension of the cuts.
};

// The numbers of states are chosen so that every one of the twelve cuts of three rounds lies in a gap, with both cut
// rules.  Measured on the host: where a cut drops states above the cutoff, the smallest kept singular value is at least
// 2.3 times the largest dropped one for the XY model and 1.39 times for the Potts model, and no singular value lies
// within a factor of 1000 of the cutoff.  With 12 states that ratio is 1.01 for the XY model.
std::array<test_model, 2> test_models()
{
  auto const K = critical_coupling_of<double>(model::potts, 3, native_precision<double>());
  return {test_model{"XY beta=1.1", xy_model::block_vertex(1.1, 1), 9},
          test_model{"Potts q=3 at K_c", block_vertex_of<double>(model::potts, 3, K), 12}};
}

// A cut that keeps no state of the null space, whose singular vectors are arbitrary.
trg::cut_rule rule_of(test_model const& at, hotrg::cut_kind kind = hotrg::cut_kind::global)
{
  return {.kind = kind, .total = at.states, .relative_cutoff = 512 * numeric_limits<double>::epsilon()};
}

// The normalized host tensor after some rounds.  After no round it is the vertex, whose blocks have one entry.
auto coarse_tensor(test_model const& at, int rounds)
{
  auto t = at.vertex.tensor;
  static_cast<void>(trg::flow(t, at.vertex.log_prefactor, {.rule = rule_of(at)}, rounds));
  return t;
}

// The tensors that are cut have norms between 0.5 and 1, so an absolute bound fits all of these numbers.  It fits `gap`
// too, a difference over the smallest kept singular value, which is at least 0.017.
void compare_cuts(trg::cut_record<double> const& actual, trg::cut_record<double> const& expected)
{
  EXPECT_EQ(actual.kept, expected.kept) << "gap " << expected.gap;
  EXPECT_NEAR(actual.squared_norm, expected.squared_norm, 1e-12);
  EXPECT_NEAR(actual.discarded, expected.discarded, 1e-12);
  EXPECT_NEAR(actual.gap, expected.gap, 1e-12);
  ASSERT_EQ(actual.spectrum.size(), expected.spectrum.size());
  for (auto const& [charge, values] : expected.spectrum)
  {
    SCOPED_TRACE("charge " + to_string(charge));
    auto const& levels = actual.spectrum.at(charge);
    ASSERT_EQ(levels.size(), values.size());
    for (std::size_t i = 0; i < values.size(); ++i)
    {
      EXPECT_NEAR(levels[i], values[i], 1e-12) << "state " << i;
    }
  }
}

template <class Device, class Host>
void compare_splits(Device const& actual, Host const& expected, uni20::cuda::DeviceResources& resources)
{
  compare_cuts(actual.cut, expected.cut);
  compare_blocks(contract(expected.out, expected.in), contract(actual.out, actual.in), resources);
}

template <class Device, class Host>
void compare_steps(Device const& actual, Host const& expected, uni20::cuda::DeviceResources& resources)
{
  {
    SCOPED_TRACE("main cut");
    compare_splits(actual.main, expected.main, resources);
  }
  {
    SCOPED_TRACE("anti cut");
    compare_splits(actual.anti, expected.anti, resources);
  }
}

class AbelianTrgCuda : public uni20::test::hotrg_cuda::HotrgCudaTest {};

TEST_F(AbelianTrgCuda, GlueOfTheHostsPieces)
{
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(0), .stream_count = 2});
  for (auto const& at : test_models())
    for (int rounds : {0, 1})
    {
      SCOPED_TRACE(::testing::Message() << at.name << ", round " << rounds);
      auto const host = trg::step(coarse_tensor(at, rounds), rule_of(at), rule_of(at));
      auto const upload = [&](auto const& piece) { return to_device(piece, resources); };
      auto const glued =
          trg::glue(upload(host.main.out), upload(host.main.in), upload(host.anti.in), upload(host.anti.out));
      compare_blocks(host.tensor, glued, resources);
    }
}

TEST_F(AbelianTrgCuda, PiecesMultiplyBackAlike)
{
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(0), .stream_count = 2});
  for (auto const& at : test_models())
    for (int rounds : {0, 1})
    {
      SCOPED_TRACE(::testing::Message() << at.name << ", round " << rounds);
      auto const rule = rule_of(at);
      auto const t = coarse_tensor(at, rounds);
      auto const first = trg::step(t, rule, rule);
      compare_steps(trg::step(to_device(t, resources), rule, rule), first, resources);

      // The second step takes the host's coarse tensor on both sides.
      SCOPED_TRACE("step back");
      auto const second = trg::step_back(first.tensor, rule, rule);
      compare_steps(trg::step_back(to_device(first.tensor, resources), rule, rule), second, resources);
    }
}

TEST_F(AbelianTrgCuda, FlowMatchesHost)
{
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(0), .stream_count = 2});
  constexpr int rounds = 3;
  for (auto const& at : test_models())
    for (auto kind : {hotrg::cut_kind::conjugate_pairs, hotrg::cut_kind::global})
    {
      SCOPED_TRACE(::testing::Message() << at.name << ", rule " << static_cast<int>(kind));
      hotrg::cut_schedule const schedule{.rule = rule_of(at, kind)};
      auto t = at.vertex.tensor;
      auto device = to_device(t, resources);
      auto const expected = trg::flow(t, at.vertex.log_prefactor, schedule, rounds);
      auto const actual = trg::flow(device, at.vertex.log_prefactor, schedule, rounds);
      EXPECT_EQ(&device.allocation_context(), &resources);
      EXPECT_NEAR(actual.unit_lnz, expected.unit_lnz, 1e-12);
      ASSERT_EQ(actual.lnz.size(), expected.lnz.size());
      for (std::size_t round = 0; round < expected.lnz.size(); ++round)
      {
        SCOPED_TRACE(::testing::Message() << "round " << round);
        EXPECT_NEAR(actual.lnz[round], expected.lnz[round], 1e-12);
        for (auto cuts : {&trg::flow_record<double>::cut_first, &trg::flow_record<double>::cut_second})
          for (auto cut : {&trg::step_cuts<double>::main, &trg::step_cuts<double>::anti})
          {
            SCOPED_TRACE(::testing::Message() << (cuts == &trg::flow_record<double>::cut_first ? "first " : "second ")
                                              << (cut == &trg::step_cuts<double>::main ? "main" : "anti"));
            compare_cuts((actual.*cuts)[round].*cut, (expected.*cuts)[round].*cut);
          }
      }
    }
}
} // namespace
