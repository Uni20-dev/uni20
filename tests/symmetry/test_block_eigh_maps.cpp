#include "block_tensor_test_indices.hpp"
#include <gtest/gtest.h>
#include <uni20/symmetry/block_tensor_adjoint.hpp>
#include <uni20/symmetry/block_tensor_contract.hpp>
#include <uni20/symmetry/block_tensor_eigh.hpp>
#include <uni20/symmetry/block_tensor_transfer.hpp>
#include <uni20/symmetry/u1.hpp>

namespace
{
using namespace uni20;
using namespace uni20::symmetry;

auto example_map(BlockEighOrder order)
{
  Symmetry const sym{"N:U(1)"};
  auto const q0 = QNum::identity(sym);
  auto const q1 = make_qnum(sym, {{"N", 1}});
  BlockSpace const x(sym, {{q0, 3}, {q1, 1}}, "x"), y(sym, {{q0, 2}}, "y");
  using Map = BlockTensor<cdouble, Codomain<BlockSpace, BlockSpace>, Domain<BlockSpace, BlockSpace>,
                          PackedCompleteBlockStorage<>>;
  Map input(sym, Codomain{x, y}, Domain{x, y});
  auto a = input.block(BlockKey<4>{{0, 0, 0, 0}});
  auto b = input.block(BlockKey<4>{{1, 0, 1, 0}});
  // The first two basis states mix. The leading eigenvalues are 9, 7, 5 or 9, -8, 7.
  bool const positive = order == BlockEighOrder::Algebraic;
  a[0, 0, 0, 0] = a[1, 0, 1, 0] = positive ? 7. : 3.;
  a[0, 0, 1, 0] = cdouble{0., positive ? 2. : 6.};
  a[1, 0, 0, 0] = uni20::conj(a[0, 0, 1, 0]);
  a[2, 0, 2, 0] = positive ? 4. : -8.;
  a[0, 1, 0, 1] = positive ? 3. : 5.;
  a[1, 1, 1, 1] = positive ? 2. : -4.;
  a[2, 1, 2, 1] = 1.;
  b[0, 0, 0, 0] = 7.;
  b[0, 1, 0, 1] = positive ? 2. : -2.;
  return input;
}

template <class Map> decltype(auto) observe(Map const& a)
{
#if UNI20_BACKEND_CUSOLVER
  if constexpr (!ImmediateBlockTensorView<Map>)
    return to_host(a);
  else
#endif
    return (a);
}

template <class Map, class Expected> void expect_same(Map const& result, Expected const& expected)
{
  auto const& actual = observe(result);
  ASSERT_EQ(actual.codomain(), expected.codomain());
  ASSERT_EQ(actual.domain(), expected.domain());
  ASSERT_TRUE(std::ranges::equal(actual.stored_keys(), expected.stored_keys()));
  for (auto const& key : expected.stored_keys())
  {
    auto const a = actual.block(key);
    auto const b = expected.block(key);
    test::for_each_block_index(a, [&](auto... index) { EXPECT_LT(math::abs(a[index...] - b[index...]), 1e-12); });
  }
}

template <class Map, class Host> void check_maps(Map const& input, Host const& host, BlockEighOrder order)
{
  auto const full = block_eigh(host, {.order = order});
  auto const selected = block_eigh(input, {.order = order, .leading = 3});
  EXPECT_EQ(selected.sectors().front().used_selected_range, order == BlockEighOrder::Algebraic);
  auto const states = select_eigh_states(selected, 3);
  ASSERT_TRUE(std::ranges::equal(states.state_ids(), select_eigh_states(full, 3).state_ids()));

  auto check = [&](auto const& values, auto const& w, std::size_t rank) {
    static_assert(DiagonalBlockTensorView<decltype(values)>);
    static_assert(std::same_as<block_tensor_value_t<decltype(values)>, double>);
    EXPECT_EQ(values.storage().buffer().size(), rank);
    EXPECT_EQ(values.domain(), w.domain());
    EXPECT_EQ(values.codomain().spaces(), w.domain().spaces());
    auto const reference = materialize_eigh(full, select_eigh_states(full, rank));
    auto const& v = reference.eigenvectors;
    auto const& d = reference.eigenvalues;
    auto const projector = contract(w, adjoint(w));
    auto const reconstructed = contract(w, contract(values, adjoint(w)));
#if UNI20_BACKEND_CUSOLVER
    if constexpr (!ImmediateBlockTensorView<Map>)
    {
      EXPECT_EQ(&values.allocation_context(), &input.allocation_context());
      EXPECT_EQ(&w.allocation_context(), &input.allocation_context());
      EXPECT_EQ(&projector.allocation_context(), &input.allocation_context());
      EXPECT_EQ(&reconstructed.allocation_context(), &input.allocation_context());
    }
#endif
    expect_same(values, d);
    expect_same(projector, contract(v, adjoint(v)));
    if (rank == 8)
      expect_same(reconstructed, host);
    else
      expect_same(reconstructed, contract(v, contract(d, adjoint(v))));
  };
  auto const [lambda, w] = linalg::eigh(input, {.order = order});
  check(lambda, w, 8);
  auto const [values, vectors, info] = linalg::truncated_eigh(input, {.maximum_retained_extent = 3}, {.order = order});
  check(values, vectors, 3);
  EXPECT_EQ(info.available_rank, 8u);
  EXPECT_EQ(info.retained_rank, 3u);
  EXPECT_EQ(info.cluster_adjustment, 0);
  double total = 0, discarded = 0;
  for (std::size_t i = 0; i < full.spectrum().size(); ++i)
  {
    auto const x = full.spectrum()[i].eigenvalue;
    auto const contribution = order == BlockEighOrder::Modulus ? x * x : x;
    total += contribution;
    if (i >= 3) discarded += contribution;
  }
  EXPECT_NEAR(info.discarded_weight, discarded / total, 1e-13);

  auto const [empty, none, dropped] = linalg::truncated_eigh(input, {.maximum_retained_extent = 0}, {.order = order});
  EXPECT_TRUE(empty.stored_keys().empty());
  EXPECT_TRUE(none.stored_keys().empty());
  EXPECT_EQ(dropped.available_rank, 8u);
  EXPECT_EQ(dropped.retained_rank, 0u);
  EXPECT_EQ(dropped.discarded_weight, 1.);
}

TEST(BlockEighMaps, MatchesStagedCutsAndReconstructs)
{
  for (auto order : {BlockEighOrder::Algebraic, BlockEighOrder::Modulus})
  {
    auto const host = example_map(order);
    check_maps(host, host, order);
  }
}

#if UNI20_BACKEND_CUSOLVER
TEST(BlockEighMaps, CudaMatchesStagedCutsAndReconstructsOnSourceDevice)
{
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || !count) GTEST_SKIP() << "CUDA device unavailable";
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 2});
  for (auto order : {BlockEighOrder::Algebraic, BlockEighOrder::Modulus})
  {
    auto const host = example_map(order);
    check_maps(to_device(host, runtime.device_resources(0)), host, order);
  }
}
#endif
} // namespace
