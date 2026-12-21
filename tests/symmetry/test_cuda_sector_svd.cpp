#include "block_tensor_test_indices.hpp"
#include <gtest/gtest.h>
#include <uni20/linalg/dispatch_diagnostics.hpp>
#include <uni20/symmetry/block_tensor_svd.hpp>
#include <uni20/symmetry/block_tensor_transfer.hpp>
#include <uni20/symmetry/u1.hpp>

#include <array>

namespace
{
using namespace uni20;

template <class Storage> class CudaSectorSvd : public ::testing::Test {};
using Policies =
    ::testing::Types<std::pair<PackedSparseBlockStorage<>, double>, std::pair<PackedCompleteBlockStorage<>, double>,
                     std::pair<PackedSparseBlockStorage<>, complex<double>>,
                     std::pair<PackedCompleteBlockStorage<>, complex<double>>>;
TYPED_TEST_SUITE(CudaSectorSvd, Policies);

TYPED_TEST(CudaSectorSvd, CombinesBothBoundariesAndSplitsSelectedVectors)
{
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || !count) GTEST_SKIP() << "CUDA device unavailable";
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 2});
  auto& resources = runtime.device_resources(0);
  symmetry::Symmetry const sym{"N:U(1)"};
  auto const zero = symmetry::QNum::identity(sym);
  auto const one = symmetry::make_qnum(sym, {{"N", 1}});
  BlockSpace const x(sym, {{zero, 2}, {one, 1}}, "x");
  using Scalar = typename TypeParam::second_type;
  using Storage = typename TypeParam::first_type;
  // Make the complex charge-zero sector wide so both transposed copies see non-real data.
  BlockSpace const y(sym, {{zero, Complex<Scalar> ? 3U : 2U}, {one, 1}}, "y");
  using Host = BlockTensor<Scalar, Codomain<BlockSpace, BlockSpace>, Domain<BlockSpace, BlockSpace>, Storage>;
  using Key = BlockKey<4>;
  // Charge one contains four rectangles, only one populated. Charge two is entirely zero.
  Key const square{{0, 0, 0, 0}}, cross{{0, 1, 1, 0}};
  auto host = [&] {
    if constexpr (CompleteBlockStorage<Storage>)
      return Host(sym, Codomain{x, x}, Domain{x, y});
    else
      return Host(sym, Codomain{x, x}, Domain{x, y}, {square, cross});
  }();
  for (auto key : {square, cross})
  {
    auto block = host.block(key);
    test::for_each_block_index(block, [&](auto i, auto j, auto k, auto l) {
      auto const row = i + block.extent(0) * j;
      auto const column = k + block.extent(2) * l;
      block[i, j, k, l] = row == column ? 7.0 + row : 0.25 * (1 + row + 2 * column);
      if constexpr (Complex<Scalar>) block[i, j, k, l] += Scalar{0.0, 0.5 * (1 + row + column)};
    });
  }
  auto const device = to_device(host, resources);
  auto const reference = block_svd(host);
  auto const svd = block_svd(device);
  ASSERT_EQ(svd.sectors().size(), 3U);
  ASSERT_EQ(svd.spectrum().size(), 9U);
  for (std::size_t i = 0; i < svd.sectors().size(); ++i)
  {
    auto const& sector = svd.sectors()[i];
    auto const& cpu = reference.sectors()[i];
    static_assert(std::same_as<tensor_element_t<decltype(sector.singular_values)>, double>);
    EXPECT_EQ(sector.charge, cpu.charge);
    EXPECT_EQ(sector.stored_source_keys, cpu.stored_source_keys);
    ASSERT_EQ(sector.host_singular_values.size(), cpu.host_singular_values.size());
    for (std::size_t j = 0; j < cpu.host_singular_values.size(); ++j)
      EXPECT_NEAR(sector.host_singular_values[j], cpu.host_singular_values[j], 1e-11);
  }
  std::vector<BlockSvdStateId> ids;
  for (auto const& state : svd.spectrum())
    if (state.singular_value > 1e-10) ids.push_back(state.id);
  ASSERT_EQ(ids.size(), 6U);
  auto const selection = make_svd_selection(svd.spectrum(), std::span<BlockSvdStateId const>{ids});
  auto const factors = materialize_svd(svd, selection);
  EXPECT_EQ(&factors.left_singular_vectors.allocation_context(), &resources);
  EXPECT_EQ(&factors.right_singular_vectors_adjoint.allocation_context(), &resources);
  auto const left = to_host(factors.left_singular_vectors);
  auto const right = to_host(factors.right_singular_vectors_adjoint);
  EXPECT_EQ(left.codomain(), host.codomain());
  EXPECT_EQ(right.domain(), host.domain());
  auto const& bond = left.domain().template space<0>();
  ASSERT_EQ(bond.size(), 2U);
  for (std::size_t s = 0; s < bond.size(); ++s)
  {
    auto const values = factors.singular_values.diagonal_values(BlockKey<2>{{s, s}});
    for (auto a : left.stored_keys())
      for (auto b : right.stored_keys())
      {
        if (a.coordinate(2) != s || b.coordinate(0) != s) continue;
        auto const u = left.block(a);
        auto const vh = right.block(b);
        auto const original = host.find_block(Key{{a.coordinate(0), a.coordinate(1), b.coordinate(1), b.coordinate(2)}});
        for (index_type i = 0; i < u.extent(0); ++i)
          for (index_type j = 0; j < u.extent(1); ++j)
            for (index_type k = 0; k < vh.extent(1); ++k)
              for (index_type l = 0; l < vh.extent(2); ++l)
              {
                Scalar value{};
                for (index_type q = 0; q < u.extent(2); ++q) value += u[i, j, q] * values[q] * vh[q, k, l];
                EXPECT_LT(uni20::math::abs(value - (original ? (*original)[i, j, k, l] : Scalar{})), 1e-11);
              }
      }
  }
}

TEST(CudaSectorSvdSelection, CopiesDisjointRunsAndAbsorbsTheirOwnSingularValues)
{
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || !count) GTEST_SKIP() << "CUDA device unavailable";
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 2});
  auto const sym = symmetry::Symmetry::trivial();
  auto const q = symmetry::QNum::identity(sym);
  BlockSpace const bond(sym, {{q, 2}});
  LocalSpace const site(sym, {q, q});
  using Host = BlockTensor<complex<double>, Codomain<BlockSpace, LocalSpace>, Domain<LocalSpace, BlockSpace>,
                           PackedSparseBlockStorage<>>;
  // Two fragments on each side. The spectrum is 8, 6, 5, 2 and the second run spans both fragments.
  BlockKey<4> const a{{0, 0, 1, 0}}, b{{0, 1, 0, 0}};
  Host host(sym, Codomain{bond, site}, Domain{site, bond}, {a, b});
  host.block(a)[0, 1] = {0., 8.};
  host.block(a)[1, 0] = {3., 4.};
  host.block(b)[0, 0] = 6.;
  host.block(b)[1, 1] = {0., -2.};
  auto const cpu = block_svd(host);
  auto const gpu = block_svd(to_device(host, runtime.device_resources(0)));
  std::array const ids{BlockSvdStateId{q, 3}, BlockSvdStateId{q, 0}, BlockSvdStateId{q, 2}};
  auto const selection = make_svd_selection(cpu.spectrum(), ids);
  auto const reference = materialize_svd(cpu, selection);
  auto const expected = reference.singular_values.diagonal_values(BlockKey<2>{{0, 0}});
  auto check = [&](auto const& factors, bool absorbed) {
    auto const left = to_host(factors.left_singular_vectors);
    auto const right = to_host(factors.right_singular_vectors_adjoint);
    auto const values = factors.singular_values.diagonal_values(BlockKey<2>{{0, 0}});
    ASSERT_EQ(values.size(), 3u);
    for (index_type k = 0; k < 3; ++k)
    {
      EXPECT_NEAR(values[k], expected[k], 1e-12);
      // Compare each rank-one contribution so provider phase choices cancel.
      for (auto l : reference.left_singular_vectors.stored_keys())
        for (auto r : reference.right_singular_vectors_adjoint.stored_keys())
          for (index_type i = 0; i < 2; ++i)
            for (index_type j = 0; j < 2; ++j)
            {
              auto const actual = left.block(l)[i, k] * right.block(r)[k, j];
              auto const product = reference.left_singular_vectors.block(l)[i, k] *
                                   reference.right_singular_vectors_adjoint.block(r)[k, j];
              EXPECT_LT(math::abs(actual - (absorbed ? expected[k] * product : product)), 1e-12);
            }
    }
  };
  auto materialize = [&](auto const& selected, [[maybe_unused]] std::size_t runs) {
#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS
    std::size_t copies = 0;
    linalg::dispatch_diagnostics::scoped_sink capture([&](auto const& event) {
      if (event.operation == "copy" && event.succeeded()) ++copies;
    });
#endif
    auto factors = materialize_svd(gpu, selected);
#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS
    // Two left and two right fragments, each copied once per consecutive run.
    EXPECT_EQ(copies, 4 * runs);
#endif
    return factors;
  };
  auto const prefix = select_svd_states(gpu.spectrum(), {.maximum_retained_extent = 3});
  (void)materialize(prefix, 1);
  check(materialize(selection, 2), false);
  check(detail::materialize_svd_with_absorption(gpu, selection, {}, true, false), true);
  check(detail::materialize_svd_with_absorption(gpu, selection, {}, false, true), true);
}
} // namespace
