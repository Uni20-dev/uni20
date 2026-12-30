#include <uni20/symmetry/block_tensor_adjoint.hpp>
#include <uni20/symmetry/block_tensor_contract.hpp>
#include <uni20/symmetry/block_tensor_transfer.hpp>

#include <gtest/gtest.h>

#include <array>
#include <bit>
#include <cstddef>

namespace
{
using namespace uni20;
using namespace uni20::symmetry;
namespace packing = uni20::detail::cuda_block_contraction;

class CudaBlockContraction : public ::testing::Test {
  protected:
    void SetUp() override
    {
      int count = 0;
      if (cudaGetDeviceCount(&count) != cudaSuccess || !count) GTEST_SKIP() << "CUDA device unavailable";
    }
};

using Key = BlockKey<4>;
using Matrix =
    BlockTensor<cdouble, Codomain<LocalSpace, BlockSpace>, Domain<LocalSpace, BlockSpace>, PackedSparseBlockStorage<>>;

// The local index has no dense axis. Both it and the dense bond index
// participate in each of the three matrix coordinates.
Matrix matrix(std::size_t copies, std::size_t cluster, bool omit)
{
  Symmetry sym{"N:U(1)"};
  auto const zero = QNum::identity(sym);
  auto const one = make_qnum(sym, {{"N", 1}});
  std::vector<QNum> states(copies, zero);
  states.resize(2 * copies, one);
  LocalSpace local(sym, states);
  BlockSpace bond(sym, {{zero, 2}});
  std::vector<Key> keys;
  for (std::size_t i = 0; i < states.size(); ++i)
    for (std::size_t j = 0; j < states.size(); ++j)
      if (i / cluster == j / cluster && (!omit || i || j)) keys.push_back(Key{{i, 0, j, 0}});
  Matrix a(sym, Codomain{local, bond}, Domain{local, bond}, keys);
  for (auto key : keys)
  {
    auto b = a.block(key);
    for (index_type j = 0; j < 2; ++j)
      for (index_type i = 0; i < 2; ++i)
        b[i, j] = cdouble{2. * key.coordinate(0) + i + 1., 3. * key.coordinate(2) + j - 2.};
  }
  return a;
}

template <class Traits, class Left, class Right, class Output>
auto bindings_for(Left const& a, Right const& b, Output const& c)
{
  auto work = uni20::detail::make_pairwise_contraction_worklist<Traits>(a, b);
  auto bindings = uni20::detail::bind_pairwise_contraction_worklist<Traits>(a, b, c, work);
  std::ranges::stable_sort(bindings, {}, &uni20::detail::LocalPairwiseContractionBinding<Traits>::result_ordinal);
  return bindings;
}

void check(Matrix const& expected, Matrix const& actual)
{
  ASSERT_TRUE(std::ranges::equal(expected.stored_keys(), actual.stored_keys()));
  for (auto key : expected.stored_keys())
  {
    auto a = expected.block(key), b = actual.block(key);
    for (index_type j = 0; j < 2; ++j)
      for (index_type i = 0; i < 2; ++i)
        EXPECT_EQ((a[i, j]), (b[i, j]));
  }
}

TEST_F(CudaBlockContraction, RepeatedChargesAndHolesAcrossTwoGroups)
{
  // Each of the two charges has three 10 x 10 complex matrices.
  constexpr std::size_t elements = 300;
  auto runtime = uni20::cuda::initialize(
      {.device_ordinals = {0}, .streams_per_device = 2, .contraction_pack_bytes = elements * sizeof(cdouble)});
  auto host = matrix(5, 5, true);
  auto const expected = contract_adjacent<2>(adjoint(host), host);
  auto a = to_device(host, runtime.device_resources(0));
  auto h = adjoint(a);
  auto c = contract_adjacent<2>(h, a);
  check(expected, to_host(c));
  using Traits = uni20::detail::PairwiseContractionTraits<decltype(h), decltype(a), 2>;
  auto const bindings = bindings_for<Traits>(h, a, c);
  auto const plan = packing::make_plan<Traits>(bindings, h, a, elements);
  ASSERT_EQ(plan.groups.size(), 2u);
  EXPECT_EQ(plan.products.size(), 2u);
  EXPECT_EQ(plan.peak, elements);
  EXPECT_TRUE(plan.groups.front().holes);
  EXPECT_FALSE(plan.groups.back().holes);
  auto const split = packing::make_plan<Traits>(bindings, h, a, elements - 1);
  EXPECT_EQ(split.products.size(), 4u);
  EXPECT_LE(split.peak, elements - 1);
  EXPECT_TRUE(split.ordinary_groups.empty());
  // A single 2-by-2 output slice needs 20 + 20 + 4 elements.
  EXPECT_TRUE(packing::make_plan<Traits>(bindings, h, a, 43).groups.empty());
  EXPECT_EQ(packing::make_plan<Traits>(bindings, h, a, 2 * elements).groups.size(), 1u);
  // Exercise admission explicitly. An ordinary contraction would give
  // the same numbers if a change accidentally disabled this path.
  constexpr auto perm = uni20::detail::make_pairwise_output_dense_permutation<Traits>();
  ASSERT_TRUE((packing::try_contract<Traits, perm>(c, h, a, bindings)));
  check(expected, to_host(c));
}

TEST_F(CudaBlockContraction, RepeatedProductsHaveIdenticalBits)
{
  auto runtime = uni20::cuda::initialize(
      {.device_ordinals = {0}, .streams_per_device = 3, .contraction_pack_bytes = 150 * sizeof(cdouble)});
  auto host = matrix(5, 5, true);
  for (auto key : host.stored_keys())
  {
    auto b = host.block(key);
    for (index_type j = 0; j < 2; ++j)
      for (index_type i = 0; i < 2; ++i)
        b[i, j] /= 7.;
  }
  auto a = to_device(host, runtime.device_resources(0));
  auto first = contract_adjacent<2>(a, a);
  auto second = contract_adjacent<2>(a, a);
  auto x = to_host(first), y = to_host(second);
  using Bits = std::array<std::byte, sizeof(cdouble)>;
  for (auto key : x.stored_keys())
  {
    auto u = x.block(key), v = y.block(key);
    for (index_type j = 0; j < 2; ++j)
      for (index_type i = 0; i < 2; ++i)
        EXPECT_EQ(std::bit_cast<Bits>(u[i, j]), std::bit_cast<Bits>(v[i, j]));
  }
}

TEST_F(CudaBlockContraction, SplitsBothAxesAndDispatchesOnlyTheUnsplittableCharge)
{
  constexpr std::size_t limit = 150;
  auto runtime = uni20::cuda::initialize(
      {.device_ordinals = {0}, .streams_per_device = 2, .contraction_pack_bytes = limit * sizeof(cdouble)});
  Symmetry sym{"N:U(1)"};
  auto const zero = QNum::identity(sym);
  auto const one = make_qnum(sym, {{"N", 1}});
  LocalSpace local(sym, {one, zero, zero, zero, zero, zero, zero});
  BlockSpace bond(sym, {{zero, 2}, {one, 6}});
  // Q=0 has five 2-wide slices. Q=2 is one 6-wide slice.
  // Q=1 has one 2-wide and five 6-wide slices. With K=32 the
  // first 2x2 piece fits (132 elements) but a 6x6 piece needs 420.
  std::vector<Key> keys;
  auto charge = [](std::size_t i, std::size_t j) { return (i == 0) + j; };
  for (std::size_t i = 0; i < 6; ++i)
    for (std::size_t j = 0; j < 2; ++j)
      for (std::size_t k = 0; k < 6; ++k)
        for (std::size_t l = 0; l < 2; ++l)
          if (charge(i, j) == charge(k, l)) keys.push_back(Key{{i, j, k, l}});
  Matrix host(sym, Codomain{local, bond}, Domain{local, bond}, keys);
  // Leave a gap in the output ordinals. The ordinary batch indexes
  // bound groups only, even when a fixed output contains extra blocks.
  Key const extra{{0, 0, 6, 1}};
  auto fixed_keys = keys;
  fixed_keys.push_back(extra);
  std::ranges::sort(fixed_keys);
  Matrix fixed(sym, Codomain{local, bond}, Domain{local, bond}, fixed_keys);
  fixed.block(extra)[0, 0] = 41.;
  double value = 0;
  for (auto key : keys)
  {
    auto b = host.block(key);
    for (index_type j = 0; j < b.extent(1); ++j)
      for (index_type i = 0; i < b.extent(0); ++i)
        fixed.block(key)[i, j] = b[i, j] = ++value;
  }

  auto const expected = contract_adjacent<2>(host, host);
  auto a = to_device(host, runtime.device_resources(0));
  auto c = to_device(fixed, runtime.device_resources(0));
  using Traits = uni20::detail::PairwiseContractionTraits<decltype(a), decltype(a), 2>;
  auto bindings = bindings_for<Traits>(a, a, c);
  auto const plan = packing::make_plan<Traits>(bindings, a, a, limit);
  ASSERT_LE(plan.peak, limit);
  ASSERT_GT(plan.products.size(), 2u);
  std::size_t outputs = 0;
  for (auto const& p : plan.products)
  {
    outputs += p.output.size();
    if (p.k == 10)
    {
      EXPECT_LT(p.m, 10u);
      EXPECT_LT(p.n, 10u);
    }
    else
      EXPECT_EQ(p.k, 6u);
  }
  EXPECT_EQ(outputs, 26u);
  ASSERT_EQ(plan.ordinary_groups.size(), 36u);
  for (auto group : plan.ordinary_groups)
    EXPECT_EQ(charge(keys.at(group).coordinate(0), keys.at(group).coordinate(1)), 1u);

  constexpr auto perm = uni20::detail::make_pairwise_output_dense_permutation<Traits>();
  auto remaining = packing::try_contract<Traits, perm>(c, a, a, bindings);
  ASSERT_TRUE(remaining);
  EXPECT_EQ(*remaining, plan.ordinary_groups);
  auto partial = to_host(c);
  contract_adjacent<2>(c, a, a);
  auto actual = to_host(c);
  EXPECT_EQ((actual.block(extra)[0, 0]), cdouble{});
  for (auto key : keys)
  {
    auto const ordinary = charge(key.coordinate(0), key.coordinate(1)) == 1;
    auto x = expected.block(key);
    auto before = host.block(key);
    auto packed = partial.block(key);
    auto y = actual.block(key);
    for (index_type j = 0; j < x.extent(1); ++j)
      for (index_type i = 0; i < x.extent(0); ++i)
      {
        EXPECT_EQ((packed[i, j]), (ordinary ? before[i, j] : x[i, j]));
        EXPECT_EQ((y[i, j]), (x[i, j]));
      }
  }
}

TEST_F(CudaBlockContraction, IrregularSlicesAndInterleavedOutput)
{
  constexpr std::size_t elements = 2048;
  auto runtime = uni20::cuda::initialize(
      {.device_ordinals = {0}, .streams_per_device = 2, .contraction_pack_bytes = elements * sizeof(double)});
  Symmetry sym{"N:U(1)"};
  auto const q = QNum::identity(sym);
  IrregularSpace leg(sym, {{q, 1}, {q, 3}, {q, 1}, {q, 2}, {q, 2}});
  BlockSpace phys(sym, {{q, 2}});
  using Storage = PackedCompleteBlockStorage<>;
  using Left = BlockTensor<double, Codomain<IrregularSpace>, Domain<BlockSpace, IrregularSpace>, Storage>;
  using Right = BlockTensor<double, Codomain<IrregularSpace, BlockSpace>, Domain<IrregularSpace>, Storage>;
  Left a(sym, Codomain{leg}, Domain{phys, leg});
  Right b(sym, Codomain{leg, phys}, Domain{leg});
  double v = 1;
  for (auto key : a.stored_keys())
  {
    auto x = a.block(key), y = b.block(key);
    for (index_type k = 0; k < x.extent(2); ++k)
      for (index_type j = 0; j < 2; ++j)
        for (index_type i = 0; i < x.extent(0); ++i)
        {
          x[i, j, k] = v;
          y[i, j, k] = 3 - v;
          ++v;
        }
  }
  auto const expected = contract_adjacent<1>(a, b);
  auto run = [&] {
    auto da = to_device(a, runtime.device_resources(0));
    auto db = to_device(b, runtime.device_resources(0));
    auto c = contract_adjacent<1>(da, db);
    // Five slices of the same charge span nine coordinates. The physical
    // axes double the two open dimensions and interleave in the output.
    using Traits = uni20::detail::PairwiseContractionTraits<decltype(da), decltype(db), 1>;
    auto const bindings = bindings_for<Traits>(da, db, c);
    auto const plan = packing::make_plan<Traits>(bindings, da, db, elements);
    EXPECT_EQ(plan.products.size(), 1u);
    if (!plan.products.empty())
    {
      auto const& product = plan.products.front();
      EXPECT_EQ(product.m, 18u);
      EXPECT_EQ(product.n, 18u);
      EXPECT_EQ(product.k, 9u);
    }
    return c;
  };
  // The device operands leave scope before the first host read.
  auto actual = to_host(run());
  ASSERT_TRUE(std::ranges::equal(actual.stored_keys(), expected.stored_keys()));
  for (auto key : expected.stored_keys())
  {
    auto x = expected.block(key);
    auto y = actual.block(key);
    for (index_type l = 0; l < x.extent(3); ++l)
      for (index_type k = 0; k < 2; ++k)
        for (index_type j = 0; j < 2; ++j)
          for (index_type i = 0; i < x.extent(0); ++i)
            EXPECT_EQ((x[i, j, k, l]), (y[i, j, k, l]));
  }
}

TEST_F(CudaBlockContraction, DeclinesSparseProductsBeforeWritingOutput)
{
  // Three independent clusters of four rows per charge. Packing would
  // turn 384 products into the equivalent of 3456.
  auto runtime =
      uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 2, .contraction_pack_bytes = 1024 * 1024});
  auto host = matrix(12, 4, false);
  auto a = to_device(host, runtime.device_resources(0));
  auto c = to_device(host, runtime.device_resources(0));
  using Traits = uni20::detail::PairwiseContractionTraits<decltype(a), decltype(a), 2>;
  auto bindings = bindings_for<Traits>(a, a, c);
  ASSERT_EQ(bindings.size(), 384u);
  constexpr auto perm = uni20::detail::make_pairwise_output_dense_permutation<Traits>();
  EXPECT_FALSE((packing::try_contract<Traits, perm>(c, a, a, bindings)));
  check(host, to_host(c));
  contract_adjacent<2>(c, a, a);
  check(contract_adjacent<2>(host, host), to_host(c));
}
} // namespace
