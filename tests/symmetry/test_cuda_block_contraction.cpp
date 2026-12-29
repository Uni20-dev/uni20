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

template <class Left, class Right, class Output> auto bindings_for(Left const& a, Right const& b, Output const& c)
{
  using Traits = uni20::detail::PairwiseContractionTraits<Left, Right, 2>;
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
  auto const bindings = bindings_for(h, a, c);
  auto const plan = packing::make_plan<Traits>(bindings, h, a, elements);
  ASSERT_EQ(plan.groups.size(), 2u);
  EXPECT_EQ(plan.products.size(), 2u);
  EXPECT_EQ(plan.peak, elements);
  EXPECT_TRUE(plan.groups.front().holes);
  EXPECT_FALSE(plan.groups.back().holes);
  EXPECT_TRUE(packing::make_plan<Traits>(bindings, h, a, elements - 1).groups.empty());
  EXPECT_EQ(packing::make_plan<Traits>(bindings, h, a, 2 * elements).groups.size(), 1u);
  // Exercise admission explicitly. An ordinary contraction would give
  // the same numbers if a change accidentally disabled this path.
  constexpr auto perm = uni20::detail::make_pairwise_output_dense_permutation<Traits>();
  ASSERT_TRUE((packing::try_contract<Traits, perm>(c, h, a, bindings)));
  check(expected, to_host(c));
}

TEST_F(CudaBlockContraction, RepeatedProductsHaveIdenticalBits)
{
  auto runtime =
      uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 3, .contraction_pack_bytes = 8192});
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
  auto bindings = bindings_for(a, a, c);
  ASSERT_EQ(bindings.size(), 384u);
  constexpr auto perm = uni20::detail::make_pairwise_output_dense_permutation<Traits>();
  EXPECT_FALSE((packing::try_contract<Traits, perm>(c, a, a, bindings)));
  check(host, to_host(c));
  contract_adjacent<2>(c, a, a);
  check(contract_adjacent<2>(host, host), to_host(c));
}
} // namespace
