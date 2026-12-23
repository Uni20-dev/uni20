#include "block_tensor_test_indices.hpp"
#include <gtest/gtest.h>
#include <uni20/symmetry/block_tensor_adjoint.hpp>
#include <uni20/symmetry/block_tensor_contract.hpp>
#include <uni20/symmetry/block_tensor_linear.hpp>
#include <uni20/symmetry/block_tensor_pairs.hpp>
#include <uni20/symmetry/block_tensor_permute.hpp>
#include <uni20/symmetry/block_tensor_repartition.hpp>
#include <uni20/symmetry/block_tensor_transfer.hpp>
#include <uni20/symmetry/u1.hpp>

namespace
{
using namespace uni20;

template <class T>
concept HasTensorProduct = requires(T const& s) { tensor_product(s, s); };
template <class T>
concept HasTwoPairs = requires(T const& s) { contract_pairs<AxisPair{0, 2}, AxisPair{2, 0}>(s, s); };
template <class Leaf>
using RankThree =
    BlockTensor<double, Codomain<BlockSpace, BlockSpace>, Domain<BlockSpace>, PackedDiagonalBlockStorage<Leaf>>;
static_assert(HasTensorProduct<RankThree<HostStorage>> && HasTwoPairs<RankThree<HostStorage>>);
static_assert(!HasTensorProduct<RankThree<CudaStorage>> && !HasTwoPairs<RankThree<CudaStorage>>);

void expect_equal(auto const& device, auto const& reference)
{
  auto const actual = to_host(device);
  EXPECT_EQ(actual.codomain(), reference.codomain());
  EXPECT_EQ(actual.domain(), reference.domain());
  ASSERT_TRUE(std::ranges::equal(actual.stored_keys(), reference.stored_keys()));
  for (auto key : reference.stored_keys())
  {
    auto a = actual.block(key);
    auto b = reference.block(key);
    ASSERT_EQ(a.extents(), b.extents());
    test::for_each_block_index(a, [&](auto... i) { EXPECT_EQ((a[i...]), (b[i...])); });
  }
}

// Fill first so copying a compressed diagonal must overwrite every structural zero.
template <class View> auto expand(View const& view)
{
  using T = typename View::value_type;
  using Storage = PackedSparseBlockStorage<typename View::storage_policy::leaf_storage_policy>;
  using Dense = BlockTensor<T, typename View::codomain_type, typename View::domain_type, Storage>;
  auto keys = view.stored_keys();
  auto allocate = [&](auto&... context) {
    return Dense(view.symmetry(), view.codomain(), view.domain(), {keys.begin(), keys.end()}, context...);
  };
  auto out = [&] {
    if constexpr (ImmediateBlockTensorView<View>)
      return allocate();
    else
      return allocate(view.allocation_context());
  }();
  for (auto key : keys)
    fill(out.block(key), T{17});
  copy(out, view);
  return out;
}

template <class T> class CudaDiagonalMap : public ::testing::Test {};
using Scalars = ::testing::Types<double, cdouble>;
TYPED_TEST_SUITE(CudaDiagonalMap, Scalars);

TYPED_TEST(CudaDiagonalMap, LinearOperationsViewsAndProductsMatchHost)
{
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || !count) GTEST_SKIP() << "CUDA device unavailable";
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(count - 1), .stream_count = 2});
  symmetry::Symmetry sym{"N:U(1)"};
  auto zero = symmetry::QNum::identity(sym);
  auto one = symmetry::make_qnum(sym, {{"N", 1}});
  BlockSpace rows(sym, {{zero, 3}, {one, 1}}, "rows");
  BlockSpace cols(sym, {{zero, 2}, {one, 4}}, "cols");
  using Diagonal = BlockTensor<TypeParam, Codomain<BlockSpace>, Domain<BlockSpace>, PackedDiagonalBlockStorage<>>;
  using Key = BlockKey<2>;
  auto check = [&](BlockSpace const& domain, std::vector<Key> keys) {
    Diagonal host(sym, Codomain{rows}, Domain{domain}, keys);
    int next = 0;
    for (auto key : host.stored_keys())
      for (auto& value : host.diagonal_values(key))
      {
        value = TypeParam(++next);
        if constexpr (Complex<TypeParam>) value.imag(1. - 2. * next);
      }
    auto s = to_device(host, resources);
    EXPECT_NEAR(norm(s)[], norm(host)[], 1e-12);
    EXPECT_EQ(inner_product(s, s)[], inner_product(host, host)[]);
    auto sum = add(s, s);
    EXPECT_EQ(&sum.allocation_context(), &resources);
    expect_equal(sum, add(host, host));
    if (!keys.empty())
    {
      Diagonal subset(sym, Codomain{rows}, Domain{domain}, {keys.back()});
      subset.diagonal_values(keys.back())[0] = 5;
      auto part = to_device(subset, resources);
      expect_equal(add(part, s), add(subset, host));
      EXPECT_EQ(inner_product(s, part)[], inner_product(host, subset)[]);
      axpy(sum, 2., part);
      auto expected = add(host, host);
      axpy(expected, 2., subset);
      expect_equal(sum, expected);
    }

    auto dense = expand(s);
    expect_equal(dense, host);
    EXPECT_EQ(inner_product(dense, s)[], inner_product(host, host)[]);
    axpy(dense, 1., s);
    expect_equal(dense, add(host, host));
    add(dense, s, s);
    expect_equal(dense, add(host, host));

    auto dagger = adjoint(s);
    expect_equal(expand(dagger), adjoint(host));
    expect_equal(expand(transpose(s)), transpose(host));
    auto bend = [](auto& a) { return repartition<MorphismSide::Codomain, BoundaryEnd::Right>(a); };
    expect_equal(expand(bend(s)), bend(host));
    expect_equal(expand(permute<1, 0>(bend(s))), permute<1, 0>(bend(host)));
    expect_equal(contract(dagger, expand(s)), contract(adjoint(host), expand(host)));
    expect_equal(tensor_product(s, dagger), tensor_product(host, adjoint(host)));
    expect_equal(contract_pairs<AxisPair{0, 1}, AxisPair{1, 0}>(s, dagger),
                 contract_pairs<AxisPair{0, 1}, AxisPair{1, 0}>(host, adjoint(host)));
    expect_equal(contract(dagger, s), contract(adjoint(host), host));
    expect_equal(contract(s, dagger), contract(host, adjoint(host)));
    if (domain == rows)
    {
      auto product = contract(s, s);
      static_assert(std::same_as<typename decltype(product)::storage_policy, PackedSparseBlockStorage<CudaStorage>>);
      expect_equal(product, contract(host, host));
      for (auto key : product.stored_keys())
        fill(product.block(key), TypeParam{17});
      contract(product, s, s);
      expect_equal(product, contract(host, host));
    }
    scale(s, 2.);
    scale(host, 2.);
    expect_equal(s, host);
    axpy(s, 2., s);
    axpy(host, 2., host);
    expect_equal(s, host);
  };
  check(rows, {Key{{0, 0}}, Key{{1, 1}}});
  check(cols, {Key{{0, 0}}, Key{{1, 1}}});
  check(rows, {});
}
} // namespace
