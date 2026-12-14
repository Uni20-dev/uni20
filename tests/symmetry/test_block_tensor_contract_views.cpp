#include "block_tensor_test_indices.hpp"

#include <uni20/async/tbb_scheduler.hpp>
#include <uni20/symmetry/block_tensor_contract.hpp>
#include <uni20/symmetry/block_tensor_permute.hpp>
#include <uni20/symmetry/block_tensor_repartition.hpp>

#include <gtest/gtest.h>

namespace
{
using namespace uni20;
using namespace uni20::symmetry;

template <class Tensor> void fill_blocks(Tensor& tensor, double next)
{
  for (auto key : tensor.stored_keys())
  {
    auto block = tensor.block(key);
    test::for_each_block_index(block, [&](auto... i) { block[i...] = ++next; });
  }
}

// Read every logical coordinate through the view and put it in an independent, contiguous block.
template <class View> auto materialized(View const& view)
{
  using Owner =
      BlockTensor<double, typename View::codomain_type, typename View::domain_type, PackedSparseBlockStorage<>>;
  auto keys = view.stored_keys();
  Owner result(uninitialized, view.symmetry(), view.codomain(), view.domain(), {keys.begin(), keys.end()});
  for (auto key : keys)
  {
    auto source = view.block(key);
    auto target = result.block(key);
    test::for_each_block_index(target, [&](auto... i) { target[i...] = source[i...]; });
  }
  return result;
}

void expect_same_blocks(auto const& actual, auto const& reference)
{
  ASSERT_EQ(actual.codomain(), reference.codomain());
  ASSERT_EQ(actual.domain(), reference.domain());
  ASSERT_FALSE(reference.stored_keys().empty());
  ASSERT_TRUE(std::ranges::equal(actual.stored_keys(), reference.stored_keys()));
  for (auto key : reference.stored_keys())
  {
    auto a = actual.block(key);
    auto r = reference.block(key);
    ASSERT_EQ(a.extents(), r.extents());
    test::for_each_block_index(r, [&](auto... i) { EXPECT_EQ((a[i...]), (r[i...])); });
  }
}

template <class Storage> class BlockViewContract : public ::testing::Test {
  protected:
    Symmetry sym{"N:U(1)"};
    BlockSpace leg{sym, {{QNum::identity(sym), 2}, {make_qnum(sym, {{"N", 1}}), 3}}, "leg"};
    using Tree = BlockTensor<double, Codomain<BlockSpace>, Domain<BlockSpace, BlockSpace>, Storage>;
    using Fork = BlockTensor<double, Codomain<BlockSpace, BlockSpace>, Domain<BlockSpace>, Storage>;
    Tree tree{
        sym, Codomain{leg}, Domain{leg, leg}, {BlockKey<3>{{0, 0, 0}}, BlockKey<3>{{1, 0, 1}}, BlockKey<3>{{1, 1, 0}}}};
    Fork fork{
        sym, Codomain{leg, leg}, Domain{leg}, {BlockKey<3>{{0, 0, 0}}, BlockKey<3>{{0, 1, 1}}, BlockKey<3>{{1, 0, 1}}}};

    void SetUp() override
    {
      fill_blocks(tree, 0);
      fill_blocks(fork, 5);
    }
};
using StorageTypes = ::testing::Types<PackedSparseBlockStorage<>, SeparateSparseBlockStorage<>>;
TYPED_TEST_SUITE(BlockViewContract, StorageTypes);

TYPED_TEST(BlockViewContract, StridedPermutationsOnEitherOrBothOperands)
{
  auto left = permute<0, 2, 1>(this->tree);
  auto right = permute<1, 0, 2>(this->fork);
  auto source = this->tree.block(BlockKey<3>{{1, 0, 1}}).mdspan();
  auto mapped = left.block(BlockKey<3>{{1, 1, 0}}).mdspan();
  EXPECT_EQ(mapped.data_handle(), source.data_handle());
  EXPECT_EQ(mapped.stride(2), source.stride(1));
  ASSERT_NE(mapped.stride(2), source.stride(2));

  EXPECT_EQ(right.block(BlockKey<3>{{1, 0, 1}}).mdspan().data_handle(),
            this->fork.block(BlockKey<3>{{0, 1, 1}}).mdspan().data_handle());

  auto l = materialized(left);
  auto r = materialized(right);
  auto expected = contract<2, 0>(l, r);
  expect_same_blocks(contract<2, 0>(left, r), expected);
  expect_same_blocks(contract<2, 0>(l, right), expected);
  auto fixed = contract<2, 0>(left, right);
  expect_same_blocks(fixed, expected);
  fill_blocks(fixed, -20);
  contract<2, 0>(fixed, left, right);
  expect_same_blocks(fixed, expected);
}

TYPED_TEST(BlockViewContract, ContractsBothEndsOfCodomainAndDomainBends)
{
  auto check = [](auto const& left, auto const& right) {
    auto expected = contract<2, 0>(materialized(left), materialized(right));
    expect_same_blocks(contract<2, 0>(left, right), expected);
  };
  check(repartition<MorphismSide::Codomain, BoundaryEnd::Left>(this->fork),
        repartition<MorphismSide::Domain, BoundaryEnd::Right>(this->tree));
  check(repartition<MorphismSide::Codomain, BoundaryEnd::Right>(this->fork),
        repartition<MorphismSide::Domain, BoundaryEnd::Left>(this->tree));
  check(permute<0, 2, 1>(repartition<MorphismSide::Codomain, BoundaryEnd::Left>(this->fork)),
        repartition<MorphismSide::Domain, BoundaryEnd::Left>(this->tree));
}

TYPED_TEST(BlockViewContract, HotrgGramContractsTwoBendPermuteBendViews)
{
  auto leg = this->leg;
  auto d = dual(leg);
  using Upper = BlockTensor<double, decltype(Codomain{leg, d}), decltype(Domain{leg, d}), TypeParam>;
  using Lower = BlockTensor<double, decltype(Codomain{leg, leg}), decltype(Domain{leg, leg}), TypeParam>;
  Upper upper(this->sym, Codomain{leg, d}, Domain{leg, d},
              {BlockKey<4>{{0, 0, 0, 0}}, BlockKey<4>{{0, 1, 0, 1}}, BlockKey<4>{{1, 1, 1, 1}}});
  Lower lower(this->sym, Codomain{leg, leg}, Domain{leg, leg},
              {BlockKey<4>{{0, 0, 0, 0}}, BlockKey<4>{{1, 0, 1, 0}}, BlockKey<4>{{1, 1, 1, 1}}});
  fill_blocks(upper, 1);
  fill_blocks(lower, 11);

  auto bend = [](auto const& tensor) {
    auto first = repartition<MorphismSide::Codomain, BoundaryEnd::Right>(tensor);
    return repartition<MorphismSide::Domain, BoundaryEnd::Right>(permute<0, 3, 2, 1>(first));
  };
  auto a = bend(upper);
  auto b = bend(lower);
  EXPECT_EQ(a.block(BlockKey<4>{{0, 0, 1, 1}}).mdspan().data_handle(),
            upper.block(BlockKey<4>{{0, 1, 0, 1}}).mdspan().data_handle());
  auto expected = contract_adjacent<2>(materialized(a), materialized(b));
  async::TbbScheduler scheduler{2};
  async::ScopedScheduler scoped(&scheduler);
  auto result = contract_adjacent<2, ParallelSeparateSparseBlockStorage<>>(a, b);
  expect_same_blocks(result, expected);
  fill_blocks(result, -30);
  contract_adjacent<2>(result, a, b);
  expect_same_blocks(result, expected);
}

TEST(BlockViewContractGroups, ReusesInputBlocksAndScattersEachOutputOnce)
{
  Symmetry sym{"N:U(1)"};
  auto q = QNum::identity(sym);
  LocalSpace states(sym, {q, q}, "state");
  BlockSpace x(sym, {{q, 2}}, "x"), y(sym, {{q, 3}}, "y"), z(sym, {{q, 4}}, "z"), w(sym, {{q, 2}}, "w");
  BlockSpace k(sym, {{q, 3}}, "k"), h(sym, {{q, 2}}, "h");
  using Left =
      BlockTensor<double, decltype(Codomain{states, x}), decltype(Domain{k, y, h, states}), PackedSparseBlockStorage<>>;
  using Right =
      BlockTensor<double, decltype(Codomain{k, z, h, states}), decltype(Domain{w, states}), PackedSparseBlockStorage<>>;
  using Key = BlockKey<6>;
  Left a(sym, Codomain{states, x}, Domain{k, y, h, states},
         {Key{}, Key{{0, 0, 0, 0, 0, 1}}, Key{{1, 0, 0, 0, 0, 0}}, Key{{1, 0, 0, 0, 0, 1}}});
  Right b(sym, Codomain{k, z, h, states}, Domain{w, states},
          {Key{}, Key{{0, 0, 0, 0, 0, 1}}, Key{{0, 0, 0, 1, 0, 0}}, Key{{0, 0, 0, 1, 0, 1}}});
  fill_blocks(a, -60);
  fill_blocks(b, -130);
  auto left = permute<0, 1, 3, 2, 4, 5>(a);
  auto right = permute<0, 2, 3, 1, 4, 5>(b);

  // Eight products read four blocks on each side. The canonical result
  // interleaves the free dense axes as x,z,y,w, so every group needs a scatter.
  auto result = contract_adjacent<3>(left, right);
  ASSERT_EQ(result.stored_block_count(), 4u);
  fill_blocks(result, 123);
  {
#if UNI20_BACKEND_BLAS && UNI20_ENABLE_DISPATCH_DIAGNOSTICS
    namespace diag = uni20::linalg::dispatch_diagnostics;
    std::vector<diag::event> events;
    diag::scoped_sink capture([&](auto const& e) { events.push_back(e); });
#endif
    contract_adjacent<3>(result, left, right);
#if UNI20_BACKEND_BLAS && UNI20_ENABLE_DISPATCH_DIAGNOSTICS
    EXPECT_EQ(std::ranges::count(events, "copy", &diag::event::operation), 4 + 4 + 4);
    EXPECT_EQ(std::ranges::count(events, "gemm", &diag::event::operation), 8);
#endif
  }
  for (auto key : result.stored_keys())
  {
    auto out = result.block(key);
    test::for_each_block_index(out, [&](auto i, auto j, auto u, auto v) {
      double expected = 0;
      for (std::size_t s = 0; s < 2; ++s)
      {
        auto l = a.block(Key{{key.coordinate(0), 0, 0, 0, 0, s}});
        auto r = b.block(Key{{0, 0, 0, s, 0, key.coordinate(5)}});
        for (int p = 0; p < 3; ++p)
          for (int t = 0; t < 2; ++t)
            expected += l[i, p, u, t] * r[p, j, t, v];
      }
      EXPECT_EQ((out[i, j, u, v]), expected);
    });
  }

  async::TbbScheduler scheduler{2};
  async::ScopedScheduler scoped(&scheduler);
  auto parallel = contract_adjacent<3, ParallelSeparateSparseBlockStorage<>>(left, right);
  expect_same_blocks(parallel, result);
}
} // namespace
