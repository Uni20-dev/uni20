#include <uni20/async/debug_scheduler.hpp>
#include <uni20/async/tbb_scheduler.hpp>
#include <uni20/symmetry/block_tensor_contract.hpp>
#include <uni20/symmetry/block_tensor_eigh.hpp>
#include <uni20/symmetry/block_tensor_svd.hpp>
#include <uni20/symmetry/block_tensor_trace.hpp>
#include <uni20/tensor/transform.hpp>

#include "block_tensor_test_indices.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <utility>
#include <vector>

using namespace uni20;
using namespace uni20::symmetry;

TEST(BlockTensorTbbTest, ParallelSeparateStorageContractsIndependentOutputBlocks)
{
  Symmetry const symmetry{"N:U(1)"};
  auto const q0 = QNum::identity(symmetry);
  auto const q1 = make_qnum(symmetry, {{"N", 1}});
  BlockSpace const external(symmetry, {{q0, 1}, {q1, 1}}, "external");
  LocalSpace const bond(symmetry, {q0, q0, q1, q1}, "bond");
  using InputStorage = SeparateSparseBlockStorage<>;
  using OutputStorage = ParallelSeparateSparseBlockStorage<>;
  using Left = BlockTensor<double, Codomain<BlockSpace>, Domain<LocalSpace>, InputStorage>;
  using Right = BlockTensor<double, Codomain<LocalSpace>, Domain<BlockSpace>, InputStorage>;
  typename Left::key_type const left_key00{{0, 0}};
  typename Left::key_type const left_key01{{0, 1}};
  typename Left::key_type const left_key12{{1, 2}};
  typename Left::key_type const left_key13{{1, 3}};
  typename Right::key_type const right_key00{{0, 0}};
  typename Right::key_type const right_key10{{1, 0}};
  typename Right::key_type const right_key21{{2, 1}};
  typename Right::key_type const right_key31{{3, 1}};
  Left left(symmetry, Codomain{external}, Domain{bond}, {left_key00, left_key01, left_key12, left_key13});
  Right right(symmetry, Codomain{bond}, Domain{external}, {right_key00, right_key10, right_key21, right_key31});

  left.block(left_key00)[0] = 2.0;
  left.block(left_key01)[0] = 3.0;
  left.block(left_key12)[0] = 5.0;
  left.block(left_key13)[0] = 7.0;
  right.block(right_key00)[0] = 11.0;
  right.block(right_key10)[0] = 13.0;
  right.block(right_key21)[0] = 17.0;
  right.block(right_key31)[0] = 19.0;

  async::TbbScheduler scheduler{4};
  async::ScopedScheduler scoped(&scheduler);
  auto result = contract<1, 0, OutputStorage>(left, right);
  static_assert(std::same_as<typename decltype(result)::storage_policy, OutputStorage>);

  EXPECT_DOUBLE_EQ((result.block(typename decltype(result)::key_type{{0, 0}})[0, 0]), 61.0);
  EXPECT_DOUBLE_EQ((result.block(typename decltype(result)::key_type{{1, 1}})[0, 0]), 218.0);
}

TEST(BlockTensorTbbTest, ParallelStorageTracesIndependentOutputBlocks)
{
  Symmetry const symmetry{"N:U(1)"};
  auto const q0 = QNum::identity(symmetry);
  auto const q1 = make_qnum(symmetry, {{"N", 1}});
  BlockSpace const external(symmetry, {{q0, 2}, {q1, 3}}, "external");
  BlockSpace const joined(symmetry, {{q0, 2}, {q1, 2}}, "joined");
  using InputStorage = SeparateSparseBlockStorage<>;
  using OutputStorage = ParallelSeparateSparseBlockStorage<>;
  using Tensor = BlockTensor<double, Codomain<BlockSpace, BlockSpace>, Domain<BlockSpace, BlockSpace>, InputStorage>;
  using Key = typename Tensor::key_type;
  // Each of the two result blocks receives a contribution from both sectors of the joined leg.
  Tensor tensor(symmetry, Codomain{external, joined}, Domain{external, joined},
                {Key{{0, 0, 0, 0}}, Key{{0, 1, 0, 1}}, Key{{1, 0, 1, 0}}, Key{{1, 1, 1, 1}}});
  double next = 0;
  for (auto const& key : tensor.stored_keys())
  {
    auto block = tensor.block(key);
    test::for_each_block_index(block, [&](auto... index) { block[index...] = ++next; });
  }

  auto const serial = trace<BoundaryEnd::Right>(tensor);
  async::TbbScheduler scheduler{4};
  async::ScopedScheduler scoped(&scheduler);
  auto const parallel = trace<BoundaryEnd::Right, OutputStorage>(tensor);
  static_assert(std::same_as<typename decltype(parallel)::storage_policy, OutputStorage>);

  ASSERT_EQ(parallel.stored_block_count(), 2U);
  ASSERT_TRUE(std::ranges::equal(parallel.stored_keys(), serial.stored_keys()));
  for (auto const& key : serial.stored_keys())
  {
    auto const expected = serial.block(key);
    auto const actual = parallel.block(key);
    test::for_each_block_index(expected,
                               [&](auto... index) { EXPECT_DOUBLE_EQ((actual[index...]), (expected[index...])); });
  }
}

TEST(BlockTensorTbbTest, ParallelPackedStorageFactorizesIndependentChargeSectors)
{
  Symmetry const symmetry{"N:U(1)"};
  std::vector<BlockSector> sectors;
  for (int charge = 0; charge < 8; ++charge)
    sectors.push_back({.q = make_qnum(symmetry, {{"N", charge}}), .dim = 24});
  BlockSpace const input(symmetry, sectors, "input");
  BlockSpace const output(symmetry, sectors, "output");

  using Storage = ParallelPackedSparseBlockStorage<>;
  using Matrix = BlockTensor<double, Codomain<BlockSpace>, Domain<BlockSpace>, Storage>;
  using Key = typename Matrix::key_type;
  std::vector<Key> keys;
  for (std::size_t sector = 0; sector < sectors.size(); ++sector)
    keys.emplace_back(std::array<std::size_t, 2>{sector, sector});
  Matrix matrix(symmetry, Codomain{input}, Domain{output}, std::move(keys));
  for (std::size_t sector = 0; sector < sectors.size(); ++sector)
  {
    auto block = matrix.block(Key{{sector, sector}});
    uni20::fill(block, 0.0);
    for (uni20::index_type index = 0; index < block.extent(0); ++index)
      block[index, index] = static_cast<double>(sector + 1);
  }

  async::TbbScheduler scheduler{4};
  async::ScopedScheduler scoped(&scheduler);
  auto decomposition = block_svd(matrix);

  ASSERT_EQ(decomposition.sectors().size(), sectors.size());
  ASSERT_EQ(decomposition.spectrum().size(), sectors.size() * 24);
  EXPECT_DOUBLE_EQ(decomposition.spectrum().front().singular_value, 8.0);
  EXPECT_EQ(decomposition.sectors().front().charge, sectors.front().q);
  EXPECT_EQ(decomposition.sectors().back().charge, sectors.back().q);
}

TEST(BlockTensorTbbTest, SelectedEighUsesTheLowerTriangleAndPreservesSectorOrder)
{
  Symmetry const symmetry{"N:U(1)"};
  auto const q0 = QNum::identity(symmetry);
  auto const q1 = make_qnum(symmetry, {{"N", 1}});
  BlockSpace const space(symmetry, {{q0, 2}, {q1, 3}});
  using Matrix = BlockTensor<double, Codomain<BlockSpace>, Domain<BlockSpace>, ParallelPackedSparseBlockStorage<>>;
  using Key = Matrix::key_type;
  Matrix matrix(symmetry, Codomain{space}, Domain{space}, {Key{{0, 0}}, Key{{1, 1}}});
  // Only the lower triangle is populated. The larger sector is scheduled first.
  matrix.block_by_ordinal(0)[1, 0] = 2.0;
  matrix.block_by_ordinal(1)[2, 1] = 3.0;

  async::TbbScheduler scheduler{4};
  async::ScopedScheduler scoped(&scheduler);
  auto const result = block_eigh(matrix, {.leading = 1, .triangle = linalg::MatrixTriangle::Lower});
  ASSERT_EQ(result.sectors().size(), 2u);
  EXPECT_EQ(result.sectors()[0].charge, q0);
  EXPECT_EQ(result.sectors()[1].charge, q1);
  ASSERT_EQ(result.spectrum().size(), 2u);
  EXPECT_EQ(result.spectrum()[0].id.sector, q1);
  EXPECT_DOUBLE_EQ(result.spectrum()[0].eigenvalue, 3.0);
  EXPECT_EQ(result.spectrum()[1].id.sector, q0);
  EXPECT_DOUBLE_EQ(result.spectrum()[1].eigenvalue, 2.0);
}

#if UNI20_BACKEND_BLAS
TEST(BlockTensorTbbTest, LargeSectorUsesTilesWithSerialAndParallelStorage)
{
  Symmetry const sym{"N:U(1)"};
  std::vector<BlockSector> sectors;
  std::vector<BlockKey<2>> keys;
  for (std::size_t d : {320, 3, 5, 7})
  {
    auto const i = sectors.size();
    sectors.push_back({.q = make_qnum(sym, {{"N", int(i)}}), .dim = d});
    keys.emplace_back(std::array{i, i});
  }
  BlockSpace const bond(sym, sectors, "bond");
  using Matrix = BlockTensor<double, Codomain<BlockSpace>, Domain<BlockSpace>, PackedSparseBlockStorage<>>;
  Matrix a(sym, Codomain{bond}, Domain{bond}, keys), b(sym, Codomain{bond}, Domain{bond}, keys);
  for (auto key : keys)
  {
    auto u = a.block(key);
    auto v = b.block(key);
    for (index_type i = 0; i < u.extent(0); ++i)
      for (index_type j = 0; j < u.extent(1); ++j)
      {
        u[i, j] = i + 1;
        v[i, j] = j + 1;
      }
  }

  auto check = [&]<class Storage>() {
    auto const product = contract<Storage>(a, b);
    ASSERT_EQ(product.stored_block_count(), keys.size());
    for (auto key : keys)
    {
      auto const block = product.block(key);
      auto const n = block.extent(0);
      for (index_type i = 0; i < n; ++i)
        for (index_type j = 0; j < n; ++j)
          ASSERT_EQ((block[i, j]), n * (i + 1) * (j + 1));
    }
  };

  // Record the outer block batch and its nested GEMM separately. Only
  // the 320-by-320 block should submit a tile batch.
  struct Scheduler : async::DebugScheduler
  {
      std::size_t batch_concurrency() const override { return 8; }
      std::vector<std::size_t> sizes;
      void execute_batch_impl(async::LightweightTaskBatch const& batch) override
      {
        EXPECT_EQ(batch.isolation(), async::BatchIsolation::isolated);
        sizes.push_back(batch.size());
        for (std::size_t i = 0; i < batch.size(); ++i)
          batch(i);
      }
  } recording;
  {
    async::ScopedScheduler installed(&recording);
    check.template operator()<PackedSparseBlockStorage<>>();
    EXPECT_EQ(recording.sizes, std::vector<std::size_t>{9});
    recording.sizes.clear();
    check.template operator()<ParallelPackedSparseBlockStorage<>>();
    EXPECT_EQ(recording.sizes, (std::vector<std::size_t>{4, 9}));
  }
  async::TbbScheduler scheduler(8);
  async::ScopedScheduler installed(&scheduler);
  check.template operator()<PackedSparseBlockStorage<>>();
  check.template operator()<ParallelPackedSparseBlockStorage<>>();
}
#endif
