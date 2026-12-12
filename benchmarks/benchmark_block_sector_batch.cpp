#include <uni20/async/async.hpp>
#include <uni20/async/tbb_scheduler.hpp>
#include <uni20/symmetry/block_tensor_contract.hpp>
#include <uni20/symmetry/block_tensor_permute.hpp>
#include <uni20/tensor/copy_into.hpp>
#include <uni20/tensor/transform.hpp>

#include <benchmark/benchmark.h>

#include <array>
#include <vector>

namespace
{
using namespace uni20;
using namespace uni20::symmetry;

void PermutedBlockSectors(benchmark::State& state)
{
  auto const count = static_cast<std::size_t>(state.range(0));
  auto const dim = static_cast<std::size_t>(state.range(1));
  auto const products = static_cast<std::size_t>(state.range(2));
  Symmetry sym{"N:U(1)"};
  using Left = BlockTensor<double, Codomain<BlockSpace>, Domain<BlockSpace, BlockSpace>, PackedSparseBlockStorage<>>;
  using Right = BlockTensor<double, Codomain<BlockSpace>, Domain<BlockSpace>, PackedSparseBlockStorage<>>;
  std::vector<BlockSector> sectors;
  std::vector<Left::key_type> left_keys;
  std::vector<Right::key_type> right_keys;
  for (std::size_t i = 0; i < count; ++i)
  {
    sectors.push_back({.q = make_qnum(sym, {{"N", static_cast<int>(i)}}), .dim = dim});
    left_keys.emplace_back(std::array<std::size_t, 3>{i, i, 0});
    right_keys.emplace_back(std::array<std::size_t, 2>{i, i});
  }
  BlockSpace charged(sym, sectors, "charged"), neutral(sym, {{QNum::identity(sym), products}}, "neutral");
  Left a(sym, Codomain{charged}, Domain{charged, neutral}, left_keys);
  Right b(sym, Codomain{charged}, Domain{charged}, right_keys);
  for (std::size_t i = 0; i < count; ++i)
  {
    fill(a.block_by_ordinal(i), 0.5);
    fill(b.block_by_ordinal(i), 0.25);
  }
  auto left = permute<0, 2, 1>(a);
  async::TbbScheduler scheduler{static_cast<int>(state.range(3))};
  async::ScopedScheduler scoped(&scheduler);
  auto out = contract<2, 0, ParallelPackedSparseBlockStorage<>>(left, b);
  if (out.stored_block_count() != count || out.block_by_ordinal(count - 1)[0, 0, 0] != 0.125 * dim)
  {
    state.SkipWithError("incorrect sector contraction");
    return;
  }
  for (auto _ : state)
    contract<2, 0>(out, left, b);
}

// Each sector submits one batch of products sharing B, with interleaved output.
BENCHMARK(PermutedBlockSectors)
    ->ArgNames({"sectors", "dim", "products", "participants"})
    ->Args({32, 8, 8, 4})
    ->Args({16, 127, 32, 1})
    ->Args({16, 128, 8, 1})
    ->Args({16, 128, 32, 4})
    ->Args({1, 128, 128, 1})
    ->Args({8, 192, 16, 1})
    ->Args({16, 256, 2, 1})
    ->Args({16, 256, 8, 4})
    ->Args({8, 256, 16, 1})
    ->Args({2, 256, 256, 1})
    ->Args({16, 320, 2, 1})
    ->Args({16, 320, 8, 4})
    ->Args({4, 320, 32, 1})
    ->Args({8, 384, 8, 4})
    ->Args({4, 384, 16, 1})
    ->Args({2, 384, 64, 1})
    ->Args({4, 448, 16, 1})
    ->Args({2, 512, 8, 1})
    ->UseRealTime();
} // namespace
