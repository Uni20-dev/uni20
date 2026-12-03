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

void PermutedBlockSectors(benchmark::State& state)
{
  constexpr std::size_t count = 32;
  constexpr int dim = 8;
  Symmetry sym{"N:U(1)"};
  using Left = BlockTensor<double, Domain<BlockSpace>, Codomain<BlockSpace, BlockSpace>, PackedSparseBlockStorage<>>;
  using Right = BlockTensor<double, Domain<BlockSpace>, Codomain<BlockSpace>, PackedSparseBlockStorage<>>;
  std::vector<BlockSector> sectors;
  std::vector<Left::key_type> left_keys;
  std::vector<Right::key_type> right_keys;
  for (std::size_t i = 0; i < count; ++i)
  {
    sectors.push_back({.q = make_qnum(sym, {{"N", static_cast<int>(i)}}), .dim = dim});
    left_keys.emplace_back(std::array<std::size_t, 3>{i, i, 0});
    right_keys.emplace_back(std::array<std::size_t, 2>{i, i});
  }
  BlockSpace charged(sym, sectors, "charged"), neutral(sym, {{QNum::identity(sym), dim}}, "neutral");
  Left a(sym, Domain{charged}, Codomain{charged, neutral}, left_keys);
  Right b(sym, Domain{charged}, Codomain{charged}, right_keys);
  for (std::size_t i = 0; i < count; ++i)
  {
    fill(a.block_by_ordinal(i), 0.5);
    fill(b.block_by_ordinal(i), 0.25);
  }
  auto left = permute<0, 2, 1>(a);
  async::TbbScheduler scheduler{4};
  async::ScopedScheduler scoped(&scheduler);
  auto out = contract<2, 0, ParallelPackedSparseBlockStorage<>>(left, b);
  if (out.stored_block_count() != count || out.block_by_ordinal(count - 1)[2, 1, 3] != 1.)
  {
    state.SkipWithError("incorrect sector contraction");
    return;
  }
  for (auto _ : state)
    contract<2, 0>(out, left, b);
}

BENCHMARK(PermutedBlockSectors)->UseRealTime();
} // namespace
