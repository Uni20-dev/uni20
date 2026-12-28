#include "gemm.hpp"

#include <uni20/async/debug_scheduler.hpp>

#include <algorithm>

namespace uni20::linalg::blas::detail
{
namespace
{
// Aim for 128 until there are five independent slices, then grow the
// slices towards 192 to amortize packing on larger matrices.
std::size_t partitions(std::size_t extent)
{
  return std::max(std::clamp<std::size_t>((extent + 64) / 128, 1, 5), (extent + 96) / 192);
}

// Distribute the remainder over the first slices. This avoids both a thin
// final slice and a product of the full extent with the partition index.
auto slice(std::size_t extent, std::size_t count, std::size_t index)
{
  auto const width = extent / count;
  auto const extra = extent % count;
  return std::pair{index * width + std::min(index, extra), static_cast<blas_int>(width + (index < extra))};
}
} // namespace

void execute_large_gemm(blas_int m, blas_int n, GemmTileCall const& call)
{
  auto const participants = async::batch_concurrency();
  if (participants <= 1) return call(0, 0, m, n);
  auto rows = partitions(m);
  auto cols = partitions(n);
  if (rows * cols == 1) return call(0, 0, m, n);

  // With a small team and many slices on both axes, one tile per
  // participant saves repeated packing. Split the longer axis first.
  if (participants <= 4 && std::min(rows, cols) > participants)
  {
    rows = participants == 4 ? 2 : 1;
    cols = participants / rows;
    if (m > n) std::swap(rows, cols);
  }

  async::execute_batch(
      rows * cols,
      [&](std::size_t t) {
        auto const [i, height] = slice(m, rows, t % rows);
        auto const [j, width] = slice(n, cols, t / rows);
        call(i, j, height, width);
      },
      async::BatchIsolation::isolated);
}
} // namespace uni20::linalg::blas::detail
