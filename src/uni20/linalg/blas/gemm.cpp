#include "gemm_tiles.hpp"
#include <uni20/config.hpp>
#if UNI20_BACKEND_BLAS
#include "gemm.hpp"
#endif

#include <uni20/async/debug_scheduler.hpp>
#if UNI20_HAS_MPREAL
#include <uni20/core/detail/mpfr_exponent_range.hpp>
#endif

#include <algorithm>
#include <numeric>

namespace uni20::linalg::blas::detail
{
namespace
{
#if UNI20_BACKEND_BLAS
// Aim for 128 until there are five independent slices, then grow the
// slices towards 192 to amortize packing on larger matrices.
std::size_t partitions(std::size_t extent)
{
  return std::max(std::clamp<std::size_t>((extent + 64) / 128, 1, 5), (extent + 96) / 192);
}
#endif

// Distribute the remainder over the first slices. This avoids both a thin
// final slice and a product of the full extent with the partition index.
auto slice(std::size_t extent, std::size_t count, std::size_t index)
{
  auto const width = extent / count;
  auto const extra = extent % count;
  return std::pair{index * width + std::min(index, extra), width + (index < extra)};
}

template <class Call> void run_grid(std::size_t m, std::size_t n, std::size_t rows, std::size_t cols, Call const& call)
{
  async::execute_batch(
      rows * cols,
      [&](std::size_t t) {
        auto const [i, height] = slice(m, rows, t % rows);
        auto const [j, width] = slice(n, cols, t / rows);
        call(i, j, height, width);
      },
      async::BatchIsolation::isolated);
}
} // namespace

void execute_extended_gemm(std::size_t m, std::size_t n, mplapack::GemmTile const& call)
{
  auto const participants = async::batch_concurrency();
  if (participants <= 1) return call(0, 0, m, n);

  // Aim for 32 on the short axis. Round the long-axis count to give
  // a multiple of the team size, avoiding a nearly empty last wave.
  constexpr std::size_t width = 32;
  auto rows = std::max<std::size_t>(1, (std::min(m, n) + width / 2) / width);
  auto const multiple = participants / std::gcd(rows, participants);
  auto const length = std::max(m, n);
  auto const target = (length + width / 2) / width;
  auto cols = std::min(length, multiple * std::max<std::size_t>(1, (target + multiple / 2) / multiple));
  if (rows * cols == 1) return call(0, 0, m, n);
  if (m > n) std::swap(rows, cols);
  run_grid(m, n, rows, cols, call);
}

#if UNI20_HAS_MPREAL
void execute_mpfr_product(std::size_t m, std::size_t n, mplapack::GemmTile const& call)
{
  auto const emin = mpfr_get_emin(), emax = mpfr_get_emax();
  execute_extended_gemm(m, n, [&](auto i, auto j, auto rows, auto cols) {
    uni20::detail::ScopedExponentRange range(emin, emax);
    call(i, j, rows, cols);
  });
}
#endif

bool try_extended_batch(std::size_t count, double entry_work, [[maybe_unused]] bool runtime_precision,
                        std::function<void(std::size_t)> const& product)
{
  auto const participants = async::batch_concurrency();
  // For a few large packed products let the caller tile each in turn.
  // Whole entries never wait inside the worker's MPFR environment.
  if (participants <= 1 || (count < participants && entry_work >= extended_gemm_threshold)) return false;
#if UNI20_HAS_MPLAPACK_MPREAL
  if (runtime_precision)
  {
    auto const emin = mpfr_get_emin(), emax = mpfr_get_emax();
    async::execute_batch(
        count,
        [&](std::size_t i) {
          uni20::detail::ScopedExponentRange range(emin, emax);
          product(i);
        },
        async::BatchIsolation::isolated);
    return true;
  }
#endif
  async::execute_batch(count, product, async::BatchIsolation::isolated);
  return true;
}

#if UNI20_BACKEND_BLAS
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

  run_grid(m, n, rows, cols, call);
}
#endif
} // namespace uni20::linalg::blas::detail
