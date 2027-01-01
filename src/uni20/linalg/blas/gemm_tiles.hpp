#pragma once

#include <uni20/backend/mplapack/gemm_tiles.hpp>
#include <uni20/config.hpp>

namespace uni20::linalg::blas::detail
{
inline constexpr double extended_gemm_threshold = 32 * 1024;

void execute_extended_gemm(std::size_t m, std::size_t n, mplapack::GemmTile const& call);

#if UNI20_HAS_MPREAL
// Preserve the caller's MPFR exponent range while executing each tile.
void execute_mpfr_product(std::size_t m, std::size_t n, mplapack::GemmTile const& call);
#endif

// Return false to retain the ordinary loop, including per-product tiling.
bool try_extended_batch(std::size_t count, double entry_work, bool runtime_precision,
                        std::function<void(std::size_t)> const& product);

// Keep the small-block path free of callback construction and scheduler lookups.
inline mplapack::GemmTileRunner extended_gemm_runner(std::size_t m, std::size_t n, std::size_t k)
{
  return static_cast<double>(m) * n * k >= extended_gemm_threshold ? execute_extended_gemm : nullptr;
}
} // namespace uni20::linalg::blas::detail
