#pragma once

#include <algorithm>
#include <cstddef>

namespace uni20::mplapack::detail
{
// The complete packed dimensions have already passed provider integer checks.
// Offsets stay in size_t even when the provider uses a narrower integer ABI.
template <class Call, class Integer, class S>
void gemm_tile(Call provider, std::size_t i, std::size_t j, std::size_t rows, std::size_t cols, Integer m, Integer k,
               S const& alpha, S* a, S* b, S const& beta, S* c)
{
  auto const ld = std::max<Integer>(1, m);
  auto const ldb = std::max<Integer>(1, k);
  auto const height = static_cast<Integer>(rows);
  auto const width = static_cast<Integer>(cols);
  provider("N", "N", height, width, k, alpha, a + i, ld, b + j * k, ldb, beta, c + i + j * m, ld);
}
} // namespace uni20::mplapack::detail
