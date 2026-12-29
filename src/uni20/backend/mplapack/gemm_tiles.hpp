#pragma once

#include <cstddef>
#include <functional>

namespace uni20::mplapack
{
/// \brief Compute an output rectangle given its row, column, height and width.
/// \details The call borrows the converted matrices and retains the full inner dimension.
using GemmTile = std::function<void(std::size_t, std::size_t, std::size_t, std::size_t)>;

/// \brief Cover an m by n output with disjoint tiles and join every call before returning or throwing.
using GemmTileRunner = void (*)(std::size_t m, std::size_t n, GemmTile const& call);
} // namespace uni20::mplapack
