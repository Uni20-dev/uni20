#pragma once

#include <uni20/mdspan/layout_blocked.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace uni20::linalg::detail::cuda_reference
{
// Mapping::offset receives the complete logical coordinate. Only explicitly
// lowered maps cross the launch boundary. None of the state owns host data.
template <class Index, std::size_t Rank, std::size_t Operands, class Mapping> struct CoordinatePlan
{
    using logical_index_type = std::make_unsigned_t<Index>;
    static constexpr std::size_t operand_count = Operands;
    logical_index_type element_count{};
    std::array<Index, Rank> extents{};
    std::array<Mapping, Operands> mappings{};

    UNI20_HOST_DEVICE constexpr auto offsets(logical_index_type linear) const
    {
      std::array<Index, Rank> coord{};
      for (std::size_t axis = Rank; axis > 1; --axis)
      {
        auto extent = static_cast<logical_index_type>(extents[axis - 1]);
        coord[axis - 1] = static_cast<Index>(linear % extent);
        linear /= extent;
      }
      if constexpr (Rank > 0) coord[0] = static_cast<Index>(linear);
      std::array<Index, Operands> result{};
      for (std::size_t i = 0; i < Operands; ++i)
        result[i] = mappings[i].offset(coord, extents);
      return result;
    }
};

template <class I> struct MatrixCoordinateMapping
{
    bool blocked = false;
    // Affine strides or the tile height and width.
    I row{}, column{};
    UNI20_HOST_DEVICE constexpr I offset(std::array<I, 2> const& coord, std::array<I, 2> const& shape) const
    {
      if (blocked) return uni20::detail::blocked_matrix_offset(coord[0], coord[1], shape[0], shape[1], row, column);
      return coord[0] * row + coord[1] * column;
    }
};
template <class I, std::size_t N> using MatrixCoordinatePlan = CoordinatePlan<I, 2, N, MatrixCoordinateMapping<I>>;
} // namespace uni20::linalg::detail::cuda_reference
