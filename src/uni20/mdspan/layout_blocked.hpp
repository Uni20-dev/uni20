#pragma once

#include <uni20/common/debug_checks.hpp>
#include <uni20/core/compiler_attributes.hpp>
#include <uni20/mdspan/extents.hpp>

#include <algorithm>
#include <cstddef>
#include <limits>

namespace uni20
{
namespace detail
{
// Tiles and their elements both run in row-major order. Edge tiles occupy
// exactly their logical size, so the full matrix needs rows * columns slots.
template <class I>
UNI20_HOST_DEVICE constexpr I blocked_matrix_offset(I row, I column, I rows, I columns, I height, I width)
{
  I const top = row - row % height;
  I const left = column - column % width;
  I const tile_rows = std::min(height, I(rows - top));
  I const tile_columns = std::min(width, I(columns - left));
  return top * columns + left * tile_rows + (row - top) * tile_columns + (column - left);
}
} // namespace detail

/// \brief Rank-two row-major tiles with compact partial tiles at the matrix edges.
/// \pre The matrix element count must be representable in the extents index type.
template <std::size_t TileRows, std::size_t TileColumns> struct layout_blocked
{
    static constexpr std::size_t tile_rows = TileRows;
    static constexpr std::size_t tile_columns = TileColumns;
    static_assert(TileRows > 0 && TileColumns > 0);
    template <class Extents> class mapping {
      public:
        using layout_type = layout_blocked;
        using extents_type = Extents;
        using index_type = typename Extents::index_type;
        using size_type = typename Extents::size_type;
        using rank_type = typename Extents::rank_type;
        static_assert(Extents::rank() == 2);
        static_assert(TileRows <= std::size_t(std::numeric_limits<index_type>::max()) &&
                      TileColumns <= std::size_t(std::numeric_limits<index_type>::max()));

        UNI20_HOST_DEVICE constexpr mapping() = default;
        UNI20_HOST_DEVICE explicit constexpr mapping(Extents shape) : shape_(shape) {}
        UNI20_HOST_DEVICE constexpr Extents const& extents() const noexcept { return shape_; }
        UNI20_HOST_DEVICE constexpr index_type required_span_size() const noexcept
        {
          return shape_.extent(0) * shape_.extent(1);
        }
        UNI20_HOST_DEVICE constexpr index_type operator()(index_type row, index_type col) const noexcept
        {
          return detail::blocked_matrix_offset(row, col, shape_.extent(0), shape_.extent(1), index_type(TileRows),
                                               index_type(TileColumns));
        }
        UNI20_HOST_DEVICE static constexpr bool is_always_unique() noexcept { return true; }
        UNI20_HOST_DEVICE static constexpr bool is_always_exhaustive() noexcept { return true; }
        UNI20_HOST_DEVICE static constexpr bool is_always_strided() noexcept { return TileRows == 1; }
        UNI20_HOST_DEVICE constexpr bool is_unique() const noexcept { return true; }
        UNI20_HOST_DEVICE constexpr bool is_exhaustive() const noexcept { return true; }
        UNI20_HOST_DEVICE constexpr bool is_strided() const noexcept
        {
          return shape_.extent(0) <= 1 || shape_.extent(1) <= index_type(TileColumns) || TileRows == 1 ||
                 (TileColumns == 1 && shape_.extent(0) <= index_type(TileRows));
        }
        /// \brief Return the axis stride when this matrix has an affine representation.
        /// \pre The mapping is strided and axis is zero or one.
        UNI20_HOST_DEVICE constexpr index_type stride(rank_type axis) const noexcept
        {
          DEBUG_PRECONDITION(axis < 2 && this->is_strided());
          if (TileColumns == 1 && shape_.extent(0) <= index_type(TileRows) && shape_.extent(1) > 1)
            return axis == 0 ? 1 : shape_.extent(0);
          return axis == 0 ? shape_.extent(1) : 1;
        }
        friend UNI20_HOST_DEVICE constexpr bool operator==(mapping const&, mapping const&) = default;

      private:
        [[no_unique_address]] Extents shape_{};
    };
};
} // namespace uni20
