/**
 * \file block_sector_matrix.hpp
 * \ingroup symmetry
 * \brief Group Abelian boundary fragments by charge and combine dense axes within a block.
 */
#pragma once

#include <uni20/symmetry/block_tensor.hpp>
#include <uni20/symmetry/block_tensor_concepts.hpp>
#include <uni20/tensor/reshape.hpp>

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <map>
#include <type_traits>
#include <utility>
#include <vector>

namespace uni20::detail
{
template <std::size_t KeyCoordinateCount, std::size_t DenseOrder> struct SectorFragment
{
    symmetry::QNum charge;
    std::array<std::size_t, KeyCoordinateCount> coordinates{};
    std::array<std::size_t, DenseOrder> extents{};
    std::size_t flattened_extent = 1;
    std::size_t sector_offset = 0;
};

template <class Fragment> struct BoundarySector
{
    symmetry::QNum charge = {};
    std::vector<Fragment> fragments = {};
    std::size_t flattened_extent = 0;
};

template <std::size_t I = 0, class Boundary, class Fragment>
void enumerate_sector_fragments(Boundary const& boundary, symmetry::QNum charge, Fragment fragment,
                                      std::size_t key_axis, std::size_t dense_axis, std::vector<Fragment>& fragments)
{
  if constexpr (I == Boundary::size())
  {
    fragment.charge = charge;
    fragment.flattened_extent = 1;
    for (std::size_t extent : fragment.extents)
      fragment.flattened_extent *= extent;
    fragments.push_back(std::move(fragment));
  }
  else
  {
    auto const& space = boundary.template space<I>();
    using space_type = std::remove_cvref_t<decltype(space)>;
    constexpr bool has_coordinate = BlockTensorSpaceTraits<space_type>::has_block_coordinate;
    constexpr bool has_dense_axis = BlockTensorSpaceTraits<space_type>::has_dense_axis;
    std::size_t coordinate_count = 1;
    if constexpr (has_coordinate) coordinate_count = factor_size(space);

    for (std::size_t coordinate = 0; coordinate < coordinate_count; ++coordinate)
    {
      Fragment next = fragment;
      if constexpr (has_coordinate) next.coordinates[key_axis] = coordinate;
      if constexpr (has_dense_axis) next.extents[dense_axis] = factor_extent(space, coordinate);
      enumerate_sector_fragments<I + 1>(boundary, charge + factor_qnum(space, coordinate), std::move(next),
                                              key_axis + (has_coordinate ? 1 : 0),
                                              dense_axis + (has_dense_axis ? 1 : 0), fragments);
    }
  }
}

template <class Boundary> auto make_sector_fragments(symmetry::Symmetry symmetry, Boundary const& boundary)
{
  using shape = BoundaryBlockShape<Boundary>;
  using fragment_type = SectorFragment<shape::key_coordinate_count, shape::dense_block_order>;
  std::vector<fragment_type> fragments;
  enumerate_sector_fragments(boundary, symmetry::QNum::identity(symmetry), fragment_type{}, 0, 0, fragments);
  return fragments;
}

template <class Fragment>
auto group_sector_fragments(std::vector<Fragment> fragments) -> std::vector<BoundarySector<Fragment>>
{
  std::map<std::uint64_t, BoundarySector<Fragment>> grouped;
  for (auto& fragment : fragments)
  {
    auto const code = fragment.charge.raw_code();
    auto [position, inserted] = grouped.try_emplace(code, BoundarySector<Fragment>{.charge = fragment.charge});
    static_cast<void>(inserted);
    fragment.sector_offset = position->second.flattened_extent;
    position->second.flattened_extent += fragment.flattened_extent;
    position->second.fragments.push_back(std::move(fragment));
  }

  std::vector<BoundarySector<Fragment>> result;
  result.reserve(grouped.size());
  for (auto& [code, sector] : grouped)
  {
    static_cast<void>(code);
    result.push_back(std::move(sector));
  }
  return result;
}

template <std::size_t First, std::size_t Second>
auto concatenate_coordinates(std::array<std::size_t, First> const& first,
                             std::array<std::size_t, Second> const& second) -> std::array<std::size_t, First + Second>
{
  std::array<std::size_t, First + Second> result{};
  for (std::size_t i = 0; i < First; ++i)
    result[i] = first[i];
  for (std::size_t i = 0; i < Second; ++i)
    result[First + i] = second[i];
  return result;
}

template <std::size_t Rank>
auto column_major_indices(std::size_t linear,
                          std::array<std::size_t, Rank> const& extents) -> std::array<uni20::index_type, Rank>
{
  std::array<uni20::index_type, Rank> result{};
  for (std::size_t axis = 0; axis < Rank; ++axis)
  {
    result[axis] = static_cast<uni20::index_type>(linear % extents[axis]);
    linear /= extents[axis];
  }
  return result;
}

template <class Block, std::size_t Rank>
decltype(auto) block_element(Block&& block, std::array<uni20::index_type, Rank> const& indices)
{
  return [&]<std::size_t... I>(std::index_sequence<I...>) -> decltype(auto) {
    return std::forward<Block>(block)[indices[I]...];
  }(std::make_index_sequence<Rank>{});
}

template <std::size_t First, std::size_t Second>
auto concatenate_indices(std::array<uni20::index_type, First> const& first,
                         std::array<uni20::index_type, Second> const& second)
    -> std::array<uni20::index_type, First + Second>
{
  std::array<uni20::index_type, First + Second> result{};
  std::ranges::copy(first, result.begin());
  std::ranges::copy(second, result.begin() + static_cast<std::ptrdiff_t>(First));
  return result;
}

// A packed block is column-major with codomain axes first. This one borrowed
// view combines those axes when reading and splits them when writing a factor.
// Empty groups have extent one. The block and its allocation context must live
// through the use of the view.
template <class Block>
concept ColumnMajorSectorBlock = std::same_as<typename tensor_mdspec_t<Block>::layout_type, ColumnMajor>;

template <ColumnMajorSectorBlock Block>
[[nodiscard]] auto sector_matrix_view(Block& block, std::size_t rows, std::size_t columns)
{
  return uni20::reshape_view(block, rows, columns);
}

// Visit only the stored rectangles. The caller supplies a zero-initialized
// sector matrix so absent fragments, including a whole sector, stay zero.
template <BlockTensorView Tensor, class Rows, class Columns, class Write>
auto assemble_sector_blocks(Tensor const& tensor, Rows const& rows, Columns const& columns, Write write)
{
  using key_type = typename block_tensor_type_t<Tensor>::key_type;
  std::vector<key_type> stored;
  auto const keys = tensor.stored_keys();
  for (auto const& column : columns.fragments)
    for (auto const& row : rows.fragments)
    {
      key_type const key{concatenate_coordinates(row.coordinates, column.coordinates)};
      auto const found = std::ranges::lower_bound(keys, key);
      if (found == keys.end() || *found != key) continue;
      auto block = tensor.block_by_ordinal(static_cast<std::size_t>(found - keys.begin()));
      if constexpr (ColumnMajorSectorBlock<decltype(block)>)
        write(sector_matrix_view(block, row.flattened_extent, column.flattened_extent), row, column);
      else
        write(block, row, column);
      stored.push_back(key);
    }
  return stored;
}
} // namespace uni20::detail
