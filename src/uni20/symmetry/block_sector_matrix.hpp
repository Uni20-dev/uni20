/**
 * \file block_sector_matrix.hpp
 * \ingroup symmetry
 * \brief Group Abelian boundary fragments by charge and combine dense axes within a block.
 */
#pragma once

#include <uni20/async/debug_scheduler.hpp>
#include <uni20/core/runtime_precision.hpp>
#include <uni20/symmetry/block_tensor.hpp>
#include <uni20/symmetry/block_tensor_concepts.hpp>
#include <uni20/tensor/reshape.hpp>

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <map>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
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
  std::map<symmetry::QNum, BoundarySector<Fragment>> grouped;
  for (auto& fragment : fragments)
  {
    auto [position, inserted] =
        grouped.try_emplace(fragment.charge, BoundarySector<Fragment>{.charge = fragment.charge});
    static_cast<void>(inserted);
    fragment.sector_offset = position->second.flattened_extent;
    position->second.flattened_extent += fragment.flattened_extent;
    position->second.fragments.push_back(std::move(fragment));
  }

  std::vector<BoundarySector<Fragment>> result;
  result.reserve(grouped.size());
  for (auto& entry : grouped)
    result.push_back(std::move(entry.second));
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

// The fragment pairs partition the uninitialized matrix. Write each rectangle
// once, including structural zeros, but retain keys only for stored blocks.
template <BlockTensorView Tensor, class Rows, class Columns, class Write, class Zero>
auto assemble_sector_blocks(Tensor const& tensor, Rows const& rows, Columns const& columns, Write write, Zero zero)
{
  using key_type = typename block_tensor_type_t<Tensor>::key_type;
  std::vector<key_type> stored;
  auto const keys = tensor.stored_keys();
  for (auto const& column : columns.fragments)
    for (auto const& row : rows.fragments)
    {
      key_type const key{concatenate_coordinates(row.coordinates, column.coordinates)};
      auto const found = std::ranges::lower_bound(keys, key);
      if (found == keys.end() || *found != key)
      {
        zero(row, column);
        continue;
      }
      auto block = tensor.block_by_ordinal(static_cast<std::size_t>(found - keys.begin()));
      if constexpr (ColumnMajorSectorBlock<decltype(block)>)
        write(sector_matrix_view(block, row.flattened_extent, column.flattened_extent), row, column);
      else
        write(block, row, column);
      stored.push_back(key);
    }
  return stored;
}

template <ImmediateBlockTensorView Tensor, class Rows, class Columns>
[[nodiscard]] auto assemble_host_sector(Tensor const& tensor, Rows const& codomain, Columns const& domain, Precision p)
{
  using scalar_type = block_tensor_value_t<Tensor>;
  ColumnMajorTensor<scalar_type, 2> matrix(uninitialized, static_cast<index_type>(codomain.flattened_extent),
                                           static_cast<index_type>(domain.flattened_extent), p);
  auto zero = [&](auto const& rows, auto const& columns) {
    auto const value = scalar_at_precision<scalar_type>(0, p);
    for (std::size_t column = 0; column < columns.flattened_extent; ++column)
      for (std::size_t row = 0; row < rows.flattened_extent; ++row)
        matrix[rows.sector_offset + row, columns.sector_offset + column] = value;
  };
  auto stored_source_keys = assemble_sector_blocks(
      tensor, codomain, domain,
      [&](auto const& block, auto const& rows, auto const& columns) {
        for (std::size_t column = 0; column < columns.flattened_extent; ++column)
          for (std::size_t row = 0; row < rows.flattened_extent; ++row)
          {
            auto& target = matrix[static_cast<index_type>(rows.sector_offset + row),
                                  static_cast<index_type>(columns.sector_offset + column)];
            if constexpr (ColumnMajorSectorBlock<decltype(block)>)
              target = block[static_cast<index_type>(row), static_cast<index_type>(column)];
            else
            {
              // Borrowed host views may permute the axes within either group.
              auto const r = column_major_indices(row, rows.extents);
              auto const c = column_major_indices(column, columns.extents);
              target = block_element(block, concatenate_indices(r, c));
            }
          }
      },
      zero);
  return std::pair{std::move(matrix), std::move(stored_source_keys)};
}

template <class Function> void execute_sector_batch(SerialBlockExecution, std::size_t size, Function&& function)
{
  for (std::size_t index = 0; index < size; ++index)
    function(index);
}

template <class Function> void execute_sector_batch(SchedulerBatchBlockExecution, std::size_t size, Function&& function)
{
  async::execute_batch(size, std::forward<Function>(function), async::BatchIsolation::isolated);
}

// Check arbitrary requests against the labelled spectrum, then restore its order.
template <class State, class Id>
auto canonical_sector_selection(std::span<State const> spectrum,
                                std::span<Id const> requested) -> std::pair<std::vector<Id>, std::vector<unsigned char>>
{
  std::vector<unsigned char> selected(spectrum.size(), 0);
  for (Id const& id : requested)
  {
    auto const found = std::ranges::find_if(spectrum, [&](auto const& state) { return state.id == id; });
    if (found == spectrum.end()) throw std::invalid_argument("sector selection contains an unknown state");
    auto const ordinal = static_cast<std::size_t>(found - spectrum.begin());
    if (selected[ordinal]) throw std::invalid_argument("sector selection contains a repeated state");
    selected[ordinal] = 1;
  }

  std::vector<Id> canonical;
  canonical.reserve(requested.size());
  for (std::size_t ordinal = 0; ordinal < spectrum.size(); ++ordinal)
  {
    if (selected[ordinal]) canonical.push_back(spectrum[ordinal].id);
  }
  return {std::move(canonical), std::move(selected)};
}

template <class Decomposition>
using sector_factor_storage_t = PackedSparseBlockStorage<tensor_storage_policy_t<typename Decomposition::matrix_type>>;

struct SectorSelectionPlan
{
    BlockSpace bond_space;
    std::vector<std::vector<std::size_t>> sector_indices;
    std::vector<std::optional<std::size_t>> bond_coordinates;
};

template <class Decomposition, class Ids, class Extent>
auto make_sector_selection_plan(Decomposition const& decomposition, Ids const& state_ids, std::string bond_label,
                                Extent&& extent) -> SectorSelectionPlan
{
  std::vector<std::vector<std::size_t>> sector_indices(decomposition.sectors().size());
  for (auto const& id : state_ids)
  {
    auto const found =
        std::ranges::find_if(decomposition.sectors(), [&](auto const& sector) { return sector.charge == id.sector; });
    if (found == decomposition.sectors().end())
      throw std::invalid_argument("sector materialization contains an unknown charge sector");
    auto const sector = static_cast<std::size_t>(found - decomposition.sectors().begin());
    if (id.index >= extent(*found)) throw std::invalid_argument("sector state index is out of range");
    sector_indices[sector].push_back(id.index);
  }

  std::vector<BlockSector> bond_sectors;
  std::vector<std::optional<std::size_t>> bond_coordinates(decomposition.sectors().size());
  for (std::size_t sector = 0; sector < decomposition.sectors().size(); ++sector)
  {
    auto& indices = sector_indices[sector];
    std::ranges::sort(indices);
    if (std::ranges::adjacent_find(indices) != indices.end())
      throw std::invalid_argument("sector materialization contains a repeated state");
    if (indices.empty()) continue;
    bond_coordinates[sector] = bond_sectors.size();
    bond_sectors.push_back({.q = decomposition.sectors()[sector].charge, .dim = indices.size()});
  }

  return {.bond_space = BlockSpace(decomposition.symmetry(), bond_sectors, std::move(bond_label)),
          .sector_indices = std::move(sector_indices),
          .bond_coordinates = std::move(bond_coordinates)};
}

// Split the selected columns back into codomain fragments, keeping the bond last.
template <class Decomposition, class Write>
auto make_sector_columns(Decomposition const& decomposition, SectorSelectionPlan const& plan, Write write)
{
  using scalar_type = typename Decomposition::scalar_type;
  using output_type = BlockTensor<scalar_type, typename Decomposition::codomain_type, Domain<BlockSpace>,
                                  sector_factor_storage_t<Decomposition>, typename Decomposition::category_type>;
  using key_type = typename output_type::key_type;
  std::vector<key_type> keys;
  for (std::size_t sector = 0; sector < decomposition.sectors().size(); ++sector)
  {
    if (!plan.bond_coordinates[sector]) continue;
    for (auto const& fragment : decomposition.sectors()[sector].codomain_fragments)
    {
      auto const coordinates =
          concatenate_coordinates(fragment.coordinates, std::array{*plan.bond_coordinates[sector]});
      keys.emplace_back(coordinates);
    }
  }

  auto result = [&] {
    if constexpr (requires {
                    output_type(uninitialized, decomposition.symmetry(), decomposition.codomain(),
                                Domain{plan.bond_space}, keys, decomposition.allocation_context());
                  })
      return output_type(uninitialized, decomposition.symmetry(), decomposition.codomain(), Domain{plan.bond_space},
                         std::move(keys), decomposition.allocation_context());
    else
      return output_type(uninitialized, decomposition.symmetry(), decomposition.codomain(), Domain{plan.bond_space},
                         std::move(keys), decomposition.working_precision());
  }();
  for (std::size_t sector = 0; sector < decomposition.sectors().size(); ++sector)
  {
    if (!plan.bond_coordinates[sector]) continue;
    auto const& source = decomposition.sectors()[sector];
    for (auto const& fragment : source.codomain_fragments)
    {
      auto const coordinates =
          concatenate_coordinates(fragment.coordinates, std::array{*plan.bond_coordinates[sector]});
      auto block = result.block(key_type{coordinates});
      auto output = sector_matrix_view(block, fragment.flattened_extent, plan.sector_indices[sector].size());
      write(output, source, fragment, plan.sector_indices[sector]);
    }
  }
  return result;
}

template <class Output, class Fragment, class Entry>
void write_host_sector_columns(Output& output, Fragment const& fragment, std::span<std::size_t const> indices,
                               Entry entry)
{
  for (std::size_t column = 0; column < indices.size(); ++column)
    for (std::size_t row = 0; row < fragment.flattened_extent; ++row)
      output[row, column] = entry(static_cast<index_type>(fragment.sector_offset + row), indices[column]);
}

// Split the selected rows back into domain fragments, keeping the bond first.
template <class Decomposition, class Write>
auto make_sector_rows(Decomposition const& decomposition, SectorSelectionPlan const& plan, Write write)
{
  using scalar_type = typename Decomposition::scalar_type;
  using output_type = BlockTensor<scalar_type, Codomain<BlockSpace>, typename Decomposition::domain_type,
                                  sector_factor_storage_t<Decomposition>, typename Decomposition::category_type>;
  using key_type = typename output_type::key_type;

  std::vector<key_type> keys;
  for (std::size_t sector = 0; sector < decomposition.sectors().size(); ++sector)
  {
    if (!plan.bond_coordinates[sector]) continue;
    for (auto const& fragment : decomposition.sectors()[sector].domain_fragments)
    {
      auto const coordinates =
          concatenate_coordinates(std::array{*plan.bond_coordinates[sector]}, fragment.coordinates);
      keys.emplace_back(coordinates);
    }
  }

  auto result = [&] {
    if constexpr (requires {
                    output_type(uninitialized, decomposition.symmetry(), Codomain{plan.bond_space},
                                decomposition.domain(), keys, decomposition.allocation_context());
                  })
      return output_type(uninitialized, decomposition.symmetry(), Codomain{plan.bond_space}, decomposition.domain(),
                         std::move(keys), decomposition.allocation_context());
    else
      return output_type(uninitialized, decomposition.symmetry(), Codomain{plan.bond_space}, decomposition.domain(),
                         std::move(keys), decomposition.working_precision());
  }();
  for (std::size_t sector = 0; sector < decomposition.sectors().size(); ++sector)
  {
    if (!plan.bond_coordinates[sector]) continue;
    auto const& source = decomposition.sectors()[sector];
    for (auto const& fragment : source.domain_fragments)
    {
      auto const coordinates =
          concatenate_coordinates(std::array{*plan.bond_coordinates[sector]}, fragment.coordinates);
      auto block = result.block(key_type{coordinates});
      auto const& indices = plan.sector_indices[sector];
      auto output = sector_matrix_view(block, indices.size(), fragment.flattened_extent);
      write(output, source, fragment, indices);
    }
  }
  return result;
}

// Every retained charge contributes one diagonal block, in bond order. The provider
// determines how its selected values are gathered into the contiguous components.
template <class Storage, class Decomposition, class Write>
auto make_sector_diagonal(Decomposition const& decomposition, SectorSelectionPlan const& plan, Write write)
{
  using Diagonal = BlockTensor<typename Decomposition::real_type, Codomain<BlockSpace>, Domain<BlockSpace>,
                               PackedDiagonalBlockStorage<Storage>, typename Decomposition::category_type>;
  std::vector<BlockKey<2>> keys;
  keys.reserve(plan.bond_space.size());
  for (std::size_t i = 0; i < plan.bond_space.size(); ++i)
    keys.emplace_back(std::array{i, i});
  auto result = [&] {
    if constexpr (std::same_as<Storage, HostStorage>)
      return Diagonal(uninitialized, decomposition.symmetry(), Codomain{plan.bond_space}, Domain{plan.bond_space},
                      std::move(keys), decomposition.working_precision());
    else
      return Diagonal(uninitialized, decomposition.symmetry(), Codomain{plan.bond_space}, Domain{plan.bond_space},
                      std::move(keys), decomposition.allocation_context());
  }();
  for (std::size_t j = 0; j < plan.bond_coordinates.size(); ++j)
  {
    if (!plan.bond_coordinates[j]) continue;
    auto diagonal = result.diagonal_values_by_ordinal(*plan.bond_coordinates[j]);
    write(diagonal, decomposition.sectors()[j], plan.sector_indices[j]);
  }
  return result;
}

template <class Decomposition, class Value>
auto make_host_sector_diagonal(Decomposition const& decomposition, SectorSelectionPlan const& plan, Value value)
{
  return make_sector_diagonal<HostStorage>(decomposition, plan,
                                           [&](auto& diagonal, auto const& sector, auto const& indices) {
                                             for (std::size_t i = 0; i < indices.size(); ++i)
                                               diagonal[i] = value(sector, indices[i]);
                                           });
}
} // namespace uni20::detail
