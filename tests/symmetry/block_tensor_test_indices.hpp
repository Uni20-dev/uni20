#pragma once

#include <uni20/core/types.hpp>

#include <array>
#include <tuple>

namespace uni20::test
{
template <class Block, class Function> void for_each_block_index(Block const& block, Function&& function)
{
  constexpr std::size_t rank = Block::rank();
  std::array<index_type, rank> indices{};
  auto visit = [&](auto&& self, std::size_t axis) -> void {
    if (axis == rank)
    {
      std::apply(function, indices);
      return;
    }
    for (index_type i = 0; i < block.extent(axis); ++i)
    {
      indices[axis] = i;
      self(self, axis + 1);
    }
  };
  visit(visit, 0);
}
} // namespace uni20::test
