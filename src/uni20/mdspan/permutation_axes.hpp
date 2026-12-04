#pragma once

#include <uni20/mdspan/strides.hpp>

#include <algorithm>
#include <cstdlib>
#include <utility>

namespace uni20::detail
{
/// \brief Remove the fastest destination and source axes from a compact two-operand iteration plan.
/// \details The plan is ordered by decreasing destination stride. A shared fastest axis gives a one-row tile.
template <class Axes> auto take_permutation_axes(Axes& axes) -> std::pair<extent_strides<2>, extent_strides<2>>
{
  if (axes.empty()) return {{1, {0, 0}}, {1, {0, 0}}};
  auto const col = axes.back();
  axes.pop_back();
  extent_strides<2> row{1, {0, 0}};
  auto fastest = axes.end();
  auto stride = std::abs(col.strides[1]);
  for (auto axis = axes.begin(); axis != axes.end(); ++axis)
  {
    if (std::abs(axis->strides[1]) < stride)
    {
      stride = std::abs(axis->strides[1]);
      fastest = axis;
    }
  }
  if (fastest != axes.end())
  {
    row = *fastest;
    std::move(fastest + 1, axes.end(), fastest);
    axes.pop_back();
  }

  return {col, row};
}
} // namespace uni20::detail
