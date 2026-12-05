#pragma once

#include <uni20/mdspan/strides.hpp>

#include <algorithm>
#include <array>
#include <cstdlib>

namespace uni20::detail
{
// The selected input is zero-based. A one-row plane has no input to transpose.
template <std::size_t N> struct ElementwiseTileAxes
{
    extent_strides<N> column{1, std::array<std::ptrdiff_t, N>{}};
    extent_strides<N> row{1, std::array<std::ptrdiff_t, N>{}};
    std::size_t input = 0;
};

/// \brief Extract the output-fast axis and the fastest axis of the widest mismatched input.
/// \details All operands have the same logical shape. Element width ranks their logical byte traffic.
///          Ties select the first input. The other axes retain their output-primary ordering.
template <class Axes, std::size_t Inputs>
auto take_elementwise_axes(Axes& axes, std::array<std::size_t, Inputs> input_bytes)
{
  ElementwiseTileAxes<1 + Inputs> result;
  if (axes.empty()) return result;
  result.column = axes.back();
  axes.pop_back();
  auto chosen = axes.end();
  std::size_t bytes = 0;
  for (std::size_t input = 0; input < Inputs; ++input)
  {
    if (input_bytes[input] <= bytes) continue;
    auto stride = std::abs(result.column.strides[1 + input]);
    auto fastest = axes.end();
    for (auto axis = axes.begin(); axis != axes.end(); ++axis)
    {
      auto candidate = std::abs(axis->strides[1 + input]);
      if (candidate < stride)
      {
        fastest = axis;
        stride = candidate;
      }
    }
    if (fastest != axes.end())
    {
      chosen = fastest;
      bytes = input_bytes[input];
      result.input = input;
    }
  }
  if (chosen != axes.end())
  {
    result.row = *chosen;
    std::move(chosen + 1, axes.end(), chosen);
    axes.pop_back();
  }
  return result;
}
} // namespace uni20::detail
