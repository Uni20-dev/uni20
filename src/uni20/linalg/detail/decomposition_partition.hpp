#pragma once

#include <uni20/linalg/operation_tags.hpp>
#include <uni20/tensor/allocate_like.hpp>
#include <uni20/tensor/shape.hpp>

#include <algorithm>
#include <array>
#include <stdexcept>
#include <tuple>

namespace uni20::linalg::detail
{
template <std::size_t L, std::size_t R> struct DecompositionPartition
{
    std::array<index_type, L> row_extents{};
    std::array<index_type, R> column_extents{};
    TensorDecompositionModes<L, R> modes{};
    index_type rows{}, columns{};
    index_type rank{};

    template <class A> auto left_tensor(A const& a, index_type k) const
    {
      return std::apply([&](auto... n) { return make_tensor_like(uninitialized, a, n..., k); }, row_extents);
    }
    template <class A> auto right_tensor(A const& a, index_type k) const
    {
      return std::apply([&](auto... n) { return make_tensor_like(uninitialized, a, k, n...); }, column_extents);
    }
};

template <TensorView A, std::integral Axis, std::size_t L, std::size_t R>
  requires(L > 0 && R > 0 && tensor_mdspec_t<A>::rank() == L + R)
auto decomposition_partition(A const& input, std::array<Axis, L> const& rows, std::array<Axis, R> const& cols)
{
  DecompositionPartition<L, R> result;
  constexpr std::int32_t bond = L + R;
  std::array<bool, L + R> seen{};
  auto side = [&]<std::size_t N>(std::array<Axis, N> const& axes, std::array<index_type, N>& extents, auto modes) {
    for (std::size_t i = 0; i < N; ++i)
    {
      auto axis = axes[i];
      if (!std::in_range<std::size_t>(axis) || static_cast<std::size_t>(axis) >= seen.size() || seen[axis])
        throw std::invalid_argument("a decomposition partition must contain each input axis exactly once");
      seen[axis] = true;
      extents[i] = input.extent(axis);
      modes[i] = static_cast<std::int32_t>(axis);
    }
    return uni20::detail::checked_element_count(dextents<index_type, N>{extents});
  };
  auto m = side(rows, result.row_extents, result.modes.left.begin());
  auto n = side(cols, result.column_extents, result.modes.right.begin() + 1);
  result.modes.left.back() = result.modes.right.front() = bond;
  auto k = std::min(m, n);
  if (!std::in_range<index_type>(m) || !std::in_range<index_type>(n))
    throw std::length_error("tensor decomposition dimension exceeds index range");
  result.rows = static_cast<index_type>(m);
  result.columns = static_cast<index_type>(n);
  result.rank = static_cast<index_type>(k);
  return result;
}
} // namespace uni20::linalg::detail
