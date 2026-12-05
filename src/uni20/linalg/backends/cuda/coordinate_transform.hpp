#pragma once

#include <uni20/linalg/backends/cuda/coordinate_plan.hpp>
#include <uni20/linalg/backends/cuda/elementwise_arithmetic.hpp>
#include <uni20/mdspan/concepts.hpp>

#include <algorithm>
#include <limits>
#include <utility>
#include <variant>

namespace uni20::linalg::detail::cuda_reference
{
template <class Layout> inline constexpr bool is_blocked_layout = false;
template <std::size_t R, std::size_t C> inline constexpr bool is_blocked_layout<layout_blocked<R, C>> = true;
template <class S>
concept BlockedMatrix =
    MdspecLike<S> && is_blocked_layout<typename S::layout_type> &&
    std::same_as<typename S::mapping_type, typename S::layout_type::template mapping<typename S::extents_type>>;
template <class S>
concept CoordinateMatrix = BlockedMatrix<S> || RankedStridedMdspecLike<S, 2>;
template <class... S>
concept CoordinateMatrices = (CoordinateMatrix<S> && ...) && (BlockedMatrix<S> || ...);

template <std::size_t N> struct LoweredCoordinatePlan
{
    std::variant<MatrixCoordinatePlan<std::int32_t, N>, MatrixCoordinatePlan<std::int64_t, N>> payload;
    std::size_t element_count() const
    {
      return std::visit([](auto const& p) { return std::size_t(p.element_count); }, payload);
    }
    template <class F> void visit(F&& f) const { std::visit(std::forward<F>(f), payload); }
};

template <class I, class Out, class... Inputs>
bool lower_coordinate_plan(MatrixCoordinatePlan<I, 1 + sizeof...(Inputs)>& plan, Out const& out, Inputs const&... in)
{
  if (!out.extent(0) || !out.extent(1)) return true;
  for (std::size_t axis = 0; axis < 2; ++axis)
  {
    if (!std::in_range<I>(+out.extent(axis))) return false;
    plan.extents[axis] = static_cast<I>(out.extent(axis));
  }
  if (plan.extents[0] > std::numeric_limits<I>::max() / plan.extents[1]) return false;
  plan.element_count = plan.extents[0] * plan.extents[1];
  std::size_t operand = 0;
  auto lower = [&]<class S>(S const& span) {
    auto& mapping = plan.mappings[operand++];
    if constexpr (BlockedMatrix<S>)
    {
      mapping.blocked = true;
      mapping.row = static_cast<I>(std::min<std::uint64_t>(S::layout_type::tile_rows, plan.extents[0]));
      mapping.column = static_cast<I>(std::min<std::uint64_t>(S::layout_type::tile_columns, plan.extents[1]));
    }
    else
    {
      // Forward mappings start at zero. Ignore strides on singleton axes.
      auto const span_size = span.mapping().required_span_size();
      if (span_size <= 0 || !std::in_range<I>(+(span_size - 1))) return false;
      mapping.row = plan.extents[0] > 1 ? static_cast<I>(span.stride(0)) : 0;
      mapping.column = plan.extents[1] > 1 ? static_cast<I>(span.stride(1)) : 0;
    }
    return true;
  };
  return lower(out) && (lower(in) && ...);
}

template <std::size_t MaximumRank, class Out, class... Inputs>
bool try_make_elementwise_transform_plan(Out const& out, LoweredCoordinatePlan<1 + sizeof...(Inputs)>& result,
                                         Inputs const&... in)
{
  if (lower_coordinate_plan(result.payload.template emplace<0>(), out, in...)) return true;
  return lower_coordinate_plan(result.payload.template emplace<1>(), out, in...);
}

template <class S, class F, class I, std::size_t N>
void enqueue_coordinate_transform(S* output, std::array<S const*, N> const& inputs, F function,
                                  MatrixCoordinatePlan<I, 1 + N> const& plan, cudaStream_t stream, int device);
} // namespace uni20::linalg::detail::cuda_reference
