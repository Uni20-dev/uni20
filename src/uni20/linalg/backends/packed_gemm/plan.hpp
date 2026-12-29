#pragma once

#include <uni20/common/static_vector.hpp>
#include <uni20/linalg/contraction_strides.hpp>
#include <uni20/mdspan/conjugate_accessor.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <numeric>
#include <optional>
#include <utility>

namespace uni20::linalg::detail::packed_contraction
{

inline constexpr std::size_t minimum_macs = 256;
inline constexpr std::size_t minimum_macs_per_packed_element = 4;

template <std::size_t Rank> struct OperandPlan
{
    ContractionMatrixProjection matrix{};
    std::array<index_type, Rank> scratch_strides{};
    std::size_t elements = 0;
};

template <std::size_t L, std::size_t R, std::size_t O> struct Plan
{
    OperandPlan<L> lhs;
    OperandPlan<R> rhs;
    OperandPlan<O> output;
    bool share = false;
    std::size_t elements = 0;
};

template <std::size_t N> auto axes_from(std::size_t first)
{
  std::array<std::size_t, N> axes{};
  std::iota(axes.begin(), axes.end(), first);
  return axes;
}

// Reorder paired axes together, fastest first for the selected operand.
template <class Span, class Axes> void order_by(Span const& span, Axes& primary, Axes& paired)
{
  auto order = axes_from<std::tuple_size_v<Axes>>(0);
  std::ranges::sort(order, [&](auto a, auto b) {
    auto sa = span.stride(primary[a]), sb = span.stride(primary[b]);
    return sa == sb ? a < b : sa < sb;
  });
  auto old_primary = primary, old_paired = paired;
  for (std::size_t i = 0; i < order.size(); ++i)
  {
    primary[i] = old_primary[order[i]];
    paired[i] = old_paired[order[i]];
  }
}

template <class X, class Y, class Axes> auto paired_orders(X const& x, Axes ix, Y const& y, Axes iy)
{
  using Pair = std::pair<Axes, Axes>;
  Pair by_x{ix, iy}, by_y{ix, iy};
  order_by(x, by_x.first, by_x.second);
  order_by(y, by_y.second, by_y.first);
  static_vector<Pair, 2> orders;
  orders.push_back(by_x);
  if (by_x != by_y) orders.push_back(by_y);
  return orders;
}

struct Group
{
    index_type size = 1;
    index_type stride = 0;
    bool contiguous = true;
};

template <class Span, class Axes> Group group(Span const& span, Axes const& axes)
{
  Group result;
  for (auto axis : axes)
  {
    if (span.extent(axis) == 1) continue;
    index_type stride = span.stride(axis);
    if (result.stride == 0)
      result.stride = stride;
    else if (stride % result.size != 0 || stride / result.size != result.stride)
      result.contiguous = false;
    result.size *= span.extent(axis);
  }
  return result;
}

template <class Span, class Rows, class Cols> auto operand(Span const& span, Rows const& rows, Cols const& cols)
{
  OperandPlan<Span::rank()> plan;
  auto r = group(span, rows), c = group(span, cols);
  plan.matrix.extents = {r.size, c.size};
  // Singleton groups do not constrain the leading dimension.
  plan.matrix.strides = {r.stride ? r.stride : (c.stride == 1 ? c.size : 1),
                         c.stride ? c.stride : (r.stride == 1 ? r.size : 1)};
  if (!mdspan_needs_conjugation_v<Span> && r.contiguous && c.contiguous &&
      contraction_strides::projection_is_directly_strided(plan.matrix))
    return plan;

  index_type stride = 1;
  auto append = [&](auto const& axes) {
    for (auto axis : axes)
    {
      plan.scratch_strides[axis] = stride;
      stride *= span.extent(axis);
    }
  };
  if (c.stride == 0 || (r.stride != 0 && r.stride <= c.stride))
  {
    append(rows);
    append(cols);
    plan.matrix.strides = {1, r.size};
  }
  else
  {
    append(cols);
    append(rows);
    plan.matrix.strides = {c.size, 1};
  }
  plan.elements = static_cast<std::size_t>(stride);
  return plan;
}

template <class Span> bool supported_mapping(Span const& span)
{
  if (!span.mapping().is_unique()) return false;
  index_type elements = 1;
  for (std::size_t i = 0; i < Span::rank(); ++i)
  {
    auto extent = span.extent(i);
    if (extent == 0 || std::cmp_greater(+extent, std::numeric_limits<index_type>::max() / elements)) return false;
    if (extent > 1 && (span.stride(i) <= 0 || !std::in_range<index_type>(+span.stride(i)))) return false;
    elements *= static_cast<index_type>(extent);
  }
  return true;
}

template <class A, class B> bool identical_inputs(A const& a, B const& b)
{
  if constexpr (A::rank() != B::rank() || !std::same_as<typename A::accessor_type, typename B::accessor_type>)
    return false;
  else
  {
    if constexpr (MdspanLike<A>)
    {
      if (a.data_handle() != b.data_handle()) return false;
    }
    else if (a.data_descriptor() != b.data_descriptor())
      return false;
    for (std::size_t i = 0; i < A::rank(); ++i)
      if (a.extent(i) != b.extent(i) || a.stride(i) != b.stride(i)) return false;
    return true;
  }
}

inline std::size_t ceil_div(std::size_t n, std::size_t d) { return n / d + (n % d != 0); }

template <class Out, class A, class B, class Axes>
auto choose_plan(Out const& out, A const& a, B const& b, Axes const& axes, std::size_t element_limit, auto fits)
{
  using Candidate = Plan<A::rank(), B::rank(), Out::rank()>;
  std::optional<Candidate> best;
  bool const identical = identical_inputs(a, b);
  auto m_orders = paired_orders(out, axes_from<Axes::lhs_surviving_rank>(0), a, axes.lhs_surviving);
  auto n_orders =
      paired_orders(out, axes_from<Axes::rhs_surviving_rank>(Axes::lhs_surviving_rank), b, axes.rhs_surviving);
  auto k_orders = paired_orders(a, axes.lhs_contracted, b, axes.rhs_contracted);
  for (auto const& [om, m] : m_orders)
    for (auto const& [on, n] : n_orders)
      for (auto const& [k, kb] : k_orders)
      {
        Candidate plan{operand(a, m, k), operand(b, kb, n), operand(out, om, on)};
        if constexpr (A::rank() == B::rank())
          plan.share = identical && plan.lhs.elements && plan.rhs.elements &&
                       plan.lhs.scratch_strides == plan.rhs.scratch_strides;
        auto rhs_elements = plan.share ? 0 : plan.rhs.elements;
        if (plan.lhs.elements > element_limit || rhs_elements > element_limit - plan.lhs.elements) continue;
        plan.elements = plan.lhs.elements + rhs_elements;
        if (plan.output.elements > element_limit - plan.elements) continue;
        plan.elements += plan.output.elements;
        if (!best || plan.elements < best->elements ||
            (plan.elements == best->elements && plan.output.elements < best->output.elements))
        {
          if (fits(plan)) best = plan;
        }
      }
  return best;
}

} // namespace uni20::linalg::detail::packed_contraction
