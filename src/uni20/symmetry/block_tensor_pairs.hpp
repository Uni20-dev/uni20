/**
 * \file block_tensor_pairs.hpp
 * \ingroup symmetry
 * \brief Positional leg-pair contraction and partial trace for block tensors.
 */
#pragma once

#include <uni20/symmetry/block_tensor_adjoint.hpp>
#include <uni20/symmetry/block_tensor_contract.hpp>
#include <uni20/symmetry/block_tensor_permute.hpp>
#include <uni20/symmetry/block_tensor_repartition.hpp>
#include <uni20/symmetry/block_tensor_trace.hpp>
#include <uni20/tensor/conjugate_inplace.hpp>

#include <array>
#include <concepts>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <utility>

namespace uni20
{
/// \brief Zero-based positions in the original codomain-then-domain order.
/// \details The positions name a left and a right leg in `contract_pairs`, or an output
///          and an input of the same tensor in `partial_trace`.
struct AxisPair
{
    std::size_t first;
    std::size_t second;
};

namespace detail
{
template <std::size_t Rank, std::size_t Count>
consteval bool distinct_leg_positions(std::array<std::size_t, Count> const& axes)
{
  std::array<bool, Rank> seen{};
  for (auto axis : axes)
  {
    if (axis >= Rank || seen[axis]) return false;
    seen[axis] = true;
  }
  return true;
}

// A positional call permits crossings. Gate even a planar list on the same category.
template <class T>
concept LocalPairOperand = BosonicAbelianBlockTensor<T> && LocalContractionSource<T>;

template <class Left, class Right, AxisPair... Pairs>
concept DistinctContractionPairs = sizeof...(Pairs) > 0 &&
                                   distinct_leg_positions<Left::order()>(std::array{Pairs.first...}) &&
                                   distinct_leg_positions<Right::order()>(std::array{Pairs.second...});

// At the right end, bend selected left outputs into inputs, or selected right
// inputs into outputs. The cut reverses the bent group. Track original positions
// through the cut so the final permutation can put the seam in pair order.
template <class Tensor, bool Left, AxisPair... Pairs> consteval auto adjacent_leg_plan()
{
  constexpr auto rank = Tensor::order();
  constexpr auto outputs = Tensor::codomain_type::size();
  constexpr std::array selected{(Left ? Pairs.first : Pairs.second)...};
  constexpr auto identity = make_identity_axis_permutation<rank>();
  constexpr auto bends = (std::size_t{0} + ... + (Left ? Pairs.first < outputs : Pairs.second >= outputs));
  constexpr auto new_outputs = Left ? outputs - bends : outputs + bends;
  constexpr auto cut = make_cut_factor_permutation<outputs, rank, new_outputs, 0>();
  struct Plan
  {
      std::array<std::size_t, rank> before;
      std::size_t bends;
      std::array<std::size_t, rank> after;
  };
  Plan plan{identity, bends, {}};
  std::array<bool, rank> paired{};
  for (auto axis : selected)
    paired[axis] = true;
  auto const first = Left ? 0 : outputs;
  auto const last = Left ? outputs : rank;
  auto next = first;
  for (auto axis = first; axis < last; ++axis)
    if (!paired[axis]) plan.before[next++] = axis;
  for (auto axis = first; axis < last; ++axis)
    if (paired[axis]) plan.before[next++] = axis;

  // contract_adjacent joins a left domain suffix to a right codomain prefix.
  std::array<std::size_t, rank> position{};
  for (auto axis : identity)
    position[plan.before[cut[axis]]] = axis;
  next = 0;
  if constexpr (!Left)
    for (auto axis : selected)
      plan.after[next++] = position[axis];
  for (auto axis : identity)
    if (!paired[axis]) plan.after[next++] = position[axis];
  if constexpr (Left)
    for (auto axis : selected)
      plan.after[next++] = position[axis];
  return plan;
}

template <auto Axes, class Tensor> decltype(auto) permute_pair_axes(Tensor const& tensor)
{
  if constexpr (Axes == make_identity_axis_permutation<Tensor::order()>())
    return (tensor);
  else
    return [&]<std::size_t... I>(std::index_sequence<I...>) {
      return permute<Axes[I]...>(tensor);
    }(std::make_index_sequence<Axes.size()>{});
}

template <bool Left, AxisPair... Pairs, class Tensor> decltype(auto) adjacent_operand(Tensor const& tensor)
{
  constexpr auto plan = adjacent_leg_plan<Tensor, Left, Pairs...>();
  if constexpr (plan.bends == 0)
    return permute_pair_axes<plan.after>(tensor);
  else
  {
    constexpr auto side = Left ? MorphismSide::Codomain : MorphismSide::Domain;
    auto bent = repartition<side, BoundaryEnd::Right, plan.bends>(permute_pair_axes<plan.before>(tensor));
    if constexpr (plan.after == make_identity_axis_permutation<Tensor::order()>())
      return bent;
    else
      return permute_pair_axes<plan.after>(bent);
  }
}

template <class Tensor, AxisPair... Pairs> consteval bool compatible_trace_pairs()
{
  constexpr auto outputs = Tensor::codomain_type::size();
  if constexpr (!distinct_leg_positions<Tensor::order()>(std::array{Pairs.first..., Pairs.second...}) ||
                !((Pairs.first < outputs && Pairs.second >= outputs) && ...))
    return false;
  else
    return (std::same_as<tensor_axis_space_t<Tensor, Pairs.first>, tensor_axis_space_t<Tensor, Pairs.second>> && ...);
}

// Close the rightmost pair first. Reverse both selected suffixes so the
// reductions run in the caller's order and leave both sets of survivors stable.
template <class Tensor, AxisPair... Pairs> consteval auto trace_pair_axes()
{
  constexpr auto outputs = Tensor::codomain_type::size();
  constexpr auto rank = Tensor::order();
  std::array<bool, rank> paired{};
  std::array<std::size_t, rank> axes{};
  auto out = outputs;
  auto in = rank;
  ((paired[Pairs.first] = paired[Pairs.second] = true, axes[--out] = Pairs.first, axes[--in] = Pairs.second), ...);
  out = 0;
  in = outputs;
  for (std::size_t axis = 0; axis < outputs; ++axis)
    if (!paired[axis]) axes[out++] = axis;
  for (std::size_t axis = outputs; axis < rank; ++axis)
    if (!paired[axis]) axes[in++] = axis;
  return axes;
}

template <std::size_t Count, class Tensor> auto trace_right_pairs(Tensor const& tensor, Precision p)
{
  if constexpr (Count == 1)
    return trace<BoundaryEnd::Right>(tensor, p);
  else
    return trace_right_pairs<Count - 1>(trace<BoundaryEnd::Right>(tensor, p), p);
}

} // namespace detail

/// \brief Contract the listed left/right legs, in pair order, through borrowed adjacent views.
/// \details On each result boundary the surviving left factors precede the surviving right
///          factors, in their original order. Opposite-side pairs require equal spaces;
///          same-side pairs require dual spaces. Labels and basis occurrences participate.
///          The borrowed views preserve the payload. The adjacent contraction validates
///          all joined spaces before planning block products.
/// \throws std::invalid_argument If the symmetries or the joined space values differ.
template <AxisPair... Pairs, detail::LocalPairOperand Left, detail::LocalPairOperand Right>
  requires detail::DistinctContractionPairs<Left, Right, Pairs...> && requires(Left const& l, Right const& r) {
    contract_adjacent<sizeof...(Pairs)>(detail::adjacent_operand<true, Pairs...>(l),
                                        detail::adjacent_operand<false, Pairs...>(r));
  }
auto contract_pairs(Left const& left, Right const& right, std::optional<Precision> requested = {})
{
  return contract_adjacent<sizeof...(Pairs)>(detail::adjacent_operand<true, Pairs...>(left),
                                             detail::adjacent_operand<false, Pairs...>(right), requested);
}

/// \brief Overwrite a fixed output with the positional contraction, zeroing extra stored blocks.
/// \pre Output storage is disjoint from both inputs.
template <AxisPair... Pairs, class Output, detail::LocalPairOperand Left, detail::LocalPairOperand Right>
  requires detail::DistinctContractionPairs<Left, Right, Pairs...> &&
           requires(Output& out, Left const& l, Right const& r) {
             contract_adjacent<sizeof...(Pairs)>(out, detail::adjacent_operand<true, Pairs...>(l),
                                                 detail::adjacent_operand<false, Pairs...>(r));
           }
void contract_pairs(Output& out, Left const& left, Right const& right, std::optional<Precision> requested = {})
{
  if (detail::same_pairwise_tensor_object(out, left) || detail::same_pairwise_tensor_object(out, right))
    throw std::invalid_argument("fixed BlockTensor contraction output must not be an input tensor");
  contract_adjacent<sizeof...(Pairs)>(out, detail::adjacent_operand<true, Pairs...>(left),
                                      detail::adjacent_operand<false, Pairs...>(right), requested);
}

/// \brief Trace one or more disjoint output/input pairs of a bosonic Abelian tensor.
/// \details Surviving legs retain their order on each side. Each pair is closed by a
///          right-end trace at the same operation precision, in the order listed.
/// \throws std::invalid_argument If any joined spaces differ, including labels.
template <AxisPair... Pairs, detail::LocalPairOperand Tensor>
  requires(!DiagonalBlockTensorView<Tensor>) && (sizeof...(Pairs) > 0) &&
          (detail::compatible_trace_pairs<Tensor, Pairs...>())
auto partial_trace(Tensor const& tensor, std::optional<Precision> requested = {})
{
  if (!((detail::source_factor_space<Pairs.first>(tensor) == detail::source_factor_space<Pairs.second>(tensor)) && ...))
    throw std::invalid_argument("BlockTensor partial trace requires exactly equal joined spaces");
  auto const p = detail::block_operation_precision<block_tensor_value_t<Tensor>>(requested, tensor);
  constexpr auto axes = detail::trace_pair_axes<Tensor, Pairs...>();
  using block = block_tensor_const_block_t<Tensor>;
  if constexpr (!ImmediateBlockTensorView<Tensor> && mdspan_needs_conjugation_v<tensor_mdspec_t<block>>)
  {
    // Device reductions read raw strided operands. Conjugation commutes with
    // the trace, so cancel the lazy accessor and conjugate the smaller result.
    auto source = uni20::conj(tensor);
    auto result = detail::trace_right_pairs<sizeof...(Pairs)>(detail::permute_pair_axes<axes>(source), p);
    for (std::size_t i = 0; i < result.stored_block_count(); ++i)
      uni20::conjugate_inplace(result.block_by_ordinal(i));
    return result;
  }
  else
    return detail::trace_right_pairs<sizeof...(Pairs)>(detail::permute_pair_axes<axes>(tensor), p);
}
} // namespace uni20
