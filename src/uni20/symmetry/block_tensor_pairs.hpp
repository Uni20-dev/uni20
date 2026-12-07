/**
 * \file block_tensor_pairs.hpp
 * \ingroup symmetry
 * \brief Positional leg-pair contraction and partial trace for block tensors.
 */
#pragma once

#include <uni20/mdspan/diagonal_view.hpp>
#include <uni20/mdspan/transform_view.hpp>
#include <uni20/symmetry/block_tensor_contract.hpp>
#include <uni20/symmetry/block_tensor_permute.hpp>
#include <uni20/symmetry/block_tensor_repartition.hpp>
#include <uni20/tensor/allocate_like.hpp>
#include <uni20/tensor/copy_into.hpp>
#include <uni20/tensor/reductions.hpp>

#include <algorithm>
#include <array>
#include <optional>
#include <tuple>
#include <vector>

namespace uni20
{
/// \brief Two flattened domain-then-codomain leg positions, numbered from zero.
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

template <class Tensor, std::size_t Axis, bool Bend>
using adjacent_space_t =
    std::conditional_t<Bend,
                       std::remove_cvref_t<decltype(dual(std::declval<tensor_axis_space_t<Tensor, Axis> const&>()))>,
                       tensor_axis_space_t<Tensor, Axis>>;

template <class Left, class Right, AxisPair... Pairs> consteval bool compatible_contraction_pairs()
{
  if constexpr (!distinct_leg_positions<Left::order()>(std::array<std::size_t, sizeof...(Pairs)>{Pairs.first...}) ||
                !distinct_leg_positions<Right::order()>(std::array<std::size_t, sizeof...(Pairs)>{Pairs.second...}))
    return false;
  else
    return (std::same_as<adjacent_space_t<Left, Pairs.first, (Pairs.first < Left::domain_type::size())>,
                         adjacent_space_t<Right, Pairs.second, (Pairs.second >= Right::domain_type::size())>> &&
            ...);
}

// First put legs that cross the boundary at its right edge. Track their original positions
// through each bend, so the last within-side permutation can line up the requested pairs.
template <class Tensor, bool Left, AxisPair... Pairs> consteval auto adjacent_leg_plan()
{
  constexpr auto rank = Tensor::order();
  constexpr auto domain = Tensor::domain_type::size();
  constexpr std::array selected{(Left ? Pairs.first : Pairs.second)...};
  constexpr auto identity = make_identity_axis_permutation<rank>();
  struct Plan
  {
      std::array<std::size_t, rank> before;
      std::size_t bends;
      std::array<std::size_t, rank> after;
  };
  Plan plan{identity, 0, {}};
  auto paired = [&](auto axis) { return std::ranges::find(selected, axis) != selected.end(); };
  auto const first = Left ? 0 : domain;
  auto const last = Left ? domain : rank;
  auto next = first;
  for (auto axis = first; axis < last; ++axis)
    if (!paired(axis)) plan.before[next++] = axis;
  plan.bends = last - next;
  for (auto axis = first; axis < last; ++axis)
    if (paired(axis)) plan.before[next++] = axis;

  auto order = plan.before;
  auto boundary = order.begin() + domain;
  for (std::size_t i = 0; i < plan.bends; ++i)
  {
    if constexpr (Left)
    {
      std::rotate(boundary - 1, boundary, order.end());
      --boundary;
    }
    else
    {
      std::rotate(boundary, order.end() - 1, order.end());
      ++boundary;
    }
  }

  next = 0;
  auto append = [&](auto axis) { plan.after[next++] = std::ranges::find(order, axis) - order.begin(); };
  if constexpr (!Left)
    for (auto axis : selected)
      append(axis);
  for (auto axis : identity)
    if (!paired(axis)) append(axis);
  if constexpr (Left)
    for (auto axis : selected)
      append(axis);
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

template <MorphismSide Side, std::size_t Count, class Tensor> auto bend_pair_axes(Tensor const& tensor)
{
  auto view = repartition<Side, BoundaryEnd::Right>(tensor);
  if constexpr (Count == 1)
    return view;
  else
    return bend_pair_axes<Side, Count - 1>(view);
}

template <bool Left, AxisPair... Pairs, class Tensor> decltype(auto) adjacent_operand(Tensor const& tensor)
{
  constexpr auto plan = adjacent_leg_plan<Tensor, Left, Pairs...>();
  if constexpr (plan.bends == 0)
    return permute_pair_axes<plan.after>(tensor);
  else
  {
    constexpr auto side = Left ? MorphismSide::Domain : MorphismSide::Codomain;
    auto bent = bend_pair_axes<side, plan.bends>(permute_pair_axes<plan.before>(tensor));
    if constexpr (plan.after == make_identity_axis_permutation<Tensor::order()>())
      return bent;
    else
      return permute_pair_axes<plan.after>(bent);
  }
}

// Both positional operations assume the bosonic symmetric category, where exchanging legs carries unit weight.
// When BlockTensor gains a Category parameter, refine this shared operand constraint.
template <class T>
concept LocalPairOperand =
    LocalContractionSource<T> && !AsyncLocalBlockStorageFor<typename T::storage_policy, typename T::value_type,
                                                            T::key_coordinate_count(), T::dense_block_order()>;

} // namespace detail

/// \brief Contract the listed left/right legs, in pair order, through borrowed adjacent views.
/// \details On each result boundary the surviving left factors precede the surviving right
///          factors, in their original order. Opposite-side pairs require equal spaces;
///          same-side pairs require dual spaces. Labels and basis occurrences participate.
template <AxisPair... Pairs, detail::LocalPairOperand Left, detail::LocalPairOperand Right>
  requires(sizeof...(Pairs) > 0) && (detail::compatible_contraction_pairs<Left, Right, Pairs...>()) &&
          requires(Left const& l, Right const& r) {
            contract_adjacent<sizeof...(Pairs)>(detail::adjacent_operand<true, Pairs...>(l),
                                                detail::adjacent_operand<false, Pairs...>(r));
          }
auto contract(Left const& left, Right const& right, std::optional<Precision> requested = {})
{
  return contract_adjacent<sizeof...(Pairs)>(detail::adjacent_operand<true, Pairs...>(left),
                                             detail::adjacent_operand<false, Pairs...>(right), requested);
}

/// \brief Overwrite a fixed output with the positional contraction, zeroing extra stored blocks.
/// \pre Output storage is disjoint from both inputs.
template <AxisPair... Pairs, class Output, detail::LocalPairOperand Left, detail::LocalPairOperand Right>
  requires(sizeof...(Pairs) > 0) && (detail::compatible_contraction_pairs<Left, Right, Pairs...>()) &&
          requires(Output& out, Left const& l, Right const& r) {
            contract_adjacent<sizeof...(Pairs)>(out, detail::adjacent_operand<true, Pairs...>(l),
                                                detail::adjacent_operand<false, Pairs...>(r));
          }
void contract(Output& out, Left const& left, Right const& right, std::optional<Precision> requested = {})
{
  if (detail::same_pairwise_tensor_object(out, left) || detail::same_pairwise_tensor_object(out, right))
    throw std::invalid_argument("fixed BlockTensor contraction output must not be an input tensor");
  contract_adjacent<sizeof...(Pairs)>(out, detail::adjacent_operand<true, Pairs...>(left),
                                      detail::adjacent_operand<false, Pairs...>(right), requested);
}

namespace detail
{
template <class Tensor, AxisPair... Pairs> consteval bool compatible_trace_pairs()
{
  constexpr auto domain = Tensor::domain_type::size();
  if constexpr (!distinct_leg_positions<domain>(std::array<std::size_t, sizeof...(Pairs)>{Pairs.first...}) ||
                !distinct_leg_positions<Tensor::order()>(std::array<std::size_t, sizeof...(Pairs)>{Pairs.second...}) ||
                ((Pairs.second < domain) || ...))
    return false;
  else
    return (std::same_as<tensor_axis_space_t<Tensor, Pairs.first>, tensor_axis_space_t<Tensor, Pairs.second>> && ...);
}

template <std::size_t Rank, auto Pairs> consteval auto untraced_axes()
{
  std::array<std::size_t, Rank - 2 * Pairs.size()> free{};
  std::size_t next = 0;
  for (std::size_t i = 0; i < Rank; ++i)
    if (std::ranges::none_of(Pairs, [i](AxisPair pair) { return pair.first == i || pair.second == i; }))
      free[next++] = i;
  return free;
}

// A LocalSpace contributes a key coordinate only, a DenseSpace a dense axis only,
// and a BlockSpace both. Project the same leg pairs into each coordinate system.
template <auto Flags, AxisPair... Pairs> consteval auto filtered_trace_pairs()
{
  constexpr std::size_t count = (std::size_t{Flags[Pairs.first]} + ...);
  std::array<AxisPair, count> pairs{};
  std::size_t next = 0;
  auto index = [](auto axis) -> std::size_t { return std::count(Flags.begin(), Flags.begin() + axis, true); };
  for (auto pair : std::array{Pairs...})
    if (Flags[pair.first]) pairs[next++] = {index(pair.first), index(pair.second)};
  return pairs;
}

template <bool DomainSide, std::size_t Offset, AxisPair... Pairs, class Boundary>
auto trace_boundary(Boundary const& boundary)
{
  constexpr auto axes = [] {
    std::array<std::size_t, Boundary::size() - sizeof...(Pairs)> free{};
    std::size_t next = 0;
    for (std::size_t i = 0; i < Boundary::size(); ++i)
      if (((i + Offset != (DomainSide ? Pairs.first : Pairs.second)) && ...)) free[next++] = i;
    return free;
  }();
  return [&]<std::size_t... I>(std::index_sequence<I...>) {
    auto spaces = std::tuple{std::get<axes[I]>(boundary.spaces())...};
    if constexpr (DomainSide)
      return domain_from_tuple(std::move(spaces));
    else
      return codomain_from_tuple(std::move(spaces));
  }(std::make_index_sequence<axes.size()>{});
}

template <auto Pairs, std::size_t N> auto trace_key(BlockKey<N> const& key)
{
  constexpr auto free = untraced_axes<N, Pairs>();
  using Key = BlockKey<free.size()>;
  for (auto pair : Pairs)
    if (key.coordinate(pair.first) != key.coordinate(pair.second)) return std::optional<Key>{};
  std::array<std::size_t, free.size()> coords{};
  for (std::size_t i = 0; i < free.size(); ++i)
    coords[i] = key.coordinate(free[i]);
  return std::optional{Key{coords}};
}

template <auto Pairs, class Span> auto trace_diagonal_spec(Span source)
{
  if constexpr (mdspan_needs_conjugation_v<Span>)
    return uni20::conj(trace_diagonal_spec<Pairs>(uni20::conj(source)));
  else if constexpr (DiagonalMdspecLike<Span>)
  {
    // Identifying two axes of a generalized diagonal leaves exactly the same stored components.
    constexpr auto free = untraced_axes<Span::rank(), Pairs>();
    std::array<index_type, free.size() + Pairs.size()> shape{};
    std::size_t next = 0;
    for (auto axis : free)
      shape[next++] = source.extent(axis);
    for (auto pair : Pairs)
      shape[next++] = source.extent(pair.first);
    return make_diagonal_mdspan(dextents<index_type, shape.size()>{shape}, diagonal_components(source));
  }
  else
  {
    constexpr auto axes = [] {
      std::array<std::size_t, 2 * Pairs.size()> flat{};
      for (std::size_t i = 0; i < Pairs.size(); ++i)
      {
        flat[2 * i] = Pairs[i].first;
        flat[2 * i + 1] = Pairs[i].second;
      }
      return flat;
    }();
    return [&]<std::size_t... I>(std::index_sequence<I...>) {
      return diagonal_mdspec<axes[I]...>(source);
    }(std::make_index_sequence<axes.size()>{});
  }
}

template <auto Pairs, class Output, class Block>
void add_trace_block(Output& out, Block const& source, bool first, Precision p)
{
  using S = tensor_element_t<Block>;
  auto convert = [p](S const& x) { return scalar_at_precision<S>(x, p); };
  if constexpr (Pairs.empty())
  {
    if constexpr (has_runtime_precision_v<S>)
    {
      if (first)
        assign_transform(out, convert, source);
      else
        transform_inplace(out, [&](S const& old, S const& x) { return old + convert(x); }, source);
    }
    else if (first)
      copy(out, source);
    else
      transform_inplace(out, linalg::add{}, source);
  }
  else
  {
    auto diag = trace_diagonal_spec<Pairs>(mdspec_of(source));
    auto axes = []<std::size_t... I>(std::index_sequence<I...>) {
      return linalg::make_reduction_axes<decltype(diag)::rank()>((Output::rank() + I)...);
    }(std::make_index_sequence<Pairs.size()>{});
    auto reduce = [&](auto& dest) {
      auto span = mdspec_of(dest);
      auto selector = linalg::select_backend(
          linalg::sum_reduction_op<decltype(diag)::rank(), Pairs.size()>{.axes = axes}, dest, source);
      if constexpr (has_runtime_precision_v<S>)
      {
        // A zero-length sum has no input element from which to inherit precision.
        for (auto axis : axes.reduced)
          if (diag.extent(axis) == 0)
          {
            fill(dest, scalar_at_precision<S>(0, p));
            return;
          }
        auto rounded = transform_view(convert, diag);
        dispatch_sum(selector, span, rounded, axes);
      }
      else
        dispatch_sum(selector, span, diag, axes);
    };
    if (first)
      reduce(out);
    else
    {
      auto part = [&]<std::size_t... I>(std::index_sequence<I...>) {
        return make_tensor_like(uninitialized, out, p, out.extent(I)...);
      }(std::make_index_sequence<Output::rank()>{});
      reduce(part);
      transform_inplace(out, linalg::add{}, part);
    }
  }
}
} // namespace detail

/// \brief Trace matching domain/codomain pairs and return the surviving boundary in its original order.
/// \details Only equal traced basis occurrences contribute. The numerical reduction sums each
///          paired dense diagonal without conjugation. A result key with no contributions is absent.
/// \throws std::invalid_argument If paired space values (including labels) differ.
template <AxisPair... Pairs, detail::LocalPairOperand Tensor>
  requires(sizeof...(Pairs) > 0) &&
          (detail::compatible_trace_pairs<Tensor, Pairs...>()) && RealOrComplex<block_tensor_value_t<Tensor>>
auto partial_trace(Tensor const& tensor, std::optional<Precision> requested = {})
{
  constexpr auto domain_size = Tensor::domain_type::size();
  if (!((std::get<Pairs.first>(tensor.domain().spaces()) ==
         std::get<Pairs.second - domain_size>(tensor.codomain().spaces())) &&
        ...))
    throw std::invalid_argument("partial_trace: paired domain and codomain spaces differ");
  using S = block_tensor_value_t<Tensor>;
  auto p = detail::block_operation_precision<S>(requested, tensor);
  auto domain = detail::trace_boundary<true, 0, Pairs...>(tensor.domain());
  auto codomain = detail::trace_boundary<false, domain_size, Pairs...>(tensor.codomain());
  using Result = BlockTensor<S, decltype(domain), decltype(codomain), detail::default_pairwise_storage_t<Tensor>>;
  constexpr auto key_pairs = detail::filtered_trace_pairs<detail::key_axis_flags<Tensor>(), Pairs...>();
  constexpr auto dense_pairs = detail::filtered_trace_pairs<detail::dense_axis_flags<Tensor>(), Pairs...>();

  std::vector<typename Result::key_type> keys;
  for (auto const& key : tensor.stored_keys())
    if (auto projected = detail::trace_key<key_pairs>(key)) keys.push_back(*projected);
  std::ranges::sort(keys);
  keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
  auto out = detail::make_pairwise_contraction_result<Result>(tensor, tensor.symmetry(), std::move(domain),
                                                              std::move(codomain), std::move(keys));
  std::vector<bool> written(out.stored_block_count(), false);
  for (std::size_t i = 0; i < tensor.stored_block_count(); ++i)
    if (auto projected = detail::trace_key<key_pairs>(tensor.stored_keys()[i]))
    {
      auto ordinal = detail::stored_key_ordinal(out.stored_keys(), *projected);
      auto target = out.block_by_ordinal(ordinal);
      detail::add_trace_block<dense_pairs>(target, tensor.block_by_ordinal(i), !written[ordinal], p);
      written[ordinal] = true;
    }
  detail::record_block_output_precision(out, p);
  return out;
}
} // namespace uni20
