/**
 * \file block_tensor_trace.hpp
 * \ingroup symmetry
 * \brief Defines the planar trace of a bosonic BlockTensor at one end of its boundary.
 */

#pragma once

#include <uni20/core/runtime_precision.hpp>
#include <uni20/symmetry/block_tensor_concepts.hpp>
#include <uni20/symmetry/block_tensor_contract.hpp>
#include <uni20/symmetry/block_tensor_precision.hpp>
#include <uni20/symmetry/block_tensor_repartition.hpp>
#include <uni20/tensor/copy_into.hpp>
#include <uni20/tensor/diagonal.hpp>
#include <uni20/tensor/precision.hpp>
#include <uni20/tensor/reductions.hpp>
#include <uni20/tensor/transform.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <optional>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace uni20
{
namespace detail
{

// The joined legs are the first output and the first input, or the last output and the last input.
template <BoundaryEnd End, class Tensor> auto make_planar_trace_codomain(Tensor const& tensor)
{
  constexpr std::size_t size = block_tensor_codomain_t<Tensor>::size();
  return codomain_from_tuple(tuple_slice < End == BoundaryEnd::Left ? 1 : 0, size - 1 > (tensor.codomain().spaces()));
}

template <BoundaryEnd End, class Tensor> auto make_planar_trace_domain(Tensor const& tensor)
{
  constexpr std::size_t size = block_tensor_domain_t<Tensor>::size();
  return domain_from_tuple(tuple_slice < End == BoundaryEnd::Left ? 1 : 0, size - 1 > (tensor.domain().spaces()));
}

template <class Tensor, BoundaryEnd End> struct PlanarTraceTraits
{
    using tensor_type = std::remove_cvref_t<Tensor>;
    using source_codomain_type = typename tensor_type::codomain_type;
    using source_domain_type = typename tensor_type::domain_type;
    static constexpr std::size_t codomain_size = source_codomain_type::size();
    static constexpr std::size_t domain_size = source_domain_type::size();
    static constexpr bool left = End == BoundaryEnd::Left;

    static constexpr std::size_t codomain_index = left ? 0 : codomain_size - 1;
    static constexpr std::size_t domain_index = left ? 0 : domain_size - 1;
    using traced_space_type = typename source_codomain_type::template space_type<codomain_index>;
    static constexpr bool traced_has_key = BlockTensorSpaceTraits<traced_space_type>::has_block_coordinate;
    static constexpr bool traced_has_dense_axis = BlockTensorSpaceTraits<traced_space_type>::has_dense_axis;

    // Positions of the joined legs among the key coordinates and among the dense axes of a block.
    static constexpr std::size_t key_count = tensor_type::key_coordinate_count();
    static constexpr std::size_t codomain_key_count = BoundaryBlockShape<source_codomain_type>::key_coordinate_count;
    static constexpr std::size_t codomain_key_position = left ? 0 : codomain_key_count - 1;
    static constexpr std::size_t domain_key_position = left ? codomain_key_count : key_count - 1;
    static constexpr std::size_t result_key_count = key_count - (traced_has_key ? 2 : 0);
    using result_key_type = BlockKey<result_key_count>;

    static constexpr std::size_t dense_order = tensor_type::dense_block_order();
    static constexpr std::size_t codomain_dense_count = BoundaryBlockShape<source_codomain_type>::dense_block_order;
    static constexpr std::size_t codomain_dense_axis = left ? 0 : codomain_dense_count - 1;
    static constexpr std::size_t domain_dense_axis = left ? codomain_dense_count : dense_order - 1;

    using codomain_type = decltype(make_planar_trace_codomain<End>(std::declval<tensor_type const&>()));
    using domain_type = decltype(make_planar_trace_domain<End>(std::declval<tensor_type const&>()));

    static auto joined_coordinates_match(typename tensor_type::key_type const& key) -> bool
    {
      if constexpr (traced_has_key)
        return key.coordinate(codomain_key_position) == key.coordinate(domain_key_position);
      else
        return true;
    }

    static auto make_result_key(typename tensor_type::key_type const& key) -> result_key_type
    {
      std::array<std::size_t, result_key_count> coordinates{};
      std::size_t output = 0;
      for (std::size_t axis = 0; axis < key_count; ++axis)
      {
        if (traced_has_key && (axis == codomain_key_position || axis == domain_key_position)) continue;
        coordinates[output++] = key.coordinate(axis);
      }
      return result_key_type{coordinates};
    }
};

template <class Tensor, BoundaryEnd End>
concept PlanarTraceSource =
    BosonicAbelianBlockTensor<Tensor> && !DiagonalBlockTensorView<Tensor> &&
    (block_tensor_codomain_t<Tensor>::size() > 0) && (block_tensor_domain_t<Tensor>::size() > 0) &&
    std::same_as<
        typename PlanarTraceTraits<Tensor, End>::traced_space_type,
        typename block_tensor_domain_t<Tensor>::template space_type<PlanarTraceTraits<Tensor, End>::domain_index>>;

template <class Traits> struct PlanarTraceBinding
{
    std::size_t source_ordinal;
    typename Traits::result_key_type result_key;
    std::size_t result_ordinal;
};

// Add one contribution to a result block. The first contribution overwrites the block, so the block
// needs no initialization, and the others are added to it.
template <class OutputBlock, class Contribution>
void accumulate_planar_trace_contribution(OutputBlock&& output, Contribution const& contribution, bool initializes)
{
  if (initializes)
    uni20::copy(std::forward<OutputBlock>(output), contribution);
  else
    uni20::transform_inplace(std::forward<OutputBlock>(output), linalg::add{}, contribution);
}

// The same for a contribution that is the sum of the last axis of a diagonal, the joined axis.
template <class OutputBlock, class Diagonal>
void accumulate_planar_trace_diagonal(OutputBlock&& output, Diagonal const& diagonal, bool initializes)
{
  constexpr std::ptrdiff_t joined_axis = -1;
  if (initializes)
    uni20::sum(std::forward<OutputBlock>(output), diagonal, joined_axis);
  else
    accumulate_planar_trace_contribution(std::forward<OutputBlock>(output), uni20::sum(diagonal, joined_axis), false);
}

// One contribution of a stored block at the operation precision: the block with its joined legs
// summed along their diagonal. The dense sums and copies use the arithmetic of the values they are
// given, so runtime scalars are first converted to a finite operation precision; only the values
// that are read are converted. A joined leg may have no extent. The sum then has no terms, and for
// runtime scalars it would be an exact zero, which has no precision, so that case writes zeros at
// the operation precision instead. Exact mode keeps the arithmetic of the stored values.
template <class Traits, class OutputBlock, class SourceBlock>
void accumulate_planar_trace_block(OutputBlock&& output, SourceBlock const& source, bool initializes,
                                   [[maybe_unused]] Precision p)
{
  using value_type = typename Traits::tensor_type::value_type;
  if constexpr (Traits::traced_has_dense_axis)
  {
    auto const diagonal = diagonal_view<Traits::codomain_dense_axis, Traits::domain_dense_axis>(source);
    if constexpr (has_runtime_precision_v<value_type>)
    {
      if (!p.is_exact())
      {
        if (source.extent(Traits::codomain_dense_axis) == 0)
        {
          if (initializes) uni20::fill(std::forward<OutputBlock>(output), scalar_at_precision<value_type>(0, p));
          return;
        }
        accumulate_planar_trace_diagonal(std::forward<OutputBlock>(output), at_precision(diagonal, p), initializes);
        return;
      }
    }
    accumulate_planar_trace_diagonal(std::forward<OutputBlock>(output), diagonal, initializes);
  }
  else
  {
    if constexpr (has_runtime_precision_v<value_type>)
    {
      if (!p.is_exact())
      {
        accumulate_planar_trace_contribution(std::forward<OutputBlock>(output), at_precision(source, p), initializes);
        return;
      }
    }
    accumulate_planar_trace_contribution(std::forward<OutputBlock>(output), source, initializes);
  }
}

} // namespace detail

/// \brief Join the legs at one end of a bosonic BlockTensor's boundary and sum over them.
/// \details For \f$t:(V_1,\dots,V_m,X)\leftarrow(W_1,\dots,W_n,X)\f$, `trace<BoundaryEnd::Right>(t)`
///          is the map \f$(V_1,\dots,V_m)\leftarrow(W_1,\dots,W_n)\f$ that sums over \f$X\f$.
///          `trace<BoundaryEnd::Left>` joins the first output to the first input. The joined legs
///          are neighbours in the cyclic word, so the trace is planar. Repeating it gives the full
///          trace of a map whose domain equals its codomain.
///
///          A source block contributes only when the two joined legs select the same sector.
///          Within a block the joined dense axes are summed along their diagonal; blocks that
///          differ only in the joined sector are added into the same result block. For the
///          bosonic Abelian symmetries the coefficient of every contribution is one.
///
///          One operation precision is resolved before any block is read, as for a contraction.
///          A fixed scalar requires its native precision. Runtime scalars are converted to a
///          finite operation precision before they are summed, and the result has that
///          precision before any block is written, so every result value and every zero of a
///          complete result has it. In exact mode the stored values are summed in their own
///          arithmetic, which requires exact operands.
///
///          The joined spaces must be exactly equal, as for a composition. A trace that joins
///          legs that are not neighbours, such as closing a lattice into a torus, is a crossing
///          and is not this operation.
/// \tparam End End of the boundary whose two legs are joined.
/// \tparam OutputStorage Local storage for the owning result. A complete policy also stores
///                       legal zero result blocks.
/// \param tensor Source tensor or view, with blocks stored as strided dense arrays.
/// \param requested Optional operation precision; otherwise use the logical default of \p tensor.
/// \return Owning tensor over the remaining legs.
/// \throws std::invalid_argument If the joined spaces differ, or if \p requested is not the
///         native precision of a fixed scalar.
/// \throws std::logic_error If a runtime tensor has no default precision and none is requested.
template <BoundaryEnd End, class OutputStorage = detail::DefaultPairwiseContractionStorage, class Tensor>
  requires detail::PlanarTraceSource<Tensor, End> && detail::LocalContractionSource<Tensor>
auto trace(Tensor const& tensor, std::optional<Precision> requested = {})
{
  using traits = detail::PlanarTraceTraits<Tensor, End>;
  using selected_output_storage =
      detail::selected_pairwise_storage_t<OutputStorage, detail::default_pairwise_storage_t<Tensor>>;
  using value_type = block_tensor_value_t<Tensor>;
  using result_type = BlockTensor<value_type, typename traits::codomain_type, typename traits::domain_type,
                                  selected_output_storage, block_tensor_category_t<Tensor>>;
  using binding_type = detail::PlanarTraceBinding<traits>;

  if (!(tensor.codomain().template space<traits::codomain_index>() ==
        tensor.domain().template space<traits::domain_index>()))
  {
    throw std::invalid_argument("BlockTensor planar trace requires exactly equal joined spaces");
  }
  auto const p = detail::block_operation_precision<value_type>(requested, tensor);

  std::vector<binding_type> bindings;
  auto const source_keys = tensor.stored_keys();
  for (std::size_t ordinal = 0; ordinal < source_keys.size(); ++ordinal)
  {
    if (traits::joined_coordinates_match(source_keys[ordinal]))
      bindings.push_back({.source_ordinal = ordinal,
                          .result_key = traits::make_result_key(source_keys[ordinal]),
                          .result_ordinal = 0});
  }
  std::vector<typename traits::result_key_type> result_keys;
  result_keys.reserve(bindings.size());
  for (auto const& binding : bindings)
    result_keys.push_back(binding.result_key);
  std::ranges::sort(result_keys);
  result_keys.erase(std::unique(result_keys.begin(), result_keys.end()), result_keys.end());

  auto result = detail::make_pairwise_contraction_result<result_type>(
      tensor, tensor.symmetry(), detail::make_planar_trace_codomain<End>(tensor),
      detail::make_planar_trace_domain<End>(tensor), std::move(result_keys));
  detail::declare_block_output_precision(result, p);
  for (auto& binding : bindings)
    binding.result_ordinal = detail::stored_key_ordinal(result.stored_keys(), binding.result_key);
  if constexpr (CompleteBlockStorage<selected_output_storage>)
    detail::zero_unbound_pairwise_output_blocks(result, bindings, p);

  std::ranges::stable_sort(bindings, {}, &binding_type::result_ordinal);
  std::vector<std::size_t> group_offsets{0};
  for (std::size_t index = 1; index < bindings.size(); ++index)
  {
    if (bindings[index - 1].result_ordinal != bindings[index].result_ordinal) group_offsets.push_back(index);
  }
  if (!bindings.empty()) group_offsets.push_back(bindings.size());

  auto execute_group = [&](std::size_t group) {
    std::size_t const first = group_offsets[group];
    std::size_t const last = group_offsets[group + 1];
    auto output_block = result.block_by_ordinal(bindings[first].result_ordinal);
    for (std::size_t index = first; index < last; ++index)
    {
      auto const source_block = tensor.block_by_ordinal(bindings[index].source_ordinal);
      detail::accumulate_planar_trace_block<traits>(output_block, source_block, index == first, p);
    }
  };
  detail::execute_block_batch(typename selected_output_storage::block_execution_policy{}, group_offsets.size() - 1,
                              execute_group);
  return result;
}

} // namespace uni20
