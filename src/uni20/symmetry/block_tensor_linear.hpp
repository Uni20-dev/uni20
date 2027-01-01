/**
 * \file block_tensor_linear.hpp
 * \ingroup symmetry
 * \brief Defines structure-preserving linear operations on BlockTensor values.
 */

#pragma once

#include <uni20/async/debug_scheduler.hpp>
#include <uni20/common/trace.hpp>
#include <uni20/config.hpp>
#include <uni20/core/math.hpp>
#include <uni20/core/scalar_concepts.hpp>
#include <uni20/linalg/async/transform.hpp>
#include <uni20/linalg/elementwise_functions.hpp>
#include <uni20/mdspan/mdspec.hpp>
#include <uni20/symmetry/block_tensor.hpp>
#include <uni20/symmetry/block_tensor_concepts.hpp>
#include <uni20/symmetry/block_tensor_precision.hpp>
#include <uni20/tensor/copy_into.hpp>
#include <uni20/tensor/reductions.hpp>
#include <uni20/tensor/transform.hpp>

#if UNI20_BACKEND_CUDA
#include <uni20/linalg/backends/cuda/partitioned_buffer_linear.hpp>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <functional>
#include <memory>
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

template <class Lhs, class Rhs>
concept SameBlockBoundaries =
    PlanarBlockTensor<Lhs, Rhs> &&
    std::same_as<typename block_tensor_type_t<Lhs>::key_type, typename block_tensor_type_t<Rhs>::key_type> &&
    std::same_as<typename block_tensor_type_t<Lhs>::domain_type, typename block_tensor_type_t<Rhs>::domain_type> &&
    std::same_as<typename block_tensor_type_t<Lhs>::codomain_type, typename block_tensor_type_t<Rhs>::codomain_type>;

template <class Output, class Input>
concept CompatibleBlockTensorValues =
    SameBlockBoundaries<Output, Input> && BlockInputFor<block_tensor_value_t<Output>, Input> &&
    (ImmediateBlockTensorView<Output> || MutableAsyncBlockTensorView<Output> ||
     std::same_as<block_tensor_value_t<Output>, block_tensor_value_t<Input>>);

template <class Lhs, class Rhs> using linear_result_t = block_binary_result_t<std::plus<>, Lhs, Rhs>;

template <class Lhs, class Rhs>
concept CompatibleLinearInputs = SameBlockBoundaries<Lhs, Rhs> && BlockInputFor<linear_result_t<Lhs, Rhs>, Lhs> &&
                                 BlockInputFor<linear_result_t<Lhs, Rhs>, Rhs>;

// CUDA linear operations require equal scalar types. The marker is then
// redundant, and the original descriptor also retains packed-buffer access.
template <class Input> auto const& linear_source(Input const& input)
{
#if UNI20_BACKEND_CUDA
  if constexpr (requires { input.stored_source(); } && CudaBlockPrecisionConversion<block_tensor_value_t<Input>, Input>)
    return unmarked_block_source(input);
  else
#endif
    return input;
}

// Resolve the precision before visiting any output key. Unlabelled operations
// retain the element-wise rules, but a marker needs a finite working precision.
template <class... Inputs> void require_linear_precision(std::optional<Precision> p, Inputs const&... inputs)
{
  if constexpr ((AssumedExactTensor<block_tensor_const_block_t<Inputs>> || ...))
    if (!p || p->is_exact())
      throw std::invalid_argument("assume_exact: use at_precision(x, p) to supply a finite working precision");
  if (p) (require_block_precision(inputs, *p), ...);
}

template <class Output, class... Inputs>
auto linear_output_precision(Output const& output, Inputs const&... inputs) -> std::optional<Precision>
{
  using S = block_tensor_value_t<Output>;
  if constexpr (has_runtime_precision_v<S>)
  {
    auto p = common_precision_label(output);
    require_linear_precision(p, inputs...);
    return p;
  }
  else if constexpr (FixedFloating<S>)
    return native_precision<S>();
  else
    return {};
}

template <class Lhs, class Rhs> auto linear_result_precision(Lhs const& lhs, Rhs const& rhs) -> std::optional<Precision>
{
  using S = linear_result_t<Lhs, Rhs>;
  if constexpr (has_runtime_precision_v<S>)
  {
    auto p = common_precision_label(lhs, rhs);
    require_linear_precision(p, lhs, rhs);
    return p;
  }
  else if constexpr (FixedFloating<S>)
    return native_precision<S>();
  else
    return {};
}

template <class S, bool Marked> struct round_linear_value
{
    using precision_transform_tag = void;
    std::optional<Precision> p;

    UNI20_HOST_DEVICE S operator()(S const& value) const
    {
      // Keep rational operands exact through arithmetic with a finite value.
      // Rounding a fraction before the addition can change the final bit.
      if (!p || (!Marked && value.is_exact())) return value;
      return convert_tensor_element<S, S, Marked>{*p}(value);
    }
};

// A mapped view such as adjoint(assume_exact(a)) holds the marker on each
// block. Keep the mapping and conjugation when exposing its device accessor.
template <TensorView Block> decltype(auto) linear_block_source(Block const& block)
{
  if constexpr (AssumedExactTensor<Block> && !ImmediateTensorView<Block>)
    return stored_view(block, operand_mdspec(block));
  else
    return (block);
}

// Keep each block's mapping and read logical entries at the operation precision.
// In particular a diagonal is still a diagonal and no block is materialized.
template <class S, TensorView Block> decltype(auto) linear_operand(Block const& block, std::optional<Precision> p)
{
  using From = tensor_element_t<Block>;
  if constexpr (!ImmediateTensorView<Block> || (std::same_as<From, S> && !has_runtime_precision_v<S>))
    return linear_block_source(block);
  else
  {
    constexpr bool marked = AssumedExactTensor<Block>;
    auto convert = [&] {
      if constexpr (has_runtime_precision_v<S>)
        return round_linear_value<S, marked>{p};
      else
        return convert_tensor_element<S, From, marked>{native_precision<S>()};
    }();
    auto span = transform_view(convert, conversion_input(block));
    using Selector = std::remove_cvref_t<decltype(block.backend_selector())>;
    return MdspecTensorView<decltype(span), decltype(span), tensor_storage_policy_t<decltype(block)>, Selector>{
        span, span, {}, block.backend_selector()};
  }
}

// Choose once per read epoch, as for an immediate batch. Even an identity
// transform would copy every MPFR or MPC value out of its source.
template <class S, class Operation, TensorView... Inputs>
auto with_linear_operands(std::optional<Precision> p, Operation operation, Inputs const&... inputs)
{
  if constexpr (((std::same_as<S, tensor_element_t<Inputs>> && !AssumedExactTensor<Inputs>) && ...))
  {
    if constexpr (!has_runtime_precision_v<S>)
      return operation(inputs...);
    else if (!p || ((common_precision_label(inputs) == p) && ...))
      return operation(inputs...);
  }
  return operation(linear_operand<S>(inputs, p)...);
}

// The read buffers keep the source tensors alive until the transform completes.
// Round before arithmetic, including when a fixed output selects fewer bits.
template <bool Inplace = false, class Output, class Function, class... Inputs>
void schedule_linear_block(async::Async<Output>& output, std::optional<Precision> p, Function function,
                           async::Async<Inputs> const&... inputs)
{
  using S = tensor_element_t<Output>;
  validate_async_transform_aliasing(output, inputs...);
  auto apply = [p, function = std::move(function)](Output& out, auto const&... values) {
    auto transform = [&](auto const&... operands) {
      if constexpr (Inplace)
        uni20::transform_inplace(out, function, operands...);
      else
        uni20::assign_transform(out, function, operands...);
    };
    with_linear_operands<S>(p, transform, values...);
  };
  auto task = co_write_block(std::move(apply), p, output.write(), inputs.read()...);
  task.debug_name(Inplace ? "transform_inplace" : "assign_transform");
  async::schedule(std::move(task));
}

template <class Output, class V> auto linear_factor(Output const& output, V const& value)
{
  using S = block_tensor_value_t<Output>;
  if constexpr (has_runtime_precision_v<S>)
  {
    using R = scale_factor_t<S, V>;
    if constexpr (AssumedExactScalar<V> || FixedFloating<V>)
    {
      auto p = precision_of(output);
      if (p.is_exact()) throw std::invalid_argument("a stored coefficient needs a finite working precision");
      return scalar_at_precision<R>(value, p);
    }
    else if constexpr (has_runtime_precision_v<V>)
    {
      if (auto p = common_precision_label(output); p && !value.is_exact()) return scalar_at_precision<R>(value, *p);
      return value;
    }
    else
      return value;
  }
  else
    return scale_factor<S>(value);
}

template <class Output, class... Inputs>
concept CompatibleLinearOutputRepresentation =
    BlockTensorView<Output> && (BlockTensorView<Inputs> && ...) &&
    (!DiagonalBlockTensorView<Output> || (DiagonalBlockTensorView<Inputs> && ...));

template <class OutputStorage, class FirstInput, class... OtherInputs>
concept CompatibleLinearOutputStorage =
    BlockTensorStorage<OutputStorage> && BlockTensorView<FirstInput> && (BlockTensorView<OtherInputs> && ...) &&
    (!DiagonalBlockStorage<OutputStorage> ||
     (DiagonalBlockTensorView<FirstInput> && (DiagonalBlockTensorView<OtherInputs> && ...))) &&
    ((ImmediateBlockTensorView<FirstInput> && (ImmediateBlockTensorView<OtherInputs> && ...) &&
      ImmediateLocalBlockStorageFor<OutputStorage, block_tensor_value_t<FirstInput>,
                                    block_tensor_type_t<FirstInput>::key_coordinate_count(),
                                    block_tensor_type_t<FirstInput>::dense_block_order()>) ||
#if UNI20_BACKEND_CUDA
     (std::same_as<typename OutputStorage::leaf_storage_policy, CudaStorage> &&
      requires(FirstInput const& input) { input.allocation_context(); } &&
      std::same_as<typename block_tensor_type_t<FirstInput>::storage_policy, OutputStorage> &&
      (std::same_as<typename block_tensor_type_t<OtherInputs>::storage_policy, OutputStorage> && ...)) ||
#endif
     (AsyncBlockTensorView<FirstInput> && (AsyncBlockTensorView<OtherInputs> && ...) &&
      AsyncLocalBlockStorageFor<OutputStorage, block_tensor_value_t<FirstInput>,
                                block_tensor_type_t<FirstInput>::key_coordinate_count(),
                                block_tensor_type_t<FirstInput>::dense_block_order()>));

template <class Lhs, class Rhs> void require_compatible_block_tensor_values(Lhs const& lhs, Rhs const& rhs)
{
  if (lhs.symmetry() != rhs.symmetry())
  {
    throw std::invalid_argument("BlockTensor linear operation requires matching symmetries");
  }
  if (lhs.domain() != rhs.domain() || lhs.codomain() != rhs.codomain())
  {
    throw std::invalid_argument("BlockTensor linear operation requires exactly equal boundaries");
  }
}

template <class Superset, class Subset> void require_stored_key_superset(Superset const& superset, Subset const& subset)
{
  if (!std::ranges::includes(superset.stored_keys(), subset.stored_keys()))
  {
    throw std::invalid_argument("fixed BlockTensor output does not store every required input block");
  }
}

template <BlockTensorView Tensor>
auto find_stored_key_ordinal(Tensor const& tensor, block_tensor_key_t<Tensor> const& key) -> std::optional<std::size_t>
{
  auto const found = std::ranges::lower_bound(tensor.stored_keys(), key);
  if (found == tensor.stored_keys().end() || *found != key) return std::nullopt;
  return static_cast<std::size_t>(found - tensor.stored_keys().begin());
}

template <class Lhs, class Rhs>
auto stored_key_union(Lhs const& lhs, Rhs const& rhs) -> std::vector<typename block_tensor_type_t<Lhs>::key_type>
{
  using key_type = typename block_tensor_type_t<Lhs>::key_type;
  std::vector<key_type> result;
  result.reserve(lhs.stored_block_count() + rhs.stored_block_count());
  std::ranges::set_union(lhs.stored_keys(), rhs.stored_keys(), std::back_inserter(result));
  return result;
}

struct BlockIntersectionBinding
{
    std::size_t lhs_ordinal;
    std::size_t rhs_ordinal;
};

template <class Lhs, class Rhs>
auto stored_key_intersection_bindings(Lhs const& lhs, Rhs const& rhs) -> std::vector<BlockIntersectionBinding>
{
  std::vector<BlockIntersectionBinding> result;
  result.reserve(std::min(lhs.stored_block_count(), rhs.stored_block_count()));
  auto const lhs_keys = lhs.stored_keys();
  auto const rhs_keys = rhs.stored_keys();
  std::size_t lhs_ordinal = 0;
  std::size_t rhs_ordinal = 0;
  while (lhs_ordinal < lhs_keys.size() && rhs_ordinal < rhs_keys.size())
  {
    if (lhs_keys[lhs_ordinal] < rhs_keys[rhs_ordinal])
    {
      ++lhs_ordinal;
    }
    else if (rhs_keys[rhs_ordinal] < lhs_keys[lhs_ordinal])
    {
      ++rhs_ordinal;
    }
    else
    {
      result.push_back({lhs_ordinal++, rhs_ordinal++});
    }
  }
  return result;
}

template <class Function> void execute_linear_block_batch(SerialBlockExecution, std::size_t size, Function&& function)
{
  for (std::size_t index = 0; index < size; ++index)
    function(index);
}

template <class Function>
void execute_linear_block_batch(SchedulerBatchBlockExecution, std::size_t size, Function&& function)
{
  async::execute_batch(size, std::forward<Function>(function), async::BatchIsolation::isolated);
}

// Select the reader once for the batch. An identity transform would still copy
// each mpreal or complex<mpreal> element out of the original block by value.
template <class S, class Policy, class Function, class... Inputs>
void execute_linear_input_batch(Policy policy, std::size_t size, std::optional<Precision> p, Function&& function,
                                Inputs const&... inputs)
{
  auto run = [&](auto read) { execute_linear_block_batch(policy, size, [&](std::size_t i) { function(i, read); }); };
  auto convert = [p](auto const& input, std::size_t i) { return linear_operand<S>(input.block_by_ordinal(i), p); };
  if constexpr ((std::same_as<S, block_tensor_value_t<Inputs>> && ...) &&
                !(AssumedExactTensor<block_tensor_const_block_t<Inputs>> || ...))
  {
    if constexpr (has_runtime_precision_v<S>)
      if (p && ((common_precision_label(inputs) != p) || ...)) return run(convert);
    run([](auto const& input, std::size_t i) { return input.block_by_ordinal(i); });
  }
  else
    run(convert);
}

template <class Tensor>
using block_execution_policy_t = typename block_tensor_type_t<Tensor>::storage_policy::block_execution_policy;

template <class Lhs, class Rhs>
using reduction_execution_policy_t =
    std::conditional_t<std::same_as<block_execution_policy_t<Lhs>, SchedulerBatchBlockExecution> ||
                           std::same_as<block_execution_policy_t<Rhs>, SchedulerBatchBlockExecution>,
                       SchedulerBatchBlockExecution, SerialBlockExecution>;

#if UNI20_BACKEND_CUDA

#if UNI20_BACKEND_CUBLAS && !defined(NDEBUG)
template <CudaPartitionedBlockTensor Tensor> bool packed_padding_is_zero(Tensor const& tensor)
{
  auto const& storage = tensor.storage();
  return !storage.has_padding() ||
         linalg::cuda_partitioned_padding_is_zero(storage.buffer(), storage.block_ends(), storage.offsets());
}
#endif

#endif

template <StridedMdspecLike Span> [[nodiscard]] auto dense_diagonal_components(Span const& span)
{
  using span_type = std::remove_cvref_t<Span>;
  using element_type = typename span_type::element_type;
  using index_type = typename span_type::index_type;
  using extents_type = uni20::dextents<index_type, 1>;
  using layout_type = uni20::layout_stride;
  using mapping_type = typename layout_type::template mapping<extents_type>;
  using accessor_type = typename span_type::accessor_type;

  index_type extent = index_type{1};
  index_type stride = index_type{1};
  if constexpr (span_type::rank() > 0)
  {
    extent = span.extent(0);
    stride = span.stride(0);
    for (std::size_t axis = 1; axis < span_type::rank(); ++axis)
    {
      extent = std::min(extent, span.extent(axis));
      stride += span.stride(axis);
    }
  }
  auto mapping = mapping_type{extents_type{extent}, std::array<index_type, 1>{stride}};
  if constexpr (MdspanLike<span_type>)
  {
    using result_type = uni20::mdspan<element_type, extents_type, layout_type, accessor_type>;
    return result_type{span.data_handle(), std::move(mapping), span.accessor()};
  }
  else
  {
    using result_type =
        mdspec<element_type, extents_type, layout_type, accessor_type, typename span_type::data_descriptor_type>;
    return result_type{span.data_descriptor(), std::move(mapping), span.accessor()};
  }
}

// Immediate spans can dispatch directly. A deferred descriptor needs a tensor
// view to preserve the storage policy, read-only accessor and stream dependencies.
template <TensorView Block> auto linear_diagonal(Block& block)
{
  auto components = [](auto span) {
    if constexpr (DiagonalMdspecLike<decltype(span)>)
      return diagonal_components(span);
    else
      return dense_diagonal_components(span);
  };
  auto values = components(mdspec_of(block));
  if constexpr (MdspanLike<decltype(values)>)
    return values;
  else
  {
    auto read = components(mdspec_of(std::as_const(block)));
    using Selector = std::remove_cvref_t<decltype(block.backend_selector())>;
    return MdspecTensorView<decltype(values), decltype(read), tensor_storage_policy_t<Block>, Selector>{
        values, read, descriptor_precision_source(block), block.backend_selector()};
  }
}

template <class Block> void set_zero_block(Block&& block)
{
  using value_type = tensor_element_t<Block>;
  using Spec = decltype(mdspec_of(block));
  if constexpr (MutableDiagonalMdspecLike<Spec>)
    uni20::fill(block.backend_selector(), linear_diagonal(block), value_type{});
  else
    uni20::fill(std::forward<Block>(block), value_type{});
}

template <class Block, class Scalar> void scale_block(Block&& block, Scalar const& factor)
{
  using Spec = decltype(mdspec_of(block));
  if constexpr (MutableDiagonalMdspecLike<Spec>)
    uni20::transform_inplace(block.backend_selector(), linear_diagonal(block), linalg::scale{factor});
  else
    uni20::transform_inplace(std::forward<Block>(block), linalg::scale{factor});
}

template <class LhsBlock, class RhsBlock> [[nodiscard]] auto inner_product_block_host(LhsBlock&& lhs, RhsBlock&& rhs)
{
  using L = decltype(mdspec_of(lhs));
  using R = decltype(mdspec_of(rhs));
  if constexpr ((DiagonalMdspecLike<L> && (DiagonalMdspecLike<R> || StridedMdspecLike<R>)) ||
                (StridedMdspecLike<L> && DiagonalMdspecLike<R>))
    return uni20::inner_product_host(lhs.backend_selector(), linear_diagonal(lhs), linear_diagonal(rhs));
  else
    return uni20::inner_product_host(std::forward<LhsBlock>(lhs), std::forward<RhsBlock>(rhs));
}

template <class OutputBlock, class InputBlock, class Scalar>
void assign_scale_block(OutputBlock&& output, Scalar const& factor, InputBlock&& input)
{
  using Out = decltype(mdspec_of(output));
  using In = decltype(mdspec_of(input));
  if constexpr (MutableDiagonalMdspecLike<Out> && DiagonalMdspecLike<In>)
    uni20::assign_transform(output.backend_selector(), linear_diagonal(output), linalg::scale{factor},
                            linear_diagonal(input));
  else if constexpr (MutableStridedMdspecLike<Out> && DiagonalMdspecLike<In> &&
                     (!MdspanLike<Out> || requires { uni20::isfinite(factor); }))
  {
    if constexpr (MdspanLike<Out>)
    {
      if (uni20::isfinite(factor))
      {
        uni20::assign_transform(std::forward<OutputBlock>(output), linalg::scale{factor},
                                std::forward<InputBlock>(input));
        return;
      }
    }
    // The device transform writes only the physical diagonal. Initialize all
    // other output entries, also preserving structural zeros for nonfinite factors.
    set_zero_block(output);
    uni20::assign_transform(output.backend_selector(), linear_diagonal(output), linalg::scale{factor},
                            linear_diagonal(input));
  }
  else
    uni20::assign_transform(std::forward<OutputBlock>(output), linalg::scale{factor}, std::forward<InputBlock>(input));
}

template <class Block> [[nodiscard]] auto norm_block_host(Block&& block)
{
  using Spec = decltype(mdspec_of(block));
  if constexpr (DiagonalMdspecLike<Spec>)
    return uni20::norm_host(block.backend_selector(), linear_diagonal(block));
  else
    return uni20::norm_host(std::forward<Block>(block));
}

template <class OutputBlock, class InputBlock> void add_inplace_block(OutputBlock&& output, InputBlock&& input)
{
  using Out = decltype(mdspec_of(output));
  using In = decltype(mdspec_of(input));
  if constexpr (DiagonalMdspecLike<In> &&
                (MutableDiagonalMdspecLike<Out> || (CudaAccessibleMdspec<Out> && MutableStridedMdspecLike<Out>)))
    uni20::transform_inplace(output.backend_selector(), linear_diagonal(output), linalg::add{}, linear_diagonal(input));
  else
    uni20::transform_inplace(std::forward<OutputBlock>(output), linalg::add{}, std::forward<InputBlock>(input));
}

template <class OutputBlock, class Scalar, class InputBlock>
void axpy_block(OutputBlock&& output, Scalar const& factor, InputBlock&& input)
{
  using Out = decltype(mdspec_of(output));
  using In = decltype(mdspec_of(input));
  if constexpr (MutableDiagonalMdspecLike<Out> && DiagonalMdspecLike<In>)
    uni20::transform_inplace(output.backend_selector(), linear_diagonal(output), linalg::add_scaled{factor},
                             linear_diagonal(input));
  else if constexpr (MutableStridedMdspecLike<Out> && DiagonalMdspecLike<In> &&
                     (!MdspanLike<Out> || requires { uni20::isfinite(factor); }))
  {
    if constexpr (MdspanLike<Out>)
    {
      if (uni20::isfinite(factor))
      {
        uni20::transform_inplace(std::forward<OutputBlock>(output), linalg::add_scaled{factor},
                                 std::forward<InputBlock>(input));
        return;
      }
    }
    uni20::transform_inplace(output.backend_selector(), linear_diagonal(output), linalg::add_scaled{factor},
                             linear_diagonal(input));
  }
  else
    uni20::transform_inplace(std::forward<OutputBlock>(output), linalg::add_scaled{factor},
                             std::forward<InputBlock>(input));
}

template <class OutputBlock, class LhsBlock, class RhsBlock>
void add_block(OutputBlock&& output, LhsBlock&& lhs, RhsBlock&& rhs)
{
  using Out = decltype(mdspec_of(output));
  using L = decltype(mdspec_of(lhs));
  using R = decltype(mdspec_of(rhs));
  if constexpr (MutableDiagonalMdspecLike<Out> && DiagonalMdspecLike<L> && DiagonalMdspecLike<R>)
    uni20::assign_transform(output.backend_selector(), linear_diagonal(output), linalg::add{}, linear_diagonal(lhs),
                            linear_diagonal(rhs));
  else if constexpr (CudaAccessibleMdspec<Out> && (DiagonalMdspecLike<L> || DiagonalMdspecLike<R>))
  {
    assign_scale_block(output, tensor_element_t<OutputBlock>{1}, lhs);
    add_inplace_block(output, rhs);
  }
  else
    uni20::assign_transform(std::forward<OutputBlock>(output), linalg::add{}, std::forward<LhsBlock>(lhs),
                            std::forward<RhsBlock>(rhs));
}

template <class RequestedStorage, class Tensor>
using selected_linear_storage_t =
    std::conditional_t<std::is_void_v<RequestedStorage>, typename block_tensor_type_t<Tensor>::storage_policy,
                       RequestedStorage>;

} // namespace detail

/// \brief Set every stored numerical block to zero without changing structure.
/// \details Legal but unstored blocks remain implicit zero. Ordinary block
///          views dispatch through their storage-domain backend; async block
///          storage schedules one update on each block timeline.
template <MutableBlockTensorView Tensor>
  requires PlanarBlockTensor<Tensor>
void set_zero(Tensor& tensor)
{
#if UNI20_BACKEND_CUDA
  if constexpr (detail::CudaPartitionedBlockTensor<Tensor> &&
                linalg::cuda_partitioned_fill_scalar<block_tensor_value_t<Tensor>>)
  {
    linalg::cuda_partitioned_set_zero(tensor.storage().buffer());
    return;
  }
#endif
  if constexpr (!MutableAsyncBlockTensorView<Tensor>)
  {
    detail::execute_linear_block_batch(detail::block_execution_policy_t<Tensor>{}, tensor.stored_block_count(),
                                       [&](std::size_t ordinal) {
                                         auto block = tensor.block_by_ordinal(ordinal);
                                         detail::set_zero_block(block);
                                       });
  }
  else
  {
    for (std::size_t ordinal = 0; ordinal < tensor.stored_block_count(); ++ordinal)
    {
      auto& block = tensor.async_block_by_ordinal(ordinal);
      using value_type = block_tensor_value_t<Tensor>;
      uni20::fill(block, value_type{});
    }
  }
}

/// \brief Multiply every stored numerical block by a scalar in place.
/// \details The stored key pattern is unchanged, including when the factor is zero.
template <MutableBlockTensorView Tensor, class Scalar>
  requires PlanarBlockTensor<Tensor> && detail::ScaleFactorFor<Scalar, block_tensor_value_t<Tensor>>
void scale(Tensor& tensor, Scalar input)
{
  auto factor = detail::linear_factor(tensor, input);
#if UNI20_BACKEND_CUDA
  if constexpr (detail::CudaPartitionedBlockTensor<Tensor> &&
                linalg::cuda_partitioned_scale_scalars<block_tensor_value_t<Tensor>, decltype(factor)>)
  {
    if (!tensor.storage().has_padding() || uni20::isfinite(factor))
    {
      linalg::cuda_partitioned_scale(tensor.storage().buffer(), factor);
      return;
    }
  }
#endif
  if constexpr (!MutableAsyncBlockTensorView<Tensor>)
  {
    detail::execute_linear_block_batch(detail::block_execution_policy_t<Tensor>{}, tensor.stored_block_count(),
                                       [&](std::size_t ordinal) {
                                         auto block = tensor.block_by_ordinal(ordinal);
                                         detail::scale_block(block, factor);
                                       });
  }
  else
  {
    for (std::size_t ordinal = 0; ordinal < tensor.stored_block_count(); ++ordinal)
    {
      uni20::transform_inplace(tensor.async_block_by_ordinal(ordinal), linalg::scale{factor});
    }
  }
}

/// \brief Overwrite a fixed BlockTensor output with a scaled input value.
/// \details The output may store additional blocks; they are set to zero. It
///          must already store every input key because BlockTensor structure is
///          immutable after construction. A generalized-diagonal output requires
///          a generalized-diagonal input.
/// \pre Distinct output and input values do not have overlapping numerical storage.
/// \throws std::invalid_argument If the symmetry or boundary values differ, or
///         the output omits an input key.
template <MutableBlockTensorView Output, class Scalar, BlockTensorView Input>
  requires detail::ScaleFactorFor<Scalar, block_tensor_value_t<Output>> &&
           detail::CompatibleBlockTensorValues<Output, Input> &&
           detail::CompatibleLinearOutputRepresentation<Output, Input> &&
           ((!MutableAsyncBlockTensorView<Output> && !AsyncBlockTensorView<Input>) ||
            (MutableAsyncBlockTensorView<Output> && AsyncBlockTensorView<Input>))
void assign_scale(Output& output, Scalar coefficient, Input const& source)
{
  auto const& input = detail::linear_source(source);
  detail::require_compatible_block_tensor_values(output, input);
  detail::require_stored_key_superset(output, input);
  auto const p = detail::linear_output_precision(output, input);
  auto factor = detail::linear_factor(output, coefficient);
  if (detail::same_block_tensor_object(output, input))
  {
    scale(output, std::move(factor));
    return;
  }

#if UNI20_BACKEND_CUDA
  if constexpr (detail::CudaPartitionedBlockTensor<Output> &&
                detail::CudaPartitionedBlockTensor<block_tensor_type_t<decltype(input)>> &&
                linalg::cuda_partitioned_scale_scalars<block_tensor_value_t<Output>, decltype(factor)>)
  {
    if (detail::same_packed_layout(output, input))
    {
      if (!output.storage().has_padding() || uni20::isfinite(factor))
      {
        linalg::cuda_partitioned_assign_scale(output.storage().buffer(), factor, input.storage().buffer());
        return;
      }
    }
  }
#endif

  if constexpr (!MutableAsyncBlockTensorView<Output>)
  {
    detail::execute_linear_input_batch<block_tensor_value_t<Output>>(
        detail::block_execution_policy_t<Output>{}, output.stored_block_count(), p,
        [&](std::size_t ordinal, auto read) {
          auto output_block = output.block_by_ordinal(ordinal);
          auto const& key = output.stored_keys()[ordinal];
          if (auto input_ordinal = detail::find_stored_key_ordinal(input, key))
          {
            auto input_block = read(input, *input_ordinal);
            detail::assign_scale_block(output_block, factor, input_block);
          }
          else
            detail::set_zero_block(output_block);
        },
        input);
  }
  else
  {
    using value_type = block_tensor_value_t<Output>;
    for (std::size_t ordinal = 0; ordinal < output.stored_block_count(); ++ordinal)
    {
      auto& output_block = output.async_block_by_ordinal(ordinal);
      auto const& key = output.stored_keys()[ordinal];
      if (auto const input_ordinal = std::ranges::lower_bound(input.stored_keys(), key);
          input_ordinal != input.stored_keys().end() && *input_ordinal == key)
      {
        auto const index = static_cast<std::size_t>(input_ordinal - input.stored_keys().begin());
        detail::schedule_linear_block(output_block, p, linalg::scale{factor}, input.async_block_by_ordinal(index));
      }
      else
      {
        uni20::fill(output_block, value_type{});
      }
    }
  }
}

/// \brief Copy a BlockTensor value into an existing fixed output structure.
/// \details A generalized-diagonal output requires a generalized-diagonal input.
/// \pre Distinct output and input values do not have overlapping numerical storage.
/// \throws std::invalid_argument If the symmetry or boundary values differ, or
///         the output omits an input key.
template <MutableBlockTensorView Output, BlockTensorView Input>
  requires detail::CompatibleBlockTensorValues<Output, Input> &&
           detail::CompatibleLinearOutputRepresentation<Output, Input> &&
           ((!MutableAsyncBlockTensorView<Output> && !AsyncBlockTensorView<Input>) ||
            (MutableAsyncBlockTensorView<Output> && AsyncBlockTensorView<Input>))
void copy(Output& output, Input const& input)
{
  if (detail::same_block_tensor_object(output, input)) return;
  using value_type = block_tensor_value_t<Output>;
  assign_scale(output, value_type{1}, input);
}

/// \brief Overwrite a fixed BlockTensor output with the sum of two values.
/// \details Missing input blocks are exact zero. The output must already store
///          the union of both input key sets; additional output blocks become zero.
///          A generalized-diagonal output requires generalized-diagonal inputs.
/// \pre Distinct output and input values do not have overlapping numerical storage.
/// \throws std::invalid_argument If symmetry or boundary values differ, or the
///         output omits an input key.
template <MutableBlockTensorView Output, BlockTensorView Lhs, BlockTensorView Rhs>
  requires detail::CompatibleBlockTensorValues<Output, Lhs> && detail::CompatibleBlockTensorValues<Output, Rhs> &&
           detail::CompatibleLinearOutputRepresentation<Output, Lhs, Rhs> &&
           ((!MutableAsyncBlockTensorView<Output> && !AsyncBlockTensorView<Lhs> && !AsyncBlockTensorView<Rhs>) ||
            (MutableAsyncBlockTensorView<Output> && AsyncBlockTensorView<Lhs> && AsyncBlockTensorView<Rhs>))
void add(Output& output, Lhs const& left, Rhs const& right)
{
  auto const& lhs = detail::linear_source(left);
  auto const& rhs = detail::linear_source(right);
  detail::require_compatible_block_tensor_values(output, lhs);
  detail::require_compatible_block_tensor_values(output, rhs);
  detail::require_stored_key_superset(output, lhs);
  detail::require_stored_key_superset(output, rhs);
  auto const p = detail::linear_output_precision(output, lhs, rhs);

  if (detail::same_block_tensor_object(output, lhs))
  {
    if (detail::same_block_tensor_object(output, rhs))
    {
      using value_type = block_tensor_value_t<Output>;
      scale(output, value_type{2});
    }
    else
    {
      add_inplace(output, rhs);
    }
    return;
  }
  if (detail::same_block_tensor_object(output, rhs))
  {
    add_inplace(output, lhs);
    return;
  }

  if constexpr (!MutableAsyncBlockTensorView<Output>)
  {
    detail::execute_linear_input_batch<block_tensor_value_t<Output>>(
        detail::block_execution_policy_t<Output>{}, output.stored_block_count(), p,
        [&](std::size_t ordinal, auto read) {
          auto output_block = output.block_by_ordinal(ordinal);
          auto const& key = output.stored_keys()[ordinal];
          auto lhs_ordinal = detail::find_stored_key_ordinal(lhs, key);
          auto rhs_ordinal = detail::find_stored_key_ordinal(rhs, key);
          if (lhs_ordinal && rhs_ordinal)
          {
            auto lhs_block = read(lhs, *lhs_ordinal);
            auto rhs_block = read(rhs, *rhs_ordinal);
            detail::add_block(output_block, lhs_block, rhs_block);
          }
          else if (lhs_ordinal)
          {
            auto lhs_block = read(lhs, *lhs_ordinal);
            if constexpr (DiagonalBlockTensorView<Lhs>)
              detail::assign_scale_block(output_block, block_tensor_value_t<Output>{1}, lhs_block);
            else
              uni20::copy(output_block, lhs_block);
          }
          else if (rhs_ordinal)
          {
            auto rhs_block = read(rhs, *rhs_ordinal);
            if constexpr (DiagonalBlockTensorView<Rhs>)
              detail::assign_scale_block(output_block, block_tensor_value_t<Output>{1}, rhs_block);
            else
              uni20::copy(output_block, rhs_block);
          }
          else
            detail::set_zero_block(output_block);
        },
        lhs, rhs);
  }
  else
  {
    using value_type = block_tensor_value_t<Output>;
    for (std::size_t ordinal = 0; ordinal < output.stored_block_count(); ++ordinal)
    {
      auto& output_block = output.async_block_by_ordinal(ordinal);
      auto const& key = output.stored_keys()[ordinal];
      auto const lhs_found = std::ranges::lower_bound(lhs.stored_keys(), key);
      auto const rhs_found = std::ranges::lower_bound(rhs.stored_keys(), key);
      bool const has_lhs = lhs_found != lhs.stored_keys().end() && *lhs_found == key;
      bool const has_rhs = rhs_found != rhs.stored_keys().end() && *rhs_found == key;
      if (has_lhs && has_rhs)
      {
        auto const lhs_ordinal = static_cast<std::size_t>(lhs_found - lhs.stored_keys().begin());
        auto const rhs_ordinal = static_cast<std::size_t>(rhs_found - rhs.stored_keys().begin());
        detail::schedule_linear_block(output_block, p, linalg::add{}, lhs.async_block_by_ordinal(lhs_ordinal),
                                      rhs.async_block_by_ordinal(rhs_ordinal));
      }
      else if (has_lhs)
      {
        auto const lhs_ordinal = static_cast<std::size_t>(lhs_found - lhs.stored_keys().begin());
        detail::schedule_linear_block(output_block, p, linalg::scale{value_type{1}},
                                      lhs.async_block_by_ordinal(lhs_ordinal));
      }
      else if (has_rhs)
      {
        auto const rhs_ordinal = static_cast<std::size_t>(rhs_found - rhs.stored_keys().begin());
        detail::schedule_linear_block(output_block, p, linalg::scale{value_type{1}},
                                      rhs.async_block_by_ordinal(rhs_ordinal));
      }
      else
      {
        uni20::fill(output_block, value_type{});
      }
    }
  }
}

/// \brief Add one BlockTensor value to an existing output in place.
/// \details Input blocks missing from the output cannot be inserted and are
///          rejected before any numerical block is modified. A generalized-diagonal
///          output requires a generalized-diagonal input.
/// \pre Distinct output and input values do not have overlapping numerical storage.
/// \throws std::invalid_argument If the symmetry or boundary values differ, or
///         the output omits an input key.
template <MutableBlockTensorView Output, BlockTensorView Input>
  requires detail::CompatibleBlockTensorValues<Output, Input> &&
           detail::CompatibleLinearOutputRepresentation<Output, Input> &&
           ((!MutableAsyncBlockTensorView<Output> && !AsyncBlockTensorView<Input>) ||
            (MutableAsyncBlockTensorView<Output> && AsyncBlockTensorView<Input>))
void add_inplace(Output& output, Input const& source)
{
  auto const& input = detail::linear_source(source);
  detail::require_compatible_block_tensor_values(output, input);
  detail::require_stored_key_superset(output, input);
  auto const p = detail::linear_output_precision(output, input);
  if (detail::same_block_tensor_object(output, input))
  {
    using value_type = block_tensor_value_t<Output>;
    scale(output, value_type{2});
    return;
  }
#if UNI20_BACKEND_CUDA
  if constexpr (detail::CudaPartitionedBlockTensor<Output> &&
                detail::CudaPartitionedBlockTensor<block_tensor_type_t<decltype(input)>> &&
                linalg::cuda_partitioned_scale_scalars<block_tensor_value_t<Output>, block_tensor_value_t<Output>>)
  {
    if (detail::same_packed_layout(output, input))
    {
      using value_type = block_tensor_value_t<Output>;
      linalg::cuda_partitioned_axpy(output.storage().buffer(), value_type{1}, input.storage().buffer());
      return;
    }
  }
#endif

  if constexpr (!MutableAsyncBlockTensorView<Output>)
  {
    detail::execute_linear_input_batch<block_tensor_value_t<Output>>(
        detail::block_execution_policy_t<Output>{}, input.stored_block_count(), p,
        [&](std::size_t input_ordinal, auto read) {
          auto const& key = input.stored_keys()[input_ordinal];
          auto const output_ordinal = *detail::find_stored_key_ordinal(output, key);
          auto output_block = output.block_by_ordinal(output_ordinal);
          auto input_block = read(input, input_ordinal);
          detail::add_inplace_block(output_block, input_block);
        },
        input);
  }
  else
  {
    for (std::size_t input_ordinal = 0; input_ordinal < input.stored_block_count(); ++input_ordinal)
    {
      auto const& key = input.stored_keys()[input_ordinal];
      auto const output_found = std::ranges::lower_bound(output.stored_keys(), key);
      auto const output_ordinal = static_cast<std::size_t>(output_found - output.stored_keys().begin());
      detail::schedule_linear_block<true>(output.async_block_by_ordinal(output_ordinal), p, linalg::add{},
                                          input.async_block_by_ordinal(input_ordinal));
    }
  }
}

/// \brief Compute `output += factor * input` without changing either key pattern.
/// \details A generalized-diagonal output requires a generalized-diagonal input.
/// \pre Distinct output and input values do not have overlapping numerical storage.
/// \throws std::invalid_argument If the symmetry or boundary values differ, or
///         the output omits an input key.
template <MutableBlockTensorView Output, class Scalar, BlockTensorView Input>
  requires detail::ScaleFactorFor<Scalar, block_tensor_value_t<Output>> &&
           detail::CompatibleBlockTensorValues<Output, Input> &&
           detail::CompatibleLinearOutputRepresentation<Output, Input> &&
           ((!MutableAsyncBlockTensorView<Output> && !AsyncBlockTensorView<Input>) ||
            (MutableAsyncBlockTensorView<Output> && AsyncBlockTensorView<Input>))
void axpy(Output& output, Scalar coefficient, Input const& source)
{
  auto const& input = detail::linear_source(source);
  detail::require_compatible_block_tensor_values(output, input);
  detail::require_stored_key_superset(output, input);
  auto const p = detail::linear_output_precision(output, input);
  auto factor = detail::linear_factor(output, coefficient);
  if (detail::same_block_tensor_object(output, input))
  {
    using value_type = block_tensor_value_t<Output>;
    // Keep a real factor real even when the entries are complex.
    using unit_type = std::conditional_t<detail::FixedFloating<value_type>, decltype(factor), value_type>;
    scale(output, unit_type{1} + factor);
    return;
  }
#if UNI20_BACKEND_CUDA
  if constexpr (detail::CudaPartitionedBlockTensor<Output> &&
                detail::CudaPartitionedBlockTensor<block_tensor_type_t<decltype(input)>> &&
                linalg::cuda_partitioned_scale_scalars<block_tensor_value_t<Output>, decltype(factor)>)
  {
    if (detail::same_packed_layout(output, input))
    {
      if (!output.storage().has_padding() || uni20::isfinite(factor))
      {
        linalg::cuda_partitioned_axpy(output.storage().buffer(), factor, input.storage().buffer());
        return;
      }
    }
  }
#endif

  if constexpr (!MutableAsyncBlockTensorView<Output>)
  {
    detail::execute_linear_input_batch<block_tensor_value_t<Output>>(
        detail::block_execution_policy_t<Output>{}, input.stored_block_count(), p,
        [&](std::size_t input_ordinal, auto read) {
          auto const& key = input.stored_keys()[input_ordinal];
          auto const output_ordinal = *detail::find_stored_key_ordinal(output, key);
          auto output_block = output.block_by_ordinal(output_ordinal);
          auto input_block = read(input, input_ordinal);
          detail::axpy_block(output_block, factor, input_block);
        },
        input);
  }
  else
  {
    for (std::size_t input_ordinal = 0; input_ordinal < input.stored_block_count(); ++input_ordinal)
    {
      auto const& key = input.stored_keys()[input_ordinal];
      auto const output_found = std::ranges::lower_bound(output.stored_keys(), key);
      auto const output_ordinal = static_cast<std::size_t>(output_found - output.stored_keys().begin());
      detail::schedule_linear_block<true>(output.async_block_by_ordinal(output_ordinal), p, linalg::add_scaled{factor},
                                          input.async_block_by_ordinal(input_ordinal));
    }
  }
}

/// \brief Return the sum of two BlockTensor values using the union of stored keys.
/// \details A selected generalized-diagonal output policy requires both inputs
///          to have generalized-diagonal block representations. The selected
///          storage must use the same execution mode as both inputs. Packed CUDA
///          tensors allocate the result in the left operand's resource domain.
///          The sum has the common precision of the inputs. Inputs without a
///          precision give a sum without one.
/// \throws std::invalid_argument If the symmetry or boundary values differ, or
///         the inputs have different finite precisions.
/// \tparam OutputStorage Sparse output policy, or `void` to preserve the left policy.
template <class OutputStorage = void, BlockTensorView Lhs, BlockTensorView Rhs>
  requires detail::CompatibleLinearInputs<Lhs, Rhs> &&
           SparseBlockStorage<detail::selected_linear_storage_t<OutputStorage, Lhs>> &&
           detail::CompatibleLinearOutputStorage<detail::selected_linear_storage_t<OutputStorage, Lhs>, Lhs, Rhs>
[[nodiscard]] auto add(Lhs const& lhs, Rhs const& rhs)
{
  detail::require_compatible_block_tensor_values(lhs, rhs);
  using storage_type = detail::selected_linear_storage_t<OutputStorage, Lhs>;
  using lhs_type = block_tensor_type_t<Lhs>;
  using result_type = BlockTensor<detail::linear_result_t<Lhs, Rhs>, typename lhs_type::codomain_type,
                                  typename lhs_type::domain_type, storage_type, block_tensor_category_t<Lhs>>;
  auto allocate = [&](auto&... context) {
    return detail::block_tensor_access::allocate_from_canonical_keys<result_type>(
        lhs.symmetry(), lhs.codomain(), lhs.domain(), detail::stored_key_union(lhs, rhs), context...);
  };
  auto result = [&] {
    if constexpr (has_runtime_precision_v<typename result_type::value_type>)
    {
      auto const p = detail::linear_result_precision(lhs, rhs);
      return p ? allocate(*p) : allocate();
    }
    else if constexpr (requires { lhs.allocation_context(); })
      return allocate(lhs.allocation_context());
    else
      return allocate();
  }();
  add(result, lhs, rhs);
  return result;
}

/// \brief Return the conjugate-linear BlockTensor inner product as a host scalar.
/// \details Only the intersection of stored key sets contributes. Immediate
///          parallel policies compute block partials concurrently and combine
///          them in canonical key order. Async block inputs are awaited by this
///          explicitly blocking operation.
/// \throws std::invalid_argument If the symmetry or boundary values differ.
template <BlockTensorView Lhs, BlockTensorView Rhs>
  requires detail::CompatibleLinearInputs<Lhs, Rhs> && RealOrComplex<block_tensor_value_t<Lhs>> &&
               ((!AsyncBlockTensorView<Lhs> && !AsyncBlockTensorView<Rhs>) ||
                (AsyncBlockTensorView<Lhs> && AsyncBlockTensorView<Rhs>))
[[nodiscard]] auto inner_product_host(Lhs const& left, Rhs const& right) -> detail::linear_result_t<Lhs, Rhs>
{
  auto const& lhs = detail::linear_source(left);
  auto const& rhs = detail::linear_source(right);
  detail::require_compatible_block_tensor_values(lhs, rhs);
  using value_type = detail::linear_result_t<Lhs, Rhs>;
#if UNI20_BACKEND_CUBLAS
  if constexpr (detail::CudaPartitionedBlockTensor<block_tensor_type_t<decltype(lhs)>> &&
                detail::CudaPartitionedBlockTensor<block_tensor_type_t<decltype(rhs)>> &&
                cublas::CublasLevelOneScalar<value_type>)
  {
    if (detail::same_packed_layout(lhs, rhs))
    {
      auto const size = lhs.storage().buffer().size();
      if (linalg::cuda_partitioned_reduction_size_supported(size))
      {
        DEBUG_CHECK(detail::packed_padding_is_zero(lhs));
        DEBUG_CHECK(detail::packed_padding_is_zero(rhs));
        return linalg::cuda_partitioned_inner_product_host(lhs.storage().buffer(), rhs.storage().buffer());
      }
    }
  }
#endif
  auto const p = detail::linear_result_precision(lhs, rhs);
  auto const bindings = detail::stored_key_intersection_bindings(lhs, rhs);
  std::vector<value_type> partials(bindings.size());
  if constexpr (!AsyncBlockTensorView<Lhs>)
  {
    detail::execute_linear_input_batch<value_type>(
        detail::reduction_execution_policy_t<Lhs, Rhs>{}, bindings.size(), p,
        [&](std::size_t index, auto read) {
          auto const& binding = bindings[index];
          auto lhs_block = read(lhs, binding.lhs_ordinal);
          auto rhs_block = read(rhs, binding.rhs_ordinal);
          partials[index] = detail::inner_product_block_host(lhs_block, rhs_block);
        },
        lhs, rhs);
  }
  else
  {
    for (std::size_t index = 0; index < bindings.size(); ++index)
    {
      auto const& binding = bindings[index];
      auto lhs_read = lhs.async_block_by_ordinal(binding.lhs_ordinal).read();
      auto rhs_read = rhs.async_block_by_ordinal(binding.rhs_ordinal).read();
      auto const& left = lhs_read.get_wait();
      auto const& right = rhs_read.get_wait();
      if (p)
      {
        detail::require_tensor_precision(left, *p);
        detail::require_tensor_precision(right, *p);
      }
      partials[index] = detail::with_linear_operands<value_type>(
          p, [](auto const& a, auto const& b) { return detail::inner_product_block_host(a, b); }, left, right);
    }
  }

  value_type result{};
  value_type compensation{};
  for (auto const& partial : partials)
  {
    if (!uni20::isfinite(result) || !uni20::isfinite(partial))
    {
      result += partial;
      compensation = value_type{};
      continue;
    }
    auto const corrected = partial - compensation;
    auto const updated = result + corrected;
    compensation = (updated - result) - corrected;
    result = updated;
  }
  if constexpr (has_runtime_precision_v<value_type>)
    if (p) return scalar_at_precision<value_type>(result, *p);
  return result;
}

/// \brief Return the BlockTensor inner product in a host rank-zero Tensor.
/// \throws std::invalid_argument If the symmetry or boundary values differ.
template <BlockTensorView Lhs, BlockTensorView Rhs>
  requires detail::CompatibleLinearInputs<Lhs, Rhs> && RealOrComplex<block_tensor_value_t<Lhs>> &&
           ((!AsyncBlockTensorView<Lhs> && !AsyncBlockTensorView<Rhs>) ||
            (AsyncBlockTensorView<Lhs> && AsyncBlockTensorView<Rhs>))
[[nodiscard]] auto inner_product(Lhs const& lhs, Rhs const& rhs)
{
  using value_type = detail::linear_result_t<Lhs, Rhs>;
  ScalarTensor<value_type> result(uninitialized);
  detail::give_reduction_result_precision(result, lhs, rhs);
  result[] = inner_product_host(lhs, rhs);
  return result;
}

/// \brief Return the Euclidean BlockTensor norm as a host scalar.
/// \details Legal but unstored blocks contribute zero. Per-block norms are
///          combined in canonical key order.
template <PlanarBlockTensor Tensor>
  requires RealOrComplex<block_tensor_value_t<Tensor>>
[[nodiscard]] auto norm_host(Tensor const& source) -> make_real_t<block_tensor_value_t<Tensor>>
{
  auto const& tensor = detail::linear_source(source);
#if UNI20_BACKEND_CUBLAS
  if constexpr (detail::CudaPartitionedBlockTensor<block_tensor_type_t<decltype(tensor)>> &&
                cublas::CublasLevelOneScalar<block_tensor_value_t<Tensor>>)
  {
    auto const size = tensor.storage().buffer().size();
    if (linalg::cuda_partitioned_reduction_size_supported(size))
    {
      DEBUG_CHECK(detail::packed_padding_is_zero(tensor));
      return linalg::cuda_partitioned_norm_host(tensor.storage().buffer());
    }
  }
#endif
  using real_type = make_real_t<block_tensor_value_t<Tensor>>;
  std::vector<real_type> partials(tensor.stored_block_count());
  if constexpr (!AsyncBlockTensorView<Tensor>)
  {
    detail::execute_linear_block_batch(
        detail::block_execution_policy_t<Tensor>{}, tensor.stored_block_count(), [&](std::size_t ordinal) {
          auto block = tensor.block_by_ordinal(ordinal);
          partials[ordinal] = detail::norm_block_host(detail::linear_block_source(block));
        });
  }
  else
  {
    for (std::size_t ordinal = 0; ordinal < tensor.stored_block_count(); ++ordinal)
    {
      auto read = tensor.async_block_by_ordinal(ordinal).read();
      partials[ordinal] = detail::norm_block_host(read.get_wait());
    }
  }

  real_type scale{};
  real_type scaled_sum{};
  for (auto const& partial : partials)
  {
    if (partial == real_type{}) continue;
    if (!uni20::isfinite(partial)) return partial;
    if (scale < partial)
    {
      auto const ratio = scale / partial;
      scaled_sum = real_type{1} + scaled_sum * ratio * ratio;
      scale = partial;
    }
    else
    {
      auto const ratio = partial / scale;
      scaled_sum += ratio * ratio;
    }
  }
  if (scale == real_type{}) return real_type{};
  using std::sqrt;
  return scale * sqrt(scaled_sum);
}

/// \brief Return the Euclidean BlockTensor norm in a host rank-zero Tensor.
template <PlanarBlockTensor Tensor>
  requires RealOrComplex<block_tensor_value_t<Tensor>>
[[nodiscard]] auto norm(Tensor const& tensor)
{
  if constexpr (requires { tensor.stored_source(); })
    return norm(tensor.stored_source());
  else
  {
    using real_type = make_real_t<block_tensor_value_t<Tensor>>;
    ScalarTensor<real_type> result(uninitialized);
    if constexpr (requires { tensor.storage_precision_source(); })
      detail::give_reduction_result_precision(result, tensor.storage_precision_source());
    else
      detail::give_reduction_result_precision(result, tensor);
    result[] = norm_host(tensor);
    return result;
  }
}

} // namespace uni20
