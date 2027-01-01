#pragma once

#include <uni20/core/runtime_precision.hpp>
#include <uni20/symmetry/block_tensor_concepts.hpp>
#include <uni20/tensor/async.hpp>
#include <uni20/tensor/output.hpp>
#include <uni20/tensor/precision.hpp>

#if UNI20_BACKEND_CUDA
#include <uni20/linalg/backends/cuda/partitioned_buffer_linear.hpp>
#endif

#include <algorithm>
#include <memory>
#include <optional>
#include <stdexcept>
#include <tuple>
#include <type_traits>

namespace uni20
{
/// \brief Read a BlockTensor's logical operation default without inspecting its numerical blocks.
template <PlanarBlockTensor Input> [[nodiscard]] Precision precision_of(Input const& input)
{
  if constexpr (has_runtime_precision_v<block_tensor_value_t<Input>>)
  {
    if constexpr (requires { input.default_precision(); })
      return input.default_precision();
    else
      throw std::logic_error("BlockTensor: no default working precision was supplied");
  }
  else
    return native_precision<block_tensor_value_t<Input>>();
}

namespace detail
{
// Borrow owners and lvalue views. Keep a temporary mapped descriptor alive
// without copying the numerical payload or constructing a second key table.
template <class Source> class StoredBlocks {
    using Base = block_tensor_type_t<Source>;

  public:
    using borrowed_block_tensor_view_tag = void;
    using value_type = block_tensor_value_t<Base>;
    using element_type = value_type const;
    using category_type = block_tensor_category_t<Base>;
    using key_type = block_tensor_key_t<Base>;
    using storage_policy = typename Base::storage_policy;
    using storage_type = typename Base::storage_type;
    using backend_selector_type = typename Base::backend_selector_type;
    using codomain_type = block_tensor_codomain_t<Base>;
    using domain_type = block_tensor_domain_t<Base>;

    explicit StoredBlocks(Source source) : source_(std::forward<Source>(source)) {}

    static constexpr auto order() { return Base::order(); }
    static constexpr auto key_coordinate_count() { return Base::key_coordinate_count(); }
    static constexpr auto dense_block_order() { return Base::dense_block_order(); }
    static constexpr auto backend_selector() { return Base::backend_selector(); }
    auto symmetry() const { return source_.symmetry(); }
    auto const& codomain() const { return source_.codomain(); }
    auto const& domain() const { return source_.domain(); }
    auto stored_block_count() const { return source_.stored_block_count(); }
    auto stored_keys() const { return source_.stored_keys(); }
    auto const& stored_source() const { return source_; }
    decltype(auto) allocation_context() const
      requires requires(Base const& source) { source.allocation_context(); }
    {
      return source_.allocation_context();
    }
    auto block_by_ordinal(std::size_t ordinal) const { return stored_descriptor(source_.block_by_ordinal(ordinal)); }
    auto block(key_type const& key) const { return stored_descriptor(source_.block(key)); }
    auto async_block_by_ordinal(std::size_t ordinal) const
      requires AsyncBlockTensorView<Base>
    {
      return uni20::assume_exact(source_.async_block_by_ordinal(ordinal));
    }
    auto async_block(key_type const& key) const
      requires AsyncBlockTensorView<Base>
    {
      return uni20::assume_exact(source_.async_block(key));
    }
    auto precision_source() const
    {
      if constexpr (has_runtime_precision_v<value_type>)
        return detail::precision_source<value_type>{stored_precision};
      else
        return detail::precision_source<value_type>{};
    }
    auto default_precision() const { return Precision::exact(); }
    auto default_precision_if_set() const { return stored_precision.default_precision_if_set(); }

  private:
    Source source_;
};

template <class Lhs, class Rhs> constexpr bool same_block_tensor_object(Lhs const& lhs, Rhs const& rhs) noexcept
{
  if constexpr (requires { rhs.stored_source(); })
    return same_block_tensor_object(lhs, rhs.stored_source());
  else if constexpr (std::same_as<block_tensor_type_t<Lhs>, block_tensor_type_t<Rhs>>)
    return std::addressof(lhs) == std::addressof(rhs);
  else
    return false;
}

// Check the dense tensor (or its stored-digits alias) yielded by the read buffer.
template <AsyncBlockTensorView Input>
using async_block_value_t =
    typename std::remove_cvref_t<decltype(std::declval<block_tensor_type_t<Input> const&>().async_block_by_ordinal(
        0))>::value_type;

#if UNI20_BACKEND_CUDA
template <class Tensor>
concept CudaPartitionedBlockTensor = BlockTensorView<Tensor> && requires(Tensor& tensor, Tensor const& const_tensor) {
  { tensor.storage().buffer() } -> std::same_as<cuda::PartitionedCudaBuffer<block_tensor_value_t<Tensor>>&>;
  { const_tensor.storage().buffer() } -> std::same_as<cuda::PartitionedCudaBuffer<block_tensor_value_t<Tensor>> const&>;
  { const_tensor.storage().offsets() } -> std::same_as<std::span<std::size_t const>>;
};

template <CudaPartitionedBlockTensor Lhs, CudaPartitionedBlockTensor Rhs>
[[nodiscard]] bool same_packed_layout(Lhs const& lhs, Rhs const& rhs)
{
  return std::ranges::equal(lhs.stored_keys(), rhs.stored_keys()) &&
         std::ranges::equal(lhs.storage().offsets(), rhs.storage().offsets()) &&
         lhs.storage().buffer().size() == rhs.storage().buffer().size();
}

template <class Input> decltype(auto) unmarked_block_source(Input const& input)
{
  if constexpr (requires { input.stored_source(); })
    return unmarked_block_source(input.stored_source());
  else
    return (input);
}

template <class S, class Input>
concept CudaBlockPrecisionConversion =
    requires(Input const& input) { input.allocation_context(); } &&
    (CudaPrecisionConversion<S, block_tensor_const_block_t<Input>> ||
     (CudaPrecisionTypes<S, block_tensor_const_block_t<Input>> &&
      DiagonalMdspecLike<conversion_input_t<block_tensor_const_block_t<Input>>> &&
      linalg::detail::cuda_reference::is_supported_cuda_mdspan<decltype(diagonal_components(
          std::declval<conversion_input_t<block_tensor_const_block_t<Input>> const&>()))>));

template <class Output, class Input> void convert_cuda_blocks(Output& output, Input const& input)
{
  namespace device = linalg::detail::cuda_reference;
  // The target uses the same storage policy, but byte alignment can place
  // its blocks at different element offsets. Mapped views need logical reads.
  if constexpr (CudaPartitionedBlockTensor<Input>)
  {
    if (same_packed_layout(output, input))
    {
      auto& destination = output.storage().buffer();
      auto plan = linalg::partitioned_buffer_detail::make_contiguous_plan<2, device::elementwise_copy_maximum_rank>(
          destination.size());
      device::convert_buffers(destination, input.storage().buffer(), plan);
      return;
    }
  }
  for (std::size_t i = 0; i < input.stored_block_count(); ++i)
  {
    auto target = output.block_by_ordinal(i);
    auto dest = mdspec_of(target);
    auto source = conversion_input(input.block_by_ordinal(i));
    if constexpr (DiagonalMdspecLike<decltype(dest)>)
      device::convert_precision(diagonal_components(dest), diagonal_components(source));
    else
      device::convert_precision(dest, source);
  }
}
#else
template <class S, class Input>
concept CudaBlockPrecisionConversion = false;
#endif

template <class S, class Input>
concept HostBlockPrecisionConversion =
    PrecisionConversion<S, block_tensor_const_block_t<Input>> ||
    (AsyncBlockTensorView<Input> && PrecisionConversion<S, async_block_value_t<Input>>);

template <class S, class Input>
concept BlockPrecisionConversion = HostBlockPrecisionConversion<S, Input> || CudaBlockPrecisionConversion<S, Input>;

template <class S, class Input>
concept BlockInputFor =
    std::same_as<S, block_tensor_value_t<Input>> ||
    (FixedFloating<S> && FixedFloating<block_tensor_value_t<Input>> && HostBlockPrecisionConversion<S, Input>);

template <BlockTensorView Input> void require_block_precision(Input const& input, Precision p)
{
  if constexpr (AssumedExactTensor<block_tensor_const_block_t<Input>>)
    return require_stored_precision<block_tensor_const_block_t<Input>>(p);
  else if constexpr (FixedFloating<block_tensor_value_t<Input>>)
    return require_rounding(native_precision<block_tensor_value_t<Input>>(), p, "block tensor");
  else if constexpr (requires { input.default_precision_if_set(); })
    if (auto declared = input.default_precision_if_set()) return require_rounding(*declared, p, "block tensor");
  if constexpr (!AsyncBlockTensorView<Input>)
    for (std::size_t i = 0; i < input.stored_block_count(); ++i)
      require_tensor_precision(input.block_by_ordinal(i), p, "block tensor");
}

// Async separate storage constructs the output tensor when it allocates
// the block table. Access it and validate unlabelled inputs under their epochs.
template <class Operation, class Output, class... Inputs>
async::AsyncTask co_write_block(Operation operation, std::optional<Precision> p, async::WriteBuffer<Output> output,
                                async::ReadBuffer<Inputs>... inputs)
{
  auto storage = output.storage();
  auto awaited = co_await async::all(storage, inputs...);
  std::apply(
      [&](auto& destination, auto const&... values) {
        if (!destination.constructed()) throw async::buffer_write_uninitialized{};
        if (p) (require_tensor_precision(values, *p, "block tensor"), ...);
        operation(*destination, values...);
      },
      awaited);
}

// Native complex operators require matching component types. Deduce the
// arithmetic type from the real components before checking input precision.
template <class Op, class L, class R> struct block_binary_result : std::invoke_result<Op, L, R>
{};

template <class Op, FixedFloating L, FixedFloating R>
  requires(is_complex_v<L> || is_complex_v<R>)
struct block_binary_result<Op, L, R>
{
    using type = complex<std::common_type_t<make_real_t<L>, make_real_t<R>>>;
};

template <class Op, class L, class R>
using block_binary_result_t =
    std::remove_cvref_t<typename block_binary_result<Op, block_tensor_value_t<L>, block_tensor_value_t<R>>::type>;

// Scalar promotion determines a fixed result's arithmetic type. Runtime result
// precision instead comes from the logical input defaults or an explicit request.
template <class S, BlockTensorView... Inputs>
[[nodiscard]] Precision block_operation_precision(std::optional<Precision> requested, Inputs const&... inputs)
{
  if (requested)
  {
    require_precision<S>(*requested);
    if constexpr (has_runtime_precision_v<S>) (require_block_precision(inputs, *requested), ...);
    return *requested;
  }
  if constexpr (has_runtime_precision_v<S>)
  {
    auto p = Precision::exact();
    ((p = common_precision(p, precision_of(inputs))), ...);
    if constexpr ((AssumedExactTensor<block_tensor_const_block_t<Inputs>> || ...))
      if (p.is_exact())
        throw std::invalid_argument("assume_exact: supply a finite precision or use at_precision(x, p) first");
    return p;
  }
  else
    return native_precision<S>();
}

// An owning BlockTensor has no setter for its precision. Operations give it the operation
// precision through this access.
struct block_tensor_precision_access
{
    /// Make p the tensor's precision and the precision of every stored element. Values held at
    /// another precision are discarded. Asynchronous blocks are not touched here: the task that
    /// writes a block gives it the operation precision in its epoch.
    template <class TensorType>
      requires requires(TensorType& tensor, Precision p) {
        tensor.precision_.default_precision(p);
        tensor.storage_;
      }
    static void reset(TensorType& tensor, Precision p)
    {
      if constexpr (requires { tensor.storage_.reset_precision(p); }) tensor.storage_.reset_precision(p);
      tensor.precision_.default_precision(p);
    }
};

// Give an output the operation precision before any block is written, as for a dense output.
// Every BlockTensor operation assigns the blocks it produces and reads none of the output's old
// values, so an owning output's values at another precision are discarded. A view cannot change
// the precision of its tensor, so a view of a tensor at another precision is rejected.
template <MutableBlockTensorView Output> void declare_block_output_precision(Output& output, Precision p)
{
  if constexpr (has_runtime_precision_v<block_tensor_value_t<Output>>)
  {
    if constexpr (requires { block_tensor_precision_access::reset(output, p); })
      block_tensor_precision_access::reset(output, p);
    else if constexpr (requires { output.default_precision_if_set(); })
    {
      auto const declared = output.default_precision_if_set();
      if (declared && *declared != p)
        throw std::invalid_argument(
            "BlockTensor: an output view has the precision of its tensor, which differs from the operation precision");
    }
  }
}
} // namespace detail

/// \brief Read a block tensor at a later operation's finite precision.
/// \details For asynchronous blocks the mark shares the source read queue.
/// \pre The source and its numerical storage outlive the view. A temporary
///      borrowed descriptor may be passed directly.
template <BlockTensorView Input>
  requires((ImmediateBlockTensorView<Input> &&
            HostReadableMdspec<tensor_mdspec_t<block_tensor_const_block_t<Input>>>) ||
           AsyncBlockTensorView<Input> || detail::CudaBlockPrecisionConversion<block_tensor_value_t<Input>, Input>) &&
          (std::is_lvalue_reference_v<Input &&> || BorrowedBlockTensorView<Input>)
[[nodiscard]] auto assume_exact(Input&& input)
{
  using Source = std::conditional_t<std::is_lvalue_reference_v<Input&&>, block_tensor_type_t<Input> const&,
                                    block_tensor_type_t<Input>>;
  return detail::StoredBlocks<Source>(std::forward<Input>(input));
}
} // namespace uni20
