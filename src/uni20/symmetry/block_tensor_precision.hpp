#pragma once

#include <uni20/core/runtime_precision.hpp>
#include <uni20/symmetry/block_tensor_concepts.hpp>
#include <uni20/tensor/output.hpp>
#include <uni20/tensor/precision.hpp>

#include <optional>
#include <stdexcept>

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
template <BlockTensorView Input> void require_block_precision(Input const& input, Precision p)
{
  if constexpr (requires { input.default_precision_if_set(); })
    if (auto declared = input.default_precision_if_set()) return require_rounding(*declared, p, "block tensor");
  for (std::size_t i = 0; i < input.stored_block_count(); ++i)
    require_tensor_precision(input.block_by_ordinal(i), p, "block tensor");
}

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
} // namespace uni20
