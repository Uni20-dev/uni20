#pragma once

#include <uni20/core/runtime_precision.hpp>
#include <uni20/symmetry/block_tensor_concepts.hpp>
#include <uni20/tensor/output.hpp>

#include <optional>
#include <stdexcept>

namespace uni20
{
/// \brief Read a BlockTensor's logical operation default without inspecting its numerical blocks.
template <BlockTensorView Input> [[nodiscard]] Precision precision_of(Input const& input)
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
// Scalar promotion determines a fixed result's arithmetic type. Runtime result
// precision instead comes from the logical input defaults or an explicit request.
template <class S, BlockTensorView... Inputs>
[[nodiscard]] Precision block_operation_precision(std::optional<Precision> requested, Inputs const&... inputs)
{
  if (requested)
  {
    require_precision<S>(*requested);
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
    /// Bring the stored blocks to p and make p the tensor's precision. Values that the operation
    /// reads are converted; values that it overwrites are discarded. Asynchronous blocks are not
    /// touched here: the task that writes a block gives it the operation precision in its epoch.
    template <class TensorType>
      requires requires(TensorType& tensor, Precision p) {
        tensor.precision_.default_precision(p);
        tensor.storage_;
      }
    static void declare(TensorType& tensor, Precision p, OutputValues values)
    {
      if constexpr (requires {
                      tensor.storage_.convert_precision(p);
                      tensor.storage_.reset_precision(p);
                    })
      {
        if (values == OutputValues::Overwritten)
          tensor.storage_.reset_precision(p);
        else
          tensor.storage_.convert_precision(p);
      }
      tensor.precision_.default_precision(p);
    }
};

// Give an output the operation precision before any block is written, as for a dense output. A
// view cannot change the precision of its tensor, so a view of a tensor at another precision is
// rejected.
template <MutableBlockTensorView Output>
void declare_block_output_precision(Output& output, Precision p, OutputValues values = OutputValues::Read)
{
  if constexpr (has_runtime_precision_v<block_tensor_value_t<Output>>)
  {
    if constexpr (requires { block_tensor_precision_access::declare(output, p, values); })
      block_tensor_precision_access::declare(output, p, values);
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
