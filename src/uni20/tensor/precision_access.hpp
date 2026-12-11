#pragma once

#include <uni20/core/precision.hpp>

namespace uni20::detail
{
// An owning tensor of runtime-precision scalars has no setter for its precision. Operations that
// produce it at another precision, and `at_precision`, convert it through this access.
struct tensor_precision_access
{
    /// Declare the precision of every element of an owning tensor, converting the values it holds.
    template <class TensorType>
      requires requires(TensorType& tensor, Precision p) { tensor.data_.convert_precision(p); }
    static void convert(TensorType& tensor, Precision p)
    {
      tensor.data_.convert_precision(p);
    }

    /// Convert as `convert` does, unless a finite value would not stay finite. Nothing changes then.
    template <class TensorType>
      requires requires(TensorType& tensor, Precision p) { tensor.data_.try_convert_precision(p); }
    [[nodiscard]] static bool try_convert(TensorType& tensor, Precision p)
    {
      return tensor.data_.try_convert_precision(p);
    }

    /// Declare the precision of every element of an owning tensor, discarding values held at
    /// another precision.
    template <class TensorType>
      requires requires(TensorType& tensor, Precision p) { tensor.data_.reset_precision(p); }
    static void reset(TensorType& tensor, Precision p)
    {
      tensor.data_.reset_precision(p);
    }
};
} // namespace uni20::detail
