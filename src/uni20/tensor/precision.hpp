#pragma once

#include "assume_exact.hpp"
#include "basic_tensor.hpp"

namespace uni20
{
/// \brief Resolve a tensor's default without reading elements; fixed types use native precision.
template <TensorView Input> [[nodiscard]] constexpr Precision precision_of(Input const& input)
{
  using S = tensor_element_t<Input>;
  if constexpr (has_runtime_precision_v<S>)
  {
    if constexpr (requires { input.default_precision(); })
      return input.default_precision();
    else
      throw std::logic_error("tensor: no default working precision was supplied");
  }
  else
    return native_precision<S>();
}

namespace detail
{
template <class Result, AssumedExactTensor Input> Result materialize_stored(Input const& input, Precision p)
{
  auto span = operand_at_precision(input, p);
  Result result(uninitialized, convert_tensor_extents<typename Result::extents_type>(input.extents()), p);
  copy(input.backend_selector(), result.mdspan(), span);
  return result;
}
} // namespace detail

/// \brief Materialize an owning tensor with every element converted to p.
/// \details The source is unchanged, and every element of the result has precision p. This is
///          the way to change the precision of a tensor. Unset source elements are not
///          numerical values and conversion throws.
template <TensorView Input> [[nodiscard]] auto at_precision(Input const& input, Precision p)
{
  using S = tensor_element_t<Input>;
  require_precision<S>(p);
  if constexpr (detail::AssumedExactTensor<Input>)
    return detail::materialize_stored<decltype(Tensor(input))>(input, p);
  else
  {
    auto result = Tensor(input);
    if constexpr (has_runtime_precision_v<S>)
    {
      for (auto const& value : result.storage())
        (void)value.precision(); // an unset element has no value to convert
      detail::tensor_precision_access::convert(result, p);
    }
    return result;
  }
}

/// \brief Select a binary operation's default without inspecting element precisions.
/// \details Exact defaults are neutral. Missing or differing finite defaults
///          require explicit operation precision. Two exact defaults remain exact;
///          approximation-only kernels require a finite override.
template <TensorView A, TensorView B> [[nodiscard]] constexpr Precision common_default_precision(A const& a, B const& b)
{
  return common_precision(precision_of(a), precision_of(b));
}
} // namespace uni20
