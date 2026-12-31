#pragma once

#include "access.hpp"
#include "assume_exact.hpp"
#include "basic_tensor.hpp"
#include "precision_source.hpp"
#include <array>
#include <tuple>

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
// A declared precision covers all elements. Without one, check the logical
// values through the accessor before preparing any output, including for views.
template <TensorView Input>
void require_tensor_precision(Input const& input, Precision p, char const* argument = "tensor")
{
  using S = tensor_element_t<Input>;
  if constexpr (has_runtime_precision_v<S> && !AssumedExactTensor<Input>)
  {
    if (auto declared = descriptor_precision_source(input).default_precision_if_set())
      return require_rounding(*declared, p, argument);
    if constexpr (HostReadableMdspec<tensor_mdspec_t<Input>>)
    {
      auto descriptor = mdspec_of(input);
      auto access = acquire_host_read_access_sync(descriptor);
      auto values = access.mdspan();
      constexpr auto rank = decltype(values)::rank();
      std::array<index_type, rank> index{};
      auto visit = [&](auto const& self, std::size_t axis) -> void {
        if (axis == rank)
        {
          std::apply(
              [&](auto... i) {
                S const& value = values[i...];
                if (value.initialized()) require_rounding(value, p, argument);
              },
              index);
          return;
        }
        for (index[axis] = 0; index[axis] < values.extent(axis); ++index[axis])
          self(self, axis + 1);
      };
      visit(visit, 0);
    }
  }
}

template <class Result, AssumedExactTensor Input> Result materialize_stored(Input const& input, Precision p)
{
  auto span = operand_at_precision(input, p);
  Result result(uninitialized, convert_tensor_extents<typename Result::extents_type>(input.extents()), p);
  copy(input.backend_selector(), result.mdspan(), span);
  return result;
}
} // namespace detail

/// \brief Materialize an owning tensor with every element rounded to p.
/// \details Use \c at_precision(assume_exact(input),p) to accept stored values at higher precision.
///          The source is unchanged, and every element of the result has precision p. This is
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
    detail::require_tensor_precision(input, p);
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
