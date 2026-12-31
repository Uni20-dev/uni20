#pragma once

#include "assume_exact.hpp"
#include "decimal_literal.hpp"
#if UNI20_HAS_MPREAL
#include "mpreal.hpp"
#endif

namespace uni20::detail
{
// Convert a retained coefficient once at the boundary. In particular, a
// decimal literal must be parsed before the backend starts its element loop.
template <class S, class V> auto operation_value(V const& value)
{
  if constexpr (FixedFloating<S> && AssumedExactScalar<V>)
    return operation_value<S>(value.value());
  else if constexpr (FixedFloating<S> && std::same_as<V, decimal_literal>)
    return S(static_cast<precision_component_t<S>>(value));
#if UNI20_HAS_MPREAL
  else if constexpr (FixedFloating<S> && std::same_as<V, exact_rational>)
    return S(static_cast<precision_component_t<S>>(mpreal(value)));
#endif
  else
    return static_cast<S>(value);
}

// Preserve a real scale factor on a complex tensor. A complex multiplication
// by (factor, 0) would introduce additional products involving infinities.
template <class S, class V> auto scale_factor(V const& value)
{
  if constexpr (!FixedFloating<S>)
    return value;
  else if constexpr (AssumedExactScalar<V>)
    return scale_factor<S>(value.value());
  else if constexpr (is_complex_v<V>)
    return operation_value<S>(value);
  else
    return operation_value<precision_component_t<S>>(value);
}

template <class S, class V> auto fill_value(V&& value)
{
  if constexpr (FixedFloating<S>)
    return operation_value<S>(value);
  else
    return std::forward<V>(value);
}
} // namespace uni20::detail
