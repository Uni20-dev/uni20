#pragma once

#include "assume_exact.hpp"
#include "decimal_literal.hpp"
#if UNI20_HAS_MPREAL
#include "mpreal.hpp"
#endif

namespace uni20::detail
{
// Exact spellings supply the real component even for complex destinations.
template <class V, class S>
concept OperationValueFor =
    use_integer_or_mp_literal_or_assume_exact_or_destination_type<V, S> &&
    (!FixedFloating<S> || ScalarCastableTo<V, S> || std::same_as<std::remove_cvref_t<V>, decimal_literal>
#if UNI20_HAS_MPREAL
     || std::same_as<std::remove_cvref_t<V>, exact_rational>
#endif
     || (AssumedExactScalar<V> && requires(V const& v) { scalar_at_precision<S>(v, native_precision<S>()); }));

// Convert a retained coefficient once at the boundary. In particular, a
// decimal literal must be parsed before the backend starts its element loop.
template <class S, class V> auto operation_value(V const& value)
{
  if constexpr (FixedFloating<S> && (AssumedExactScalar<V> || has_runtime_precision_v<V>))
    return scalar_at_precision<S>(value, native_precision<S>());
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
template <class S, class V> struct scale_factor_type
{
    using type = std::conditional_t<is_complex_v<V>, S, precision_component_t<S>>;
};
template <class S, class V> struct scale_factor_type<S, AssumedExact<V>> : scale_factor_type<S, V>
{};
template <class S, class V> using scale_factor_t = typename scale_factor_type<S, V>::type;

template <class V, class S>
concept ScaleFactorFor = OperationValueFor<V, scale_factor_t<S, V>>;

template <class S, class V> auto scale_factor(V const& value)
{
  if constexpr (FixedFloating<S>)
    return operation_value<scale_factor_t<S, V>>(value);
  else
    return value;
}

template <class S, class V> auto fill_value(V&& value)
{
  if constexpr (FixedFloating<S>)
    return operation_value<S>(value);
  else
    return std::forward<V>(value);
}
} // namespace uni20::detail
