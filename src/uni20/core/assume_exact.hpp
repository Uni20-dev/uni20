#pragma once

#include "runtime_precision.hpp"
#include "scalar_concepts.hpp"

#include <utility>

namespace uni20
{
namespace detail
{
// Keep the unchecked import private to the explicit marker. This also
// permits a real value to be used as the real part of a complex result.
struct stored_scalar_access
{
    template <class S, class V> static S import(V const& value, Precision p)
    {
      S result(p);
      if constexpr (has_runtime_precision_v<V>)
        value.copy_to(result.approximate());
      else
        result.import_native(value);
      return result;
    }
};

// Consume the stored binary value directly. Even a finite MPFR number can
// require an impractically large numerator or denominator as a rational.
template <class S, class V>
  requires((requires { native_precision<S>(); } && std::constructible_from<S, V const&>) ||
           (has_runtime_precision_v<S> && std::constructible_from<S, V const&, Precision>))
[[nodiscard]] constexpr S stored_at_precision(V const& value, Precision p)
{
  require_precision<S>(p);
  if constexpr (has_runtime_precision_v<S>)
  {
    if (p.is_exact() && !precision_of(value).is_exact())
      throw std::invalid_argument("assume_exact: pass a finite precision for a stored approximation");
    if constexpr (has_runtime_precision_v<V>)
    {
      if (!value.is_exact())
      {
        if constexpr (std::same_as<S, V>)
          return stored_scalar_access::import <S>(value, p);
        else
          return S(stored_scalar_access::import <V>(value, p));
      }
    }
    else if constexpr (!native_precision<V>().is_exact())
      return stored_scalar_access::import <S>(value, p);
    return S(value, p);
  }
  else
    return S(value);
}
} // namespace detail

/// \brief A stored number that does not participate in precision inference.
/// \details Convert explicitly with at(p) or scalar_at_precision<S> before arithmetic.
template <Scalar S> class AssumedExact {
  public:
    using assumed_scalar_type = S;
    explicit constexpr AssumedExact(S value) : value_(std::move(value)) {}
    [[nodiscard]] constexpr S const& value() const noexcept { return value_; }
    [[nodiscard]] static constexpr Precision precision() noexcept { return Precision::exact(); }
    [[nodiscard]] constexpr S at(Precision p) const { return detail::stored_at_precision<S>(value_, p); }

  private:
    S value_;
};

/// \brief Own the stored digits as an exact input to a subsequent conversion.
template <Scalar S> [[nodiscard]] constexpr auto assume_exact(S value) { return AssumedExact<S>(std::move(value)); }

template <Scalar S> [[nodiscard]] constexpr auto assume_exact(AssumedExact<S> value) { return value; }

template <class T>
concept AssumedExactScalar = requires { typename std::remove_cvref_t<T>::assumed_scalar_type; };

/// \brief Convert a marked scalar directly to the destination type and precision.
template <class S, AssumedExactScalar V>
  requires requires(V const& v, Precision p) { detail::stored_at_precision<S>(v.value(), p); }
[[nodiscard]] constexpr S scalar_at_precision(V const& value, Precision p)
{
  return detail::stored_at_precision<S>(value.value(), p);
}
} // namespace uni20
