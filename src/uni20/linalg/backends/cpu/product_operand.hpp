#pragma once

#include <uni20/tensor/assume_exact.hpp>

#include <concepts>
#include <type_traits>

namespace uni20::linalg::cpu::detail
{
#if UNI20_HAS_MPREAL
template <class A> inline constexpr bool marked_real = false;
template <class Span>
inline constexpr bool
    marked_real<uni20::detail::unary_transform_accessor<uni20::detail::convert_stored_digits<mpreal>, Span>> =
        uni20::detail::reads_stored_digits<typename Span::accessor_type> &&
        std::same_as<std::remove_cvref_t<typename Span::reference>, mpreal>;
#endif

// The front end has already checked the precision of unmarked operands.
// Only the CPU real product can consume the marked digits without first
// converting them. Keep the mapping and all user accessor transformations.
template <class Product, class Span> auto product_operand(Span span)
{
#if UNI20_HAS_MPREAL
  if constexpr (std::same_as<Product, mpreal> && marked_real<typename Span::accessor_type>)
  {
    auto original = uni20::detail::without_stored_digits(
        uni20::detail::with_operand_accessor(span, span.accessor().wrapped_accessor()));
    if constexpr (DefaultAccessorMdspanLike<decltype(original)>)
      return original;
    else
      return span;
  }
  else
#endif
    return span;
}

} // namespace uni20::linalg::cpu::detail
