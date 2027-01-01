#pragma once

#include <uni20/tensor/assume_exact.hpp>

#include <concepts>
#include <type_traits>

namespace uni20::linalg::cpu::detail
{
#if UNI20_HAS_MPREAL
template <class S>
concept MpfrScalar = std::same_as<S, mpreal> || std::same_as<S, complex<mpreal>>;

template <class S, class A> inline constexpr bool marked_factor = false;
template <class S, class Span>
inline constexpr bool
    marked_factor<S, uni20::detail::unary_transform_accessor<uni20::detail::convert_stored_digits<S>, Span>> =
        uni20::detail::reads_stored_digits<typename Span::accessor_type> &&
        std::same_as<std::remove_cvref_t<typename Span::reference>, S>;

// Only the in-place kernels can borrow marked digits. Keep the conversion
// for a different product scalar or a user accessor transformation.
template <MpfrScalar Product, class Span> auto product_operand(Span span)
{
  if constexpr (marked_factor<Product, typename Span::accessor_type>)
  {
    auto original = uni20::detail::without_stored_digits(
        uni20::detail::with_operand_accessor(span, span.accessor().wrapped_accessor()));
    if constexpr (DefaultAccessorMdspanLike<decltype(original)>)
      return original;
    else
      return span;
  }
  else
    return span;
}
#endif

} // namespace uni20::linalg::cpu::detail
