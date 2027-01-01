#pragma once

#include <uni20/core/assume_exact.hpp>
#include <uni20/mdspan/mdspec.hpp>
#include <uni20/mdspan/transform_view.hpp>
#include <uni20/tensor/conjugate.hpp>
#include <uni20/tensor/mdspec_tensor_view.hpp>

namespace uni20
{
namespace detail
{
// Keep the marker in the accessor so that permutations retain it. Preserve
// references to storage, but own any computed value (e.g. conjugation).
struct stored_digits
{
    using precision_transform_tag = void;
    template <class V> UNI20_HOST_DEVICE constexpr V operator()(V&& value) const { return std::forward<V>(value); }
};

template <class A> inline constexpr bool reads_stored_digits = false;
template <class Span> inline constexpr bool reads_stored_digits<unary_transform_accessor<stored_digits, Span>> = true;
template <class A> inline constexpr bool reads_stored_digits<conjugated_accessor<A>> = reads_stored_digits<A>;

template <class T>
concept AssumedExactTensor = TensorView<T> && reads_stored_digits<typename tensor_mdspec_t<T>::accessor_type>;

template <class Input, class Out>
concept TensorPrecisionFor =
    AssumedExactTensor<Input> ||
    use_integer_or_mp_literal_or_assume_exact_or_destination_type<tensor_element_t<Input>, tensor_element_t<Out>>;

// A marker must survive a permutation, so keep the current mapping and the
// original handle or deferred allocation descriptor when changing accessors.
template <MdspecLike Span, class A> auto with_operand_accessor(Span const& span, A accessor)
{
  using T = typename A::element_type;
  using E = typename Span::extents_type;
  using L = typename Span::layout_type;
  if constexpr (MdspanLike<Span>)
    return mdspan<T, E, L, A>{span.data_handle(), span.mapping(), std::move(accessor)};
  else
    return mdspec<T, E, L, A, typename Span::data_descriptor_type>{span.data_descriptor(), span.mapping(),
                                                                   std::move(accessor)};
}

template <MdspecLike Span> auto without_stored_digits(Span const& span)
{
  // Conjugation may have been applied on either side of the marker.
  if constexpr (accessor_applies_conjugation_v<typename Span::accessor_type>)
    return uni20::conj(without_stored_digits(uni20::conj(span)));
  else
    return with_operand_accessor(span, span.accessor().wrapped_accessor());
}

// Fixed digits only affect overload eligibility. Providers must see the
// underlying accessor, including conjugation and device access semantics.
template <TensorView T> auto operand_mdspec(T const& input)
{
  if constexpr (AssumedExactTensor<T> && !has_runtime_precision_v<tensor_element_t<T>>)
    return without_stored_digits(mdspec_of(input));
  else
    return mdspec_of(input);
}

struct exact_default
{
    constexpr std::optional<Precision> default_precision_if_set() const { return Precision::exact(); }
};
inline constexpr exact_default stored_precision{};

template <class T, class Span> auto stored_view(T const& input, Span span)
{
  using selector = std::remove_cvref_t<decltype(input.backend_selector())>;
  auto source = [] {
    if constexpr (has_runtime_precision_v<tensor_element_t<T>>)
      return precision_source<tensor_element_t<T>>{stored_precision};
    else
      return precision_source<tensor_element_t<T>>{};
  }();
  return MdspecTensorView<Span, Span, tensor_storage_policy_t<T>, selector>{span, span, source,
                                                                            input.backend_selector()};
}

// An async block descriptor also carries the marker. Only its read epoch
// can resolve the tensor behind the descriptor.
template <TensorView T> auto stored_descriptor(T const& input)
{
  auto span = mdspec_of(input);
  if constexpr (AssumedExactTensor<T>)
    return stored_view(input, span);
  else
  {
    using A = unary_transform_accessor<stored_digits, decltype(span)>;
    return stored_view(input, with_operand_accessor(span, A(stored_digits{}, span)));
  }
}

template <class T> inline constexpr bool borrowed_conjugate = false;
template <class T> inline constexpr bool borrowed_conjugate<ConjugatedTensorView<T>> = true;
template <class T> inline constexpr bool borrowed_conjugate<ConstTensorView<T>> = true;

template <class T>
concept BorrowableTensor = std::is_lvalue_reference_v<T&&> || borrowed_conjugate<std::remove_cvref_t<T>> ||
                           requires { typename std::remove_cvref_t<T>::borrowed_tensor_view_tag; };

template <class... Inputs> void require_stored_precision(Precision p)
{
  if constexpr ((AssumedExactTensor<Inputs> || ...))
    if (p.is_exact()) throw std::invalid_argument("assume_exact: pass a finite precision for stored tensor values");
}

// Resolve only after precision inference. Packing and generic kernels see
// ordinary logical values at p, even if they cannot widen unmarked elements.
template <class S> struct convert_stored_digits
{
    using precision_transform_tag = void;
    Precision precision;
    UNI20_HOST_DEVICE S operator()(S const& value) const { return stored_at_precision<S>(value, precision); }
};

template <TensorView T> auto operand_at_precision(T const& input, Precision p)
{
  if constexpr (AssumedExactTensor<T> && has_runtime_precision_v<tensor_element_t<T>>)
  {
    require_stored_precision<T>(p);
    return transform_view(convert_stored_digits<tensor_element_t<T>>{p}, mdspec_of(input));
  }
  else
    return operand_mdspec(input);
}
} // namespace detail

/// \brief Apply a precision transform to the physical entries of a diagonal.
/// \details Precision transforms preserve structural zeros. A general transform may not.
template <MdspecLike Span>
  requires requires { typename Span::accessor_type::function_type::precision_transform_tag; } &&
           DiagonalMdspecLike<typename Span::accessor_type::span_type>
[[nodiscard]] auto diagonal_components(Span const& span)
{
  auto underlying = detail::with_operand_accessor(span, span.accessor().wrapped_accessor());
  auto components = diagonal_components(underlying);
  using A = detail::unary_transform_accessor<typename Span::accessor_type::function_type, decltype(components)>;
  return detail::with_operand_accessor(components, A(span.accessor().function(), components));
}

/// \brief Borrow a read-only tensor whose stored values may be used at any finite precision.
/// \pre The source storage must remain valid for the lifetime of the returned descriptor.
template <TensorView T>
  requires Scalar<tensor_element_t<T>> && detail::BorrowableTensor<T> &&
           (ImmediateTensorView<T> || !has_runtime_precision_v<tensor_element_t<T>>)
[[nodiscard]] auto assume_exact(T&& input)
{
  return detail::stored_descriptor(input);
}

/// \brief Conjugate a temporary marked descriptor without borrowing the descriptor itself.
template <detail::AssumedExactTensor T>
  requires(!std::is_lvalue_reference_v<T> && requires { typename T::borrowed_tensor_view_tag; })
[[nodiscard]] auto conj(T&& input)
{
  return detail::stored_view(input, uni20::conj(mdspec_of(std::as_const(input))));
}
} // namespace uni20
