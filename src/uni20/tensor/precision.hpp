#pragma once

#include "access.hpp"
#include "assume_exact.hpp"
#include "basic_tensor.hpp"
#include "precision_source.hpp"
#include <array>
#include <tuple>

#if UNI20_BACKEND_CUDA
#include <uni20/linalg/backends/cuda/precision.hpp>
#endif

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

// Keep the two remedies visible in constraint diagnostics.
template <class S, class Input>
concept use_assume_exact_or_at_precision =
    AssumedExactTensor<Input> ||
    use_integer_or_mp_literal_or_assume_exact_or_destination_type<tensor_element_t<Input>, S>;

template <class S, class Input>
concept PrecisionConversion =
    ImmediateTensorView<Input> && HostReadableMdspec<tensor_mdspec_t<Input>> && RealOrComplex<S> &&
    RealOrComplex<tensor_element_t<Input>> && (!is_complex_v<tensor_element_t<Input>> || is_complex_v<S>) &&
    use_assume_exact_or_at_precision<S, Input>;

template <class To, class From, bool Marked> struct convert_tensor_element
{
    using precision_transform_tag = void;
    Precision p;

    // Component-wise conversion also covers native complex <-> MPC.
    UNI20_HOST_DEVICE To operator()(From const& value) const
    {
      if constexpr (is_complex_v<To> && !std::same_as<From, To>)
      {
        using R = make_real_t<To>;
        convert_tensor_element<R, precision_component_t<From>, Marked> convert{p};
        if constexpr (is_complex_v<From>)
          return To(convert(value.real()), convert(value.imag()));
        else
          return To(convert(value));
      }
      else if constexpr (Marked)
        return stored_at_precision<To>(value, p);
      else
        return scalar_at_precision<To>(value, p);
    }
};

template <TensorView Input> auto conversion_input(Input const& input)
{
  if constexpr (AssumedExactTensor<Input>)
    return without_stored_digits(mdspec_of(input));
  else
    return mdspec_of(input);
}

#if UNI20_BACKEND_CUDA
template <class Input> using conversion_input_t = decltype(conversion_input(std::declval<Input const&>()));

template <class S, class Input>
concept CudaPrecisionTypes =
    std::same_as<tensor_storage_policy_t<Input>, CudaStorage> &&
    linalg::detail::cuda_reference::supports_elementwise_arithmetic<S> &&
    linalg::detail::cuda_reference::supports_elementwise_arithmetic<tensor_element_t<Input>> &&
    (!is_complex_v<tensor_element_t<Input>> || is_complex_v<S>) && use_assume_exact_or_at_precision<S, Input>;

template <class S, class Input>
concept CudaPrecisionConversion = CudaPrecisionTypes<S, Input> && AffineMdspecLike<conversion_input_t<Input>> &&
                                  linalg::detail::cuda_reference::is_supported_cuda_mdspan<conversion_input_t<Input>>;
#endif

template <class S, TensorView Input>
void copy_at_precision(auto const& selector, auto output, Input const& input, Precision p)
{
  using Convert = convert_tensor_element<S, tensor_element_t<Input>, AssumedExactTensor<Input>>;
  auto source = conversion_input(input);
  if constexpr (DiagonalMdspecLike<decltype(output)>)
    copy(selector, diagonal_components(output), transform_view(Convert{p}, diagonal_components(source)));
  else
    copy(selector, output, transform_view(Convert{p}, source));
}

template <class Result, AssumedExactTensor Input> Result materialize_stored(Input const& input, Precision p)
{
  auto span = operand_at_precision(input, p);
  Result result(uninitialized, convert_tensor_extents<typename Result::extents_type>(input.extents()), p);
  copy(input.backend_selector(), result.mdspan(), span);
  return result;
}
} // namespace detail

#if UNI20_BACKEND_CUDA
/// \brief Convert a CUDA tensor on its device, preserving the source allocation context.
/// \details The conversion reads affine views, including conjugation, on the operation stream.
///          A complex input requires a complex result. Mark a narrower source with \c assume_exact.
template <class S, TensorView Input>
  requires detail::CudaPrecisionConversion<S, Input>
[[nodiscard]] auto at_precision(Input const& input, Precision p)
{
  require_precision<S>(p);
  auto source = detail::conversion_input(input);
  using Span = decltype(source);
  using Result = Tensor<S, Span::rank(), CudaStorage, detail::materialized_layout_t<void, Span>>;
  Result result(uninitialized, source.data_descriptor().buffer().resources(),
                convert_tensor_extents<typename Result::extents_type>(input.extents()));
  linalg::detail::cuda_reference::convert_precision(mdspec_of(result), source);
  return result;
}

/// \brief Convert a CUDA tensor at the native precision of the target scalar.
template <class S, TensorView Input>
  requires detail::CudaPrecisionConversion<S, Input>
[[nodiscard]] auto at_precision(Input const& input)
{
  return at_precision<S>(input, native_precision<S>());
}
#endif

/// \brief Materialize an owning tensor with every element rounded to p.
/// \details Use \c at_precision(assume_exact(input),p) to accept stored values at higher precision.
///          The source is unchanged, and every element of the result has precision p. This is
///          the way to change the precision of a tensor. Unset source elements are not
///          numerical values and conversion throws.
template <TensorView Input> [[nodiscard]] auto at_precision(Input const& input, Precision p)
{
  using S = tensor_element_t<Input>;
  require_precision<S>(p);
#if UNI20_BACKEND_CUDA
  if constexpr (detail::CudaPrecisionConversion<S, Input>)
    return at_precision<S>(input, p);
  else
#endif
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

/// \brief Materialize a host tensor with scalar type S at precision p.
/// \details A complex input requires a complex result. Mark a narrower source
///          with `assume_exact` before requesting more digits.
template <class S, ImmediateTensorView Input>
  requires detail::PrecisionConversion<S, Input>
[[nodiscard]] auto at_precision(Input const& input, Precision p)
{
  require_precision<S>(p);
  detail::require_stored_precision<Input>(p);
  if constexpr (detail::FixedFloating<tensor_element_t<Input>> && !detail::AssumedExactTensor<Input>)
    detail::require_rounding(native_precision<tensor_element_t<Input>>(), p, "tensor");
  else
    detail::require_tensor_precision(input, p);
  using Span = tensor_mdspec_t<Input>;
  using Result = Tensor<S, Span::rank(), HostStorage, detail::materialized_layout_t<void, Span>>;
  Result result(uninitialized, convert_tensor_extents<typename Result::extents_type>(input.extents()), p);
  detail::copy_at_precision<S>(input.backend_selector(), result.mdspan(), input, p);
  return result;
}

/// \brief Convert a host tensor to the native precision of the result scalar.
template <class S, ImmediateTensorView Input>
  requires detail::FixedFloating<S> && detail::PrecisionConversion<S, Input>
[[nodiscard]] auto at_precision(Input const& input)
{
  return at_precision<S>(input, native_precision<S>());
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
