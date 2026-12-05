#pragma once

/**
 * \file transform.hpp
 * \ingroup linalg
 * \brief Reference CPU backend for generic elementwise transforms.
 */

#include <uni20/common/trace.hpp>
#include <uni20/linalg/backends/cpu/copy.hpp>
#include <uni20/linalg/backends/cpu/strided_transform.hpp>
#include <uni20/linalg/dispatch.hpp>
#include <uni20/linalg/elementwise_functions.hpp>
#include <uni20/linalg/operation_tags.hpp>
#include <uni20/mdspan/concepts.hpp>
#include <uni20/tensor/access.hpp>
#include <uni20/tensor/concepts.hpp>

#include <array>
#include <concepts>
#include <cstddef>
#include <functional>
#include <tuple>
#include <type_traits>
#include <utility>

namespace uni20::linalg
{
namespace detail
{

template <class Mdspan> consteval bool transform_value_is_readable()
{
  using span_type = std::remove_cvref_t<Mdspan>;
  return requires(typename span_type::reference element) { static_cast<typename span_type::value_type>(element); };
}

template <class OutputMdspan, class Function, class... InputMdspans> consteval bool overwrite_transform_is_supported()
{
  using output_type = std::remove_cvref_t<OutputMdspan>;
  if constexpr (!uni20::MutableMdspanLike<output_type> ||
                (!(uni20::MdspanLike<std::remove_cvref_t<InputMdspans>> && ...)) ||
                !((output_type::rank() == std::remove_cvref_t<InputMdspans>::rank()) && ...))
  {
    return false;
  }
  else
  {
    return (transform_value_is_readable<InputMdspans>() && ...) && requires(Function const& function) {
      std::declval<typename output_type::reference>() =
          std::invoke(function, std::declval<typename std::remove_cvref_t<InputMdspans>::value_type>()...);
    };
  }
}

template <class OutputMdspan, class Function, class... InputMdspans> consteval bool update_transform_is_supported()
{
  using output_type = std::remove_cvref_t<OutputMdspan>;
  if constexpr (!uni20::MutableMdspanLike<output_type> ||
                (!(uni20::MdspanLike<std::remove_cvref_t<InputMdspans>> && ...)) ||
                !((output_type::rank() == std::remove_cvref_t<InputMdspans>::rank()) && ...))
  {
    return false;
  }
  else
  {
    return transform_value_is_readable<OutputMdspan>() && (transform_value_is_readable<InputMdspans>() && ...) &&
           requires(Function const& function) {
             std::declval<typename output_type::reference>() =
                 std::invoke(function, std::declval<typename output_type::value_type>(),
                             std::declval<typename std::remove_cvref_t<InputMdspans>::value_type>()...);
           };
  }
}

template <class OutputMdspan, class... InputMdspans>
void check_transform_extents(OutputMdspan const& output, InputMdspans const&... inputs)
{
  if constexpr (sizeof...(InputMdspans) > 0)
  {
    constexpr std::size_t rank = std::remove_cvref_t<OutputMdspan>::rank();
    auto check_input = [&](auto const& input) {
      for (std::size_t axis = 0; axis < rank; ++axis)
        CHECK_EQUAL(output.extent(axis), input.extent(axis));
    };
    (check_input(inputs), ...);
  }
}

template <class Mdspan, class Index, std::size_t... Axis>
decltype(auto) transform_element(Mdspan&& span, Index const& index, std::index_sequence<Axis...>)
{
  using span_type = std::remove_cvref_t<Mdspan>;
  using index_type = typename span_type::index_type;
  return std::forward<Mdspan>(span)[static_cast<index_type>(index[Axis])...];
}

template <bool ReadsOutput, class Operation, class OutputMdspan, class Index, class... InputMdspans>
void apply_transform_element(Operation const& operation, OutputMdspan& output, Index const& index,
                             InputMdspans&... inputs)
{
  constexpr auto axes = std::make_index_sequence<std::remove_cvref_t<OutputMdspan>::rank()>{};
  auto&& output_element = transform_element(output, index, axes);
  if constexpr (ReadsOutput)
  {
    using output_value = typename std::remove_cvref_t<OutputMdspan>::value_type;
    std::forward<decltype(output_element)>(output_element) = std::invoke(
        operation.function, static_cast<output_value>(output_element),
        static_cast<typename std::remove_cvref_t<InputMdspans>::value_type>(transform_element(inputs, index, axes))...);
  }
  else
  {
    std::forward<decltype(output_element)>(output_element) = std::invoke(
        operation.function,
        static_cast<typename std::remove_cvref_t<InputMdspans>::value_type>(transform_element(inputs, index, axes))...);
  }
}

template <std::size_t Axis, bool ReadsOutput, class Operation, class OutputMdspan, class Index, class... InputMdspans>
void transform_elements(Operation const& operation, OutputMdspan& output, Index& index, InputMdspans&... inputs)
{
  if constexpr (Axis == std::remove_cvref_t<OutputMdspan>::rank())
  {
    apply_transform_element<ReadsOutput>(operation, output, index, inputs...);
  }
  else
  {
    using output_index = typename std::remove_cvref_t<OutputMdspan>::index_type;
    for (output_index i = 0; i < static_cast<output_index>(output.extent(Axis)); ++i)
    {
      index[Axis] = i;
      transform_elements<Axis + 1, ReadsOutput>(operation, output, index, inputs...);
    }
  }
}

template <bool ReadsOutput, class Operation, class OutputMdspan, class... InputMdspans>
void reference_transform(Operation const& operation, OutputMdspan& output, InputMdspans&... inputs)
{
  using output_type = std::remove_cvref_t<OutputMdspan>;
  if constexpr (uni20::AffineMdspanLike<output_type> &&
                (uni20::AffineMdspanLike<std::remove_cvref_t<InputMdspans>> && ...))
  {
    if constexpr (ReadsOutput)
    {
      auto invoke_with_values = [&operation](auto&& output_value, auto&&... input_values) {
        return std::invoke(operation.function, static_cast<typename output_type::value_type>(output_value),
                           static_cast<typename std::remove_cvref_t<InputMdspans>::value_type>(input_values)...);
      };
      cpu::detail::transform_strided<true>(output, std::cref(invoke_with_values), inputs...);
    }
    else
    {
      auto invoke_with_values = [&operation](auto&&... input_values) {
        return std::invoke(operation.function,
                           static_cast<typename std::remove_cvref_t<InputMdspans>::value_type>(input_values)...);
      };
      cpu::detail::transform_strided<false>(output, std::cref(invoke_with_values), inputs...);
    }
  }
  else
  {
    std::array<typename output_type::index_type, output_type::rank()> index{};
    transform_elements<0, ReadsOutput>(operation, output, index, inputs...);
  }
}

template <bool ReadsOutput, class Operation, class Output, class... Inputs>
KernelAttempt apply_host_transform(Operation const& operation, Output& output, Inputs&... inputs)
{
  auto output_access = acquire_host_write_access_sync(output);
  auto input_accesses = std::tuple{acquire_host_read_access_sync(inputs)...};
  return std::apply(
      [&](auto&... input_access) {
        auto output_span = output_access.mdspan();
        check_transform_extents(output_span, input_access.mdspan()...);
        reference_transform<ReadsOutput>(operation, output_span, input_access.mdspan()...);
        return KernelAttempt::success;
      },
      input_accesses);
}

} // namespace detail

/// \brief Report eligibility for host-accessible mdspec overwrite transforms.
template <class Function, uni20::MutableMdspecLike OutputMdspan, uni20::MdspecLike... InputMdspans>
  requires uni20::HostWritableMdspec<OutputMdspan> && (uni20::HostReadableMdspec<InputMdspans> && ...)
consteval auto kernel_accepts_types(CpuReferenceBackend const&, transform_op<Function> const&, OutputMdspan&,
                                    InputMdspans&...)
{
  using output_span = uni20::host_write_mdspan_t<OutputMdspan>;
  if constexpr (detail::overwrite_transform_is_supported<output_span, Function,
                                                         uni20::host_read_mdspan_t<InputMdspans>...>())
    return kernel_types_yes;
  else
    return kernel_types_no;
}

/// \brief Resolve host access and apply an overwrite transform.
template <class Function, class OutputMdspan, class... InputMdspans>
KernelAttempt try_kernel(CpuReferenceBackend, transform_op<Function> const& operation, OutputMdspan& output,
                         InputMdspans&... inputs)
{
  return detail::apply_host_transform<false>(operation, output, inputs...);
}

/// \brief Report eligibility for host-accessible mdspec update transforms.
template <class Function, uni20::MutableMdspecLike OutputMdspan, uni20::MdspecLike... InputMdspans>
  requires uni20::HostWritableMdspec<OutputMdspan> && (uni20::HostReadableMdspec<InputMdspans> && ...)
consteval auto kernel_accepts_types(CpuReferenceBackend const&, transform_inplace_op<Function> const&, OutputMdspan&,
                                    InputMdspans&...)
{
  using output_span = uni20::host_write_mdspan_t<OutputMdspan>;
  if constexpr (detail::update_transform_is_supported<output_span, Function,
                                                      uni20::host_read_mdspan_t<InputMdspans>...>())
    return kernel_types_yes;
  else
    return kernel_types_no;
}

/// \brief Resolve host access and apply an update transform.
template <class Function, class OutputMdspan, class... InputMdspans>
KernelAttempt try_kernel(CpuReferenceBackend, transform_inplace_op<Function> const& operation, OutputMdspan& output,
                         InputMdspans&... inputs)
{
  return detail::apply_host_transform<true>(operation, output, inputs...);
}

namespace detail
{
template <class Factor, class Out, class In>
KernelAttempt apply_host_scale(CpuReferenceBackend backend, Factor const& alpha, Out& out, In& in)
{
  using S = typename In::value_type;
  if constexpr (std::same_as<S, typename Out::value_type> && UnitScaleIsCopy<S, Factor>)
  {
    if (alpha == Factor{1})
    {
      if constexpr (backend_type_acceptance<CpuReferenceBackend, copy_op, Out, In>() == KernelTypeAcceptance::yes)
        return try_kernel(backend, copy_op{}, out, in);
      else
        return apply_host_transform<false>(transform_op{std::identity{}}, out, in);
    }
  }
  auto multiply = [&alpha](auto&& input) -> decltype(auto) { return alpha * input; };
  return apply_host_transform<false>(transform_op{multiply}, out, in);
}
} // namespace detail

template <class Factor, class Out, class In>
KernelAttempt try_kernel(CpuReferenceBackend backend, transform_op<scale<Factor>> const& op, Out& out, In& in)
{
  return detail::apply_host_scale(backend, op.function.factor, out, in);
}

template <class Factor, class Out, class In>
KernelAttempt try_kernel(CpuReferenceBackend backend, transform_inplace_op<axpby<Factor>> const& op, Out& out, In& in)
{
  auto const& [alpha, beta] = op.function;
  if (beta == Factor{0}) return detail::apply_host_scale(backend, alpha, out, in);
  if (beta == Factor{1})
  {
    auto add = [&alpha](auto&& current, auto&& input) -> decltype(auto) { return current + alpha * input; };
    return detail::apply_host_transform<true>(transform_inplace_op{add}, out, in);
  }
  return detail::apply_host_transform<true>(op, out, in);
}

} // namespace uni20::linalg
