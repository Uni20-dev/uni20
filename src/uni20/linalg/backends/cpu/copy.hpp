#pragma once

/**
 * \file copy.hpp
 * \ingroup linalg
 * \brief Reference CPU backend for accessor-respecting element copies.
 */

#include <uni20/common/trace.hpp>
#include <uni20/core/runtime_precision.hpp>
#include <uni20/linalg/backends/cpu/strided_transform.hpp>
#include <uni20/linalg/dispatch.hpp>
#include <uni20/linalg/operation_tags.hpp>
#include <uni20/mdspan/concepts.hpp>
#include <uni20/tensor/access.hpp>
#include <uni20/tensor/concepts.hpp>

#include <array>
#include <cstddef>
#include <type_traits>
#include <utility>

namespace uni20::linalg
{
namespace detail::cpu_reference
{
// Preserve direct assignment (including proxy references) when possible.
// Some native floating conversions, notably _Float128 to double, are explicit.
template <class Output> struct copy_value
{
    template <class V> decltype(auto) operator()(V&& value) const
    {
      using S = typename Output::value_type;
      if constexpr (!std::is_assignable_v<typename Output::reference, V&&> && uni20::detail::FixedFloating<S> &&
                    uni20::detail::FixedFloating<V> && uni20::detail::ScalarCastableTo<V, S>)
        return static_cast<S>(value);
      else
        return std::forward<V>(value);
    }
};

template <class OutputMdspan, class InputMdspan, std::size_t... Axis>
consteval bool copy_element_is_assignable(std::index_sequence<Axis...>)
{
  using output_index = typename OutputMdspan::index_type;
  using input_index = typename InputMdspan::index_type;
  return requires(OutputMdspan& output, InputMdspan& input, output_index output_i, input_index input_i) {
    output.operator[](((void)Axis, output_i)...) =
        copy_value<OutputMdspan>{}(input.operator[](((void)Axis, input_i)...));
  };
}

template <class OutputMdspan, class InputMdspan, std::size_t... Axis>
void copy_element(OutputMdspan& output, InputMdspan& input,
                  std::array<typename OutputMdspan::index_type, OutputMdspan::rank()> const& index,
                  std::index_sequence<Axis...>)
{
  using input_index = typename InputMdspan::index_type;
  output.operator[](index[Axis]...) =
      copy_value<OutputMdspan>{}(input.operator[](static_cast<input_index>(index[Axis])...));
}

template <std::size_t Depth, bool ColumnMajor, class OutputMdspan, class InputMdspan>
void copy_elements(OutputMdspan& output, InputMdspan& input,
                   std::array<typename OutputMdspan::index_type, OutputMdspan::rank()>& index)
{
  if constexpr (Depth == OutputMdspan::rank())
  {
    copy_element(output, input, index, std::make_index_sequence<OutputMdspan::rank()>{});
  }
  else
  {
    constexpr std::size_t axis = ColumnMajor ? OutputMdspan::rank() - Depth - 1 : Depth;
    using output_index = typename OutputMdspan::index_type;
    for (output_index i = 0; i < static_cast<output_index>(output.extent(axis)); ++i)
    {
      index[axis] = i;
      copy_elements<Depth + 1, ColumnMajor>(output, input, index);
    }
  }
}

/// \brief Report compile-time eligibility for reference CPU mdspan copy lowering.
template <uni20::MutableMdspanLike OutputMdspan, uni20::MdspanLike InputMdspan> consteval auto copy_acceptance()
{
  if constexpr (OutputMdspan::rank() == InputMdspan::rank() &&
                copy_element_is_assignable<OutputMdspan, InputMdspan>(std::make_index_sequence<OutputMdspan::rank()>{}))
  {
    return kernel_types_yes;
  }
  else
  {
    return kernel_types_no;
  }
}

/// \brief Copy mdspans after tensor-level CPU backend selection.
/// \pre Input and output have equal extents and do not destructively overlap.
template <uni20::MutableMdspanLike OutputMdspan, uni20::MdspanLike InputMdspan>
KernelAttempt copy(OutputMdspan&& output, InputMdspan&& input)
{
  using output_type = std::remove_cvref_t<OutputMdspan>;
  static_assert(output_type::rank() == std::remove_cvref_t<InputMdspan>::rank());

  if constexpr (output_type::rank() > 0)
  {
    for (std::size_t axis = 0; axis < output_type::rank(); ++axis)
      CHECK_EQUAL(output.extent(axis), input.extent(axis));
  }

  if constexpr (uni20::AffineMdspanLike<output_type> && uni20::AffineMdspanLike<std::remove_cvref_t<InputMdspan>>)
  {
    cpu::detail::transform_strided<false>(output, copy_value<output_type>{}, input);
  }
  else
  {
    std::array<typename output_type::index_type, output_type::rank()> index{};
    if constexpr (std::same_as<typename output_type::layout_type, uni20::layout_left>)
      copy_elements<0, true>(output, input, index);
    else
      copy_elements<0, false>(output, input, index);
  }
  return KernelAttempt::success;
}
} // namespace detail::cpu_reference

/// \brief Report eligibility for a host-accessible mdspec element copy.
template <uni20::MutableMdspecLike OutputMdspan, uni20::MdspecLike InputMdspan>
  requires uni20::HostWritableMdspec<OutputMdspan> && uni20::HostReadableMdspec<InputMdspan>
consteval auto kernel_accepts_types(CpuReferenceBackend const&, copy_op const&, OutputMdspan&, InputMdspan&)
{
  using output_span = uni20::host_write_mdspan_t<OutputMdspan>;
  using input_span = uni20::host_read_mdspan_t<InputMdspan>;
  constexpr auto acceptance = detail::cpu_reference::copy_acceptance<output_span, input_span>();
  if constexpr (acceptance == KernelTypeAcceptance::yes)
    return kernel_types_yes;
  else
    return kernel_types_no;
}

/// \brief Resolve host access and copy through the resulting mdspans.
template <class OutputMdspan, class InputMdspan>
KernelAttempt try_kernel(CpuReferenceBackend, copy_op const&, OutputMdspan& output, InputMdspan& input)
{
  auto output_access = acquire_host_write_access_sync(output);
  auto input_access = acquire_host_read_access_sync(input);
  auto output_span = output_access.mdspan();
  auto input_span = input_access.mdspan();
  return detail::cpu_reference::copy(output_span, input_span);
}

} // namespace uni20::linalg
