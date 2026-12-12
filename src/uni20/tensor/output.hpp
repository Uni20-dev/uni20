#pragma once

/**
 * \file output.hpp
 * \ingroup tensor
 * \brief Shape preparation contracts for tensor operation outputs.
 */

#include <uni20/async/shared_storage.hpp>
#include <uni20/common/initialization.hpp>
#include <uni20/common/trace.hpp>
#include <uni20/core/runtime_precision.hpp>
#include <uni20/tensor/concepts.hpp>
#include <uni20/tensor/precision_access.hpp>

#include <concepts>
#include <cstddef>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace uni20
{
/// \brief Extents-like shape accepted by tensor output preparation.
template <class Extents>
concept TensorExtentsLike = requires(Extents const& extents) {
  { std::remove_cvref_t<Extents>::rank() } -> std::convertible_to<std::size_t>;
  extents.extent(std::size_t{});
};

/// \brief Compare two tensor extent objects by rank and per-axis extent.
template <TensorExtentsLike LhsExtents, TensorExtentsLike RhsExtents>
[[nodiscard]] constexpr bool tensor_extents_equal(LhsExtents const& lhs, RhsExtents const& rhs) noexcept
{
  if constexpr (std::remove_cvref_t<LhsExtents>::rank() != std::remove_cvref_t<RhsExtents>::rank())
  {
    return false;
  }
  else
  {
    for (std::size_t axis = 0; axis < std::remove_cvref_t<LhsExtents>::rank(); ++axis)
    {
      if (lhs.extent(axis) != rhs.extent(axis)) return false;
    }
    return true;
  }
}

namespace detail
{
template <class TargetExtents, TensorExtentsLike SourceExtents, std::size_t... Axis>
[[nodiscard]] TargetExtents convert_tensor_extents_impl(SourceExtents const& source, std::index_sequence<Axis...>)
{
  for (std::size_t axis = 0; axis < TargetExtents::rank(); ++axis)
  {
    auto const fixed_extent = TargetExtents::static_extent(axis);
    ERROR_IF(fixed_extent != uni20::dynamic_extent && !std::cmp_equal(source.extent(axis), fixed_extent),
             "tensor extent does not match the destination's static extent");
  }
  using index_type = typename TargetExtents::index_type;
  return TargetExtents(static_cast<index_type>(source.extent(Axis))...);
}
} // namespace detail

/// \brief Convert tensor extents while validating the target's static extents.
template <class TargetExtents, TensorExtentsLike SourceExtents>
[[nodiscard]] TargetExtents convert_tensor_extents(SourceExtents const& source)
{
  static_assert(TargetExtents::rank() == std::remove_cvref_t<SourceExtents>::rank(),
                "tensor output rank does not match the required shape");
  return detail::convert_tensor_extents_impl<TargetExtents>(source, std::make_index_sequence<TargetExtents::rank()>{});
}

/// \brief Mutable tensor output that can replace its shape and storage.
/// \details A resizable output provides `reset_shape(extents)`, whose contract
///          discards old values and leaves the object with the requested shape.
template <class T>
concept ResizableTensorOutput =
    MutableTensorView<T> &&
    requires(std::remove_reference_t<T>& output, tensor_extents_t<T> const& extents) { output.reset_shape(extents); };

/// \brief Require an existing tensor output to have the specified shape.
/// \details This operation validates only and never modifies the output,
///          including when the output owns replaceable storage.
template <TensorView Output, TensorExtentsLike RequiredExtents>
void require_output(Output const& output, RequiredExtents const& required)
{
  static_assert(tensor_extents_t<Output>::rank() == std::remove_cvref_t<RequiredExtents>::rank(),
                "tensor output rank does not match the required shape");
  ERROR_IF(!tensor_extents_equal(output.extents(), required),
           "tensor output shape does not match the required extents");
}

/// \brief Prepare a mutable tensor output with the specified shape.
/// \details Resizable outputs retain their current storage and values when the
///          shape already matches, and allocate explicitly uninitialized replacement
///          storage when supported. Otherwise they call ordinary `reset_shape`. Fixed
///          outputs validate through `require_output` and never rebind storage.
/// \warning This operation may construct, resize, or replace the output.
///          For operations whose contract declares the output replaceable, a
///          backend may call this before completing all side-effect-free
///          acceptance checks. If that backend later declines, subsequent
///          backends may reuse or replace the prepared output.
/// \return Reference to the prepared output.
template <MutableTensorView Output, TensorExtentsLike RequiredExtents>
Output& prepare_output(Output& output, RequiredExtents const& required)
{
  static_assert(tensor_extents_t<Output>::rank() == std::remove_cvref_t<RequiredExtents>::rank(),
                "tensor output rank does not match the required shape");
  if (tensor_extents_equal(output.extents(), required)) return output;

  if constexpr (ResizableTensorOutput<Output>)
  {
    auto const converted = convert_tensor_extents<tensor_extents_t<Output>>(required);
    if constexpr (requires { output.reset_shape(uninitialized, converted); })
      output.reset_shape(uninitialized, converted);
    else
      output.reset_shape(converted);
    CHECK(tensor_extents_equal(output.extents(), required));
  }
  else
  {
    require_output(output, required);
  }
  return output;
}

/// \brief Prepare a mutable Tensor output with compatible shape and storage.
/// \details A matching output is retained. Otherwise a replaceable output is
///          reconstructed with the required extents and placement.
/// \warning This operation may construct, resize, or replace the output.
///          For operations whose contract declares the output replaceable, a
///          backend may call this before completing all side-effect-free
///          acceptance checks. If that backend later declines, subsequent
///          backends may reuse or replace the prepared output.
/// \tparam Placement Storage-policy placement requirement.
/// \return Reference to the prepared output.
template <MutableTensorView Output, TensorExtentsLike RequiredExtents, class Placement>
  requires requires(Output& output, tensor_extents_t<Output> const& extents, Placement const& placement) {
    { output.storage_is_compatible(placement) } -> std::convertible_to<bool>;
    output.reset_shape(extents);
    output.replace(extents, placement);
  }
Output& prepare_output(Output& output, RequiredExtents const& required, Placement const& placement)
{
  static_assert(tensor_extents_t<Output>::rank() == std::remove_cvref_t<RequiredExtents>::rank(),
                "tensor output rank does not match the required shape");
  if (tensor_extents_equal(output.extents(), required) && output.storage_is_compatible(placement)) return output;

  auto const converted = convert_tensor_extents<tensor_extents_t<Output>>(required);
  if (output.storage_is_compatible(placement))
  {
    if constexpr (requires { output.reset_shape(uninitialized, converted); })
      output.reset_shape(uninitialized, converted);
    else
      output.reset_shape(converted);
  }
  else
  {
    if constexpr (requires { output.replace(uninitialized, converted, placement); })
      output.replace(uninitialized, converted, placement);
    else
      output.replace(converted, placement);
  }

  CHECK(tensor_extents_equal(output.extents(), required));
  CHECK(output.storage_is_compatible(placement));
  return output;
}

/// \brief Construct or resize a deferred Tensor output to the required shape.
/// \details A constructed output is prepared through its ordinary tensor-view
///          interface. An unconstructed output is initialized from the required
///          extents when its type supports that construction; otherwise
///          preparation reports an error.
/// \warning This operation may construct, resize, or replace the output.
///          For operations whose contract declares the output replaceable, a
///          backend may call this before completing all side-effect-free
///          acceptance checks. If that backend later declines, subsequent
///          backends may reuse or replace the prepared output.
/// \return Reference to the prepared output value.
template <MutableTensorView Output, TensorExtentsLike RequiredExtents>
Output& prepare_output(async::shared_storage<Output>& storage, RequiredExtents const& required)
{
  if (storage.constructed()) return prepare_output(*storage, required);

  if constexpr (std::constructible_from<Output, tensor_extents_t<Output> const&>)
  {
    auto const converted = convert_tensor_extents<tensor_extents_t<Output>>(required);
    if constexpr (std::constructible_from<Output, uninitialized_t, tensor_extents_t<Output> const&>)
      return storage.emplace(uninitialized, converted);
    else
      return storage.emplace(converted);
  }
  else
  {
    ERROR("unconstructed tensor output cannot be initialized from the required extents");
  }
}

/// \brief Construct or replace a deferred Tensor output with compatible shape and storage.
/// \warning This operation may construct, resize, or replace the output.
///          For operations whose contract declares the output replaceable, a
///          backend may call this before completing all side-effect-free
///          acceptance checks. If that backend later declines, subsequent
///          backends may reuse or replace the prepared output.
/// \tparam Placement Storage-policy placement requirement.
/// \return Reference to the prepared output value.
template <MutableTensorView Output, TensorExtentsLike RequiredExtents, class Placement>
  requires std::constructible_from<Output, Placement const&, tensor_extents_t<Output> const&> &&
           requires(Output& output, tensor_extents_t<Output> const& extents, Placement const& placement) {
             prepare_output(output, extents, placement);
           }
Output& prepare_output(async::shared_storage<Output>& storage, RequiredExtents const& required,
                       Placement const& placement)
{
  if (storage.constructed()) return prepare_output(*storage, required, placement);

  auto const converted = convert_tensor_extents<tensor_extents_t<Output>>(required);
  if constexpr (std::constructible_from<Output, uninitialized_t, Placement const&, tensor_extents_t<Output> const&>)
    return storage.emplace(uninitialized, placement, converted);
  else
    return storage.emplace(placement, converted);
}

/// \brief What an operation does with the values that an output already holds.
enum class OutputValues
{
  Overwritten, ///< The operation assigns every element it produces and reads none.
  Read,        ///< The operation reads them, as an accumulation or a factorization in place does.
  Workspace    ///< Read, by an operation that reports by status a workspace that cannot be converted.
};

namespace detail
{
// Give an output the operation precision before anything is written to it.
// - An owning output is brought to that precision. Values that the operation overwrites are
//   discarded, so that their elements become unset. Values that it reads are converted, like any
//   other input; one that overflows on rounding becomes an infinity.
// - A workspace is converted too, unless a finite value would not stay finite. It is then left as
//   it was: the backend rounds its inputs itself, finds the same failure, and reports it by status
//   without writing.
// - A structural view cannot change the precision of its tensor, so a view of a tensor at another
//   precision is rejected.
// - An owning output that was built without a precision takes the operation precision in the same
//   way. A view of such a tensor gets no precision here: each element keeps the precision of the
//   value it holds, so a write at another precision fails in the kernel, possibly after other
//   elements were written.
// - This happens before any backend runs, and it is not undone if the operation then fails.
template <MutableTensorView Output> void declare_output_precision(Output& output, Precision p, OutputValues values)
{
  using scalar_type = tensor_element_t<Output>;
  require_precision<scalar_type>(p);
  if constexpr (has_runtime_precision_v<scalar_type>)
  {
    if constexpr (requires { tensor_precision_access::convert(output, p); })
    {
      switch (values)
      {
        case OutputValues::Overwritten:
          tensor_precision_access::reset(output, p);
          break;
        case OutputValues::Read:
          tensor_precision_access::convert(output, p);
          break;
        case OutputValues::Workspace:
          (void)tensor_precision_access::try_convert(output, p);
          break;
      }
    }
    else if constexpr (requires { output.default_precision_if_set(); })
    {
      auto const declared = output.default_precision_if_set();
      if (declared && *declared != p)
        throw std::invalid_argument(
            "tensor: an output view has the precision of its tensor, which differs from the operation precision");
    }
  }
}
} // namespace detail

/// \brief Prepare an output with the required shape and the operation precision.
/// \details The shape is prepared first, as for `prepare_output(output, required)`. An owning
///          output of runtime-precision scalars is then given precision \p p. Values it holds at
///          another precision are discarded, so its elements are unset; the operation must assign
///          every element it promises to produce.
/// \throws std::invalid_argument If the output is a structural view of a tensor whose precision
///         differs from \p p; a view cannot change the precision of its tensor. Nothing is written.
template <MutableTensorView Output, TensorExtentsLike RequiredExtents>
Output& prepare_output(Output& output, RequiredExtents const& required, Precision p)
{
  prepare_output(output, required);
  detail::declare_output_precision(output, p, OutputValues::Overwritten);
  return output;
}

/// \brief Construct or resize a deferred output at an explicit working precision.
template <MutableTensorView Output, TensorExtentsLike RequiredExtents>
  requires(!has_runtime_precision_v<tensor_element_t<Output>> ||
           std::constructible_from<Output, uninitialized_t, tensor_extents_t<Output> const&, Precision>)
Output& prepare_output(async::shared_storage<Output>& storage, RequiredExtents const& required, Precision p)
{
  require_precision<tensor_element_t<Output>>(p);
  if (storage.constructed()) return prepare_output(*storage, required, p);
  if constexpr (has_runtime_precision_v<tensor_element_t<Output>>)
  {
    auto const converted = convert_tensor_extents<tensor_extents_t<Output>>(required);
    return storage.emplace(uninitialized, converted, p);
  }
  else
    return prepare_output(storage, required);
}

} // namespace uni20
