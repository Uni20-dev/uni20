#pragma once

/**
 * \file transform_view.hpp
 * \ingroup mdspan_ext
 * \brief Lazy read-only elementwise transform views over mdspan-like inputs.
 */

#include <uni20/core/compiler_attributes.hpp>
#include <uni20/core/types.hpp>
#include <uni20/mdspan/concepts.hpp>
#include <uni20/mdspan/mdspan.hpp>
#include <uni20/mdspan/zip_layout.hpp>

#include <cstddef>
#include <tuple>
#include <type_traits>
#include <utility>

namespace uni20
{
namespace detail
{

template <class Function, class... Arguments>
concept ConstDirectlyCallable = requires(Function const& function) { function(std::declval<Arguments>()...); };

template <class Function, class... Arguments>
using direct_call_result_t = decltype(std::declval<Function const&>()(std::declval<Arguments>()...));

template <class Function, MdspecLike Span> class unary_transform_accessor {
  public:
    using function_type = Function;
    using span_type = Span;
    using wrapped_accessor_type = typename span_type::accessor_type;
    using data_handle_type = typename span_type::data_handle_type;
    using reference = direct_call_result_t<function_type, typename span_type::reference>;
    using element_type = logical_value_t<remove_proxy_reference_t<reference>> const;
    using offset_policy = unary_transform_accessor;

    template <class FwdFunction>
    UNI20_HOST_DEVICE constexpr unary_transform_accessor(FwdFunction&& function, span_type const& span)
        : function_(std::forward<FwdFunction>(function)), accessor_(span.accessor())
    {}

    template <class Offset>
    [[nodiscard]] UNI20_HOST_DEVICE constexpr auto offset(data_handle_type const& handle, Offset&& offset) const
        -> data_handle_type
    {
      return accessor_.offset(handle, std::forward<Offset>(offset));
    }

    template <class Offset>
    [[nodiscard]] UNI20_HOST_DEVICE constexpr auto access(data_handle_type const& handle, Offset&& offset) const
        -> reference
    {
      return function_(accessor_.access(handle, std::forward<Offset>(offset)));
    }

    /// \brief Retain the element transform when rebinding to a diagonal's components.
    [[nodiscard]] UNI20_HOST_DEVICE constexpr function_type const& function() const noexcept { return function_; }

    /// \brief Return the original accessor, including any state needed to read the input.
    [[nodiscard]] UNI20_HOST_DEVICE constexpr wrapped_accessor_type const& wrapped_accessor() const noexcept
    {
      return accessor_;
    }

  private:
    [[no_unique_address]] function_type function_;
    [[no_unique_address]] wrapped_accessor_type accessor_;
};

template <class Function, MdspanLike... Spans> class transform_accessor {
  public:
    static_assert(sizeof...(Spans) >= 2);

    using function_type = Function;
    using accessor_tuple = std::tuple<typename Spans::accessor_type...>;
    using data_handle_type = std::tuple<typename Spans::data_handle_type...>;
    using offset_type = std::tuple<typename Spans::offset_type...>;
    using reference = direct_call_result_t<function_type, typename Spans::reference...>;
    using element_type = logical_value_t<remove_proxy_reference_t<reference>> const;
    using offset_policy = transform_accessor;

    template <class FwdFunction>
    UNI20_HOST_DEVICE constexpr transform_accessor(FwdFunction&& function, Spans const&... spans)
        : function_(std::forward<FwdFunction>(function)), accessors_(spans.accessor()...)
    {}

    template <class Offsets>
    [[nodiscard]] UNI20_HOST_DEVICE constexpr auto offset(data_handle_type const& handles, Offsets&& offsets) const
        -> data_handle_type
    {
      return this->offset_impl(handles, child_offsets(std::forward<Offsets>(offsets)),
                               std::index_sequence_for<Spans...>{});
    }

    template <class Offsets>
    [[nodiscard]] UNI20_HOST_DEVICE constexpr auto access(data_handle_type const& handles, Offsets&& offsets) const
        -> reference
    {
      return this->access_impl(handles, child_offsets(std::forward<Offsets>(offsets)),
                               std::index_sequence_for<Spans...>{});
    }

  private:
    template <class Offsets>
    [[nodiscard]] UNI20_HOST_DEVICE static constexpr decltype(auto) child_offsets(Offsets&& offsets)
    {
      // A packed strided zip can promote its integer offsets to a common index type.
      if constexpr (std::same_as<std::remove_cvref_t<Offsets>, offset_type>)
        return std::forward<Offsets>(offsets);
      else
        return offset_type(std::forward<Offsets>(offsets));
    }

    template <class Offsets, std::size_t... Index>
    [[nodiscard]] UNI20_HOST_DEVICE constexpr auto offset_impl(data_handle_type const& handles, Offsets&& offsets,
                                                               std::index_sequence<Index...>) const -> data_handle_type
    {
      return {std::get<Index>(accessors_)
                  .offset(std::get<Index>(handles), std::get<Index>(std::forward<Offsets>(offsets)))...};
    }

    template <class Offsets, std::size_t... Index>
    [[nodiscard]] UNI20_HOST_DEVICE constexpr auto access_impl(data_handle_type const& handles, Offsets&& offsets,
                                                               std::index_sequence<Index...>) const -> reference
    {
      return function_(std::get<Index>(accessors_)
                           .access(std::get<Index>(handles), std::get<Index>(std::forward<Offsets>(offsets)))...);
    }

    [[no_unique_address]] function_type function_;
    [[no_unique_address]] accessor_tuple accessors_;
};

} // namespace detail

/// \brief A unary transform is accessible wherever its wrapped span is accessible.
template <class Function, MdspecLike Span, class Domain>
inline constexpr bool enable_accessor_in_domain<detail::unary_transform_accessor<Function, Span>, Domain> =
    enable_accessor_in_domain<typename Span::accessor_type, Domain>;

/// \brief A multi-input transform is host-accessible when every wrapped span is.
template <class Function, MdspanLike... Spans>
inline constexpr bool enable_accessor_in_domain<detail::transform_accessor<Function, Spans...>, host_access_domain> =
    (enable_accessor_in_domain<typename Spans::accessor_type, host_access_domain> && ...);

/// \brief A multi-input transform is CUDA-accessible when every wrapped span is.
template <class Function, MdspanLike... Spans>
inline constexpr bool enable_accessor_in_domain<detail::transform_accessor<Function, Spans...>, cuda_access_domain> =
    (enable_accessor_in_domain<typename Spans::accessor_type, cuda_access_domain> && ...);

/// \brief Create a lazy read-only unary transform view while preserving the input mapping.
template <class Function, MdspanLike Span>
  requires detail::ConstDirectlyCallable<std::decay_t<Function>, typename Span::reference>
[[nodiscard]] constexpr auto transform_view(Function&& function, Span const& span)
{
  using function_type = std::decay_t<Function>;
  using accessor_type = detail::unary_transform_accessor<function_type, Span>;
  using element_type = typename accessor_type::element_type;
  using extents_type = typename Span::extents_type;
  using layout_type = typename Span::layout_type;

  return uni20::mdspan<element_type, extents_type, layout_type, accessor_type>{
      span.data_handle(), span.mapping(), accessor_type(std::forward<Function>(function), span)};
}

/// \brief Create a lazy read-only elementwise transform view over two or more inputs.
/// \pre Every input has the same runtime extents.
template <class Function, MdspanLike First, MdspanLike Second, MdspanLike... Rest>
  requires detail::ConstDirectlyCallable<std::decay_t<Function>, typename First::reference, typename Second::reference,
                                         typename Rest::reference...>
[[nodiscard]] constexpr auto transform_view(Function&& function, First const& first, Second const& second,
                                            Rest const&... rest)
{
  static_assert(First::rank() == Second::rank() && ((First::rank() == Rest::rank()) && ...));

  using function_type = std::decay_t<Function>;
  using extents_type = common_extents_t<First, Second, Rest...>;
  using layout_type = zip_layout_t<First, Second, Rest...>;
  using mapping_type = typename layout_type::template mapping<extents_type>;
  using accessor_type = detail::transform_accessor<function_type, First, Second, Rest...>;
  using element_type = typename accessor_type::element_type;

  auto extents = make_common_extents(first, second, rest...);
  return uni20::mdspan<element_type, extents_type, layout_type, accessor_type>{
      std::tuple{first.data_handle(), second.data_handle(), rest.data_handle()...},
      mapping_type{extents, first.mapping(), second.mapping(), rest.mapping()...},
      accessor_type(std::forward<Function>(function), first, second, rest...)};
}

} // namespace uni20
