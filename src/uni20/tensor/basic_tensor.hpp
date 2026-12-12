#pragma once

/**
 * \file basic_tensor.hpp
 * \ingroup tensor
 * \brief Owning tensor implementation and configurable extents alias.
 */

#include "concepts.hpp"
#include "layout.hpp"

#include <uni20/common/initialization.hpp>
#include <uni20/common/trace.hpp>
#include <uni20/mdspan/mdspan.hpp>
#include <uni20/mdspan/mdspec.hpp>
#include <uni20/storage/host_storage.hpp>
#include <uni20/tensor/copy_into.hpp>
#include <uni20/tensor/precision_access.hpp>

#include <array>
#include <concepts>
#include <cstddef>
#include <ranges>
#include <tuple>
#include <type_traits>
#include <utility>

namespace uni20
{
namespace detail
{

template <class RequestedLayout, class InputMdspan>
using materialized_layout_t =
    std::conditional_t<std::is_void_v<RequestedLayout>,
                       std::conditional_t<std::same_as<typename InputMdspan::layout_type, uni20::layout_left> ||
                                              std::same_as<typename InputMdspan::layout_type, uni20::layout_right>,
                                          typename InputMdspan::layout_type, uni20::layout_left>,
                       RequestedLayout>;

template <class Storage>
concept DefaultTensorStorage =
    (std::default_initializable<Storage> && requires(Storage& storage) { storage.resize(std::size_t{}); }) ||
    std::constructible_from<Storage, std::size_t> || std::constructible_from<Storage, size_type>;

template <class Accessor>
inline constexpr bool declares_access_domain = HostAccessibleAccessor<Accessor> || CudaAccessibleAccessor<Accessor>;

/// \brief Whether values read through `SourceAccessor` can be written into storage read through
///        `DestinationAccessor` without a storage-domain transfer.
/// \details Two accessors are compatible when they share a declared access
///          domain. Accessors that declare no domain are not classified and
///          remain compatible. Moving values between host and CUDA storage is
///          an explicit `to_host`, `to_device`, or `copy(destination, source)`.
template <class DestinationAccessor, class SourceAccessor>
concept AccessDomainsCompatible =
    !declares_access_domain<DestinationAccessor> || !declares_access_domain<SourceAccessor> ||
    (HostAccessibleAccessor<DestinationAccessor> && HostAccessibleAccessor<SourceAccessor>) ||
    (CudaAccessibleAccessor<DestinationAccessor> && CudaAccessibleAccessor<SourceAccessor>);

/// \brief Owning storage policy that materializes values read in `Domain`.
/// \details The CUDA storage header supplies the `cuda_access_domain` policy.
template <class Domain> struct domain_materialization_storage;

template <> struct domain_materialization_storage<host_access_domain>
{
    using type = HostStorage;
};

/// \brief Storage policy that materializes a source without a storage-domain transfer.
/// \details Host-accessible sources, including generated sources valid in
///          every domain, and sources without a declared domain use host
///          storage. Sources readable only on CUDA stay in CUDA storage.
template <class SourceAccessor>
using materialized_storage_t =
    typename std::conditional_t<HostAccessibleAccessor<SourceAccessor> || !CudaAccessibleAccessor<SourceAccessor>,
                                domain_materialization_storage<host_access_domain>,
                                domain_materialization_storage<cuda_access_domain>>::type;

/// \brief Source whose buffer supplies the allocation context of a `Policy` result.
/// \details A materialized CUDA tensor is allocated on its source's device, so
///          construction never implies a peer transfer either.
template <class Policy, class InputTensor>
concept SourceAllocationContext =
    requires { typename Policy::context_type; } && requires(std::remove_cvref_t<InputTensor> const& input) {
      { mdspec_of(input).data_descriptor().buffer().resources() } -> std::same_as<typename Policy::context_type&>;
    };

template <class InputTensor> [[nodiscard]] decltype(auto) source_allocation_context(InputTensor const& input)
{
  return mdspec_of(input).data_descriptor().buffer().resources();
}

template <typename Tuple, std::size_t... I> constexpr bool integral_prefix(std::index_sequence<I...>)
{
  return (std::integral<std::tuple_element_t<I, Tuple>> && ...);
}

} // namespace detail

/// \brief Factory that provides default accessors for tensor storage containers.
struct DefaultAccessorFactory
{
    template <typename ElementType> using accessor_t = uni20::default_accessor<ElementType>;

    template <typename ElementType, typename Storage>
    [[nodiscard]] constexpr auto make_accessor(Storage const&) const noexcept -> accessor_t<ElementType>
    {
      return accessor_t<ElementType>{};
    }
};

namespace detail
{

template <class StoragePolicy, class = void> struct TensorAccessorFactory
{
    using type = DefaultAccessorFactory;
};

template <class StoragePolicy>
struct TensorAccessorFactory<StoragePolicy, std::void_t<typename StoragePolicy::accessor_factory_type>>
{
    using type = typename StoragePolicy::accessor_factory_type;
};

template <class StoragePolicy> using tensor_accessor_factory_t = typename TensorAccessorFactory<StoragePolicy>::type;

template <class AccessorFactory, class ElementType, class = void> struct TensorDeviceAccessor
{
    using type = typename AccessorFactory::template accessor_t<ElementType>;
};

template <class AccessorFactory, class ElementType>
struct TensorDeviceAccessor<AccessorFactory, ElementType,
                            std::void_t<typename AccessorFactory::template device_accessor_t<ElementType>>>
{
    using type = typename AccessorFactory::template device_accessor_t<ElementType>;
};

template <class AccessorFactory, class ElementType>
using tensor_device_accessor_t = typename TensorDeviceAccessor<AccessorFactory, ElementType>::type;

} // namespace detail

/// \brief General-purpose owning tensor with immediate or deferred mdspan metadata.
/// \details The storage handle addresses the start of the allocation. The
///          layout must guarantee a zero logical origin and nonnegative strides.
/// \ingroup tensor
/// \tparam ElementType Value type stored by the tensor.
/// \tparam Rank Static rank of the tensor.
/// \tparam StoragePolicy Policy controlling ownership and allocation of the buffer.
/// \tparam LayoutPolicy Layout policy that determines index ordering and stride computation.
/// \tparam AccessorFactory Factory that produces accessors for the storage handle.
/// \tparam Extents Extents type describing the tensor shape; fully dynamic by default.
template <typename ElementType, std::size_t Rank, typename StoragePolicy = HostStorage,
          typename LayoutPolicy = uni20::layout_left,
          typename AccessorFactory = detail::tensor_accessor_factory_t<StoragePolicy>,
          typename Extents = uni20::dextents<index_type, Rank>>
  requires detail::ForwardMapping<typename LayoutPolicy::template mapping<Extents>>
class Tensor {
  public:
    static_assert(Rank == Extents::rank());

    using element_type = ElementType;
    using value_type = std::remove_cv_t<element_type>;
    using storage_policy = StoragePolicy;
    using layout_policy = LayoutPolicy;
    using layout_type = layout_policy;
    using accessor_factory_type = AccessorFactory;
    using accessor_type = typename accessor_factory_type::template accessor_t<element_type>;
    using const_accessor_type = typename accessor_factory_type::template accessor_t<element_type const>;
    using device_accessor_type = detail::tensor_device_accessor_t<accessor_factory_type, element_type>;
    using const_device_accessor_type = detail::tensor_device_accessor_t<accessor_factory_type, element_type const>;
    using extents_type = Extents;
    using handle_type = typename const_accessor_type::data_handle_type;
    using mutable_handle_type = typename accessor_type::data_handle_type;
    using index_type = typename extents_type::index_type;
    using mapping_type = typename layout_policy::template mapping<extents_type>;
    using size_type = uni20::size_type;
    using backend_selector_type = typename storage_policy::backend_selector_type;
    using mdspan_type = uni20::mdspan<element_type, extents_type, layout_policy, accessor_type>;
    using const_mdspan_type = uni20::mdspan<element_type const, extents_type, layout_policy, const_accessor_type>;

    using storage_type = typename storage_policy::template storage_t<element_type>;

    /// \brief Whether const storage provides a readable data handle without acquisition.
    static constexpr bool immediately_readable = requires(storage_type const& storage) {
      { storage_policy::make_handle(storage) } -> std::convertible_to<handle_type>;
    };

    /// \brief Whether mutable storage provides a writable data handle without acquisition.
    static constexpr bool immediately_writable = requires(storage_type& storage) {
      { storage_policy::make_handle(storage) } -> std::convertible_to<mutable_handle_type>;
    };

    /// \brief Whether const storage provides deferred read metadata.
    static constexpr bool deferred_readable =
        requires(storage_type const& storage) { storage_policy::make_data_descriptor(storage); };

    /// \brief Whether mutable storage provides deferred write metadata.
    static constexpr bool deferred_writable =
        requires(storage_type& storage) { storage_policy::make_data_descriptor(storage); };

    /// \brief Rebind this owning tensor configuration to another layout policy.
    template <typename NewLayoutPolicy>
    using rebind_layout_type =
        Tensor<element_type, Rank, storage_policy, NewLayoutPolicy, accessor_factory_type, extents_type>;

    /// \brief Rebind this owning tensor configuration to another extents type.
    template <typename NewExtents>
    using rebind_extents_type =
        Tensor<element_type, NewExtents::rank(), storage_policy, layout_policy, accessor_factory_type, NewExtents>;

    /// \brief Default-construct an empty positive-rank tensor without allocated storage.
    Tensor()
      requires(Rank > 0)
    = default;

    /// \brief Default-construct a rank-zero tensor with its one logical element set to zero.
    Tensor()
      requires(Rank == 0 && detail::DefaultTensorStorage<storage_type>)
        : Tensor(extents_type{})
    {}

    /// \brief Allocate the single rank-zero element without numerical initialization.
    explicit Tensor(uninitialized_t)
      requires(Rank == 0 && detail::DefaultTensorStorage<storage_type>)
        : Tensor(uninitialized, extents_type{})
    {}

    /// \brief Copy-construct a tensor with independent owned storage.
    /// \details Tensor elements, mapping, and accessor-factory state are copied.
    ///          Resolved mdspans are constructed on demand from this tensor's
    ///          own storage.
    /// \param other Source tensor to copy.
    Tensor(Tensor const& other) = default;

    /// \brief Move-construct an owning tensor.
    /// \details Existing non-owning views and mdspans into the source must not
    ///          be used after ownership is transferred.
    /// \param other Source tensor to move from.
    Tensor(Tensor&& other) = default;

    /// \brief Copy-assign tensor storage and descriptor state.
    /// \param other Source tensor to copy.
    /// \return Reference to `*this`.
    Tensor& operator=(Tensor const& other) = default;

    /// \brief Move-assign tensor storage and descriptor state.
    /// \details Existing non-owning views and mdspans into either tensor must
    ///          not be used after ownership is transferred.
    /// \param other Source tensor to move from.
    /// \return Reference to `*this`.
    Tensor& operator=(Tensor&& other) = default;

    /// \brief Materialize an independent owning tensor from a readable tensor view.
    /// \details The destination's scalar, extents, storage, layout, and accessor
    ///          policies are fixed by this specialization. Values are copied
    ///          through the ordinary backend-dispatch path. The source must be
    ///          readable in this tensor's storage domain: host and CUDA tensors
    ///          do not convert into each other. Use `to_host`, `to_device`, or
    ///          `copy(destination, source)` to transfer between domains.
    /// \tparam InputTensor Readable tensor-level source with matching static rank.
    /// \param input Source tensor view whose values are materialized.
    template <TensorView InputTensor>
      requires(
          tensor_mdspec_t<InputTensor>::rank() == extents_type::rank() &&
          std::default_initializable<accessor_factory_type> && detail::DefaultTensorStorage<storage_type> &&
          detail::AccessDomainsCompatible<const_accessor_type, typename tensor_mdspec_t<InputTensor>::accessor_type> &&
          !detail::SourceAllocationContext<storage_policy, InputTensor>)
    explicit Tensor(InputTensor const& input)
        : Tensor(uninitialized, convert_tensor_extents<extents_type>(input.extents()))
    {
#if UNI20_HAS_MPREAL
      if constexpr (has_runtime_precision_v<value_type> && requires { input.default_precision_if_set(); })
        if (auto p = input.default_precision_if_set()) data_.convert_precision(*p);
#endif
      copy(*this, input);
    }

    /// \brief Materialize a context-bound tensor in its source's allocation context.
    /// \details A CUDA result is allocated on the source buffer's device, so
    ///          construction neither transfers between domains nor between devices.
    template <TensorView InputTensor>
      requires(
          tensor_mdspec_t<InputTensor>::rank() == extents_type::rank() &&
          std::default_initializable<accessor_factory_type> &&
          detail::AccessDomainsCompatible<const_accessor_type, typename tensor_mdspec_t<InputTensor>::accessor_type> &&
          detail::SourceAllocationContext<storage_policy, InputTensor>)
    explicit Tensor(InputTensor const& input)
        : Tensor(uninitialized, detail::source_allocation_context(input),
                 convert_tensor_extents<extents_type>(input.extents()))
    {
      copy(*this, input);
    }

    /// \brief Construct a zero-initialized tensor with default layout and accessor factory.
    /// \param exts Extents that describe the tensor shape.
    /// \param accessor_factory Factory used to create the accessor for the storage handle.
    explicit Tensor(extents_type const& exts, accessor_factory_type accessor_factory = accessor_factory_type{})
      requires detail::DefaultTensorStorage<storage_type>
        : Tensor(internal_tag{}, make_payload(make_default_mapping(exts), std::move(accessor_factory)))
    {}

    /// \brief Construct actual zeros at the supplied default working precision.
    /// \details Fixed scalar types require their native precision and store no precision metadata.
    explicit Tensor(extents_type const& exts, Precision p)
      requires(std::same_as<storage_policy, HostStorage> && requires(Precision p) { require_precision<value_type>(p); })
        : Tensor(internal_tag{}, make_precision_payload(exts, p, StorageInitialization::Zero))
    {}

    /// \brief Allocate uninitialized elements with a compatible working precision.
    /// \details Runtime scalars are unset placeholders; fixed scalars require native precision.
    explicit Tensor(uninitialized_t, extents_type const& exts, Precision p)
      requires(std::same_as<storage_policy, HostStorage> && requires(Precision p) { require_precision<value_type>(p); })
        : Tensor(internal_tag{}, make_precision_payload(exts, p, StorageInitialization::Uninitialized))
    {}

    /// \brief Construct a dynamically shaped tensor with a trailing Precision argument.
    template <class... Args>
      requires(std::same_as<storage_policy, HostStorage> &&
               requires(Precision p) { require_precision<value_type>(p); } && extents_type::rank_dynamic() == Rank &&
               sizeof...(Args) == Rank + 1 &&
               std::same_as<std::tuple_element_t<Rank, std::tuple<Args...>>, Precision> &&
               detail::integral_prefix<std::tuple<Args...>>(std::make_index_sequence<Rank>{}))
    explicit Tensor(Args... args)
        : Tensor(precision_extents(std::tuple{args...}, std::make_index_sequence<Rank>{}),
                 std::get<Rank>(std::tuple{args...}))
    {}

    template <class... Args>
      requires(std::same_as<storage_policy, HostStorage> &&
               requires(Precision p) { require_precision<value_type>(p); } && extents_type::rank_dynamic() == Rank &&
               sizeof...(Args) == Rank + 1 &&
               std::same_as<std::tuple_element_t<Rank, std::tuple<Args...>>, Precision> &&
               detail::integral_prefix<std::tuple<Args...>>(std::make_index_sequence<Rank>{}))
    explicit Tensor(uninitialized_t, Args... args)
        : Tensor(uninitialized, precision_extents(std::tuple{args...}, std::make_index_sequence<Rank>{}),
                 std::get<Rank>(std::tuple{args...}))
    {}

#if UNI20_HAS_MPREAL
    /// \brief Precision of every element of this tensor.
    /// \details Elements keep it on assignment: an exact value is rounded into it, and a value
    ///          of another finite precision is rejected. `at_precision(tensor, p)` converts to
    ///          another precision; there is no setter.
    /// \throws std::logic_error If the tensor was built without a precision. Each element then
    ///         takes the precision of the first finite value assigned to it.
    Precision default_precision() const
      requires has_runtime_precision_v<value_type>
    {
      return data_.default_precision();
    }
    std::optional<Precision> default_precision_if_set() const noexcept
      requires has_runtime_precision_v<value_type>
    {
      return data_.default_precision_if_set();
    }
#endif

    /// \brief Allocate the requested tensor shape without numerical initialization.
    explicit Tensor(uninitialized_t, extents_type const& exts,
                    accessor_factory_type accessor_factory = accessor_factory_type{})
      requires detail::DefaultTensorStorage<storage_type>
        : Tensor(internal_tag{}, make_payload(make_default_mapping(exts), std::move(accessor_factory),
                                              StorageInitialization::Uninitialized))
    {}

    /// \brief Construct a tensor in an explicit storage context.
    /// \details Context-bound storage policies use this form to retain device
    ///          placement without hiding allocation or transfer decisions.
    /// \tparam Policy Context-bound storage policy; defaults to this Tensor's policy.
    /// \param context Context used by the storage policy to allocate the buffer.
    /// \param exts Extents that describe the tensor shape.
    /// \param accessor_factory Factory used to create the accessor for the storage handle.
    template <class Policy = storage_policy>
      requires requires(typename Policy::context_type& context, std::size_t count) {
        {
          Policy::template make_storage<element_type>(context, count, StorageInitialization::Uninitialized)
        } -> std::same_as<storage_type>;
      }
    explicit Tensor(typename Policy::context_type& context, extents_type const& exts,
                    accessor_factory_type accessor_factory = accessor_factory_type{})
        : Tensor(internal_tag{}, make_payload(context, make_default_mapping(exts), std::move(accessor_factory)))
    {}

    /// \brief Allocate the requested tensor shape without numerical initialization.
    template <class Policy = storage_policy>
      requires requires(typename Policy::context_type& context, std::size_t count) {
        {
          Policy::template make_storage<element_type>(context, count, StorageInitialization::Uninitialized)
        } -> std::same_as<storage_type>;
      }
    explicit Tensor(uninitialized_t, typename Policy::context_type& context, extents_type const& exts,
                    accessor_factory_type accessor_factory = accessor_factory_type{})
        : Tensor(internal_tag{}, make_payload(context, make_default_mapping(exts), std::move(accessor_factory),
                                              StorageInitialization::Uninitialized))
    {}

    /// \brief Construct a tensor with storage satisfying a placement value.
    /// \details The storage policy interprets the placement and resolves any
    ///          allocation resources needed to construct the buffer.
    /// \tparam Placement Storage-policy placement value.
    /// \param placement Required storage placement.
    /// \param exts Extents that describe the tensor shape.
    /// \param accessor_factory Factory used to create the accessor for the storage handle.
    template <class Placement>
      requires requires(Placement const& placement, std::size_t count) {
        {
          storage_policy::template make_storage<element_type>(placement, count, StorageInitialization::Uninitialized)
        } -> std::same_as<storage_type>;
      }
    explicit Tensor(Placement const& placement, extents_type const& exts,
                    accessor_factory_type accessor_factory = accessor_factory_type{})
        : Tensor(internal_tag{}, make_payload(placement, make_default_mapping(exts), std::move(accessor_factory)))
    {}

    /// \brief Allocate the requested tensor shape without numerical initialization.
    template <class Placement>
      requires requires(Placement const& placement, std::size_t count) {
        {
          storage_policy::template make_storage<element_type>(placement, count, StorageInitialization::Uninitialized)
        } -> std::same_as<storage_type>;
      }
    explicit Tensor(uninitialized_t, Placement const& placement, extents_type const& exts,
                    accessor_factory_type accessor_factory = accessor_factory_type{})
        : Tensor(internal_tag{}, make_payload(placement, make_default_mapping(exts), std::move(accessor_factory),
                                              StorageInitialization::Uninitialized))
    {}

    /// \brief Construct a fully dynamic tensor from one extent per axis.
    /// \details This convenience form is available when every extent is
    ///          dynamic and keeps rank-specific aliases ergonomic without
    ///          adding wrapper classes solely for constructors.
    /// \tparam DynamicExtents Integral extent arguments, one per tensor axis.
    /// \param dynamic_extents Tensor extents in axis order.
    template <std::integral... DynamicExtents>
      requires(extents_type::rank() > 0 && extents_type::rank_dynamic() == extents_type::rank() &&
               sizeof...(DynamicExtents) == extents_type::rank() && detail::DefaultTensorStorage<storage_type>)
    explicit Tensor(DynamicExtents... dynamic_extents)
        : Tensor(extents_type{static_cast<index_type>(dynamic_extents)...})
    {}

    /// \brief Allocate the requested tensor shape without numerical initialization.
    template <std::integral... DynamicExtents>
      requires(extents_type::rank() > 0 && extents_type::rank_dynamic() == extents_type::rank() &&
               sizeof...(DynamicExtents) == extents_type::rank() && detail::DefaultTensorStorage<storage_type>)
    explicit Tensor(uninitialized_t, DynamicExtents... dynamic_extents)
        : Tensor(uninitialized, extents_type{static_cast<index_type>(dynamic_extents)...})
    {}

    /// \brief Construct a fully dynamic tensor in an explicit storage context.
    /// \tparam Policy Context-bound storage policy; defaults to this Tensor's policy.
    /// \tparam DynamicExtents Integral extent arguments, one per tensor axis.
    /// \param context Context used by the storage policy to allocate the buffer.
    /// \param dynamic_extents Tensor extents in axis order.
    template <class Policy = storage_policy, std::integral... DynamicExtents>
      requires(extents_type::rank() > 0 && extents_type::rank_dynamic() == extents_type::rank() &&
               sizeof...(DynamicExtents) == extents_type::rank() &&
               requires(typename Policy::context_type& context, std::size_t count) {
                 {
                   Policy::template make_storage<element_type>(context, count, StorageInitialization::Uninitialized)
                 } -> std::same_as<storage_type>;
               })
    explicit Tensor(typename Policy::context_type& context, DynamicExtents... dynamic_extents)
        : Tensor(context, extents_type{static_cast<index_type>(dynamic_extents)...})
    {}

    /// \brief Allocate the requested tensor shape without numerical initialization.
    template <class Policy = storage_policy, std::integral... DynamicExtents>
      requires(extents_type::rank() > 0 && extents_type::rank_dynamic() == extents_type::rank() &&
               sizeof...(DynamicExtents) == extents_type::rank() &&
               requires(typename Policy::context_type& context, std::size_t count) {
                 {
                   Policy::template make_storage<element_type>(context, count, StorageInitialization::Uninitialized)
                 } -> std::same_as<storage_type>;
               })
    explicit Tensor(uninitialized_t, typename Policy::context_type& context, DynamicExtents... dynamic_extents)
        : Tensor(uninitialized, context, extents_type{static_cast<index_type>(dynamic_extents)...})
    {}

    /// \brief Construct a tensor using a custom mapping builder.
    /// \tparam MappingBuilder Callable that returns a mapping compatible with the layout policy.
    /// \param exts Extents that describe the tensor shape.
    /// \param mapping_builder Builder used to derive the mapping from the extents.
    /// \param accessor_factory Factory used to create the accessor for the storage handle.
    template <typename MappingBuilder>
      requires(layout::mapping_builder_for<MappingBuilder, layout_policy, extents_type> &&
               (!std::same_as<std::remove_cvref_t<MappingBuilder>, accessor_factory_type>) &&
               detail::DefaultTensorStorage<storage_type>)
    explicit Tensor(extents_type const& exts, MappingBuilder&& mapping_builder,
                    accessor_factory_type accessor_factory = accessor_factory_type{})
        : Tensor(internal_tag{},
                 make_payload(std::forward<MappingBuilder>(mapping_builder)(exts), std::move(accessor_factory)))
    {}

    /// \brief Allocate the requested tensor shape without numerical initialization.
    template <typename MappingBuilder>
      requires(layout::mapping_builder_for<MappingBuilder, layout_policy, extents_type> &&
               (!std::same_as<std::remove_cvref_t<MappingBuilder>, accessor_factory_type>) &&
               detail::DefaultTensorStorage<storage_type>)
    explicit Tensor(uninitialized_t, extents_type const& exts, MappingBuilder&& mapping_builder,
                    accessor_factory_type accessor_factory = accessor_factory_type{})
        : Tensor(internal_tag{}, make_payload(std::forward<MappingBuilder>(mapping_builder)(exts),
                                              std::move(accessor_factory), StorageInitialization::Uninitialized))
    {}

    /// \brief Construct a tensor from explicit extents and strides.
    /// \param exts Extents that describe the tensor shape.
    /// \param strides Stride specification per dimension for the layout mapping.
    /// \param accessor_factory Factory used to create the accessor for the storage handle.
    explicit Tensor(extents_type const& exts, std::array<index_type, extents_type::rank()> const& strides,
                    accessor_factory_type accessor_factory = accessor_factory_type{})
      requires(std::constructible_from<mapping_type, extents_type const&,
                                       std::array<index_type, extents_type::rank()> const&> &&
               detail::DefaultTensorStorage<storage_type>)
        : Tensor(internal_tag{}, make_payload(mapping_type{exts, strides}, std::move(accessor_factory)))
    {}

    /// \brief Allocate the requested tensor shape without numerical initialization.
    explicit Tensor(uninitialized_t, extents_type const& exts,
                    std::array<index_type, extents_type::rank()> const& strides,
                    accessor_factory_type accessor_factory = accessor_factory_type{})
      requires(std::constructible_from<mapping_type, extents_type const&,
                                       std::array<index_type, extents_type::rank()> const&> &&
               detail::DefaultTensorStorage<storage_type>)
        : Tensor(internal_tag{}, make_payload(mapping_type{exts, strides}, std::move(accessor_factory),
                                              StorageInitialization::Uninitialized))
    {}

    /// \brief Replace the tensor shape and initialize its new elements to zero.
    /// \details The replacement uses the storage policy's default mapping for
    ///          the new extents and preserves accessor-factory state. The
    ///          replacement is constructed before the current tensor changes;
    ///          supported tensor state must be nothrow-swappable so the update
    ///          provides the strong exception guarantee.
    /// \param exts New tensor extents.
    void reset_shape(extents_type const& exts)
      requires(std::copy_constructible<accessor_factory_type> && std::is_nothrow_swappable_v<mapping_type> &&
               std::is_nothrow_swappable_v<storage_type> && std::is_nothrow_swappable_v<accessor_factory_type>)
    {
      auto mapping = make_default_mapping(exts);
      Tensor replacement(internal_tag{}, make_payload_like(data_, std::move(mapping), accessor_factory_));
      this->swap_state(replacement);
    }

    /// \brief Replace the shape with explicitly uninitialized storage.
    void reset_shape(uninitialized_t, extents_type const& exts)
      requires(std::copy_constructible<accessor_factory_type> && std::is_nothrow_swappable_v<mapping_type> &&
               std::is_nothrow_swappable_v<storage_type> && std::is_nothrow_swappable_v<accessor_factory_type>)
    {
      auto mapping = make_default_mapping(exts);
      Tensor replacement(internal_tag{}, make_payload_like(data_, std::move(mapping), accessor_factory_,
                                                           StorageInitialization::Uninitialized));
      this->swap_state(replacement);
    }

    /// \brief Report whether owned storage satisfies a placement requirement.
    /// \tparam Placement Storage-policy placement value.
    /// \param placement Required storage placement.
    /// \return `true` when the current allocation may be retained.
    template <class Placement>
      requires requires(storage_type const& storage, Placement const& placement) {
        { storage_policy::storage_is_compatible(storage, placement) } -> std::convertible_to<bool>;
      }
    [[nodiscard]] bool storage_is_compatible(Placement const& placement) const
    {
      return storage_policy::storage_is_compatible(data_, placement);
    }

    /// \brief Replace tensor shape and storage to satisfy a placement requirement.
    /// \details The replacement discards current values and uses the storage
    ///          policy to allocate for `placement`. Construction completes before
    ///          the current tensor state is swapped.
    /// \tparam Placement Storage-policy placement value.
    /// \param exts New tensor extents.
    /// \param placement Required storage placement.
    template <class Placement>
      requires(std::copy_constructible<accessor_factory_type> && std::is_nothrow_swappable_v<mapping_type> &&
               std::is_nothrow_swappable_v<storage_type> && std::is_nothrow_swappable_v<accessor_factory_type> &&
               requires(Placement const& required_placement, std::size_t count) {
                 {
                   storage_policy::template make_storage<element_type>(required_placement, count,
                                                                       StorageInitialization::Uninitialized)
                 } -> std::same_as<storage_type>;
               })
    void replace(extents_type const& exts, Placement const& placement)
    {
      auto mapping = make_default_mapping(exts);
      Tensor replacement(internal_tag{}, make_payload(placement, std::move(mapping), accessor_factory_));
      this->swap_state(replacement);
    }

    /// \brief Replace shape and placement with explicitly uninitialized storage.
    template <class Placement>
      requires(std::copy_constructible<accessor_factory_type> && std::is_nothrow_swappable_v<mapping_type> &&
               std::is_nothrow_swappable_v<storage_type> && std::is_nothrow_swappable_v<accessor_factory_type> &&
               requires(Placement const& required_placement, std::size_t count) {
                 {
                   storage_policy::template make_storage<element_type>(required_placement, count,
                                                                       StorageInitialization::Uninitialized)
                 } -> std::same_as<storage_type>;
               })
    void replace(uninitialized_t, extents_type const& exts, Placement const& placement)
    {
      auto mapping = make_default_mapping(exts);
      Tensor replacement(internal_tag{}, make_payload(placement, std::move(mapping), accessor_factory_,
                                                      StorageInitialization::Uninitialized));
      this->swap_state(replacement);
    }

    /// \brief Access the owned storage container.
    /// \return Mutable reference to the underlying storage.
    [[nodiscard]] storage_type& storage() noexcept { return data_; }

    /// \brief Access the owned storage container.
    /// \return Constant reference to the underlying storage.
    [[nodiscard]] storage_type const& storage() const noexcept { return data_; }

    /// \brief Transfer the underlying storage container out of this tensor.
    /// \details The mapping and accessor-factory state remain in the moved-from
    ///          tensor. Existing views and mdspans into this tensor must not be
    ///          used after the transfer.
    /// \return The concrete storage container selected by `storage_policy`.
    [[nodiscard]] storage_type release_storage() && noexcept(std::is_nothrow_move_constructible_v<storage_type>)
    {
      return std::move(data_);
    }

    /// \brief Transfer the accessor-factory state out of this tensor.
    /// \details This accompanies storage transfer when an owning operation
    ///          rebinds the allocation to a different tensor descriptor.
    /// \return The factory used to resolve accessors for the transferred storage.
    [[nodiscard]] accessor_factory_type
    release_accessor_factory() && noexcept(std::is_nothrow_move_constructible_v<accessor_factory_type>)
    {
      return std::move(accessor_factory_);
    }

    /// \brief Adopt an existing storage container without reallocating it.
    /// \details The storage may contain padding or an unused tail, but its
    ///          logical size must cover the mapping's required span. The
    ///          caller is responsible for ensuring that the mapping and
    ///          accessor factory are valid for the transferred allocation.
    /// \param mapping Mapping to expose through the adopted tensor.
    /// \param storage Storage container whose ownership is transferred.
    /// \param accessor_factory Factory used to resolve mdspan accessors.
    /// \return An owning tensor over the transferred storage.
    [[nodiscard]] static Tensor adopt_storage(mapping_type mapping, storage_type storage,
                                              accessor_factory_type accessor_factory = accessor_factory_type{})
      requires requires(storage_type const& value) { value.size(); }
    {
      ERROR_IF(std::cmp_less(storage.size(), mapping.required_span_size()),
               "adopted tensor storage is smaller than the mapping's required span");
      return Tensor(internal_tag{}, ctor_payload{std::move(mapping), std::move(storage), std::move(accessor_factory)});
    }

    /// \brief Replace the tensor mapping without moving or reallocating storage.
    /// \details Existing values are reinterpreted through the replacement
    ///          mapping. The mapping's required span must fit the current
    ///          allocation; higher-level operations establish any stronger
    ///          ordering or contiguity requirements.
    /// \param mapping Replacement mapping over the existing allocation.
    void replace_mapping(mapping_type mapping)
      requires requires(storage_type const& value) { value.size(); }
    {
      ERROR_IF(std::cmp_less(data_.size(), mapping.required_span_size()),
               "replacement tensor mapping exceeds the owned storage");
      mapping_ = std::move(mapping);
    }

    /// \brief Return the default backend selector associated with this tensor's storage.
    /// \return Ordered backend selector value for tensor-level dispatch.
    [[nodiscard]] static constexpr auto backend_selector() noexcept -> backend_selector_type
    {
      return storage_policy::backend_selector();
    }

    /// \brief Resolve a writable mdspan over the owned storage.
    /// \return Mutable mdspan preserving the tensor mapping and accessor semantics.
    [[nodiscard]] auto mdspan() noexcept -> mdspan_type
      requires immediately_writable
    {
      return mdspan_type(this->mutable_handle(), mapping_, this->accessor());
    }

    /// \brief Resolve a read-only mdspan over the owned storage.
    /// \return Const mdspan preserving the tensor mapping and accessor semantics.
    [[nodiscard]] auto mdspan() const noexcept -> const_mdspan_type
      requires immediately_readable
    {
      return const_mdspan_type(this->handle(), mapping_, this->accessor());
    }

    /// \brief Return mutable mdspan metadata for explicit data-handle acquisition.
    /// \details Immediate storage returns the ordinary mdspan. Descriptor-backed
    ///          storage returns `mdspec` without acquiring its handle.
    [[nodiscard]] auto mdspec() noexcept
      requires(immediately_writable || deferred_writable)
    {
      if constexpr (immediately_writable)
      {
        return this->mdspan();
      }
      else
      {
        using descriptor_type = decltype(storage_policy::make_data_descriptor(data_));
        using span_type =
            uni20::mdspec<element_type, extents_type, layout_policy, device_accessor_type, descriptor_type>;
        return span_type{storage_policy::make_data_descriptor(data_), mapping_, this->device_accessor()};
      }
    }

    /// \brief Return read-only mdspan metadata for explicit data-handle acquisition.
    /// \details Immediate storage returns the ordinary const mdspan. Descriptor-backed
    ///          storage returns `mdspec` without acquiring its handle.
    [[nodiscard]] auto mdspec() const noexcept
      requires(immediately_readable || deferred_readable)
    {
      if constexpr (immediately_readable)
      {
        return this->mdspan();
      }
      else
      {
        using descriptor_type = decltype(storage_policy::make_data_descriptor(data_));
        using span_type =
            uni20::mdspec<element_type const, extents_type, layout_policy, const_device_accessor_type, descriptor_type>;
        return span_type{storage_policy::make_data_descriptor(data_), mapping_, this->device_accessor()};
      }
    }

    /// \brief Return the tensor's const storage handle.
    /// \return Handle addressing the beginning of the owned storage.
    [[nodiscard]] auto handle() const noexcept -> handle_type
      requires immediately_readable
    {
      return storage_policy::make_handle(data_);
    }

    /// \brief Return the tensor's mutable storage handle.
    /// \return Mutable handle addressing the beginning of the owned storage.
    [[nodiscard]] auto mutable_handle() noexcept -> mutable_handle_type
      requires immediately_writable
    {
      return storage_policy::make_handle(data_);
    }

    /// \brief Return contiguous mutable element storage for a canonical tensor.
    /// \details This convenience is available only for immediately accessible
    ///          `layout_left` or `layout_right` tensors using the ordinary
    ///          default accessor and a pointer data handle. Other tensors must
    ///          preserve mapping and accessor semantics through `mdspan()` or
    ///          explicit access acquisition.
    /// \return Pointer to the first element in canonical contiguous storage.
    [[nodiscard]] auto data() noexcept -> element_type*
      requires(immediately_writable &&
               (std::same_as<layout_type, uni20::layout_left> || std::same_as<layout_type, uni20::layout_right>) &&
               is_default_accessor_v<accessor_type> && std::same_as<mutable_handle_type, element_type*>)
    {
      return this->mutable_handle();
    }

    /// \brief Return contiguous read-only element storage for a canonical tensor.
    /// \details This convenience is available only for immediately accessible
    ///          `layout_left` or `layout_right` tensors using the ordinary
    ///          default accessor and a pointer data handle. Other tensors must
    ///          preserve mapping and accessor semantics through `mdspan()` or
    ///          explicit access acquisition.
    /// \return Pointer to the first element in canonical contiguous storage.
    [[nodiscard]] auto data() const noexcept -> element_type const*
      requires(immediately_readable &&
               (std::same_as<layout_type, uni20::layout_left> || std::same_as<layout_type, uni20::layout_right>) &&
               is_default_accessor_v<const_accessor_type> && std::same_as<handle_type, element_type const*>)
    {
      return this->handle();
    }

    /// \brief Return the tensor mapping.
    /// \return Mapping containing extents and strides.
    [[nodiscard]] auto mapping() const noexcept -> mapping_type const&
    {
      return mapping_;
    }

    /// \brief Return the tensor extents.
    /// \return Extents contained in the mapping.
    [[nodiscard]] auto extents() const noexcept -> extents_type const& { return mapping_.extents(); }

    /// \brief Return one tensor extent.
    /// \param axis Axis whose extent is requested.
    /// \return Extent of the requested axis.
    [[nodiscard]] auto extent(size_type axis) const noexcept { return this->extents().extent(axis); }

    /// \brief Construct the tensor's mutable accessor.
    /// \return Accessor used to construct writable resolved mdspans.
    [[nodiscard]] auto accessor() noexcept -> accessor_type
    {
      return accessor_factory_.template make_accessor<element_type>(data_);
    }

    /// \brief Construct the tensor's read-only accessor.
    /// \return Accessor used to construct read-only resolved mdspans.
    [[nodiscard]] auto accessor() const noexcept -> const_accessor_type
    {
      return accessor_factory_.template make_accessor<element_type const>(data_);
    }

    /// \brief Construct the accessor stored in a mutable mdspec.
    [[nodiscard]] auto device_accessor() noexcept -> device_accessor_type
    {
      if constexpr (requires { accessor_factory_.template make_device_accessor<element_type>(data_); })
        return accessor_factory_.template make_device_accessor<element_type>(data_);
      else
        return this->accessor();
    }

    /// \brief Construct the accessor stored in a read-only mdspec.
    [[nodiscard]] auto device_accessor() const noexcept -> const_device_accessor_type
    {
      if constexpr (requires { accessor_factory_.template make_device_accessor<element_type const>(data_); })
        return accessor_factory_.template make_device_accessor<element_type const>(data_);
      else
        return this->accessor();
    }

    /// \brief Return the logical element count, the product of the tensor extents.
    [[nodiscard]] auto size() const noexcept -> size_type
    {
      std::size_t count = 1;
      for (std::size_t axis = 0; axis != extents_type::rank(); ++axis)
        count *= static_cast<std::size_t>(this->extents().extent(axis));
      return static_cast<size_type>(count);
    }

    /// \brief Return the tensor rank.
    /// \return Static rank of the extents type.
    static constexpr size_type rank() noexcept { return extents_type::rank(); }

    /// \brief Return the number of dynamic extents.
    /// \return Static dynamic-rank count of the extents type.
    static constexpr size_type rank_dynamic() noexcept { return extents_type::rank_dynamic(); }

    /// \brief Return the matrix row count for rank-two tensors.
    /// \return First tensor extent.
    [[nodiscard]] auto rows() const noexcept
      requires(extents_type::rank() == 2)
    {
      return this->extent(0);
    }

    /// \brief Return the matrix column count for rank-two tensors.
    /// \return Second tensor extent.
    [[nodiscard]] auto cols() const noexcept
      requires(extents_type::rank() == 2)
    {
      return this->extent(1);
    }

    /// \brief Access a mutable tensor element.
    template <class... Index>
      requires(sizeof...(Index) == extents_type::rank() && immediately_writable)
    decltype(auto) operator[](Index... indices) noexcept
    {
      return this->mdspan()[indices...];
    }

    /// \brief Access a const tensor element.
    template <class... Index>
      requires(sizeof...(Index) == extents_type::rank() && immediately_readable)
    decltype(auto) operator[](Index... indices) const noexcept
    {
      return this->mdspan()[indices...];
    }

    /// \brief Access a mutable tensor element through an index array.
    /// \param indices Coordinates for every tensor axis.
    /// \return Mutable element reference.
    decltype(auto) operator[](std::array<index_type, extents_type::rank()> const& indices) noexcept
      requires immediately_writable
    {
      auto span = this->mdspan();
      return [&]<std::size_t... I>(std::index_sequence<I...>) -> decltype(auto) {
        return span[indices[I]...];
      }(std::make_index_sequence<extents_type::rank()>{});
    }

    /// \brief Access a const tensor element through an index array.
    /// \param indices Coordinates for every tensor axis.
    /// \return Const element reference.
    decltype(auto) operator[](std::array<index_type, extents_type::rank()> const& indices) const noexcept
      requires immediately_readable
    {
      auto span = this->mdspan();
      return [&]<std::size_t... I>(std::index_sequence<I...>) -> decltype(auto) {
        return span[indices[I]...];
      }(std::make_index_sequence<extents_type::rank()>{});
    }

  private:
    struct internal_tag
    {};

    struct ctor_payload
    {
        mapping_type mapping;
        storage_type storage;
        accessor_factory_type accessor_factory;
    };

    Tensor(internal_tag, ctor_payload payload)
        : mapping_(std::move(payload.mapping)), data_(std::move(payload.storage)),
          accessor_factory_(std::move(payload.accessor_factory))
    {}

    template <class Tuple, std::size_t... I>
    static extents_type precision_extents(Tuple const& args, std::index_sequence<I...>)
    {
      return extents_type{static_cast<index_type>(std::get<I>(args))...};
    }
    static ctor_payload make_precision_payload(extents_type const& exts, Precision p,
                                               StorageInitialization initialization)
      requires(std::same_as<storage_policy, HostStorage> && requires(Precision p) { require_precision<value_type>(p); })
    {
      require_precision<value_type>(p);
      auto mapping = make_default_mapping(exts);
      if constexpr (!has_runtime_precision_v<value_type>)
        return make_payload(std::move(mapping), accessor_factory_type{}, initialization);
      else
      {
        auto storage = storage_policy::template make_storage<element_type>(
            static_cast<std::size_t>(mapping.required_span_size()), initialization, p);
        return ctor_payload{std::move(mapping), std::move(storage), accessor_factory_type{}};
      }
    }

    static ctor_payload make_payload(mapping_type mapping, accessor_factory_type accessor_factory,
                                     StorageInitialization initialization = StorageInitialization::Zero)
    {
      auto storage = create_storage(static_cast<std::size_t>(mapping.required_span_size()), initialization);
      return ctor_payload{std::move(mapping), std::move(storage), std::move(accessor_factory)};
    }

    template <class Policy = storage_policy>
    static ctor_payload make_payload(typename Policy::context_type& context, mapping_type mapping,
                                     accessor_factory_type accessor_factory,
                                     StorageInitialization initialization = StorageInitialization::Zero)
      requires requires(typename Policy::context_type& storage_context, std::size_t count) {
        {
          Policy::template make_storage<element_type>(storage_context, count, initialization)
        } -> std::same_as<storage_type>;
      }
    {
      auto const count = static_cast<std::size_t>(mapping.required_span_size());
      auto storage = Policy::template make_storage<element_type>(context, count, initialization);
      return ctor_payload{std::move(mapping), std::move(storage), std::move(accessor_factory)};
    }

    template <class Placement>
    static ctor_payload make_payload(Placement const& placement, mapping_type mapping,
                                     accessor_factory_type accessor_factory,
                                     StorageInitialization initialization = StorageInitialization::Zero)
      requires requires(Placement const& required_placement, std::size_t count) {
        {
          storage_policy::template make_storage<element_type>(required_placement, count, initialization)
        } -> std::same_as<storage_type>;
      }
    {
      auto const count = static_cast<std::size_t>(mapping.required_span_size());
      auto storage = storage_policy::template make_storage<element_type>(placement, count, initialization);
      return ctor_payload{std::move(mapping), std::move(storage), std::move(accessor_factory)};
    }

    static ctor_payload make_payload_like(storage_type const& source, mapping_type mapping,
                                          accessor_factory_type accessor_factory,
                                          StorageInitialization initialization = StorageInitialization::Zero)
    {
      auto const count = static_cast<std::size_t>(mapping.required_span_size());
      if constexpr (requires {
                      storage_policy::template make_storage_like<element_type>(source, count, initialization);
                    })
      {
        auto storage = storage_policy::template make_storage_like<element_type>(source, count, initialization);
        return ctor_payload{std::move(mapping), std::move(storage), std::move(accessor_factory)};
      }
      else
      {
        auto storage = create_storage(count, initialization);
        return ctor_payload{std::move(mapping), std::move(storage), std::move(accessor_factory)};
      }
    }

    static storage_type create_storage(std::size_t count, StorageInitialization initialization)
    {
      if constexpr (requires { storage_policy::template make_storage<element_type>(count, initialization); })
      {
        return storage_policy::template make_storage<element_type>(count, initialization);
      }
      else
      {
        // Ordinary contiguous host containers can implement the policy directly.
        // Opaque/device storage must provide its own initialization-aware factory.
        static_assert(std::ranges::contiguous_range<storage_type>,
                      "Non-contiguous storage requires an initialization-aware make_storage factory");
        auto storage = [count] {
          if constexpr (requires(storage_type& value) { value.resize(count); })
          {
            storage_type result{};
            result.resize(count);
            return result;
          }
          else
          {
            return storage_type(count);
          }
        }();
        detail::initialize_host_elements(std::ranges::data(storage), count, initialization);
        return storage;
      }
    }

    static constexpr auto make_default_mapping(extents_type const& exts)
    {
      if constexpr (requires { typename storage_policy::default_mapping_builder; })
      {
        using builder_type = typename storage_policy::default_mapping_builder;
        if constexpr (layout::mapping_builder_for<builder_type, layout_policy, extents_type>)
        {
          return builder_type{}(exts);
        }
        else
        {
          return layout::make_mapping<layout_policy>(exts);
        }
      }
      else
      {
        return layout::make_mapping<layout_policy>(exts);
      }
    }

    void swap_state(Tensor& other) noexcept
      requires(std::is_nothrow_swappable_v<mapping_type> && std::is_nothrow_swappable_v<storage_type> &&
               std::is_nothrow_swappable_v<accessor_factory_type>)
    {
      using std::swap;
      swap(mapping_, other.mapping_);
      swap(data_, other.data_);
      swap(accessor_factory_, other.accessor_factory_);
    }

    [[no_unique_address]] mapping_type mapping_{};
    friend struct detail::tensor_precision_access;
    storage_type data_;
    [[no_unique_address]] accessor_factory_type accessor_factory_{};
};

template <typename ElementType, std::size_t Rank, typename StoragePolicy, typename LayoutPolicy,
          typename AccessorFactory, typename Extents>
inline constexpr bool
    enable_owning_tensor<Tensor<ElementType, Rank, StoragePolicy, LayoutPolicy, AccessorFactory, Extents>> = true;

/// \brief Deduce a runtime-extents tensor that materializes a tensor view in its own storage domain.
/// \details Host-readable sources deduce host storage; CUDA sources deduce
///          CUDA storage on the source's device. Canonical source layout is
///          preserved. Sources without canonical physical layout deduce the
///          default column-major layout.
template <TensorView InputTensor>
Tensor(InputTensor const&)
    -> Tensor<tensor_element_t<InputTensor>, tensor_mdspec_t<InputTensor>::rank(),
              detail::materialized_storage_t<typename tensor_mdspec_t<InputTensor>::accessor_type>,
              detail::materialized_layout_t<void, tensor_mdspec_t<InputTensor>>,
              detail::tensor_accessor_factory_t<
                  detail::materialized_storage_t<typename tensor_mdspec_t<InputTensor>::accessor_type>>>;

/// \brief Configurable owning tensor with an explicit mdspan extents type.
/// \ingroup tensor
/// \tparam ElementType Value type stored by the tensor.
/// \tparam Extents Extents type describing the tensor shape.
/// \tparam StoragePolicy Policy controlling ownership and allocation of the buffer.
/// \tparam LayoutPolicy Layout policy that determines index ordering and stride computation.
/// \tparam AccessorFactory Factory that produces accessors for the storage handle.
template <typename ElementType, typename Extents, typename StoragePolicy = HostStorage,
          typename LayoutPolicy = uni20::layout_left,
          typename AccessorFactory = detail::tensor_accessor_factory_t<StoragePolicy>>
using BasicTensor = Tensor<ElementType, Extents::rank(), StoragePolicy, LayoutPolicy, AccessorFactory, Extents>;

} // namespace uni20
