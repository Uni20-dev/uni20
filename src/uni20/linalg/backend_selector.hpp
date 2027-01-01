#pragma once

/**
 * \file backend_selector.hpp
 * \ingroup linalg
 * \brief Ordered backend selector values shared by tensor storage and linalg dispatch.
 */

#include <concepts>
#include <cstddef>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>

namespace uni20::linalg
{

/// \brief Backend family for configured dense LAPACK kernels, including MPLAPACK scalar adapters.
struct LapackBackend
{
    static constexpr std::string_view name = "lapack";
    friend constexpr bool operator==(LapackBackend const&, LapackBackend const&) = default;
};

/// \brief Backend family for BLAS dense linalg kernels, including MPLAPACK scalar adapters.
struct BlasBackend
{
    static constexpr std::string_view name = "blas";
    friend constexpr bool operator==(BlasBackend const&, BlasBackend const&) = default;
};

/// \brief Operation-specific kernels that stage operands for a named provider.
template <class Provider> struct LayoutRepair;

template <> struct LayoutRepair<BlasBackend>
{
    static constexpr std::string_view name = "layout_repair_blas";
    std::size_t scratch_limit_bytes = 256u * 1024u * 1024u;
    /// Standalone GEMM skips staging below its measured crossover. Contraction batches can opt into smaller repairs.
    bool use_gemm_crossover = true;
    /// Disable to gather conjugate-only inputs even when host GEMM has a qualified R option.
    bool use_native_conjugation = true;
    friend constexpr bool operator==(LayoutRepair const&, LayoutRepair const&) = default;
};

template <> struct LayoutRepair<LapackBackend>
{
    static constexpr std::string_view name = "layout_repair_lapack";
    std::size_t scratch_limit_bytes = 256u * 1024u * 1024u;
    friend constexpr bool operator==(LayoutRepair const&, LayoutRepair const&) = default;
};

/// \brief Backend value for cuBLAS dense linalg kernels.
struct CublasBackend
{
    static constexpr std::string_view name = "cublas";
    friend constexpr bool operator==(CublasBackend const&, CublasBackend const&) = default;
};

/// \brief Backend value for cuTENSOR dense contractions and reductions.
struct CutensorBackend
{
    static constexpr std::string_view name = "cutensor";
    friend constexpr bool operator==(CutensorBackend const&, CutensorBackend const&) = default;
};

/// \brief Backend value for cuSOLVER dense factorization kernels.
struct CusolverBackend
{
    static constexpr std::string_view name = "cusolver";
    friend constexpr bool operator==(CusolverBackend const&, CusolverBackend const&) = default;
};

/// \brief CUDA shared-memory tiled copy and arithmetic permutation kernels.
struct CudaTilingBackend
{
    /// Storage defaults may defer short packing copies to the reference backend.
    bool use_copy_crossover = false;
    static constexpr std::string_view name = "cuda_tiling";
    friend constexpr bool operator==(CudaTilingBackend const&, CudaTilingBackend const&) = default;
};

/// \brief Backend value for generic CUDA runtime kernels and transfers.
struct CudaReferenceBackend
{
    static constexpr std::string_view name = "cuda_reference";
    friend constexpr bool operator==(CudaReferenceBackend const&, CudaReferenceBackend const&) = default;
};

/// \brief Backend for scheduler-parallel permutations and real MPFR products on host storage.
struct CpuTilingBackend
{
    /// Storage defaults may defer short packing copies to the reference backend.
    bool use_copy_crossover = false;
    static constexpr std::string_view name = "cpu_tiling";
    friend constexpr bool operator==(CpuTilingBackend const&, CpuTilingBackend const&) = default;
};

/// \brief Backend value for the reference host CPU dense linalg oracle.
struct CpuReferenceBackend
{
    static constexpr std::string_view name = "cpu_reference";
    friend constexpr bool operator==(CpuReferenceBackend const&, CpuReferenceBackend const&) = default;
};

/// \brief Ordered list of backend values tried by the dispatch walk.
template <class... Backends> struct backend_list
{
    std::tuple<Backends...> entries;

    constexpr explicit backend_list(Backends... backends) : entries(std::move(backends)...) {}

    friend constexpr bool operator==(backend_list const&, backend_list const&) = default;
};

template <class... Backends> backend_list(Backends...) -> backend_list<std::remove_cvref_t<Backends>...>;

template <class T> struct is_backend_list : std::false_type
{};

template <class... Backends> struct is_backend_list<backend_list<Backends...>> : std::true_type
{};

template <class T> inline constexpr bool is_backend_list_v = is_backend_list<std::remove_cvref_t<T>>::value;

/// \brief Named backend value accepted as one dispatch candidate.
template <class T>
concept KernelBackend = requires {
  { std::remove_cvref_t<T>::name } -> std::convertible_to<std::string_view>;
};

/// \brief Single named backend or ordered backend list accepted by dispatch front ends.
template <class T>
concept KernelBackendSelector = KernelBackend<T> || is_backend_list_v<T>;

/// \brief Optional global backend-selector override for an operation and storage policy.
/// \details Specializations may define a static `select(operation)` function.
///          This user customization completely replaces both Uni20's
///          operation-specific default and the storage policy's general
///          selector. Selector resolution does not inspect Tensor values.
template <class Operation, class StoragePolicy> struct backend_selector_override
{};

/// \brief Uni20-owned operation-specific default for a storage policy.
/// \details Library specializations may define
///          `select(operation, storage_selector)`. The supplied selector is
///          the storage policy's general default and may be retained inside
///          operation-specific backend values. Users should specialize
///          `backend_selector_override` instead when replacing a default.
template <class Operation, class StoragePolicy> struct backend_selector_default
{};

/// \brief Opt-in marker for storage policies that do not constrain backend selection.
/// \details Backend-neutral operands may be evaluated by any backend that
///          accepts their resolved accessor. When concrete storage operands
///          are also present, their common storage policy selects the default
///          backend list.
template <class StoragePolicy> inline constexpr bool enable_backend_neutral_storage = false;

namespace detail
{
template <class Tensor>
concept HasStoragePolicy = requires { typename std::remove_cvref_t<Tensor>::storage_policy; } &&
                           (!std::same_as<typename std::remove_cvref_t<Tensor>::storage_policy, void>);

template <class Provider>
concept HasStaticBackendSelector = requires { std::remove_cvref_t<Provider>::backend_selector(); };

template <class Tensor> using tensor_storage_policy_t = typename std::remove_cvref_t<Tensor>::storage_policy;

template <class... StoragePolicies> struct FirstBackendBoundStorage
{
    using type = void;
};

template <class StoragePolicy, class... Rest> struct FirstBackendBoundStorage<StoragePolicy, Rest...>
{
    using type = std::conditional_t<enable_backend_neutral_storage<StoragePolicy>,
                                    typename FirstBackendBoundStorage<Rest...>::type, StoragePolicy>;
};

template <class... Tensors>
using first_backend_bound_storage_t = typename FirstBackendBoundStorage<tensor_storage_policy_t<Tensors>...>::type;

template <class StoragePolicy, class... Tensors>
inline constexpr bool tensors_have_compatible_storage =
    ((enable_backend_neutral_storage<tensor_storage_policy_t<Tensors>> ||
      std::same_as<StoragePolicy, tensor_storage_policy_t<Tensors>>) &&
     ...);

template <class StoragePolicy, class Operation>
[[nodiscard]] constexpr auto select_backend_for_storage(Operation const& operation)
{
  using operation_type = std::remove_cvref_t<Operation>;
  using override_type = backend_selector_override<operation_type, StoragePolicy>;
  if constexpr (requires { override_type::select(operation); })
  {
    auto selector = override_type::select(operation);
    static_assert(KernelBackendSelector<decltype(selector)>,
                  "backend_selector_override::select must return a backend selector");
    return selector;
  }
  else
  {
    auto storage_selector = StoragePolicy::backend_selector();
    using default_type = backend_selector_default<operation_type, StoragePolicy>;
    if constexpr (requires { default_type::select(operation, std::move(storage_selector)); })
    {
      auto selector = default_type::select(operation, std::move(storage_selector));
      static_assert(KernelBackendSelector<decltype(selector)>,
                    "backend_selector_default::select must return a backend selector");
      return selector;
    }
    else
    {
      static_assert(KernelBackendSelector<decltype(storage_selector)>,
                    "storage policy backend_selector must return a backend selector");
      return storage_selector;
    }
  }
}
} // namespace detail

/// \brief Resolve a backend selector directly from one storage policy.
/// \details This overload is useful for an operation backend that delegates
///          lower-level work through another operation-specific selector. User
///          overrides and Uni20 defaults have the same priority as ordinary
///          tensor-based selection.
/// \tparam StoragePolicy Storage policy governing the nested operation.
/// \param operation Operation whose selector is requested.
/// \return Resolved backend selector value.
template <class StoragePolicy, class Operation>
[[nodiscard]] constexpr auto select_backend_for_storage(Operation const& operation)
{
  return detail::select_backend_for_storage<StoragePolicy>(operation);
}

/// \brief Resolve the immutable backend selector for Tensor operand types.
/// \details Every operand must declare a storage policy. Backend-bound
///          operands must use one common policy; backend-neutral storage
///          operands are ignored when finding that policy. A user
///          `backend_selector_override` completely replaces selector
///          resolution. Otherwise a Uni20 `backend_selector_default` may
///          compose an operation-specific list from the storage policy's
///          general selector.
template <class FirstTensor, class... RestTensors, class Operation>
[[nodiscard]] constexpr auto select_backend_for(Operation const& operation)
{
  static_assert(detail::HasStoragePolicy<FirstTensor> && (detail::HasStoragePolicy<RestTensors> && ...),
                "tensor operands must declare a storage_policy; pass an explicit selector for bare mdspans");
  using storage_policy = detail::first_backend_bound_storage_t<FirstTensor, RestTensors...>;
  if constexpr (std::is_void_v<storage_policy>)
  {
    using first_storage = detail::tensor_storage_policy_t<FirstTensor>;
    static_assert(detail::HasStaticBackendSelector<first_storage> &&
                      (detail::HasStaticBackendSelector<detail::tensor_storage_policy_t<RestTensors>> && ...),
                  "backend-neutral storage policies must provide a static backend_selector()");
    using selector_type = std::remove_cvref_t<decltype(first_storage::backend_selector())>;
    static_assert(
        (std::same_as<selector_type, std::remove_cvref_t<
                                         decltype(detail::tensor_storage_policy_t<RestTensors>::backend_selector())>> &&
         ...),
        "backend-neutral storage policies must provide compatible default backend selector types");
    return detail::select_backend_for_storage<first_storage>(operation);
  }
  else
  {
    static_assert(
        detail::tensors_have_compatible_storage<storage_policy, FirstTensor, RestTensors...>,
        "tensor operands with different backend-bound storage policies require an explicit selector or transfer");
    static_assert(detail::HasStaticBackendSelector<storage_policy>,
                  "tensor storage policy must provide a static backend_selector()");

    return detail::select_backend_for_storage<storage_policy>(operation);
  }
}

/// \brief Select the default backend list for an operation on Tensor operands.
/// \details Tensor values are accepted for operation-front-end ergonomics but
///          selector resolution depends only on their static types and the
///          operation value.
template <class Operation, class FirstTensor, class... RestTensors>
[[nodiscard]] constexpr auto select_backend(Operation const& operation, FirstTensor const&, RestTensors const&...)
{
  return select_backend_for<FirstTensor, RestTensors...>(operation);
}

/// \brief Return an explicit backend list unchanged.
template <class... Backends>
[[nodiscard]] constexpr auto normalize_backend_selector(backend_list<Backends...> selector) -> backend_list<Backends...>
{
  return selector;
}

/// \brief Treat a single backend value as a one-entry backend list.
template <class Backend>
  requires(!is_backend_list_v<Backend>)
[[nodiscard]] constexpr auto normalize_backend_selector(Backend&& backend)
{
  return backend_list{std::forward<Backend>(backend)};
}

} // namespace uni20::linalg
