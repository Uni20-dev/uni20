#pragma once

/**
 * \file contract.hpp
 * \ingroup linalg
 * \brief Fixed-output pairwise Tensor contraction front end.
 */

#include <uni20/config.hpp>

#if UNI20_BACKEND_CUDA
#include <uni20/linalg/backends/cuda/contract.hpp>
#endif

#include <uni20/common/trace.hpp>
#include <uni20/linalg/backends/cpu/contract.hpp>
#include <uni20/linalg/backends/direct_gemm/contract.hpp>
#include <uni20/linalg/backends/looped_gemm/contract.hpp>
#include <uni20/linalg/backends/packed_gemm/contract.hpp>
#include <uni20/linalg/contraction_axes.hpp>
#include <uni20/linalg/detail/operand_precision.hpp>
#include <uni20/linalg/dispatch.hpp>
#include <uni20/linalg/operation_tags.hpp>
#include <uni20/linalg/precision.hpp>
#include <uni20/tensor/concepts.hpp>
#include <uni20/tensor/output.hpp>
#include <uni20/tensor/precision.hpp>

#if UNI20_BACKEND_CUTENSOR
#include <uni20/linalg/backends/cutensor/contract.hpp>
#endif

#include <array>
#include <concepts>
#include <cstddef>
#include <memory>
#include <tuple>
#include <type_traits>
#include <utility>

namespace uni20::linalg
{

namespace detail
{

template <class Storage, KernelBackendSelector ExecutionSelector, class... NativeBackends>
[[nodiscard]] auto make_contraction_backend_selector(ExecutionSelector execution_selector, NativeBackends... native)
{
  auto fallback_selector = normalize_backend_selector(execution_selector);
  return std::apply(
      [&](auto const&... backends) {
        // Keep the caller's provider order. In both projections try the provider's
        // ordinary GEMM (including general-stride BLIS) before repairing a matrix.
        auto before_reference = [&]([[maybe_unused]] auto repair) {
          auto entry = [&]<class B>(B const& backend) {
#if UNI20_BACKEND_BLAS
            if constexpr (std::same_as<B, CpuReferenceBackend> &&
                          (std::same_as<std::remove_cvref_t<decltype(backends)>, BlasBackend> || ...))
              return std::tuple{repair, backend};
            else
#endif
              return std::tuple{backend};
          };
          return std::tuple_cat(entry(backends)...);
        };
        auto gemm_selector = [&](bool use_crossover) {
          // Use the same in-place MPFR/MPC product as standalone GEMM. Keep the
          // outer contraction fallbacks in the storage policy's original order.
          using Default = backend_selector_default<gemm_op, Storage>;
          if constexpr (std::same_as<Storage, HostStorage> &&
                        requires { Default::select(gemm_op{}, execution_selector); })
          {
            auto selector = Default::select(gemm_op{}, execution_selector);
#if UNI20_BACKEND_BLAS
            std::get<LayoutRepair<BlasBackend>>(selector.entries).use_gemm_crossover = use_crossover;
#endif
            return selector;
          }
          else
            return std::apply([](auto... entries) { return backend_list{entries...}; },
                              before_reference(LayoutRepair<BlasBackend>{.use_gemm_crossover = use_crossover}));
        };
        auto entries = std::tuple_cat(std::tuple{DirectGemmContractionBackend{gemm_selector(true)}, native...,
                                                 LoopedGemmContractionBackend{gemm_selector(false)}},
                                      before_reference(PackedGemmContractionBackend{BlasBackend{}}));
        return std::apply([](auto&&... backend) { return backend_list{std::move(backend)...}; }, std::move(entries));
      },
      fallback_selector.entries);
}

} // namespace detail

/// \brief Install GEMM contraction strategies around a storage execution selector.
/// \details Direct and looped contractions use the host GEMM default for host storage
///          and keep other storage selectors for nested products. With host BLAS, both add
///          layout repair before the CPU reference. Only the direct strategy
///          applies the standalone GEMM size threshold.
///          The original entries follow as outer
///          fallbacks when they implement `contract_op` directly. The default CUDA selector
///          tries provider strategies before the general same-device reference contraction.
template <std::size_t LhsRank, std::size_t RhsRank, std::size_t ContractedRank, class StoragePolicy>
struct backend_selector_default<contract_op<LhsRank, RhsRank, ContractedRank>, StoragePolicy>
{
#if UNI20_BACKEND_CUDA
    static auto select(contract_op<LhsRank, RhsRank, ContractedRank> const&, CudaStorage::backend_selector_type)
      requires std::same_as<StoragePolicy, CudaStorage>
    {
      // A reference GEMM inside the direct strategy would preempt the remaining providers.
      return backend_list{
#if UNI20_BACKEND_CUBLAS
          DirectGemmContractionBackend{CublasBackend{}},
#endif
#if UNI20_BACKEND_CUTENSOR
          CutensorBackend{},
#endif
#if UNI20_BACKEND_CUBLAS
          LoopedGemmContractionBackend{CublasBackend{}},
          // With cuTENSOR, preserve the existing raw-operand fallback after a native decline.
          PackedGemmContractionBackend<CublasBackend, UNI20_BACKEND_CUTENSOR>{CublasBackend{}},
#endif
          CudaReferenceBackend{}};
    }
#endif

    template <class StorageSelector>
    static auto select(contract_op<LhsRank, RhsRank, ContractedRank> const&, StorageSelector storage_selector)
    {
#if UNI20_BACKEND_CUTENSOR
      if constexpr (std::same_as<StoragePolicy, CudaStorage>)
        return detail::make_contraction_backend_selector<StoragePolicy>(std::move(storage_selector), CutensorBackend{});
      else
#endif
        return detail::make_contraction_backend_selector<StoragePolicy>(std::move(storage_selector));
    }
};

namespace detail
{

template <class OutputTensor, class InputTensor>
[[nodiscard]] constexpr bool is_obvious_contraction_alias(OutputTensor& output, InputTensor const& input) noexcept
{
  if constexpr (std::same_as<std::remove_cvref_t<OutputTensor>, std::remove_cvref_t<InputTensor>>)
  {
    return static_cast<void const*>(std::addressof(output)) == static_cast<void const*>(std::addressof(input));
  }
  return false;
}

template <class OutputTensor, class LhsTensor, class RhsTensor>
concept CompatibleContractionTensors =
    uni20::MutableTensorView<OutputTensor> && uni20::TensorView<LhsTensor> && uni20::TensorView<RhsTensor> &&
    uni20::Scalar<uni20::tensor_element_t<OutputTensor>> && uni20::Scalar<uni20::tensor_element_t<LhsTensor>> &&
    uni20::Scalar<uni20::tensor_element_t<RhsTensor>> && uni20::detail::TensorPrecisionFor<LhsTensor, OutputTensor> &&
    uni20::detail::TensorPrecisionFor<RhsTensor, OutputTensor> &&
    requires(uni20::tensor_element_t<LhsTensor> lhs, uni20::tensor_element_t<RhsTensor> rhs) {
      static_cast<uni20::tensor_element_t<OutputTensor>>(lhs);
      static_cast<uni20::tensor_element_t<OutputTensor>>(rhs);
    };

// A packed diagonal needs an explicit lowering. Ask the selected kernels
// before a caller instantiates the body of contract, including through BlockTensor.
template <class Out, class Left, class Right, std::size_t K, class Selector = void>
consteval bool supports_diagonal_contraction()
{
#if UNI20_BACKEND_CUDA
  using A = decltype(uni20::detail::operand_mdspec(std::declval<Left const&>()));
  using B = decltype(uni20::detail::operand_mdspec(std::declval<Right const&>()));
  if constexpr ((DiagonalMdspecLike<A> || DiagonalMdspecLike<B>) &&
                (CudaAccessibleMdspec<A> || CudaAccessibleMdspec<B>))
  {
    using Op = contract_op<A::rank(), B::rank(), K>;
    using S = tensor_element_t<Out>;
    if constexpr (!std::is_void_v<Selector>)
      return probe_dispatch_kernel_types<Selector, Op, mutable_tensor_mdspec_t<Out>&, S&, A&, B&, S&>() !=
             KernelTypeAcceptance::no;
    else if constexpr (!(HasStoragePolicy<Out> && HasStoragePolicy<Left> && HasStoragePolicy<Right>))
      return false;
    else if constexpr (!tensors_have_compatible_storage<CudaStorage, Out, Left, Right>)
      return false;
    else
    {
      using Default = decltype(select_backend_for<Out, Left, Right>(Op{}));
      return supports_diagonal_contraction<Out, Left, Right, K, Default>();
    }
  }
#endif
  return true;
}

template <class OutputTensor, class LhsTensor, class RhsTensor>
void validate_contraction_aliasing(OutputTensor& output, LhsTensor const& lhs, RhsTensor const& rhs)
{
  ERROR_IF(is_obvious_contraction_alias(output, lhs) || is_obvious_contraction_alias(output, rhs),
           "tensor contraction output must not alias an input tensor");
}

} // namespace detail

/// \brief Contract two tensors into an existing fixed-storage output.
/// \details Computes `output = alpha * contract(lhs, rhs) + beta * output`.
///          Surviving left axes precede surviving right axes in their original
///          order. Backend selection occurs before operands are normalized to
///          mdspec values. Runtime precision is explicit or inferred from input defaults,
///          including output when beta is nonzero. Inputs below the selected
///          finite precision are rejected before output preparation. Fixed results use
///          native precision. Runtime precision is forwarded to nested GEMM dispatch.
/// \pre Output storage does not overlap either input, beyond the cheap
///      same-object aliases rejected by this front end.
template <class BackendSelector, class OutputTensor, class LhsTensor, class RhsTensor, std::size_t LhsRank,
          std::size_t RhsRank, std::size_t ContractedRank, class Alpha = tensor_element_t<OutputTensor>,
          class Beta = tensor_element_t<OutputTensor>>
  requires detail::CompatibleContractionTensors<OutputTensor, LhsTensor, RhsTensor> &&
           ProductScalar<Alpha, tensor_element_t<OutputTensor>> &&
           ProductScalar<Beta, tensor_element_t<OutputTensor>> &&
           uni20::MutableRankedTensorView<OutputTensor,
                                          ContractionAxes<LhsRank, RhsRank, ContractedRank>::output_rank> &&
           uni20::RankedTensorView<LhsTensor, LhsRank> && uni20::RankedTensorView<RhsTensor, RhsRank> &&
           (detail::supports_diagonal_contraction<OutputTensor, LhsTensor, RhsTensor, ContractedRank,
                                                  BackendSelector>())
void contract(BackendSelector&& selector, OutputTensor&& output, Alpha alpha, LhsTensor const& lhs,
              RhsTensor const& rhs, ContractionAxes<LhsRank, RhsRank, ContractedRank> axes, Beta beta,
              std::optional<Precision> requested = {})
{
  detail::validate_contraction_aliasing(output, lhs, rhs);
  auto const required_extents = contraction_output_extents(lhs, rhs, axes);
  uni20::require_output(output, required_extents);

  auto output_descriptor = uni20::mdspec_of(output);
  auto operation = contract_op<LhsRank, RhsRank, ContractedRank>{.axes = std::move(axes)};
  using scalar_type = uni20::tensor_element_t<OutputTensor>;
  auto p = [&] {
    if (requested) return *requested;
    if constexpr (has_runtime_precision_v<scalar_type>)
      return common_default_precision(lhs, rhs);
    else
      return native_precision<scalar_type>();
  }();
  // A fixed result supplies a target even without an explicit precision.
  if (requested || !has_runtime_precision_v<scalar_type>)
  {
    uni20::detail::require_tensor_precision(lhs, p, "left operand");
    uni20::detail::require_tensor_precision(rhs, p, "right operand");
  }
  auto [alpha_scalar, beta_scalar] =
      detail::product_coefficients(output, alpha, beta, p, !requested, "contract alpha", "contract beta");
  auto lhs_descriptor = uni20::detail::operand_at_precision(lhs, p);
  auto rhs_descriptor = uni20::detail::operand_at_precision(rhs, p);
  uni20::detail::declare_output_precision(
      output, p, beta_scalar == scalar_type{} ? uni20::OutputValues::Overwritten : uni20::OutputValues::Read);
  detail::dispatch_at_precision<scalar_type>(std::forward<BackendSelector>(selector), operation, p, output_descriptor,
                                             alpha_scalar, lhs_descriptor, rhs_descriptor, beta_scalar);
}

/// \brief Contract two tensors using their default backend selector.
template <class OutputTensor, class LhsTensor, class RhsTensor, std::size_t LhsRank, std::size_t RhsRank,
          std::size_t ContractedRank, class Alpha = tensor_element_t<OutputTensor>,
          class Beta = tensor_element_t<OutputTensor>>
  requires detail::CompatibleContractionTensors<OutputTensor, LhsTensor, RhsTensor> &&
           ProductScalar<Alpha, tensor_element_t<OutputTensor>> &&
           ProductScalar<Beta, tensor_element_t<OutputTensor>> &&
           uni20::MutableRankedTensorView<OutputTensor,
                                          ContractionAxes<LhsRank, RhsRank, ContractedRank>::output_rank> &&
           uni20::RankedTensorView<LhsTensor, LhsRank> && uni20::RankedTensorView<RhsTensor, RhsRank> &&
           (detail::supports_diagonal_contraction<OutputTensor, LhsTensor, RhsTensor, ContractedRank>())
void contract(OutputTensor&& output, Alpha alpha, LhsTensor const& lhs, RhsTensor const& rhs,
              ContractionAxes<LhsRank, RhsRank, ContractedRank> axes, Beta beta,
              std::optional<Precision> requested = {})
{
  auto operation = contract_op<LhsRank, RhsRank, ContractedRank>{.axes = axes};
  auto selector = select_backend(operation, output, lhs, rhs);
  contract(std::move(selector), std::forward<OutputTensor>(output), alpha, lhs, rhs, std::move(axes), beta, requested);
}

/// \brief Contract two tensors using an explicit selector and raw axis pairs.
template <class BackendSelector, class OutputTensor, class LhsTensor, class RhsTensor, std::size_t ContractedRank,
          class Alpha = tensor_element_t<OutputTensor>, class Beta = tensor_element_t<OutputTensor>>
  requires detail::CompatibleContractionTensors<OutputTensor, LhsTensor, RhsTensor> &&
           ProductScalar<Alpha, tensor_element_t<OutputTensor>> &&
           ProductScalar<Beta, tensor_element_t<OutputTensor>> &&
           (ContractedRank <= uni20::tensor_mdspec_t<LhsTensor>::rank()) &&
           (ContractedRank <= uni20::tensor_mdspec_t<RhsTensor>::rank()) &&
           (uni20::tensor_mdspec_t<OutputTensor>::rank() == uni20::tensor_mdspec_t<LhsTensor>::rank() +
                                                                uni20::tensor_mdspec_t<RhsTensor>::rank() -
                                                                2 * ContractedRank) &&
           (detail::supports_diagonal_contraction<OutputTensor, LhsTensor, RhsTensor, ContractedRank,
                                                  BackendSelector>())
void contract(BackendSelector&& selector, OutputTensor&& output, Alpha alpha, LhsTensor const& lhs,
              RhsTensor const& rhs, std::array<std::pair<std::size_t, std::size_t>, ContractedRank> requested_axes,
              Beta beta, std::optional<Precision> requested = {})
{
  constexpr std::size_t lhs_rank = uni20::tensor_mdspec_t<LhsTensor>::rank();
  constexpr std::size_t rhs_rank = uni20::tensor_mdspec_t<RhsTensor>::rank();
  auto axes = make_contraction_axes<lhs_rank, rhs_rank>(std::move(requested_axes));
  contract(std::forward<BackendSelector>(selector), std::forward<OutputTensor>(output), alpha, lhs, rhs,
           std::move(axes), beta, requested);
}

/// \brief Contract two tensors using storage policy and raw axis pairs.
template <class OutputTensor, class LhsTensor, class RhsTensor, std::size_t ContractedRank,
          class Alpha = tensor_element_t<OutputTensor>, class Beta = tensor_element_t<OutputTensor>>
  requires detail::CompatibleContractionTensors<OutputTensor, LhsTensor, RhsTensor> &&
           ProductScalar<Alpha, tensor_element_t<OutputTensor>> &&
           ProductScalar<Beta, tensor_element_t<OutputTensor>> &&
           (ContractedRank <= uni20::tensor_mdspec_t<LhsTensor>::rank()) &&
           (ContractedRank <= uni20::tensor_mdspec_t<RhsTensor>::rank()) &&
           (uni20::tensor_mdspec_t<OutputTensor>::rank() == uni20::tensor_mdspec_t<LhsTensor>::rank() +
                                                                uni20::tensor_mdspec_t<RhsTensor>::rank() -
                                                                2 * ContractedRank) &&
           (detail::supports_diagonal_contraction<OutputTensor, LhsTensor, RhsTensor, ContractedRank>())
void contract(OutputTensor&& output, Alpha alpha, LhsTensor const& lhs, RhsTensor const& rhs,
              std::array<std::pair<std::size_t, std::size_t>, ContractedRank> requested_axes, Beta beta,
              std::optional<Precision> requested = {})
{
  constexpr std::size_t lhs_rank = uni20::tensor_mdspec_t<LhsTensor>::rank();
  constexpr std::size_t rhs_rank = uni20::tensor_mdspec_t<RhsTensor>::rank();
  auto axes = make_contraction_axes<lhs_rank, rhs_rank>(std::move(requested_axes));
  contract(std::forward<OutputTensor>(output), alpha, lhs, rhs, std::move(axes), beta, requested);
}

} // namespace uni20::linalg
