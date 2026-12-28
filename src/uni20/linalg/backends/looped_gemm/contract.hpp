#pragma once

/**
 * \file contract.hpp
 * \ingroup linalg
 * \brief Residual-axis looped GEMM backend for pairwise tensor contraction.
 */

#include <uni20/core/scalar_concepts.hpp>
#include <uni20/linalg/backend_selector.hpp>
#include <uni20/linalg/contraction_strides.hpp>
#include <uni20/linalg/dispatch.hpp>
#include <uni20/linalg/operation_tags.hpp>
#include <uni20/linalg/ops/gemm_batch.hpp>

#if UNI20_BACKEND_BLAS
#include "blas.hpp"
#endif

#include <concepts>
#include <string_view>
#include <type_traits>
#include <utility>

namespace uni20::linalg
{

/// \brief Dispatch regular batches of disjoint GEMMs through the retained execution selector.
template <KernelBackendSelector GemmSelector> struct LoopedGemmContractionBackend
{
    static constexpr std::string_view name = "looped_gemm_contraction";

    GemmSelector gemm_selector;
};

template <class GemmSelector>
LoopedGemmContractionBackend(GemmSelector) -> LoopedGemmContractionBackend<std::remove_cvref_t<GemmSelector>>;

namespace detail::looped_gemm_contraction_backend
{

template <class GemmSelector, class OutputMdspec, class Scalar, class LhsMdspec, class RhsMdspec,
          class... PrecisionArgs>
consteval bool batch_dispatch_types_compatible()
{
  using BatchSelector =
      decltype(detail::gemm_batch::make_selector(std::declval<GemmSelector>(), std::declval<GemmSelector>()));
  return requires(BatchSelector const& selector, offset_contraction_matrix_mdspec_t<OutputMdspec>& output, Scalar alpha,
                  offset_contraction_matrix_mdspec_t<LhsMdspec>& lhs,
                  offset_contraction_matrix_mdspec_t<RhsMdspec>& rhs, PrecisionArgs... precision) {
    try_dispatch_kernel(selector, gemm_batch_op{}, output, alpha, lhs, rhs, alpha, precision...);
  };
}

} // namespace detail::looped_gemm_contraction_backend

/// \brief Report looped-GEMM contraction eligibility for the retained GEMM selector.
template <
    class GemmSelector, std::size_t LhsRank, std::size_t RhsRank, std::size_t ContractedRank,
    uni20::MutableRankedStridedMdspecLike<ContractionAxes<LhsRank, RhsRank, ContractedRank>::output_rank> OutputMdspec,
    uni20::Scalar Scalar, uni20::RankedStridedMdspecLike<LhsRank> LhsMdspec,
    uni20::RankedStridedMdspecLike<RhsRank> RhsMdspec, class... PrecisionArgs>
consteval auto kernel_accepts_types(LoopedGemmContractionBackend<GemmSelector> const&,
                                    contract_op<LhsRank, RhsRank, ContractedRank> const&, OutputMdspec&, Scalar const&,
                                    LhsMdspec&, RhsMdspec&, Scalar const&, PrecisionArgs...)
{
  if constexpr (detail::looped_gemm_contraction_backend::batch_dispatch_types_compatible<
                    GemmSelector, OutputMdspec, Scalar, LhsMdspec, RhsMdspec, PrecisionArgs...>())
    return kernel_types_maybe;
  else
    return kernel_types_no;
}

/// \brief Submit disjoint GEMMs over the remaining free-index tuples.
/// \details A batch can decline cleanly until the first successful dispatch modifies the output.
template <class GemmSelector, std::size_t LhsRank, std::size_t RhsRank, std::size_t ContractedRank, class OutputMdspec,
          class Scalar, class LhsMdspec, class RhsMdspec, class... PrecisionArgs>
KernelAttempt try_kernel(LoopedGemmContractionBackend<GemmSelector> const& backend,
                         contract_op<LhsRank, RhsRank, ContractedRank> const& operation, OutputMdspec& output,
                         Scalar alpha, LhsMdspec& lhs, RhsMdspec& rhs, Scalar beta, PrecisionArgs... precision)
{
  auto plan = try_make_looped_contraction_gemm_plan(output, lhs, rhs, operation.axes);
  if (!plan) return KernelAttempt::unsupported_layout;
  if (plan->batch_count == 0) return KernelAttempt::success;

#if UNI20_BACKEND_BLAS
  std::optional<blas::detail::GemmMetadataPreparation> layout;
  [[maybe_unused]] bool prefer_reference = false;
  auto uniform = [&]<class Backend>(Backend entry) {
    if constexpr (std::same_as<Backend, BlasBackend>)
      return detail::blas_backend::UniformBlasBackend{entry, layout};
    else
      return entry;
  };
  auto gemms = std::apply([&](auto... entries) { return backend_list{uniform(entries)...}; },
                          normalize_backend_selector(backend.gemm_selector).entries);
#else
  auto const& gemms = backend.gemm_selector;
#endif
  auto selector = detail::gemm_batch::make_selector(gemms, gemms);
  bool const empty_inputs = plan->gemm.lhs.extents[1] == 0;
  if (empty_inputs) plan->batch.lhs_stride = plan->batch.rhs_stride = 0;
  for (std::size_t i = 0; i < plan->batch_count; ++i)
  {
    auto offsets = plan->outer_offsets(i);
    auto c = make_offset_contraction_matrix_mdspec(output, plan->gemm.output, offsets[0]);
    auto a = make_offset_contraction_matrix_mdspec(lhs, plan->gemm.lhs, empty_inputs ? 0 : offsets[1]);
    auto b = make_offset_contraction_matrix_mdspec(rhs, plan->gemm.rhs, empty_inputs ? 0 : offsets[2]);
    auto submit = [&](auto const& selected) {
      if (i == 0) return try_dispatch_kernel(selected, plan->batch, c, alpha, a, b, beta, precision...);
      dispatch_kernel(selected, plan->batch, c, alpha, a, b, beta, precision...);
      return true;
    };
#if UNI20_BACKEND_BLAS
    if constexpr (sizeof...(PrecisionArgs) == 0 &&
                  (uni20::detail::has_builtin_blas_real_backend_v<Scalar> ||
                   uni20::detail::has_builtin_blas_complex_backend_v<Scalar>) &&
                  blas::detail::blas_writable_mdspan<OutputMdspec, decltype(operation.axes)::output_rank> &&
                  blas::detail::blas_readable_mdspan<LhsMdspec, LhsRank> &&
                  blas::detail::blas_readable_mdspan<RhsMdspec, RhsRank> &&
                  detail::backend_type_acceptance<BlasBackend, gemm_batch_op, decltype(c)&, Scalar, decltype(a)&,
                                                  decltype(b)&, Scalar>() != KernelTypeAcceptance::no)
    {
      using namespace detail::looped_gemm_contraction_backend;
      constexpr int crossover = conjugation_crossover<Scalar>(gemms);
      constexpr bool check_conjugation =
          crossover > 0 && (mdspan_needs_conjugation_v<decltype(a)> || mdspan_needs_conjugation_v<decltype(b)>);
      if (i == 0)
      {
        auto schedule = Schedule::make(*plan);
        if constexpr (check_conjugation)
          prefer_reference =
              schedule.participants == 1 && !empty_inputs && small_conjugate_product<Scalar>(crossover, c, a, b);
        if (!prefer_reference)
        {
          auto first = std::apply([&](auto... entries) { return backend_list{scheduled(entries, schedule)...}; },
                                  selector.entries);
          if (!submit(first)) return KernelAttempt::unsupported_instance;
          if (schedule.submitted) return KernelAttempt::success;
          // Only the first regular batch was handled. Continue in selector order.
          continue;
        }
      }
      if constexpr (check_conjugation)
      {
        if (prefer_reference)
        {
          if (!submit(PortableGemmBatchBackend{CpuReferenceBackend{}})) return KernelAttempt::unsupported_instance;
          continue;
        }
      }
    }
#endif
    if (!submit(selector)) return KernelAttempt::unsupported_instance;
  }
  return KernelAttempt::success;
}

} // namespace uni20::linalg
