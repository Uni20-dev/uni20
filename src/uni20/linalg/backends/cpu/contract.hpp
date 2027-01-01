#pragma once

/**
 * \file contract.hpp
 * \ingroup linalg
 * \brief Reference CPU backend for pairwise tensor contraction dispatch.
 */

#include <uni20/core/scalar_concepts.hpp>
#include <uni20/linalg/backends/cpu/product_operand.hpp>
#include <uni20/linalg/blas/gemm_tiles.hpp>
#include <uni20/linalg/cpu/contract.hpp>
#include <uni20/linalg/dispatch.hpp>
#include <uni20/linalg/operation_tags.hpp>
#include <uni20/tensor/access.hpp>

#include <type_traits>
#include <utility>

namespace uni20::linalg
{
namespace detail::cpu_contract_backend
{

template <class OutputMdspec, class LhsMdspec, class RhsMdspec>
concept HostContractionAccess = uni20::HostWritableMdspec<OutputMdspec> && uni20::HostReadableMdspec<LhsMdspec> &&
                                uni20::HostReadableMdspec<RhsMdspec>;

template <class OutputMdspec, class Scalar, class LhsMdspec, class RhsMdspec, std::size_t LhsRank, std::size_t RhsRank,
          std::size_t ContractedRank>
consteval bool contraction_types_compatible()
{
  using output_span = uni20::host_write_mdspan_t<OutputMdspec>;
  using lhs_span = uni20::host_read_mdspan_t<LhsMdspec>;
  using rhs_span = uni20::host_read_mdspan_t<RhsMdspec>;
  return uni20::linalg::cpu::ContractionCompatible<output_span, Scalar, lhs_span, rhs_span, LhsRank, RhsRank,
                                                   ContractedRank>;
}

template <class Operation, class Output, class S, class Lhs, class Rhs>
KernelAttempt execute(Operation const& operation, Output& output, S const& alpha, Lhs& lhs, Rhs& rhs, S const& beta,
                      cpu::detail::ProductArithmetic<S> arithmetic)
{
  auto output_access = acquire_host_write_access_sync(output);
  auto lhs_access = acquire_host_read_access_sync(lhs);
  auto rhs_access = acquire_host_read_access_sync(rhs);
  // A diagonal contraction reads individual factors with arithmetic.read.
  // Only add_product can consume the underlying marked digits directly.
  auto operand = [](auto span) {
    if constexpr (DiagonalMdspecLike<host_read_mdspan_t<Lhs>> || DiagonalMdspecLike<host_read_mdspan_t<Rhs>>)
      return span;
    else
      return cpu::detail::product_operand<S>(span);
  };
  auto left = operand(lhs_access.mdspan());
  auto right = operand(rhs_access.mdspan());
  cpu::contract(output_access.mdspan(), alpha, left, right, beta, operation.axes, std::move(arithmetic));
  return KernelAttempt::success;
}

} // namespace detail::cpu_contract_backend

/// \brief Report eligibility for host-accessible pairwise contraction operands.
template <std::size_t LhsRank, std::size_t RhsRank, std::size_t ContractedRank,
          uni20::MutableRankedMdspecLike<ContractionAxes<LhsRank, RhsRank, ContractedRank>::output_rank> OutputMdspec,
          uni20::Scalar Scalar, uni20::RankedMdspecLike<LhsRank> LhsMdspec, uni20::RankedMdspecLike<RhsRank> RhsMdspec>
  requires detail::cpu_contract_backend::HostContractionAccess<OutputMdspec, LhsMdspec, RhsMdspec>
consteval auto kernel_accepts_types(CpuReferenceBackend const&, contract_op<LhsRank, RhsRank, ContractedRank> const&,
                                    OutputMdspec&, Scalar const&, LhsMdspec&, RhsMdspec&, Scalar const&)
{
  if constexpr (!has_runtime_precision_v<Scalar> &&
                detail::cpu_contract_backend::contraction_types_compatible<OutputMdspec, Scalar, LhsMdspec, RhsMdspec,
                                                                           LhsRank, RhsRank, ContractedRank>())
    return kernel_types_yes;
  else
    return kernel_types_no;
}

/// \brief Acquire host access and execute the reference contraction kernel.
template <std::size_t LhsRank, std::size_t RhsRank, std::size_t ContractedRank, class OutputMdspec, class Scalar,
          class LhsMdspec, class RhsMdspec>
KernelAttempt try_kernel(CpuReferenceBackend, contract_op<LhsRank, RhsRank, ContractedRank> const& operation,
                         OutputMdspec& output, Scalar alpha, LhsMdspec& lhs, RhsMdspec& rhs, Scalar beta)
{
  return detail::cpu_contract_backend::execute(operation, output, alpha, lhs, rhs, beta, {});
}

/// \brief Report reference contraction eligibility for runtime-precision scalars.
template <std::size_t LhsRank, std::size_t RhsRank, std::size_t ContractedRank,
          MutableRankedMdspecLike<ContractionAxes<LhsRank, RhsRank, ContractedRank>::output_rank> OutputMdspec,
          Scalar S, RankedMdspecLike<LhsRank> LhsMdspec, RankedMdspecLike<RhsRank> RhsMdspec>
  requires has_runtime_precision_v<S> &&
           detail::cpu_contract_backend::HostContractionAccess<OutputMdspec, LhsMdspec, RhsMdspec>
consteval auto kernel_accepts_types(CpuReferenceBackend, contract_op<LhsRank, RhsRank, ContractedRank> const&,
                                    OutputMdspec&, S const&, LhsMdspec&, RhsMdspec&, S const&, Precision)
{
  if constexpr (detail::cpu_contract_backend::contraction_types_compatible<OutputMdspec, S, LhsMdspec, RhsMdspec,
                                                                           LhsRank, RhsRank, ContractedRank>())
    return kernel_types_yes;
  else
    return kernel_types_no;
}

/// \brief Contract with finite input conversion or ordinary scalar arithmetic in exact mode.
template <std::size_t LhsRank, std::size_t RhsRank, std::size_t ContractedRank, class OutputMdspec, class S,
          class LhsMdspec, class RhsMdspec>
KernelAttempt try_kernel(CpuReferenceBackend, contract_op<LhsRank, RhsRank, ContractedRank> const& operation,
                         OutputMdspec& output, S alpha, LhsMdspec& lhs, RhsMdspec& rhs, S beta, Precision p)
{
  // An empty reduction leaves only beta scaling, even for a nonfinite alpha.
  if (!p.is_exact())
    for (auto axis : operation.axes.lhs_contracted)
      if (lhs.extent(axis) == 0)
      {
        alpha = S{};
        break;
      }
  return detail::cpu_contract_backend::execute(operation, output, alpha, lhs, rhs, beta,
                                               cpu::detail::ProductArithmetic<S>{p});
}

#if UNI20_HAS_MPREAL
/// \brief Use the original strides when several contracted axes cannot form a GEMM.
template <std::size_t L, std::size_t R, std::size_t K,
          MutableRankedStridedMdspanLike<ContractionAxes<L, R, K>::output_rank> C, RankedStridedMdspanLike<L> A,
          RankedStridedMdspanLike<R> B>
  requires(K > 1) && DefaultAccessorMdspanLike<C> && DefaultAccessorMdspanLike<A> && DefaultAccessorMdspanLike<B> &&
          std::same_as<typename C::value_type, mpreal> && std::same_as<typename A::value_type, mpreal> &&
          std::same_as<typename B::value_type, mpreal>
consteval auto kernel_accepts_types(CpuTilingBackend, contract_op<L, R, K> const&, C&, mpreal const&, A&, B&,
                                    mpreal const&, Precision)
{
  return kernel_types_maybe;
}

template <std::size_t L, std::size_t R, std::size_t K, class C, class A, class B>
KernelAttempt try_kernel(CpuTilingBackend, contract_op<L, R, K> const& op, C& c, mpreal const& alpha, A& a, B& b,
                         mpreal const& beta, Precision p)
{
  if (p.is_exact() || !c.mapping().is_unique()) return KernelAttempt::unsupported_instance;
  std::size_t elements = 1;
  for (std::size_t axis = 0; axis < C::rank(); ++axis)
    elements *= c.extent(axis);
  if (elements == 0) return KernelAttempt::success;
  std::size_t k = 1;
  for (auto axis : op.axes.lhs_contracted)
    k *= a.extent(axis);
  auto const scale = k == 0 ? mpreal(p) : alpha.at(p);
  auto const old = beta.at(p);
  auto tile = [&](std::size_t first, std::size_t, std::size_t count, std::size_t) {
    cpu::detail::ContractionLoop loop(c, scale, a, b, old, op.axes, cpu::detail::ProductArithmetic<mpreal>{p});
    if (count == elements)
      loop.run();
    else
      loop.run_slice(first, count);
  };
  if (blas::detail::extended_gemm_runner(elements, 1, k))
    blas::detail::execute_mpfr_product(elements, 1, tile);
  else
    tile(0, 0, elements, 1);
  return KernelAttempt::success;
}
#endif
} // namespace uni20::linalg
