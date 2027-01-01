#pragma once

/**
 * \file layout_repair.hpp
 * \brief Selective compact staging for fixed-output host BLAS GEMM.
 */

#include <uni20/config.hpp>
#if UNI20_BACKEND_BLAS
#include <uni20/core/runtime_precision.hpp>
#include <uni20/linalg/backends/blas/gemm.hpp>
#include <uni20/linalg/backends/host_matrix_scratch.hpp>

#include <optional>

namespace uni20::linalg
{
template <> struct backend_selector_default<gemm_op, HostStorage>
{
    static constexpr auto select(gemm_op, HostStorage::backend_selector_type)
    {
      return backend_list{LapackBackend{},
#if UNI20_HAS_MPREAL
                          CpuTilingBackend{},
#endif
                          BlasBackend{}, LayoutRepair<BlasBackend>{}, CpuReferenceBackend{}};
    }
};

namespace detail::blas_backend
{
template <class M>
constexpr bool compact_layout =
    std::same_as<typename M::layout_type, layout_left> || std::same_as<typename M::layout_type, layout_right>;

struct RepairOperand
{
    std::optional<blas::MdspanMatrixMetadata> metadata;
    bool gather;
    bool scatter;

    bool staged() const { return gather || scatter; }
};

template <class M, class S>
concept RepairInput = blas::detail::blas_readable_mdspec<M, 2> &&
                      blas::detail::readable_blas_mdspan_for<host_read_mdspan_t<M>, typename M::value_type> &&
                      uni20::detail::ScalarCastableTo<typename M::value_type, S>;

template <class S, class Matrix>
KernelAttempt prepare_repair_operand(RepairOperand& operand, Matrix const& matrix, std::size_t& remaining)
{
  if (!operand.staged()) return KernelAttempt::success;
  auto const admission = layout_repair::admit_matrix<Matrix, S>(matrix, remaining);
  if (admission != KernelAttempt::success) return admission;
  operand.metadata = blas::try_mdspan_matrix_metadata(layout_repair::compact_descriptor<Matrix, S>(matrix));
  return operand.metadata ? KernelAttempt::success : KernelAttempt::unsupported_layout;
}

// The CPU sweep first favored one transfer at order 8 and four transfers at order 12.
// Three multiply-accumulates per transferred element reproduces the latter crossover.
inline bool repair_gemm_pays(double m, double n, double k, RepairOperand const& output, RepairOperand const& lhs,
                             RepairOperand const& rhs)
{
  double const work = m * n * k;
  double const transfers = lhs.gather * (m * k) + rhs.gather * (k * n) + (output.gather + output.scatter) * (m * n);
  return work >= 512 && work >= 3 * transfers;
}
} // namespace detail::blas_backend

template <MutableRankedStridedMdspecLike<2> C, BlasScalar S, RankedStridedMdspecLike<2> A, RankedStridedMdspecLike<2> B>
  requires HostWritableMdspec<C> && HostReadableMdspec<A> && HostReadableMdspec<B>
consteval auto kernel_accepts_types(LayoutRepair<BlasBackend>, gemm_op, C&, S, A&, B&, S)
{
  constexpr bool mixed = !std::same_as<typename A::value_type, S> || !std::same_as<typename B::value_type, S>;
  constexpr bool compact = detail::blas_backend::compact_layout<C> && detail::blas_backend::compact_layout<A> &&
                           detail::blas_backend::compact_layout<B>;
  constexpr bool conjugated = is_complex_v<S> && (mdspan_needs_conjugation_v<A> || mdspan_needs_conjugation_v<B>);
  if constexpr ((mixed || !compact || conjugated) && blas::detail::writable_blas_mdspec_for<C, S> &&
                blas::detail::writable_blas_mdspan_for<host_write_mdspan_t<C>, S> &&
                detail::blas_backend::RepairInput<A, S> && detail::blas_backend::RepairInput<B, S>)
    return kernel_types_maybe;
  else
    return kernel_types_no;
}

namespace detail::blas_backend
{
struct GemmRepair
{
    blas::detail::GemmMetadataPreparation metadata;
    RepairOperand output, lhs, rhs;
    std::size_t bytes;
};

// The same admission and transform probe applies to every slice of a uniform loop.
template <class C, class S, class A, class B, class Execute>
KernelAttempt with_gemm_repair(LayoutRepair<BlasBackend> repair, std::vector<KernelOperandTransfer>* transfers, C& c,
                               S alpha, A& a, B& b, S beta, Execute execute)
{
  CHECK_EQUAL(a.extent(1), b.extent(0));
  CHECK_EQUAL(c.extent(0), a.extent(0));
  CHECK_EQUAL(c.extent(1), b.extent(1));
  if (alpha == S{} || (c.extent(0) == 0 || c.extent(1) == 0) || a.extent(1) == 0)
    return KernelAttempt::unsupported_instance;

  // A staged output can change which input transforms are representable.
  auto remaining = repair.scratch_limit_bytes;
  auto output = blas::try_mdspan_matrix_metadata(c);
  RepairOperand output_role{output, !output && beta != S{}, !output};
  if (auto result = prepare_repair_operand<S>(output_role, c, remaining); result != KernelAttempt::success)
    return result;
  auto input_role = [&]<class M>(M const& matrix) {
    // Fixed products read each operand in the output type before multiplication.
    if constexpr (!std::same_as<typename M::value_type, S>) return RepairOperand{std::nullopt, true, false};
    auto input = blas::try_mdspan_matrix_metadata(matrix);
    bool const gather =
        !input || !blas::detail::gemm_input_supported<S>(*output_role.metadata, *input, repair.use_native_conjugation);
    return RepairOperand{input, gather, false};
  };
  auto lhs_role = input_role(a);
  auto rhs_role = input_role(b);
  if (!output_role.staged() && !lhs_role.staged() && !rhs_role.staged()) return KernelAttempt::unsupported_layout;
  if (repair.use_gemm_crossover &&
      !repair_gemm_pays(c.extent(0), c.extent(1), a.extent(1), output_role, lhs_role, rhs_role))
    return KernelAttempt::unsupported_instance;

  for (auto result :
       {prepare_repair_operand<S>(lhs_role, a, remaining), prepare_repair_operand<S>(rhs_role, b, remaining)})
    if (result != KernelAttempt::success) return result;
  auto const metadata = blas::detail::check_gemm_layouts<S>(output_role.metadata, lhs_role.metadata, rhs_role.metadata);
  if (metadata.attempt != KernelAttempt::success) return metadata.attempt;

  execute(GemmRepair{metadata, output_role, lhs_role, rhs_role, repair.scratch_limit_bytes - remaining});
  if (transfers)
  {
    auto append = [&](auto const& matrix, std::string_view name, RepairOperand const& role) {
      if (role.staged())
        transfers->push_back({name, static_cast<std::size_t>(matrix.extent(0)) * matrix.extent(1) * sizeof(S),
                              role.gather, role.scatter});
    };
    append(a, "A", lhs_role);
    append(b, "B", rhs_role);
    append(c, "C", output_role);
  }
  return KernelAttempt::success;
}

struct GemmSliceOptions
{
    bool gather_lhs = true;
    bool gather_rhs = true;
    bool tile = true;
};

template <class C, class A, class B> class GemmScratch {
  public:
    GemmScratch(C const& c, A const& a, B const& b, GemmRepair const& repair)
        : output_(c, repair.output.staged()), lhs_(a, repair.lhs.staged()), rhs_(b, repair.rhs.staged())
    {}

    template <class S>
    void execute(GemmRepair const& repair, auto output_span, S alpha, auto lhs_span, auto rhs_span, S beta,
                 GemmSliceOptions options = {})
    {
      auto input_data = []<class M>(M input, auto packed, RepairOperand const& role, bool refresh) -> S const* {
        if constexpr (std::same_as<typename M::value_type, S>)
          if (!role.gather) return input.data_handle();
        if (refresh) detail::cpu_reference::copy(packed, input);
        return packed.data_handle();
      };
      auto const* a = input_data(lhs_span, lhs_.span(), repair.lhs, options.gather_lhs);
      auto const* b = input_data(rhs_span, rhs_.span(), repair.rhs, options.gather_rhs);
      auto packed_c = output_.span();
      if (repair.output.gather) detail::cpu_reference::copy(packed_c, output_span);

      auto const plan = blas::detail::bind_gemm<S>(
          repair.metadata, repair.output.staged() ? packed_c.data_handle() : output_span.data_handle(), a, b);
      if (options.tile)
        blas::detail::execute_gemm(plan, alpha, beta);
      else
        blas::detail::execute_whole_gemm(plan, alpha, beta);
      if (repair.output.scatter) detail::cpu_reference::copy(output_span, packed_c);
    }

  private:
    layout_repair::MatrixScratch<C> output_;
    layout_repair::MatrixScratch<A, typename C::value_type> lhs_;
    layout_repair::MatrixScratch<B, typename C::value_type> rhs_;
};
} // namespace detail::blas_backend

template <class C, class S, class A, class B>
[[gnu::noinline]] KernelAttempt try_kernel_with_transfers(LayoutRepair<BlasBackend> repair, gemm_op,
                                                          std::vector<KernelOperandTransfer>* transfers, C& c, S alpha,
                                                          A& a, B& b, S beta)
{
  using namespace detail::blas_backend;
  return with_gemm_repair(repair, transfers, c, alpha, a, b, beta, [&](GemmRepair const& plan) {
    auto output_access = acquire_host_write_access_sync(c);
    auto lhs_access = acquire_host_read_access_sync(a);
    auto rhs_access = acquire_host_read_access_sync(b);
    auto output_span = output_access.mdspan();
    auto lhs_span = lhs_access.mdspan();
    auto rhs_span = rhs_access.mdspan();
    GemmScratch scratch(c, a, b, plan);
    scratch.execute(plan, output_span, alpha, lhs_span, rhs_span, beta);
  });
}

template <class C, class S, class A, class B>
KernelAttempt try_kernel(LayoutRepair<BlasBackend> repair, gemm_op op, C& c, S alpha, A& a, B& b, S beta)
{
  return try_kernel_with_transfers(repair, op, nullptr, c, alpha, a, b, beta);
}
} // namespace uni20::linalg

#endif // UNI20_BACKEND_BLAS
