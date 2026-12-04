#pragma once

/**
 * \file layout_repair.hpp
 * \brief Selective compact staging for fixed-output host BLAS GEMM.
 */

#include <uni20/config.hpp>
#if UNI20_BACKEND_BLAS
#include <uni20/linalg/backends/blas/gemm.hpp>
#include <uni20/linalg/backends/host_matrix_scratch.hpp>

#include <array>

namespace uni20::linalg
{
template <> struct backend_selector_default<gemm_op, HostStorage>
{
    static constexpr auto select(gemm_op, HostStorage::backend_selector_type)
    {
      return backend_list{LapackBackend{}, BlasBackend{}, LayoutRepair<BlasBackend>{}, CpuReferenceBackend{}};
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

template <class Matrix> RepairOperand repair_operand(Matrix const& matrix, bool read, bool write)
{
  auto direct = blas::try_mdspan_matrix_metadata(matrix);
  return {direct, !direct && read, !direct && write};
}

template <class C, class A, class B, class S> auto gemm_repair_operands(C const& c, A const& a, B const& b, S beta)
{
  return std::array{repair_operand(c, beta != S{}, true), repair_operand(a, true, false),
                    repair_operand(b, true, false)};
}

template <class Matrix> auto compact_metadata(Matrix const& matrix)
{
  using Scalar = typename Matrix::value_type;
  using Probe =
      mdspec<Scalar, layout_repair::ScratchExtents<Matrix>, layout_left, default_accessor<Scalar>, std::nullptr_t>;
  return blas::try_mdspan_matrix_metadata(Probe(nullptr, layout_repair::compact_mapping(matrix), {}));
}

template <class Matrix>
KernelAttempt prepare_repair_operand(RepairOperand& operand, Matrix const& matrix, std::size_t& remaining)
{
  if (!operand.staged()) return KernelAttempt::success;
  if (!matrix.mapping().is_unique()) return KernelAttempt::unsupported_layout;
  if (!::uni20::blas::is_valid_blas_int(::uni20::blas::try_blas_int(matrix.extent(0))) ||
      !::uni20::blas::is_valid_blas_int(::uni20::blas::try_blas_int(matrix.extent(1))))
    return KernelAttempt::unsupported_shape;
  if (!layout_repair::charge(matrix, remaining)) return KernelAttempt::insufficient_resources;
  operand.metadata = compact_metadata(matrix);
  return KernelAttempt::success;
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
  if constexpr (!(detail::blas_backend::compact_layout<C> && detail::blas_backend::compact_layout<A> &&
                  detail::blas_backend::compact_layout<B>) &&
                blas::detail::writable_blas_mdspec_for<C, S> && blas::detail::readable_blas_mdspec_for<A, S> &&
                blas::detail::readable_blas_mdspec_for<B, S> &&
                detail::blas_backend::gemm_mdspan_types_compatible<C, S, A, B>())
    return kernel_types_maybe;
  else
    return kernel_types_no;
}

template <class C, class S, class A, class B>
[[gnu::noinline]] KernelAttempt try_kernel(LayoutRepair<BlasBackend> repair, gemm_op, C& c, S alpha, A& a, B& b, S beta)
{
  using namespace detail::blas_backend;
  CHECK_EQUAL(a.extent(1), b.extent(0));
  CHECK_EQUAL(c.extent(0), a.extent(0));
  CHECK_EQUAL(c.extent(1), b.extent(1));
  if (alpha == S{} || (c.extent(0) == 0 || c.extent(1) == 0) || a.extent(1) == 0)
    return KernelAttempt::unsupported_instance;

  auto [output_role, lhs_role, rhs_role] = gemm_repair_operands(c, a, b, beta);
  if (!output_role.staged() && !lhs_role.staged() && !rhs_role.staged()) return KernelAttempt::unsupported_layout;
  if (!repair_gemm_pays(c.extent(0), c.extent(1), a.extent(1), output_role, lhs_role, rhs_role))
    return KernelAttempt::unsupported_instance;

  auto remaining = repair.scratch_limit_bytes;
  for (auto result : {prepare_repair_operand(output_role, c, remaining), prepare_repair_operand(lhs_role, a, remaining),
                      prepare_repair_operand(rhs_role, b, remaining)})
    if (result != KernelAttempt::success) return result;
  auto const metadata = blas::detail::check_gemm_layouts<S>(output_role.metadata, lhs_role.metadata, rhs_role.metadata);
  if (metadata.attempt != KernelAttempt::success) return metadata.attempt;

  auto output_access = acquire_host_write_access_sync(c);
  auto lhs_access = acquire_host_read_access_sync(a);
  auto rhs_access = acquire_host_read_access_sync(b);
  auto output_span = output_access.mdspan();
  auto lhs_span = lhs_access.mdspan();
  auto rhs_span = rhs_access.mdspan();
  detail::layout_repair::MatrixScratch lhs_scratch(a, lhs_role.staged());
  detail::layout_repair::MatrixScratch rhs_scratch(b, rhs_role.staged());
  detail::layout_repair::MatrixScratch output_scratch(c, output_role.staged());
  auto packed_a = lhs_scratch.span();
  auto packed_b = rhs_scratch.span();
  auto packed_c = output_scratch.span();
  if (lhs_role.gather) detail::cpu_reference::copy(packed_a, lhs_span);
  if (rhs_role.gather) detail::cpu_reference::copy(packed_b, rhs_span);
  if (output_role.gather) detail::cpu_reference::copy(packed_c, output_span);

  auto const plan =
      blas::detail::bind_gemm<S>(metadata, output_role.staged() ? packed_c.data_handle() : output_span.data_handle(),
                                 lhs_role.staged() ? packed_a.data_handle() : lhs_span.data_handle(),
                                 rhs_role.staged() ? packed_b.data_handle() : rhs_span.data_handle());
  blas::detail::execute_gemm(plan, alpha, beta);
  if (output_role.scatter) detail::cpu_reference::copy(output_span, packed_c);
  return KernelAttempt::success;
}

// Fixed-output GEMM leaves the mappings and beta intact. The diagnostic walk can describe the same roles
// after success without storing transient plan data on selectors or execution threads.
template <class C, class S, class A, class B>
auto kernel_operand_transfers(LayoutRepair<BlasBackend>, gemm_op, C& c, S, A& a, B& b, S beta)
{
  std::vector<KernelOperandTransfer> transfers;
  auto [output, lhs, rhs] = detail::blas_backend::gemm_repair_operands(c, a, b, beta);
  auto append = [&](auto const& matrix, std::string_view name, detail::blas_backend::RepairOperand const& role) {
    if (role.staged())
      transfers.push_back(
          {name, static_cast<std::size_t>(matrix.extent(0)) * matrix.extent(1) * sizeof(S), role.gather, role.scatter});
  };
  append(a, "A", lhs);
  append(b, "B", rhs);
  append(c, "C", output);
  return transfers;
}
} // namespace uni20::linalg

#endif // UNI20_BACKEND_BLAS
