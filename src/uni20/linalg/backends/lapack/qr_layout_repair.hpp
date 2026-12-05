#pragma once

/**
 * \file qr_layout_repair.hpp
 * \brief Destructive reduced QR with a compact host LAPACK workspace.
 */

#include <uni20/linalg/backends/host_matrix_scratch.hpp>
#include <uni20/linalg/backends/lapack/qr.hpp>

namespace uni20::linalg
{
template <> struct backend_selector_default<qr_op, HostStorage>
{
    template <class... Rest> static constexpr auto select(qr_op, backend_list<LapackBackend, Rest...> backends)
    {
      return std::apply([](LapackBackend lapack,
                           auto... rest) { return backend_list{lapack, LayoutRepair<LapackBackend>{}, rest...}; },
                        backends.entries);
    }
};

template <MutableRankedMdspecLike<2> Q, MutableRankedMdspecLike<2> R, MutableRankedStridedMdspecLike<2> Matrix>
  requires HostWritableMdspec<Q> && HostWritableMdspec<R> && HostWritableMdspec<Matrix>
consteval auto kernel_accepts_types(LayoutRepair<LapackBackend>, qr_op, Q&, R&, Matrix&)
{
  if constexpr (!std::same_as<typename Matrix::layout_type, layout_left> &&
                is_default_accessor_v<typename Matrix::accessor_type> &&
                lapack_detail::qr_acceptance<host_write_mdspan_t<Q>, host_write_mdspan_t<R>,
                                             host_write_mdspan_t<Matrix>>() != KernelTypeAcceptance::no)
    return kernel_types_maybe;
  else
    return kernel_types_no;
}

template <class Q, class R, class Matrix>
KernelAttempt try_kernel_with_transfers(LayoutRepair<LapackBackend> repair, qr_op,
                                        std::vector<KernelOperandTransfer>* transfers, Q& q, R& r, Matrix& matrix)
{
  lapack_detail::check_qr_shapes(q, r, matrix);
  if (!matrix.extent(0) || !matrix.extent(1) || blas::try_lapack_matrix_metadata(matrix))
    return KernelAttempt::unsupported_instance;
  auto const admission = detail::layout_repair::admit_matrix(matrix, repair.scratch_limit_bytes);
  if (admission != KernelAttempt::success) return admission;
  if (!blas::try_lapack_matrix_metadata(detail::layout_repair::compact_descriptor(matrix)))
    return KernelAttempt::unsupported_layout;
  return lapack_detail::with_host_write_mdspans(
      [&](auto& qs, auto& rs, auto& work) {
        detail::layout_repair::MatrixScratch scratch(matrix, true);
        auto packed = scratch.span();
        detail::cpu_reference::copy(packed, work);
        auto const result = lapack_detail::try_qr(qs, rs, packed);
        CHECK(kernel_attempt_succeeded(result));
        detail::cpu_reference::copy(work, packed);
        if (transfers)
          transfers->push_back(
              {"workspace",
               static_cast<std::size_t>(work.extent(0)) * work.extent(1) * sizeof(typename Matrix::value_type), true,
               true});
        return KernelAttempt::success;
      },
      q, r, matrix);
}

template <class Q, class R, class Matrix>
KernelAttempt try_kernel(LayoutRepair<LapackBackend> repair, qr_op op, Q& q, R& r, Matrix& matrix)
{
  return try_kernel_with_transfers(repair, op, nullptr, q, r, matrix);
}
} // namespace uni20::linalg
