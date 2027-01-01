#pragma once

/**
 * \file gemm.hpp
 * \ingroup linalg
 * \brief BLAS backend adapter for operation-tag GEMM dispatch.
 */

#include <uni20/config.hpp>
#if UNI20_HAS_MPLAPACK_MPREAL
#include "mpfr.hpp"
#endif

#if UNI20_BACKEND_BLAS
#if UNI20_HAS_BLIS_GEMM
#include <uni20/backend/blas/blis/operations.hpp>
#endif
#include <uni20/linalg/blas/gemm.hpp>
#include <uni20/linalg/dispatch.hpp>
#include <uni20/linalg/operation_tags.hpp>
#include <uni20/tensor/access.hpp>
#include <uni20/tensor/concepts.hpp>
#include <uni20/tensor/layout.hpp>

#include <concepts>
#include <cstddef>
#include <type_traits>

namespace uni20::linalg
{
namespace detail::blas_backend
{

template <class OutputMdspan, class Scalar, class LhsMdspan, class RhsMdspan>
consteval bool gemm_mdspan_types_compatible()
{
  using output_span = uni20::host_write_mdspan_t<OutputMdspan>;
  using lhs_span = uni20::host_read_mdspan_t<LhsMdspan>;
  using rhs_span = uni20::host_read_mdspan_t<RhsMdspan>;
  return requires(output_span& output, Scalar alpha, lhs_span& lhs, rhs_span& rhs) {
    { uni20::linalg::blas::try_gemm(output, alpha, lhs, rhs, alpha) } -> std::same_as<KernelAttempt>;
  };
}

#if UNI20_HAS_BLIS_GEMM
template <class S>
void execute_strided_gemm(bool conj_a, bool conj_b, blas::MatrixStrides c, S* output, S alpha, blas::MatrixStrides a,
                          S const* lhs, blas::MatrixStrides b, S const* rhs, S beta, bool tile = true)
{
  auto call = [&](std::size_t i, std::size_t j, blas_int m, blas_int n) {
    ::uni20::blas::blis::Operations<S>::strided_gemm(
        conj_a, conj_b, m, n, a.cols, alpha, lhs + i * a.row_stride, a.row_stride, a.col_stride, rhs + j * b.col_stride,
        b.row_stride, b.col_stride, beta, output + i * c.row_stride + j * c.col_stride, c.row_stride, c.col_stride);
  };
  if (tile)
    blas::detail::for_each_gemm_tile<S>(c.rows, c.cols, a.cols, call);
  else
    call(0, 0, c.rows, c.cols);
}

// AOCL 6.0, one thread on fracton. For conj(A) B, copy plus GEMM won at
// orders 8 through 192 and for narrow outputs. Typed BLIS won at 256 and
// above, including short reductions. Use the same choice for output probes.
template <class Scalar, class C, class A, class B, class Invoke>
KernelAttempt try_strided_gemm(KernelAttempt attempt, C const& c, A const& a, B const& b, Invoke invoke)
{
  if constexpr (::uni20::detail::has_builtin_blas_real_backend_v<Scalar> ||
                ::uni20::detail::has_builtin_blas_complex_backend_v<Scalar>)
  {
    if (attempt == KernelAttempt::unsupported_layout ||
        (attempt == KernelAttempt::unsupported_transform && c.extent(0) >= 256 && c.extent(1) >= 256))
    {
      auto cs = blas::try_matrix_strides(c);
      auto as = blas::try_matrix_strides(a);
      auto bs = blas::try_matrix_strides(b);
      if (cs && as && bs)
      {
        invoke(*cs, *as, *bs);
        return KernelAttempt::success;
      }
    }
  }
  return attempt;
}
#endif

template <uni20::MutableRankedMdspecLike<2> OutputMdspan, class Scalar, uni20::RankedMdspecLike<2> LhsMdspan,
          uni20::RankedMdspecLike<2> RhsMdspan>
  requires uni20::HostWritableMdspec<OutputMdspan> && uni20::HostReadableMdspec<LhsMdspan> &&
           uni20::HostReadableMdspec<RhsMdspan>
KernelAttempt try_gemm(OutputMdspan& output, Scalar alpha, LhsMdspan& lhs, RhsMdspan& rhs, Scalar beta)
{
  auto output_access = acquire_host_write_access_sync(output);
  auto lhs_access = acquire_host_read_access_sync(lhs);
  auto rhs_access = acquire_host_read_access_sync(rhs);
  auto output_span = output_access.mdspan();
  auto lhs_span = lhs_access.mdspan();
  auto rhs_span = rhs_access.mdspan();
  auto attempt = uni20::linalg::blas::try_gemm(output_span, alpha, lhs_span, rhs_span, beta);
#if UNI20_HAS_BLIS_GEMM
  return try_strided_gemm<Scalar>(attempt, output_span, lhs_span, rhs_span, [&](auto c, auto a, auto b) {
    execute_strided_gemm<Scalar>(mdspan_needs_conjugation_v<decltype(lhs_span)>,
                                 mdspan_needs_conjugation_v<decltype(rhs_span)>, c, output_span.data_handle(), alpha, a,
                                 lhs_span.data_handle(), b, rhs_span.data_handle(), beta);
  });
#else
  return attempt;
#endif
}

} // namespace detail::blas_backend

/// \brief Report BLAS eligibility for host-accessible mdspec GEMM operands.
template <uni20::MutableRankedMdspecLike<2> OutputMdspan, class Scalar, uni20::RankedMdspecLike<2> LhsMdspan,
          uni20::RankedMdspecLike<2> RhsMdspan>
  requires BlasScalar<Scalar> && uni20::HostWritableMdspec<OutputMdspan> && uni20::HostReadableMdspec<LhsMdspan> &&
           uni20::HostReadableMdspec<RhsMdspan>
consteval auto kernel_accepts_types(BlasBackend const&, gemm_op const&, OutputMdspan&, Scalar const&, LhsMdspan&,
                                    RhsMdspan&, Scalar const&)
{
  if constexpr (detail::blas_backend::gemm_mdspan_types_compatible<OutputMdspan, Scalar, LhsMdspan, RhsMdspan>())
    return kernel_types_maybe;
  else
    return kernel_types_no;
}

// Overload resolution: select the native BLAS implementation alongside the binary80 overload.
/// \brief Resolve host access and invoke the BLAS GEMM adapter.
template <class OutputMdspan, class Scalar, class LhsMdspan, class RhsMdspan>
  requires BlasScalar<Scalar>
KernelAttempt try_kernel(BlasBackend, gemm_op const&, OutputMdspan& output, Scalar alpha, LhsMdspan& lhs,
                         RhsMdspan& rhs, Scalar beta)
{
  return detail::blas_backend::try_gemm(output, alpha, lhs, rhs, beta);
}

} // namespace uni20::linalg

#endif // UNI20_BACKEND_BLAS
