#pragma once

/**
 * \file copy.hpp
 * \brief Rank-two host copies through bit-exact vendor matrix copy routines.
 */

#include <uni20/config.hpp>
#if UNI20_HAS_BLIS_COPYM
#include <uni20/backend/blas/blis/operations.hpp>
#endif
#if UNI20_HAS_EXACT_OMATCOPY || UNI20_HAS_BLIS_COPYM
#include <uni20/linalg/blas/mdspan_matrix.hpp>
#include <uni20/linalg/dispatch.hpp>
#include <uni20/linalg/operation_tags.hpp>

#include <functional>

namespace uni20::linalg
{
namespace detail::blas_backend
{
template <class S> constexpr bool exact_omatcopy(bool transpose)
{
  if constexpr (std::same_as<S, float>) return transpose ? UNI20_EXACT_SOMATCOPY_T : UNI20_EXACT_SOMATCOPY_N;
  if constexpr (std::same_as<S, double>) return transpose ? UNI20_EXACT_DOMATCOPY_T : UNI20_EXACT_DOMATCOPY_N;
  if constexpr (std::same_as<S, cfloat>) return transpose ? UNI20_EXACT_COMATCOPY_T : UNI20_EXACT_COMATCOPY_N;
  if constexpr (std::same_as<S, cdouble>) return transpose ? UNI20_EXACT_ZOMATCOPY_T : UNI20_EXACT_ZOMATCOPY_N;
  return false;
}

template <class S>
void omatcopy(bool transpose, blas_int rows, blas_int cols, S const* input, blas_int lda, S* output, blas_int ldb);
} // namespace detail::blas_backend

template <MutableRankedMdspecLike<2> C, RankedMdspecLike<2> A>
consteval auto kernel_accepts_types(BlasBackend, copy_op const&, C&, A&)
{
  using S = typename C::element_type;
  if constexpr (RankedStridedMdspanLike<C, 2> && RankedStridedMdspanLike<A, 2> && DefaultAccessorMdspanLike<C> &&
                DefaultAccessorMdspanLike<A> && HostAccessibleMdspan<C> && HostAccessibleMdspan<A> &&
                std::same_as<S, std::remove_const_t<typename A::element_type>> &&
                ((UNI20_HAS_BLIS_COPYM && (uni20::detail::has_builtin_blas_real_backend_v<S> ||
                                           uni20::detail::has_builtin_blas_complex_backend_v<S>)) ||
                 detail::blas_backend::exact_omatcopy<S>(true) || detail::blas_backend::exact_omatcopy<S>(false)))
    return kernel_types_maybe;
  else
    return kernel_types_no;
}

template <class C, class A> KernelAttempt try_kernel(BlasBackend, copy_op const&, C& output, A& input)
{
  if (output.extent(0) != input.extent(0) || output.extent(1) != input.extent(1))
    return KernelAttempt::unsupported_shape;
  if (output.extent(0) == 0 || output.extent(1) == 0) return KernelAttempt::success;
#if UNI20_HAS_BLIS_COPYM
  auto src = blas::try_matrix_strides(input);
  auto dst = blas::try_matrix_strides(output);
  if (!src || !dst) return KernelAttempt::unsupported_layout;
#else
  if (output.extent(0) > UNI20_OMATCOPY_MAX_EXTENT || output.extent(1) > UNI20_OMATCOPY_MAX_EXTENT)
    return KernelAttempt::unsupported_shape;
  auto src = blas::try_mdspan_matrix_stage(input);
  auto dst = blas::try_mdspan_matrix_stage(output);
  if (!src || !dst) return KernelAttempt::unsupported_layout;

  auto matrix = blas::blas_writable_matrix(*src);
  auto target = blas::blas_writable_matrix(*dst);
  // Padded MKL copies can quiet a signaling NaN even when packed copies preserve it.
  // Packing also guarantees that both arrays cover the full final leading dimension.
  if (matrix.leading_dimension != matrix.rows || target.leading_dimension != target.rows)
    return KernelAttempt::unsupported_layout;
  bool const transpose = src->unit_stride_axis != dst->unit_stride_axis;
  if (!detail::blas_backend::exact_omatcopy<typename C::element_type>(transpose))
    return KernelAttempt::unsupported_transform;
#endif
  // Provider copies require separate arrays. Disjoint views can share an allocation;
  // leave intersecting bounding spans to indexed copy, including self-copy.
  std::less<> before;
  auto* a = input.data_handle();
  auto* b = output.data_handle();
  if (before(a, b + output.mapping().required_span_size()) && before(b, a + input.mapping().required_span_size()))
    return KernelAttempt::unsupported_instance;

#if UNI20_HAS_BLIS_COPYM
  ::uni20::blas::blis::Operations<typename C::element_type>::copy(src->rows, src->cols, a, src->row_stride,
                                                                  src->col_stride, b, dst->row_stride, dst->col_stride);
#else
  detail::blas_backend::omatcopy(transpose, matrix.rows, matrix.cols, matrix.data, matrix.leading_dimension, dst->data,
                                 dst->nonunit_stride);
#endif
  return KernelAttempt::success;
}

} // namespace uni20::linalg
#endif
