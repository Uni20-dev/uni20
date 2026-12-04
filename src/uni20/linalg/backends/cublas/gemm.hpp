#pragma once

/**
 * \file gemm.hpp
 * \ingroup linalg
 * \brief cuBLAS backend adapter for provider-ready GEMM dispatch.
 */

#include <uni20/linalg/backends/cublas/detail/gemm.hpp>
#include <uni20/linalg/backends/cuda/product_output.hpp>
#include <uni20/linalg/dispatch.hpp>
#include <uni20/linalg/matrix_product_shape.hpp>
#include <uni20/linalg/operation_tags.hpp>
#include <uni20/tensor/concepts.hpp>
#include <uni20/tensor/output.hpp>

#include <type_traits>
#include <utility>

namespace uni20::linalg
{
/// \brief Report cuBLAS eligibility for normalized mdspec GEMM operands.
template <uni20::MutableRankedMdspecLike<2> OutputMdspan, class Scalar, uni20::RankedMdspecLike<2> LhsMdspan,
          uni20::RankedMdspecLike<2> RhsMdspan>
consteval auto kernel_accepts_types(CublasBackend const&, gemm_op const&, OutputMdspan&, Scalar const&, LhsMdspan&,
                                    RhsMdspan&, Scalar const&)
{
  if constexpr (detail::cublas_backend::accepts_gemm_types<Scalar, OutputMdspan, LhsMdspan, RhsMdspan>())
    return kernel_types_maybe;
  else
    return kernel_types_no;
}

/// \brief Invoke the cuBLAS GEMM adapter with normalized mdspecs.
template <class Admission, class OutputMdspan, class Scalar, class LhsMdspan, class RhsMdspan>
typename Admission::result_type prepare_kernel(Admission admission, CublasBackend, gemm_op const&, OutputMdspan& output,
                                               Scalar alpha, LhsMdspan& lhs, RhsMdspan& rhs, Scalar beta)
{
  return detail::cublas_backend::admit_gemm(admission, output, alpha, lhs, rhs, beta);
}

/// \brief Report cuBLAS eligibility for replaceable-output matrix products.
template <uni20::MutableRankedTensorView<2> OutputTensor, class Scalar, uni20::RankedMdspecLike<2> LhsMdspan,
          uni20::RankedMdspecLike<2> RhsMdspan>
consteval auto kernel_accepts_types(CublasBackend const&, assign_product_op const&, OutputTensor&, Scalar const&,
                                    LhsMdspan&, RhsMdspan&)
{
  using output_span = std::remove_cvref_t<decltype(uni20::mdspec_of(std::declval<OutputTensor&>()))>;
  if constexpr (detail::cublas_backend::accepts_gemm_types<Scalar, output_span, LhsMdspan, RhsMdspan>())
    return kernel_types_maybe;
  else
    return kernel_types_no;
}

/// \brief Prepare a replaceable output and lower normalized operands for cuBLAS GEMM.
template <class Admission, class OutputTensor, class Scalar, class LhsMdspan, class RhsMdspan>
typename Admission::result_type prepare_kernel(Admission admission, CublasBackend, assign_product_op const&,
                                               OutputTensor& output, Scalar alpha, LhsMdspan& lhs, RhsMdspan& rhs)
{
  return detail::with_cuda_product_output(output, lhs, rhs, [&](auto& c) {
    return detail::cublas_backend::admit_gemm(admission, c, alpha, lhs, rhs, Scalar{});
  });
}

/// \brief Report cuBLAS eligibility for a deferred Tensor matrix-product output.
template <uni20::MutableRankedTensorView<2> OutputTensor, class Scalar, uni20::RankedMdspecLike<2> LhsMdspan,
          uni20::RankedMdspecLike<2> RhsMdspan>
  requires requires(async::shared_storage<OutputTensor>& storage, detail::matrix_product_extents const& shape,
                    uni20::cuda::Device device) { uni20::prepare_output(storage, shape, device); }
consteval auto kernel_accepts_types(CublasBackend const&, assign_product_op const&,
                                    async::shared_storage<OutputTensor>&, Scalar const&, LhsMdspan&, RhsMdspan&)
{
  using output_span = std::remove_cvref_t<decltype(uni20::mdspec_of(std::declval<OutputTensor&>()))>;
  if constexpr (detail::cublas_backend::accepts_gemm_types<Scalar, output_span, LhsMdspan, RhsMdspan>())
    return kernel_types_maybe;
  else
    return kernel_types_no;
}

/// \brief Construct or relocate a deferred CUDA output and run blocking cuBLAS GEMM.
template <class Admission, class OutputTensor, class Scalar, class LhsMdspan, class RhsMdspan>
typename Admission::result_type prepare_kernel(Admission admission, CublasBackend, assign_product_op const&,
                                               async::shared_storage<OutputTensor>& output_storage, Scalar alpha,
                                               LhsMdspan& lhs, RhsMdspan& rhs)
{
  return detail::with_cuda_product_output(output_storage, lhs, rhs, [&](auto& c) {
    return detail::cublas_backend::admit_gemm(admission, c, alpha, lhs, rhs, Scalar{});
  });
}

} // namespace uni20::linalg
