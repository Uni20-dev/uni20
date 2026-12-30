#pragma once

/**
 * \file gemm.hpp
 * \ingroup linalg
 * \brief Fixed-output Tensor GEMM front end.
 */

#include <uni20/linalg/backends/cpu/gemm.hpp>
#include <uni20/linalg/detail/operand_precision.hpp>
#include <uni20/linalg/dispatch.hpp>
#include <uni20/linalg/operation_scalar.hpp>
#include <uni20/linalg/operation_tags.hpp>
#include <uni20/linalg/precision.hpp>
#include <uni20/tensor/concepts.hpp>
#include <uni20/tensor/output.hpp>
#include <uni20/tensor/precision.hpp>
#if UNI20_HAS_MPLAPACK_FLOAT80
#include <uni20/linalg/backends/blas/binary80.hpp>
#endif

#if UNI20_BACKEND_BLAS || UNI20_HAS_MPLAPACK_MPREAL
#include <uni20/linalg/backends/blas/gemm.hpp>
#endif

#if UNI20_BACKEND_BLAS
#include <uni20/linalg/backends/blas/layout_repair.hpp>
#endif

#if UNI20_BACKEND_CUDA
#include <uni20/linalg/backends/cuda/gemm.hpp>
#endif

#if UNI20_BACKEND_CUBLAS
#include <uni20/linalg/backends/cublas/gemm.hpp>
#endif

#include <utility>

namespace uni20::linalg
{
/// \brief Update a fixed-size matrix as `output = alpha * lhs * rhs + beta * output`.
/// \details For `lhs` of shape `m x k` and `rhs` of shape `k x n`, `output` must already
///          have shape `m x n`; it is never resized. Operands use the same scalar
///          type. An explicit precision must match fixed result types; otherwise
///          input defaults infer precision (including the output when beta is nonzero).
///          Coefficients are converted to the output scalar type. Runtime-precision
///          coefficients also accept integers or exact literals. With inferred finite
///          precision, a lower-precision coefficient is rejected before changing the output.
///          Multiplication observes the supplied views. Transpose or conjugate explicitly.
///          With `beta == 0`, old output elements are not read. With `alpha == 0` or
///          `k == 0`, only the beta scaling remains. An empty output has no elements
///          to update; compatible dimensions are still required.
/// \pre Output storage must not overlap either input. Input views may overlap each other.
/// \note Use `assign_product` for an overwrite operation that may resize its output.
template <class BackendSelector, uni20::MutableRankedTensorView<2> OutputTensor, class Alpha, class Beta,
          uni20::RankedTensorView<2> LhsTensor, uni20::RankedTensorView<2> RhsTensor>
  requires(OperationScalar<Alpha, tensor_element_t<OutputTensor>> &&
           OperationScalar<Beta, tensor_element_t<OutputTensor>>)
void gemm(BackendSelector&& selector, OutputTensor&& output, Alpha alpha, LhsTensor const& lhs, RhsTensor const& rhs,
          Beta beta, std::optional<Precision> requested = {})
{
  using scalar_type = tensor_element_t<OutputTensor>;
  ERROR_IF(lhs.extent(1) != rhs.extent(0) || output.extent(0) != lhs.extent(0) || output.extent(1) != rhs.extent(1),
           "GEMM operand shapes do not agree");
  auto output_span = uni20::mdspec_of(output);
  auto lhs_span = uni20::mdspec_of(lhs);
  auto rhs_span = uni20::mdspec_of(rhs);
  auto p = requested ? *requested : common_default_precision(lhs, rhs);
  scalar_type const alpha_scalar(alpha);
  scalar_type const beta_scalar(beta);
  if (!requested)
  {
    if (beta_scalar != scalar_type{}) p = common_precision(p, precision_of(output));
    detail::require_coefficient_precision(alpha_scalar, p, "gemm alpha");
    detail::require_coefficient_precision(beta_scalar, p, "gemm beta");
  }
  uni20::detail::declare_output_precision(
      output, p, beta_scalar == scalar_type{} ? uni20::OutputValues::Overwritten : uni20::OutputValues::Read);
  detail::dispatch_at_precision<scalar_type>(std::forward<BackendSelector>(selector), gemm_op{}, p, output_span,
                                             alpha_scalar, lhs_span, rhs_span, beta_scalar);
}

/// \brief Apply the fixed-storage `gemm` contract using the operands' default backend selector.
template <uni20::MutableRankedTensorView<2> OutputTensor, class Alpha, class Beta, uni20::RankedTensorView<2> LhsTensor,
          uni20::RankedTensorView<2> RhsTensor>
  requires(OperationScalar<Alpha, tensor_element_t<OutputTensor>> &&
           OperationScalar<Beta, tensor_element_t<OutputTensor>>)
void gemm(OutputTensor&& output, Alpha alpha, LhsTensor const& lhs, RhsTensor const& rhs, Beta beta,
          std::optional<Precision> p = {})
{
  auto selector = select_backend(gemm_op{}, output, lhs, rhs);
  gemm(selector, std::forward<OutputTensor>(output), alpha, lhs, rhs, beta, p);
}

} // namespace uni20::linalg
