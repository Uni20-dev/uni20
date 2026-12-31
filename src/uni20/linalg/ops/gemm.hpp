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
namespace detail
{
template <class Output, class Input>
concept MatrixProductInput =
    uni20::detail::TensorPrecisionFor<Input, Output> &&
    (std::same_as<tensor_element_t<Output>, tensor_element_t<Input>> ||
     (uni20::detail::FixedFloating<tensor_element_t<Output>> && !has_runtime_precision_v<tensor_element_t<Input>> &&
      uni20::detail::ScalarCastableTo<tensor_element_t<Input>, tensor_element_t<Output>>));

template <class Output, class A, class B>
concept CompatibleMatrixProductTensors = MatrixProductInput<Output, A> && MatrixProductInput<Output, B>;

template <class S, class A, class B>
Precision product_precision(A const& a, B const& b, std::optional<Precision> requested)
{
  if (requested) return *requested;
  if constexpr (has_runtime_precision_v<S>)
    return common_default_precision(a, b);
  else
    return native_precision<S>();
}
} // namespace detail

/// \brief Update a fixed-size matrix as `output = alpha * lhs * rhs + beta * output`.
/// \details For `lhs` of shape `m x k` and `rhs` of shape `k x n`, `output` must already
///          have shape `m x n`; it is never resized. Fixed operands are converted to the
///          output scalar before multiplication. An explicit precision must match fixed result types; otherwise
///          input defaults infer precision (including the output when beta is nonzero).
///          Coefficients are converted to the output scalar type. Runtime-precision
///          coefficients also accept integers or exact literals. An input with fewer bits
///          than the operation precision is rejected before changing the output.
///          Multiplication observes the supplied views. Transpose or conjugate explicitly.
///          With `beta == 0`, old output elements are not read. With `alpha == 0` or
///          `k == 0`, only the beta scaling remains. An empty output has no elements
///          to update; compatible dimensions are still required.
/// \pre Output storage must not overlap either input. Input views may overlap each other.
/// \note Use `assign_product` for an overwrite operation that may resize its output.
template <class BackendSelector, uni20::MutableRankedTensorView<2> OutputTensor, class Alpha, class Beta,
          uni20::RankedTensorView<2> LhsTensor, uni20::RankedTensorView<2> RhsTensor>
  requires detail::CompatibleMatrixProductTensors<OutputTensor, LhsTensor, RhsTensor> &&
           (ProductScalar<Alpha, tensor_element_t<OutputTensor>> && ProductScalar<Beta, tensor_element_t<OutputTensor>>)
void gemm(BackendSelector&& selector, OutputTensor&& output, Alpha alpha, LhsTensor const& lhs, RhsTensor const& rhs,
          Beta beta, std::optional<Precision> requested = {})
{
  using scalar_type = tensor_element_t<OutputTensor>;
  ERROR_IF(lhs.extent(1) != rhs.extent(0) || output.extent(0) != lhs.extent(0) || output.extent(1) != rhs.extent(1),
           "GEMM operand shapes do not agree");
  auto output_span = uni20::mdspec_of(output);
  auto p = detail::product_precision<scalar_type>(lhs, rhs, requested);
  if (requested)
  {
    uni20::detail::require_tensor_precision(lhs, p, "left operand");
    uni20::detail::require_tensor_precision(rhs, p, "right operand");
  }
  auto [alpha_scalar, beta_scalar] =
      detail::product_coefficients(output, alpha, beta, p, !requested, "gemm alpha", "gemm beta");
  auto lhs_span = uni20::detail::operand_at_precision(lhs, p);
  auto rhs_span = uni20::detail::operand_at_precision(rhs, p);
  uni20::detail::declare_output_precision(
      output, p, beta_scalar == scalar_type{} ? uni20::OutputValues::Overwritten : uni20::OutputValues::Read);
  detail::dispatch_at_precision<scalar_type>(std::forward<BackendSelector>(selector), gemm_op{}, p, output_span,
                                             alpha_scalar, lhs_span, rhs_span, beta_scalar);
}

/// \brief Apply the fixed-storage `gemm` contract using the operands' default backend selector.
template <uni20::MutableRankedTensorView<2> OutputTensor, class Alpha, class Beta, uni20::RankedTensorView<2> LhsTensor,
          uni20::RankedTensorView<2> RhsTensor>
  requires detail::CompatibleMatrixProductTensors<OutputTensor, LhsTensor, RhsTensor> &&
           (ProductScalar<Alpha, tensor_element_t<OutputTensor>> && ProductScalar<Beta, tensor_element_t<OutputTensor>>)
void gemm(OutputTensor&& output, Alpha alpha, LhsTensor const& lhs, RhsTensor const& rhs, Beta beta,
          std::optional<Precision> p = {})
{
  auto selector = select_backend(gemm_op{}, output, lhs, rhs);
  gemm(selector, std::forward<OutputTensor>(output), alpha, lhs, rhs, beta, p);
}

} // namespace uni20::linalg
