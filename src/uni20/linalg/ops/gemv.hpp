#pragma once

/**
 * \file gemv.hpp
 * \ingroup linalg
 * \brief Fixed-output Tensor GEMV front end.
 */

#include <uni20/config.hpp>

#if UNI20_BACKEND_CUDA
#include <uni20/linalg/backends/cuda/contract.hpp>
#endif

#include <uni20/linalg/backends/cpu/gemv.hpp>
#include <uni20/linalg/detail/operand_precision.hpp>
#include <uni20/linalg/dispatch.hpp>
#include <uni20/linalg/operation_tags.hpp>
#include <uni20/tensor/concepts.hpp>

#if UNI20_BACKEND_BLAS
#include <uni20/linalg/backends/blas/gemv.hpp>
#endif

#include <utility>

namespace uni20::linalg
{

/// \brief Update a fixed-size vector as `output = alpha * matrix * input + beta * output`.
/// \details For a matrix of shape `m x n`, `input` has length `n` and `output` must
///          already have length `m`. The output scalar and operation precision
///          determine how inputs and coefficients are rounded, as for `gemm`.
///          Use `assume_exact` to allow narrower inputs. Transpose or conjugate
///          the matrix explicitly when required. With `beta == 0`, old output
///          elements are not read. With `alpha == 0` or a zero inner dimension,
///          only beta scaling remains. Compatible dimensions are still required.
/// \pre Output storage must not overlap the matrix or input vector.
template <class BackendSelector, uni20::MutableRankedTensorView<1> OutputTensor, class Alpha, class Beta,
          uni20::RankedTensorView<2> MatrixTensor, uni20::RankedTensorView<1> InputTensor>
  requires detail::CompatibleMatrixProductTensors<OutputTensor, MatrixTensor, InputTensor> &&
           (ProductScalar<Alpha, tensor_element_t<OutputTensor>> && ProductScalar<Beta, tensor_element_t<OutputTensor>>)
void gemv(BackendSelector&& selector, OutputTensor&& output, Alpha alpha, MatrixTensor const& matrix,
          InputTensor const& input, Beta beta, std::optional<Precision> requested = {})
{
  ERROR_IF(matrix.extent(1) != input.extent(0) || output.extent(0) != matrix.extent(0),
           "GEMV operand shapes do not agree");
  detail::update_product(std::forward<BackendSelector>(selector), gemv_op{}, output, alpha, matrix, input, beta,
                         requested, "gemv alpha", "gemv beta");
}

/// \brief Apply the fixed-storage `gemv` contract using the operands' default backend selector.
template <uni20::MutableRankedTensorView<1> OutputTensor, class Alpha, class Beta,
          uni20::RankedTensorView<2> MatrixTensor, uni20::RankedTensorView<1> InputTensor>
  requires detail::CompatibleMatrixProductTensors<OutputTensor, MatrixTensor, InputTensor> &&
           (ProductScalar<Alpha, tensor_element_t<OutputTensor>> && ProductScalar<Beta, tensor_element_t<OutputTensor>>)
void gemv(OutputTensor&& output, Alpha alpha, MatrixTensor const& matrix, InputTensor const& input, Beta beta,
          std::optional<Precision> p = {})
{
  auto selector = select_backend(gemv_op{}, output, matrix, input);
  gemv(selector, std::forward<OutputTensor>(output), alpha, matrix, input, beta, p);
}

} // namespace uni20::linalg
