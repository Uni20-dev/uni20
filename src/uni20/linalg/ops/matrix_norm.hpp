#pragma once

/**
 * \file matrix_norm.hpp
 * \ingroup linalg
 * \brief Dense matrix norm front ends over operation-tag dispatch.
 */

#include <uni20/config.hpp>

#include <uni20/core/scalar_concepts.hpp>
#include <uni20/core/scalar_traits.hpp>
#include <uni20/linalg/backends/cpu/matrix_norm.hpp>
#include <uni20/linalg/backends/lapack/matrix_norm.hpp>
#include <uni20/linalg/dispatch.hpp>
#include <uni20/linalg/operation_tags.hpp>
#include <uni20/mdspan/concepts.hpp>
#include <uni20/tensor/concepts.hpp>
#include <uni20/tensor/reductions.hpp>

#if UNI20_BACKEND_CUDA
#include <uni20/linalg/backends/cuda/matrix_norm.hpp>
#endif

#include <concepts>
#include <type_traits>
#include <utility>

namespace uni20::linalg
{

/// \brief Compute a bare mdspan matrix norm into a rank-zero output.
/// \details `MatrixNorm` defines the four supported norms. Input may be rectangular;
///          either zero extent gives zero. Complex input uses mathematical magnitude,
///          and the result has the corresponding real scalar type. Output's old value
///          is ignored. Tensor overloads use the same numerical definitions.
template <KernelBackendSelector BackendSelector, uni20::MutableRankedMdspanLike<0> OutputMdspan,
          uni20::RankedMdspanLike<2> MatrixMdspan>
  requires uni20::RealOrComplex<typename std::remove_cvref_t<MatrixMdspan>::value_type> &&
           std::same_as<typename std::remove_cvref_t<OutputMdspan>::value_type,
                        uni20::make_real_t<typename std::remove_cvref_t<MatrixMdspan>::value_type>>
void matrix_norm(BackendSelector&& selector, OutputMdspan&& output, MatrixMdspan&& matrix, MatrixNorm kind)
{
  auto output_descriptor = std::forward<OutputMdspan>(output);
  auto matrix_descriptor = uni20::make_const_mdspan(matrix);
  dispatch_kernel(std::forward<BackendSelector>(selector), matrix_norm_op{.kind = kind}, output_descriptor,
                  matrix_descriptor);
}

/// \brief Return a bare mdspan matrix norm as a host C++ scalar.
template <KernelBackendSelector BackendSelector, uni20::RankedMdspanLike<2> MatrixMdspan>
  requires uni20::RealOrComplex<typename std::remove_cvref_t<MatrixMdspan>::value_type>
[[nodiscard]] auto matrix_norm_host(BackendSelector&& selector, MatrixMdspan&& matrix, MatrixNorm kind)
    -> uni20::make_real_t<typename std::remove_cvref_t<MatrixMdspan>::value_type>
{
  using result_type = uni20::make_real_t<typename std::remove_cvref_t<MatrixMdspan>::value_type>;
  result_type result{};
  auto matrix_descriptor = uni20::make_const_mdspan(matrix);
  dispatch_kernel(std::forward<BackendSelector>(selector), matrix_norm_op{.kind = kind}, result, matrix_descriptor);
  return result;
}

/// \brief Compute a Tensor matrix norm into an existing real scalar Tensor.
/// \details Uses the `MatrixNorm` definitions, including zero for empty input and
///          mathematical complex magnitude. Output has rank zero and the input's
///          corresponding real scalar type; its old value is ignored.
template <KernelBackendSelector BackendSelector, uni20::MutableScalarTensorView OutputTensor,
          uni20::RankedTensorView<2> MatrixTensor>
  requires uni20::RealOrComplex<uni20::tensor_element_t<MatrixTensor>> &&
           std::same_as<uni20::tensor_element_t<OutputTensor>,
                        uni20::make_real_t<uni20::tensor_element_t<MatrixTensor>>>
void matrix_norm(BackendSelector&& selector, OutputTensor&& output, MatrixTensor const& matrix, MatrixNorm kind)
{
  auto output_descriptor = uni20::mdspec_of(output);
  auto matrix_descriptor = uni20::mdspec_of(matrix);
  dispatch_kernel(std::forward<BackendSelector>(selector), matrix_norm_op{.kind = kind}, output_descriptor,
                  matrix_descriptor);
}

/// \brief Compute a Tensor matrix norm using the operands' storage policy.
template <uni20::MutableScalarTensorView OutputTensor, uni20::RankedTensorView<2> MatrixTensor>
  requires uni20::RealOrComplex<uni20::tensor_element_t<MatrixTensor>> &&
           std::same_as<uni20::tensor_element_t<OutputTensor>,
                        uni20::make_real_t<uni20::tensor_element_t<MatrixTensor>>>
void matrix_norm(OutputTensor&& output, MatrixTensor const& matrix, MatrixNorm kind)
{
  auto operation = matrix_norm_op{.kind = kind};
  auto selector = select_backend(operation, output, matrix);
  matrix_norm(selector, std::forward<OutputTensor>(output), matrix, kind);
}

/// \brief Return a storage-preserving rank-zero Tensor matrix norm.
/// \details Uses the `MatrixNorm` definitions. The result has the same owning storage
///          policy as `uni20::norm(matrix)` and the input's corresponding real scalar
///          type. Use `matrix_norm_host` when a host C++ scalar is required.
template <KernelBackendSelector BackendSelector, uni20::RankedTensorView<2> MatrixTensor>
  requires uni20::RealOrComplex<uni20::tensor_element_t<MatrixTensor>> &&
           uni20::detail::ReductionResultAvailable<make_real_t<tensor_element_t<MatrixTensor>>, MatrixTensor>
[[nodiscard]] auto matrix_norm(BackendSelector&& selector, MatrixTensor const& matrix, MatrixNorm kind)
{
  using result_type = ScalarTensor<make_real_t<tensor_element_t<MatrixTensor>>,
                                   uni20::detail::reduction_result_storage_t<MatrixTensor>>;
  auto result = [&] {
    if constexpr (uni20::detail::SourceAllocationContext<tensor_storage_policy_t<result_type>, MatrixTensor>)
      if (mdspec_of(matrix).data_descriptor())
        return result_type(uninitialized, uni20::detail::source_allocation_context(matrix),
                           tensor_extents_t<result_type>{});
    return result_type(uninitialized);
  }();
  uni20::detail::give_reduction_result_precision(result, matrix);
  matrix_norm(std::forward<BackendSelector>(selector), result, matrix, kind);
  return result;
}

/// \brief Return a storage-preserving rank-zero Tensor matrix norm using storage policy.
template <uni20::RankedTensorView<2> MatrixTensor>
  requires uni20::RealOrComplex<uni20::tensor_element_t<MatrixTensor>> &&
           uni20::detail::ReductionResultAvailable<make_real_t<tensor_element_t<MatrixTensor>>, MatrixTensor>
[[nodiscard]] auto matrix_norm(MatrixTensor const& matrix, MatrixNorm kind)
{
  auto selector = select_backend(matrix_norm_op{.kind = kind}, matrix);
  return matrix_norm(selector, matrix, kind);
}

/// \brief Return a Tensor matrix norm as a host C++ scalar through an explicit selector.
/// \details Uses the `MatrixNorm` definitions and the input's corresponding real scalar
///          type. This synchronous overload returns a completed host value; it does not
///          preserve the input storage policy. Backend availability still determines
///          which input memory domains are supported.
template <KernelBackendSelector BackendSelector, uni20::RankedTensorView<2> MatrixTensor>
  requires uni20::RealOrComplex<uni20::tensor_element_t<MatrixTensor>>
[[nodiscard]] auto matrix_norm_host(BackendSelector&& selector, MatrixTensor const& matrix,
                                    MatrixNorm kind) -> uni20::make_real_t<uni20::tensor_element_t<MatrixTensor>>
{
  using result_type = uni20::make_real_t<uni20::tensor_element_t<MatrixTensor>>;
  result_type result{};
  auto matrix_descriptor = uni20::mdspec_of(matrix);
  dispatch_kernel(std::forward<BackendSelector>(selector), matrix_norm_op{.kind = kind}, result, matrix_descriptor);
  return result;
}

/// \brief Return a Tensor matrix norm as a host C++ scalar using storage policy.
template <uni20::RankedTensorView<2> MatrixTensor>
  requires uni20::RealOrComplex<uni20::tensor_element_t<MatrixTensor>>
[[nodiscard]] auto matrix_norm_host(MatrixTensor const& matrix,
                                    MatrixNorm kind) -> uni20::make_real_t<uni20::tensor_element_t<MatrixTensor>>
{
  auto selector = select_backend(matrix_norm_op{.kind = kind}, matrix);
  return matrix_norm_host(selector, matrix, kind);
}

} // namespace uni20::linalg
