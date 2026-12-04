#pragma once

/**
 * \file qr.hpp
 * \ingroup linalg
 * \brief Destructive-workspace and value-producing reduced real or complex QR factorizations.
 * \details Precision may be inferred from the input matrix or supplied explicitly.
 *          Fixed results require their native precision; runtime decompositions
 *          require finite precision. Owning results record the selected default.
 */

#include <uni20/core/scalar_concepts.hpp>
#include <uni20/linalg/backends/lapack/qr_layout_repair.hpp>
#include <uni20/linalg/decomposition_precision.hpp>
#include <uni20/linalg/detail/decomposition_partition.hpp>
#include <uni20/linalg/dispatch.hpp>
#include <uni20/linalg/operation_tags.hpp>
#if UNI20_BACKEND_CUTENSORNET
#include <uni20/linalg/backends/cutensornet/decomposition.hpp>
#endif

#if UNI20_BACKEND_CUSOLVER
#include <uni20/linalg/backends/cusolver/qr.hpp>
#endif
#include <uni20/tensor/allocate_like.hpp>
#include <uni20/tensor/concepts.hpp>
#include <uni20/tensor/copy.hpp>
#include <uni20/tensor/output.hpp>
#include <uni20/tensor/tensor.hpp>

#include <algorithm>
#include <concepts>
#include <type_traits>
#include <utility>

namespace uni20::linalg
{
namespace detail
{
using qr_matrix_extents = uni20::dextents<uni20::index_type, 2>;

template <class QTensor, class RTensor, class MatrixTensor>
concept CompatibleQrTensors =
    uni20::MutableRankedTensorView<QTensor, 2> && uni20::MutableRankedTensorView<RTensor, 2> &&
    uni20::MutableRankedTensorView<MatrixTensor, 2> &&
    detail::DecompositionScalar<uni20::tensor_element_t<MatrixTensor>> &&
    std::same_as<uni20::tensor_element_t<QTensor>, uni20::tensor_element_t<MatrixTensor>> &&
    std::same_as<uni20::tensor_element_t<RTensor>, uni20::tensor_element_t<MatrixTensor>>;

template <uni20::MutableRankedTensorView<2> QTensor, uni20::MutableRankedTensorView<2> RTensor,
          uni20::MutableRankedTensorView<2> MatrixTensor>
void prepare_qr(QTensor& q, RTensor& r, MatrixTensor const& matrix_work)
{
  auto const rows = static_cast<uni20::index_type>(matrix_work.extent(0));
  auto const cols = static_cast<uni20::index_type>(matrix_work.extent(1));
  auto const rank = std::min(rows, cols);
  auto prepare = [&](auto& output, qr_matrix_extents shape) {
    if constexpr (requires {
                    prepare_output(output, shape, mdspec_of(matrix_work).data_descriptor().buffer().device());
                  })
    {
      auto desc = mdspec_of(matrix_work).data_descriptor();
      if (desc)
      {
        prepare_output(output, shape, desc.buffer().device());
        return;
      }
    }
    prepare_output(output, shape);
  };
  prepare(q, qr_matrix_extents{rows, rank});
  prepare(r, qr_matrix_extents{rank, cols});
}

template <KernelBackendSelector BackendSelector, uni20::MutableRankedTensorView<2> QTensor,
          uni20::MutableRankedTensorView<2> RTensor, uni20::MutableRankedTensorView<2> MatrixTensor>
void dispatch_qr(BackendSelector&& selector, QTensor& q, RTensor& r, MatrixTensor& matrix_work, Precision p)
{
  auto q_descriptor = uni20::mdspec_of(q);
  auto r_descriptor = uni20::mdspec_of(r);
  auto matrix_descriptor = uni20::mdspec_of(matrix_work);
  detail::dispatch_at_precision<uni20::tensor_element_t<MatrixTensor>>(
      std::forward<BackendSelector>(selector), qr_op{}, p, q_descriptor, r_descriptor, matrix_descriptor);

  uni20::detail::record_output_precision(q, p);
  uni20::detail::record_output_precision(r, p);
  uni20::detail::record_output_precision(matrix_work, p);
}
} // namespace detail

/// \brief Compute reduced QR in a destructive input workspace through an explicit selector.
/// \details `matrix_work` is overwritten. For an `m x n` input, `q` is
///          prepared with shape `m x k` and `r` with shape `k x n`, where
///          `k = min(m,n)`.
/// \pre The two outputs and input workspace do not overlap.
template <KernelBackendSelector BackendSelector, class QTensor, class RTensor, class MatrixTensor>
  requires detail::CompatibleQrTensors<QTensor, RTensor, MatrixTensor>
void qr_factorization(BackendSelector&& selector, QTensor&& q, RTensor&& r, MatrixTensor&& matrix_work,
                      std::optional<Precision> requested = {})
{
  auto const p = detail::decomposition_precision(matrix_work, requested);
  detail::prepare_qr(q, r, matrix_work);
  detail::dispatch_qr(std::forward<BackendSelector>(selector), q, r, matrix_work, p);
}

/// \brief Compute reduced QR in a destructive workspace using tensor storage policy.
template <class QTensor, class RTensor, class MatrixTensor>
  requires detail::CompatibleQrTensors<QTensor, RTensor, MatrixTensor>
void qr_factorization(QTensor&& q, RTensor&& r, MatrixTensor&& matrix_work, std::optional<Precision> requested = {})
{
  auto const p = detail::decomposition_precision(matrix_work, requested);
  detail::prepare_qr(q, r, matrix_work);
  auto selector = select_backend(qr_op{}, q, r, matrix_work);
  detail::dispatch_qr(selector, q, r, matrix_work, p);
}

/// \brief Owning reduced factors returned by `qr`.
/// \details Aggregate member order supports `auto [q, r] = qr(matrix)`.
template <class QTensor, class RTensor> struct QrResult
{
    using q_tensor_type = QTensor;
    using r_tensor_type = RTensor;

    QTensor q;
    RTensor r;
};

namespace detail
{
template <class MatrixTensor>
using qr_matrix_tensor_t = uni20::detail::materialized_tensor_t<uni20::ColumnMajor, MatrixTensor>;

template <class Matrix> auto qr_work_copy(Matrix const& input, Precision p)
{
  auto work = make_tensor_like(uninitialized, input, p, input.extent(0), input.extent(1));
  copy(work, input);
  return work;
}

template <class MatrixTensor> consteval bool can_use_qr_storage_as_workspace()
{
  return std::same_as<std::remove_cvref_t<MatrixTensor>, qr_matrix_tensor_t<MatrixTensor>>;
}

template <KernelBackendSelector BackendSelector, uni20::OwningTensor MatrixTensor>
  requires uni20::MutableRankedTensorView<MatrixTensor, 2>
[[nodiscard]] auto qr_from_work_matrix(BackendSelector&& selector, MatrixTensor matrix_work, Precision p)
{
  auto const rank = std::min(matrix_work.extent(0), matrix_work.extent(1));
  auto q = make_tensor_like(uninitialized, matrix_work, p, matrix_work.extent(0), rank);
  auto r = make_tensor_like(uninitialized, matrix_work, p, rank, matrix_work.extent(1));
  qr_factorization(std::forward<BackendSelector>(selector), q, r, matrix_work, p);
  return QrResult<decltype(q), decltype(r)>{.q = std::move(q), .r = std::move(r)};
}

template <class MatrixTensor> [[nodiscard]] constexpr auto select_qr_backend()
{
  return select_backend_for<qr_matrix_tensor_t<MatrixTensor>, qr_matrix_tensor_t<MatrixTensor>,
                            std::remove_cvref_t<MatrixTensor>>(qr_op{});
}
} // namespace detail

/// \brief Preserve a real or complex matrix and return its reduced QR factorization through an explicit selector.
template <KernelBackendSelector BackendSelector, uni20::RankedTensorView<2> MatrixTensor>
  requires detail::DecompositionScalar<uni20::tensor_element_t<MatrixTensor>>
[[nodiscard]] auto qr(BackendSelector&& selector, MatrixTensor const& matrix, std::optional<Precision> requested = {})
{
  auto const p = detail::decomposition_precision(matrix, requested);
  auto matrix_work = detail::qr_work_copy(matrix, p);
  return detail::qr_from_work_matrix(std::forward<BackendSelector>(selector), std::move(matrix_work), p);
}

/// \brief Preserve a real or complex matrix and return its reduced QR factorization.
template <uni20::RankedTensorView<2> MatrixTensor>
  requires detail::DecompositionScalar<uni20::tensor_element_t<MatrixTensor>>
[[nodiscard]] auto qr(MatrixTensor const& matrix, std::optional<Precision> requested = {})
{
  auto const p = detail::decomposition_precision(matrix, requested);
  auto matrix_work = detail::qr_work_copy(matrix, p);
  auto selector = detail::select_qr_backend<decltype(matrix_work)>();
  return detail::qr_from_work_matrix(std::move(selector), std::move(matrix_work), p);
}

/// \brief Consume an owning real or complex matrix and return its reduced QR factorization through an explicit
/// selector. \details A canonical column-major tensor is moved directly into the
///          destructive workspace. Other owning tensor views are materialized.
template <KernelBackendSelector BackendSelector, class MatrixTensor>
  requires uni20::OwningTensor<MatrixTensor> && uni20::MutableRankedTensorView<MatrixTensor, 2> &&
           detail::DecompositionScalar<uni20::tensor_element_t<MatrixTensor>> &&
           (!std::is_lvalue_reference_v<MatrixTensor>) && (!std::is_const_v<std::remove_reference_t<MatrixTensor>>)
[[nodiscard]] auto qr(BackendSelector&& selector, MatrixTensor&& matrix, std::optional<Precision> requested = {})
{
  auto const p = detail::decomposition_precision(matrix, requested);
  if constexpr (detail::can_use_qr_storage_as_workspace<MatrixTensor>())
  {
    return detail::qr_from_work_matrix(std::forward<BackendSelector>(selector), std::forward<MatrixTensor>(matrix), p);
  }
  else
  {
    auto matrix_work = detail::qr_work_copy(matrix, p);
    return detail::qr_from_work_matrix(std::forward<BackendSelector>(selector), std::move(matrix_work), p);
  }
}

/// \brief Consume an owning real or complex matrix and return its reduced QR factorization.
template <class MatrixTensor>
  requires uni20::OwningTensor<MatrixTensor> && uni20::MutableRankedTensorView<MatrixTensor, 2> &&
           detail::DecompositionScalar<uni20::tensor_element_t<MatrixTensor>> &&
           (!std::is_lvalue_reference_v<MatrixTensor>) && (!std::is_const_v<std::remove_reference_t<MatrixTensor>>)
[[nodiscard]] auto qr(MatrixTensor&& matrix, std::optional<Precision> requested = {})
{
  auto const p = detail::decomposition_precision(matrix, requested);
  using work_type = std::conditional_t<detail::can_use_qr_storage_as_workspace<MatrixTensor>(),
                                       std::remove_cvref_t<MatrixTensor>, detail::qr_matrix_tensor_t<MatrixTensor>>;
  auto selector = detail::select_qr_backend<work_type>();
  return uni20::linalg::qr(std::move(selector), std::forward<MatrixTensor>(matrix), p);
}

/// \brief Return the thin Householder Q of a tall or square matrix.
/// \details A canonical owning rvalue supplies the workspace. Other inputs are copied into
///          column-major storage in their source domain. No R factor is allocated.
///          Rank-deficient inputs receive an orthonormal completion.
template <KernelBackendSelector Selector, RankedTensorView<2> Matrix>
[[nodiscard]] auto orthonormal_basis(Selector&& selector, Matrix&& matrix)
{
  if (matrix.extent(0) < matrix.extent(1)) throw std::invalid_argument("orthonormal_basis requires rows >= columns");
  auto const p = detail::decomposition_precision(matrix, {});
  auto work = [&] {
    if constexpr (!std::is_lvalue_reference_v<Matrix> && !std::is_const_v<std::remove_reference_t<Matrix>> &&
                  detail::can_use_qr_storage_as_workspace<Matrix>())
      return std::move(matrix);
    else
      return detail::qr_work_copy(matrix, p);
  }();
  auto span = mdspec_of(work);
  detail::dispatch_at_precision<tensor_element_t<Matrix>>(std::forward<Selector>(selector), orthonormal_basis_op{}, p,
                                                          span);
  return work;
}

template <RankedTensorView<2> Matrix> [[nodiscard]] auto orthonormal_basis(Matrix&& matrix)
{
  using Work = detail::qr_matrix_tensor_t<Matrix>;
  return orthonormal_basis(select_backend_for<Work>(orthonormal_basis_op{}), std::forward<Matrix>(matrix));
}
/// \brief Factor a dense tensor across a partition into ordered row and column axes.
/// \details Q carries the row axes followed by the bond. R carries the bond followed
///          by the column axes. The bond extent is the smaller side's dimension.
///          cuTensorNet supports this operation directly on strided CUDA tensors.
template <KernelBackendSelector Selector, TensorView A, std::integral Axis, std::size_t L, std::size_t R>
  requires(L > 0 && R > 0 && tensor_mdspec_t<A>::rank() == L + R)
[[nodiscard]] auto qr(Selector selector, A const& input, std::array<Axis, L> row_axes, std::array<Axis, R> column_axes)
{
  auto part = detail::decomposition_partition(input, row_axes, column_axes);
  auto q = part.left_tensor(input, part.rank);
  auto r = part.right_tensor(input, part.rank);
  if (part.rank)
  {
    auto a = mdspec_of(input);
    auto qd = mdspec_of(q);
    auto rd = mdspec_of(r);
    dispatch_kernel(std::move(selector), tensor_qr_op<L, R>{part.modes}, qd, rd, a);
  }
  return QrResult<decltype(q), decltype(r)>{std::move(q), std::move(r)};
}

} // namespace uni20::linalg
