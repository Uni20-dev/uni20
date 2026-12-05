#pragma once

/**
 * \file svd.hpp
 * \ingroup linalg
 * \brief Async Tensor wrappers for exact dense singular value decompositions.
 * \details Precision may be inferred from the input matrix or supplied explicitly.
 *          Fixed results require their native precision; runtime decompositions
 *          require finite precision. Owning results record the selected default.
 *          Inference occurs only after the input epoch is readable.
 */

#include <uni20/async/async.hpp>
#include <uni20/async/debug_scheduler.hpp>
#include <uni20/linalg/ops/svd.hpp>
#if UNI20_BACKEND_CUSOLVER
#include <uni20/linalg/async/cuda/matrix_work.hpp>
#endif

#include <type_traits>
#include <utility>

namespace uni20::linalg
{
namespace detail
{
template <class MatrixTensor>
using preserving_singular_values_result_t =
    std::remove_cvref_t<decltype(uni20::linalg::singular_values(std::declval<MatrixTensor const&>()))>;

template <class MatrixTensor>
using consuming_singular_values_result_t =
    std::remove_cvref_t<decltype(uni20::linalg::singular_values(std::declval<MatrixTensor&&>()))>;

template <class MatrixTensor>
using preserving_svd_left_result_t = std::remove_cvref_t<decltype(uni20::linalg::svd_left(
    std::declval<MatrixTensor const&>(), SvdVectorExtent::Reduced))>;

template <class MatrixTensor>
using consuming_svd_left_result_t =
    std::remove_cvref_t<decltype(uni20::linalg::svd_left(std::declval<MatrixTensor&&>(), SvdVectorExtent::Reduced))>;

template <class MatrixTensor>
using preserving_svd_right_result_t = std::remove_cvref_t<decltype(uni20::linalg::svd_right(
    std::declval<MatrixTensor const&>(), SvdVectorExtent::Reduced))>;

template <class MatrixTensor>
using consuming_svd_right_result_t =
    std::remove_cvref_t<decltype(uni20::linalg::svd_right(std::declval<MatrixTensor&&>(), SvdVectorExtent::Reduced))>;

template <class MatrixTensor>
using preserving_svd_result_t =
    std::remove_cvref_t<decltype(uni20::linalg::svd(std::declval<MatrixTensor const&>(), SvdOptions{}))>;

template <class MatrixTensor>
using consuming_svd_result_t =
    std::remove_cvref_t<decltype(uni20::linalg::svd(std::declval<MatrixTensor&&>(), SvdOptions{}))>;

template <class Result>
using async_svd_left_result_t = SvdLeftResult<async::Async<typename Result::left_singular_vector_tensor_type>,
                                              async::Async<typename Result::singular_value_tensor_type>>;

template <class Result>
using async_svd_right_result_t =
    SvdRightResult<async::Async<typename Result::singular_value_tensor_type>,
                   async::Async<typename Result::right_singular_vector_adjoint_tensor_type>>;

template <class Result>
using async_svd_result_t = SvdResult<async::Async<typename Result::left_singular_vector_tensor_type>,
                                     async::Async<typename Result::singular_value_tensor_type>,
                                     async::Async<typename Result::right_singular_vector_adjoint_tensor_type>>;

template <class Result, class MatrixTensor>
[[nodiscard]] constexpr auto select_async_consuming_singular_values_backend()
{
  if constexpr (cuda_resident_singular_values<MatrixTensor>())
  {
    return select_consuming_singular_values_backend<MatrixTensor>();
  }
  else if constexpr (can_transfer_svd_storage<MatrixTensor>())
  {
    return select_backend_for<Result, std::remove_cvref_t<MatrixTensor>>(singular_values_op{});
  }
  else
  {
    using work_type = svd_matrix_tensor_t<MatrixTensor>;
    return select_singular_values_backend<work_type>();
  }
}

template <class Result, class MatrixTensor>
[[nodiscard]] constexpr auto select_async_consuming_svd_left_backend(SvdVectorExtent extent)
{
  if constexpr (can_transfer_svd_storage<MatrixTensor>())
  {
    return select_backend_for<typename Result::singular_value_tensor_type,
                              typename Result::left_singular_vector_tensor_type, std::remove_cvref_t<MatrixTensor>>(
        svd_left_op{.left = extent});
  }
  else
  {
    return select_svd_left_backend<typename Result::left_singular_vector_tensor_type>(extent);
  }
}

template <class Result, class MatrixTensor>
[[nodiscard]] constexpr auto select_async_consuming_svd_right_backend(SvdVectorExtent extent)
{
  if constexpr (can_transfer_svd_storage<MatrixTensor>())
  {
    return select_backend_for<typename Result::singular_value_tensor_type,
                              typename Result::right_singular_vector_adjoint_tensor_type,
                              std::remove_cvref_t<MatrixTensor>>(svd_right_op{.right = extent});
  }
  else
  {
    return select_svd_right_backend<typename Result::right_singular_vector_adjoint_tensor_type>(extent);
  }
}

template <class Result, class MatrixTensor>
[[nodiscard]] constexpr auto select_async_consuming_svd_backend(SvdOptions options)
{
  if constexpr (can_transfer_svd_storage<MatrixTensor>())
  {
    return select_backend_for<
        typename Result::singular_value_tensor_type, typename Result::left_singular_vector_tensor_type,
        typename Result::right_singular_vector_adjoint_tensor_type, std::remove_cvref_t<MatrixTensor>>(
        svd_op{.left = options.left, .right = options.right, .driver = options.driver});
  }
  else
  {
    return select_svd_backend<typename Result::left_singular_vector_tensor_type>(options);
  }
}

#if UNI20_BACKEND_CUSOLVER
template <class Work, class Selector, class Values, class Matrix>
async::AsyncTask co_singular_values_from_copy(Selector const& selector, Values& values, Matrix const& matrix)
{
  auto work = async::make_unconstructed_shared_storage<Work>();
  co_await co_copy_cuda_matrix(work, matrix);
  auto descriptor = mdspec_of(*work);
  co_await co_dispatch_kernel(selector, singular_values_op{}, values, descriptor);
}

template <class Selector, class Values, class Matrix>
async::AsyncTask co_cuda_singular_values(Selector const& selector, async::shared_storage<Values>& output,
                                         Matrix& matrix, std::optional<Precision> requested)
{
  auto const p = decomposition_precision(matrix, requested);
  auto const rows = matrix.extent(0), cols = matrix.extent(1);
  auto const rank = std::min(rows, cols);
  co_await uni20::detail::co_allocate_cuda_output(output, tensor_extents_t<Values>{rank},
                                                  cuda_matrix_resources(matrix));
  uni20::detail::record_output_precision(*output, p);
  if (rank == 0) co_return;
  auto values = mdspec_of(*output);
  auto descriptor = mdspec_of(matrix);
  if constexpr (cusolver_backend::CusolverSingularValueMdspecs<decltype(values), decltype(descriptor)>)
  {
    auto provider = cusolver_backend::try_provider_matrix_descriptor(descriptor);
    if (provider && provider->rows >= provider->columns)
    {
      co_await co_dispatch_kernel(selector, singular_values_op{}, values, descriptor);
      co_return;
    }
  }
  using S = tensor_element_t<Matrix>;
  if (rows >= cols)
    co_await co_singular_values_from_copy<CudaMatrix<S, ColumnMajor>>(selector, values, matrix);
  else
    co_await co_singular_values_from_copy<CudaMatrix<S, RowMajor>>(selector, values, matrix);
}

template <class Side, class Selector, class Values, class Factor, class Matrix>
async::AsyncTask co_cuda_svd_factor(Selector const& selector, Values& values, async::shared_storage<Factor>& factor,
                                    Matrix const& matrix, SvdVectorExtent extent, cuda::DeviceResources& resources)
{
  auto const shape = cuda_svd_factor_shape<Side>(matrix.extent(0), matrix.extent(1), extent);
  co_await uni20::detail::co_allocate_cuda_output(factor, shape, resources);
  auto output = mdspec_of(*factor);
  if (values.size() == 0)
  {
    if (factor->size())
    {
      using S = tensor_element_t<Factor>;
      S const diagonal{1}, off_diagonal{};
      co_await co_dispatch_kernel(select_backend_for<Factor>(matrix_set_op{}), matrix_set_op{}, output, diagonal,
                                  off_diagonal);
    }
    co_return;
  }

  auto work = async::make_unconstructed_shared_storage<Factor>();
  co_await co_copy_cuda_matrix(work, matrix);
  auto singular_values = mdspec_of(values);
  auto workspace = mdspec_of(*work);
  co_await co_dispatch_kernel(selector, Side{extent}, singular_values, output, workspace);
}

template <class Side, class Selector, class Values, class Factor, class Matrix>
async::AsyncTask co_cuda_svd_side(Selector const& selector, async::shared_storage<Values>& values,
                                  async::shared_storage<Factor>& factor, Matrix const& matrix, SvdVectorExtent extent,
                                  std::optional<Precision> requested)
{
  auto const p = decomposition_precision(matrix, requested);
  auto& resources = cuda_matrix_resources(matrix);
  auto const rows = matrix.extent(0), cols = matrix.extent(1);
  co_await uni20::detail::co_allocate_cuda_output(values, tensor_extents_t<Values>{std::min(rows, cols)}, resources);
  if (rows < cols && rows != 0)
  {
    // Factor the plain transpose and transpose the opposite basis back, including for complex inputs.
    using Opposite = std::conditional_t<std::same_as<Side, svd_left_op>, svd_right_op, svd_left_op>;
    auto opposite = async::make_unconstructed_shared_storage<Factor>();
    auto transposed = permute<1, 0>(matrix);
    co_await co_cuda_svd_factor<Opposite>(selector, *values, opposite, transposed, extent, resources);
    co_await co_copy_cuda_matrix(factor, permute<1, 0>(std::as_const(*opposite)));
  }
  else
  {
    co_await co_cuda_svd_factor<Side>(selector, *values, factor, matrix, extent, resources);
  }
  uni20::detail::record_output_precision(*values, p);
  uni20::detail::record_output_precision(*factor, p);
}
#endif

template <KernelBackendSelector BackendSelector, class SingularValueTensor, uni20::RankedTensorView<2> MatrixTensor>
async::AsyncTask
co_preserving_singular_values(BackendSelector const selector, async::WriteBuffer<SingularValueTensor> singular_values,
                              async::ReadBuffer<MatrixTensor> matrix, std::optional<Precision> requested = {})
{
  auto singular_value_storage_awaiter = singular_values.storage();
  auto& singular_value_storage = co_await singular_value_storage_awaiter;
  auto const& matrix_value = co_await matrix;
#if UNI20_BACKEND_CUSOLVER
  if constexpr (cuda_resident_singular_values<MatrixTensor>())
    co_await co_cuda_singular_values(selector, singular_value_storage, matrix_value, requested);
  else
#endif
    singular_value_storage.emplace(uni20::linalg::singular_values(selector, matrix_value, requested));
  co_return;
}

template <KernelBackendSelector BackendSelector, class SingularValueTensor,
          uni20::MutableRankedTensorView<2> MatrixTensor>
  requires uni20::OwningTensor<MatrixTensor>
async::AsyncTask
co_consuming_singular_values(BackendSelector const selector, async::WriteBuffer<SingularValueTensor> singular_values,
                             async::WriteBuffer<MatrixTensor> matrix, std::optional<Precision> requested = {})
{
  auto singular_value_storage_awaiter = singular_values.storage();
  auto& singular_value_storage = co_await singular_value_storage_awaiter;
  auto matrix_value = co_await matrix.take();
#if UNI20_BACKEND_CUSOLVER
  if constexpr (cuda_resident_singular_values<MatrixTensor>())
    co_await co_cuda_singular_values(selector, singular_value_storage, matrix_value, requested);
  else
#endif
    singular_value_storage.emplace(uni20::linalg::singular_values(selector, std::move(matrix_value), requested));
  co_return;
}

template <KernelBackendSelector BackendSelector, class LeftTensor, class SingularValueTensor,
          uni20::RankedTensorView<2> MatrixTensor>
async::AsyncTask
co_preserving_svd_left(BackendSelector const selector, async::WriteBuffer<LeftTensor> left_singular_vectors,
                       async::WriteBuffer<SingularValueTensor> singular_values, async::ReadBuffer<MatrixTensor> matrix,
                       SvdVectorExtent const extent, std::optional<Precision> requested = {})
{
  auto left_storage_awaiter = left_singular_vectors.storage();
  auto singular_value_storage_awaiter = singular_values.storage();
  auto& left_storage = co_await left_storage_awaiter;
  auto& singular_value_storage = co_await singular_value_storage_awaiter;
  auto const& matrix_value = co_await matrix;

#if UNI20_BACKEND_CUSOLVER
  if constexpr (cuda_resident_singular_values<MatrixTensor>())
    co_await co_cuda_svd_side<svd_left_op>(selector, singular_value_storage, left_storage, matrix_value, extent,
                                          requested);
  else
#endif
  {
    auto result = uni20::linalg::svd_left(selector, matrix_value, extent, requested);
    left_storage.emplace(std::move(result.left_singular_vectors));
    singular_value_storage.emplace(std::move(result.singular_values));
  }
  co_return;
}

template <KernelBackendSelector BackendSelector, class LeftTensor, class SingularValueTensor,
          uni20::MutableRankedTensorView<2> MatrixTensor>
  requires uni20::OwningTensor<MatrixTensor>
async::AsyncTask
co_consuming_svd_left(BackendSelector const selector, async::WriteBuffer<LeftTensor> left_singular_vectors,
                      async::WriteBuffer<SingularValueTensor> singular_values, async::WriteBuffer<MatrixTensor> matrix,
                      SvdVectorExtent const extent, std::optional<Precision> requested = {})
{
  auto left_storage_awaiter = left_singular_vectors.storage();
  auto singular_value_storage_awaiter = singular_values.storage();
  auto& left_storage = co_await left_storage_awaiter;
  auto& singular_value_storage = co_await singular_value_storage_awaiter;
  auto matrix_value = co_await matrix.take();

#if UNI20_BACKEND_CUSOLVER
  if constexpr (cuda_resident_singular_values<MatrixTensor>())
    co_await co_cuda_svd_side<svd_left_op>(selector, singular_value_storage, left_storage, matrix_value, extent,
                                          requested);
  else
#endif
  {
    auto result = uni20::linalg::svd_left(selector, std::move(matrix_value), extent, requested);
    left_storage.emplace(std::move(result.left_singular_vectors));
    singular_value_storage.emplace(std::move(result.singular_values));
  }
  co_return;
}

template <KernelBackendSelector BackendSelector, class SingularValueTensor, class RightAdjointTensor,
          uni20::RankedTensorView<2> MatrixTensor>
async::AsyncTask co_preserving_svd_right(BackendSelector const selector,
                                         async::WriteBuffer<SingularValueTensor> singular_values,
                                         async::WriteBuffer<RightAdjointTensor> right_singular_vectors_adjoint,
                                         async::ReadBuffer<MatrixTensor> matrix, SvdVectorExtent const extent,
                                         std::optional<Precision> requested = {})
{
  auto singular_value_storage_awaiter = singular_values.storage();
  auto right_storage_awaiter = right_singular_vectors_adjoint.storage();
  auto& singular_value_storage = co_await singular_value_storage_awaiter;
  auto& right_storage = co_await right_storage_awaiter;
  auto const& matrix_value = co_await matrix;

#if UNI20_BACKEND_CUSOLVER
  if constexpr (cuda_resident_singular_values<MatrixTensor>())
    co_await co_cuda_svd_side<svd_right_op>(selector, singular_value_storage, right_storage, matrix_value, extent,
                                           requested);
  else
#endif
  {
    auto result = uni20::linalg::svd_right(selector, matrix_value, extent, requested);
    singular_value_storage.emplace(std::move(result.singular_values));
    right_storage.emplace(std::move(result.right_singular_vectors_adjoint));
  }
  co_return;
}

template <KernelBackendSelector BackendSelector, class SingularValueTensor, class RightAdjointTensor,
          uni20::MutableRankedTensorView<2> MatrixTensor>
  requires uni20::OwningTensor<MatrixTensor>
async::AsyncTask co_consuming_svd_right(BackendSelector const selector,
                                        async::WriteBuffer<SingularValueTensor> singular_values,
                                        async::WriteBuffer<RightAdjointTensor> right_singular_vectors_adjoint,
                                        async::WriteBuffer<MatrixTensor> matrix, SvdVectorExtent const extent,
                                        std::optional<Precision> requested = {})
{
  auto singular_value_storage_awaiter = singular_values.storage();
  auto right_storage_awaiter = right_singular_vectors_adjoint.storage();
  auto& singular_value_storage = co_await singular_value_storage_awaiter;
  auto& right_storage = co_await right_storage_awaiter;
  auto matrix_value = co_await matrix.take();

#if UNI20_BACKEND_CUSOLVER
  if constexpr (cuda_resident_singular_values<MatrixTensor>())
    co_await co_cuda_svd_side<svd_right_op>(selector, singular_value_storage, right_storage, matrix_value, extent,
                                           requested);
  else
#endif
  {
    auto result = uni20::linalg::svd_right(selector, std::move(matrix_value), extent, requested);
    singular_value_storage.emplace(std::move(result.singular_values));
    right_storage.emplace(std::move(result.right_singular_vectors_adjoint));
  }
  co_return;
}

template <KernelBackendSelector BackendSelector, class LeftTensor, class SingularValueTensor, class RightAdjointTensor,
          uni20::RankedTensorView<2> MatrixTensor>
async::AsyncTask co_preserving_svd(BackendSelector const selector, async::WriteBuffer<LeftTensor> left_singular_vectors,
                                   async::WriteBuffer<SingularValueTensor> singular_values,
                                   async::WriteBuffer<RightAdjointTensor> right_singular_vectors_adjoint,
                                   async::ReadBuffer<MatrixTensor> matrix, SvdOptions const options,
                                   std::optional<Precision> requested = {})
{
  auto left_storage_awaiter = left_singular_vectors.storage();
  auto singular_value_storage_awaiter = singular_values.storage();
  auto right_storage_awaiter = right_singular_vectors_adjoint.storage();
  auto& left_storage = co_await left_storage_awaiter;
  auto& singular_value_storage = co_await singular_value_storage_awaiter;
  auto& right_storage = co_await right_storage_awaiter;
  auto const& matrix_value = co_await matrix;

  auto result = uni20::linalg::svd(selector, matrix_value, options, requested);
  left_storage.emplace(std::move(result.left_singular_vectors));
  singular_value_storage.emplace(std::move(result.singular_values));
  right_storage.emplace(std::move(result.right_singular_vectors_adjoint));
  co_return;
}

template <KernelBackendSelector BackendSelector, class LeftTensor, class SingularValueTensor, class RightAdjointTensor,
          uni20::MutableRankedTensorView<2> MatrixTensor>
  requires uni20::OwningTensor<MatrixTensor>
async::AsyncTask co_consuming_svd(BackendSelector const selector, async::WriteBuffer<LeftTensor> left_singular_vectors,
                                  async::WriteBuffer<SingularValueTensor> singular_values,
                                  async::WriteBuffer<RightAdjointTensor> right_singular_vectors_adjoint,
                                  async::WriteBuffer<MatrixTensor> matrix, SvdOptions const options,
                                  std::optional<Precision> requested = {})
{
  auto left_storage_awaiter = left_singular_vectors.storage();
  auto singular_value_storage_awaiter = singular_values.storage();
  auto right_storage_awaiter = right_singular_vectors_adjoint.storage();
  auto& left_storage = co_await left_storage_awaiter;
  auto& singular_value_storage = co_await singular_value_storage_awaiter;
  auto& right_storage = co_await right_storage_awaiter;
  // Retain the consumed writer gate until every output commits, so a failure
  // reaches the input and all independent result epochs.
  auto matrix_value = co_await matrix.take();

  auto result = uni20::linalg::svd(selector, std::move(matrix_value), options, requested);
  left_storage.emplace(std::move(result.left_singular_vectors));
  singular_value_storage.emplace(std::move(result.singular_values));
  right_storage.emplace(std::move(result.right_singular_vectors_adjoint));
  co_return;
}

template <KernelBackendSelector BackendSelector, uni20::RankedTensorView<2> MatrixTensor>
[[nodiscard]] auto schedule_preserving_singular_values(BackendSelector selector,
                                                       async::Async<MatrixTensor> const& matrix,
                                                       std::optional<Precision> requested = {})
{
  async::Async<preserving_singular_values_result_t<MatrixTensor>> output;
  output.debug_name("singular_values.values");
  auto task = co_preserving_singular_values(std::move(selector), output.write(), matrix.read(), requested);
  task.debug_name("singular_values");
  async::schedule(std::move(task));
  return output;
}

template <KernelBackendSelector BackendSelector, uni20::MutableRankedTensorView<2> MatrixTensor>
  requires uni20::OwningTensor<MatrixTensor>
[[nodiscard]] auto schedule_consuming_singular_values(BackendSelector selector, async::Async<MatrixTensor>& matrix,
                                                      std::optional<Precision> requested = {})
{
  async::Async<consuming_singular_values_result_t<MatrixTensor>> output;
  output.debug_name("singular_values.values");
  auto task = co_consuming_singular_values(std::move(selector), output.write(), matrix.write(), requested);
  task.debug_name("singular_values");
  async::schedule(std::move(task));
  return output;
}

template <KernelBackendSelector BackendSelector, uni20::RankedTensorView<2> MatrixTensor>
[[nodiscard]] auto schedule_preserving_svd_left(BackendSelector selector, async::Async<MatrixTensor> const& matrix,
                                                SvdVectorExtent extent, std::optional<Precision> requested = {})
{
  using result_type = preserving_svd_left_result_t<MatrixTensor>;
  async_svd_left_result_t<result_type> outputs;
  outputs.left_singular_vectors.debug_name("svd_left.left_singular_vectors");
  outputs.singular_values.debug_name("svd_left.singular_values");
  auto task = co_preserving_svd_left(std::move(selector), outputs.left_singular_vectors.write(),
                                     outputs.singular_values.write(), matrix.read(), extent, requested);
  task.debug_name("svd_left");
  async::schedule(std::move(task));
  return outputs;
}

template <KernelBackendSelector BackendSelector, uni20::MutableRankedTensorView<2> MatrixTensor>
  requires uni20::OwningTensor<MatrixTensor>
[[nodiscard]] auto schedule_consuming_svd_left(BackendSelector selector, async::Async<MatrixTensor>& matrix,
                                               SvdVectorExtent extent, std::optional<Precision> requested = {})
{
  using result_type = consuming_svd_left_result_t<MatrixTensor>;
  async_svd_left_result_t<result_type> outputs;
  outputs.left_singular_vectors.debug_name("svd_left.left_singular_vectors");
  outputs.singular_values.debug_name("svd_left.singular_values");
  auto task = co_consuming_svd_left(std::move(selector), outputs.left_singular_vectors.write(),
                                    outputs.singular_values.write(), matrix.write(), extent, requested);
  task.debug_name("svd_left");
  async::schedule(std::move(task));
  return outputs;
}

template <KernelBackendSelector BackendSelector, uni20::RankedTensorView<2> MatrixTensor>
[[nodiscard]] auto schedule_preserving_svd_right(BackendSelector selector, async::Async<MatrixTensor> const& matrix,
                                                 SvdVectorExtent extent, std::optional<Precision> requested = {})
{
  using result_type = preserving_svd_right_result_t<MatrixTensor>;
  async_svd_right_result_t<result_type> outputs;
  outputs.singular_values.debug_name("svd_right.singular_values");
  outputs.right_singular_vectors_adjoint.debug_name("svd_right.right_singular_vectors_adjoint");
  auto task = co_preserving_svd_right(std::move(selector), outputs.singular_values.write(),
                                      outputs.right_singular_vectors_adjoint.write(), matrix.read(), extent, requested);
  task.debug_name("svd_right");
  async::schedule(std::move(task));
  return outputs;
}

template <KernelBackendSelector BackendSelector, uni20::MutableRankedTensorView<2> MatrixTensor>
  requires uni20::OwningTensor<MatrixTensor>
[[nodiscard]] auto schedule_consuming_svd_right(BackendSelector selector, async::Async<MatrixTensor>& matrix,
                                                SvdVectorExtent extent, std::optional<Precision> requested = {})
{
  using result_type = consuming_svd_right_result_t<MatrixTensor>;
  async_svd_right_result_t<result_type> outputs;
  outputs.singular_values.debug_name("svd_right.singular_values");
  outputs.right_singular_vectors_adjoint.debug_name("svd_right.right_singular_vectors_adjoint");
  auto task = co_consuming_svd_right(std::move(selector), outputs.singular_values.write(),
                                     outputs.right_singular_vectors_adjoint.write(), matrix.write(), extent, requested);
  task.debug_name("svd_right");
  async::schedule(std::move(task));
  return outputs;
}

template <KernelBackendSelector BackendSelector, uni20::RankedTensorView<2> MatrixTensor>
[[nodiscard]] auto schedule_preserving_svd(BackendSelector selector, async::Async<MatrixTensor> const& matrix,
                                           SvdOptions options, std::optional<Precision> requested = {})
{
  using result_type = preserving_svd_result_t<MatrixTensor>;
  async_svd_result_t<result_type> outputs;
  outputs.left_singular_vectors.debug_name("svd.left_singular_vectors");
  outputs.singular_values.debug_name("svd.singular_values");
  outputs.right_singular_vectors_adjoint.debug_name("svd.right_singular_vectors_adjoint");

  auto task =
      co_preserving_svd(std::move(selector), outputs.left_singular_vectors.write(), outputs.singular_values.write(),
                        outputs.right_singular_vectors_adjoint.write(), matrix.read(), options, requested);
  task.debug_name("svd");
  async::schedule(std::move(task));
  return outputs;
}

template <KernelBackendSelector BackendSelector, uni20::MutableRankedTensorView<2> MatrixTensor>
  requires uni20::OwningTensor<MatrixTensor>
[[nodiscard]] auto schedule_consuming_svd(BackendSelector selector, async::Async<MatrixTensor>& matrix,
                                          SvdOptions options, std::optional<Precision> requested = {})
{
  using result_type = consuming_svd_result_t<MatrixTensor>;
  async_svd_result_t<result_type> outputs;
  outputs.left_singular_vectors.debug_name("svd.left_singular_vectors");
  outputs.singular_values.debug_name("svd.singular_values");
  outputs.right_singular_vectors_adjoint.debug_name("svd.right_singular_vectors_adjoint");

  auto task =
      co_consuming_svd(std::move(selector), outputs.left_singular_vectors.write(), outputs.singular_values.write(),
                       outputs.right_singular_vectors_adjoint.write(), matrix.write(), options, requested);
  task.debug_name("svd");
  async::schedule(std::move(task));
  return outputs;
}
} // namespace detail

/// \brief Schedule preserving exact singular values through an explicit selector.
template <KernelBackendSelector BackendSelector, uni20::RankedTensorView<2> MatrixTensor>
[[nodiscard]] auto singular_values(BackendSelector selector, async::Async<MatrixTensor> const& matrix,
                                   std::optional<Precision> requested = {})
{
  return detail::schedule_preserving_singular_values(std::move(selector), matrix, requested);
}

/// \brief Schedule preserving exact singular values using the static Tensor selector.
template <uni20::RankedTensorView<2> MatrixTensor>
[[nodiscard]] auto singular_values(async::Async<MatrixTensor> const& matrix, std::optional<Precision> requested = {})
{
  auto selector = detail::select_preserving_singular_values_backend<MatrixTensor>();
  return detail::schedule_preserving_singular_values(std::move(selector), matrix, requested);
}

/// \brief Schedule consuming exact singular values through an explicit selector.
template <KernelBackendSelector BackendSelector, class MatrixTensor>
  requires uni20::OwningTensor<MatrixTensor> && uni20::MutableRankedTensorView<MatrixTensor, 2>
[[nodiscard]] auto singular_values(BackendSelector selector, async::Async<MatrixTensor>&& matrix,
                                   std::optional<Precision> requested = {})
{
  return detail::schedule_consuming_singular_values(std::move(selector), matrix, requested);
}

/// \brief Schedule consuming exact singular values using the static Tensor selector.
template <class MatrixTensor>
  requires uni20::OwningTensor<MatrixTensor> && uni20::MutableRankedTensorView<MatrixTensor, 2>
[[nodiscard]] auto singular_values(async::Async<MatrixTensor>&& matrix, std::optional<Precision> requested = {})
{
  using result_type = detail::consuming_singular_values_result_t<MatrixTensor>;
  auto selector = detail::select_async_consuming_singular_values_backend<result_type, MatrixTensor>();
  return detail::schedule_consuming_singular_values(std::move(selector), matrix, requested);
}

/// \brief Schedule preserving left singular vectors through an explicit selector.
template <KernelBackendSelector BackendSelector, uni20::RankedTensorView<2> MatrixTensor>
[[nodiscard]] auto svd_left(BackendSelector selector, async::Async<MatrixTensor> const& matrix,
                            SvdVectorExtent extent = SvdVectorExtent::Reduced, std::optional<Precision> requested = {})
{
  return detail::schedule_preserving_svd_left(std::move(selector), matrix, extent, requested);
}

/// \brief Schedule preserving left singular vectors using the static Tensor selector.
template <uni20::RankedTensorView<2> MatrixTensor>
[[nodiscard]] auto svd_left(async::Async<MatrixTensor> const& matrix, SvdVectorExtent extent = SvdVectorExtent::Reduced,
                            std::optional<Precision> requested = {})
{
  using result_type = detail::preserving_svd_left_result_t<MatrixTensor>;
  auto selector = detail::select_svd_left_backend<typename result_type::left_singular_vector_tensor_type>(extent);
  return detail::schedule_preserving_svd_left(std::move(selector), matrix, extent, requested);
}

/// \brief Schedule consuming left singular vectors through an explicit selector.
template <KernelBackendSelector BackendSelector, class MatrixTensor>
  requires uni20::OwningTensor<MatrixTensor> && uni20::MutableRankedTensorView<MatrixTensor, 2>
[[nodiscard]] auto svd_left(BackendSelector selector, async::Async<MatrixTensor>&& matrix,
                            SvdVectorExtent extent = SvdVectorExtent::Reduced, std::optional<Precision> requested = {})
{
  return detail::schedule_consuming_svd_left(std::move(selector), matrix, extent, requested);
}

/// \brief Schedule consuming left singular vectors using the static Tensor selector.
template <class MatrixTensor>
  requires uni20::OwningTensor<MatrixTensor> && uni20::MutableRankedTensorView<MatrixTensor, 2>
[[nodiscard]] auto svd_left(async::Async<MatrixTensor>&& matrix, SvdVectorExtent extent = SvdVectorExtent::Reduced,
                            std::optional<Precision> requested = {})
{
  using result_type = detail::consuming_svd_left_result_t<MatrixTensor>;
  auto selector = detail::select_async_consuming_svd_left_backend<result_type, MatrixTensor>(extent);
  return detail::schedule_consuming_svd_left(std::move(selector), matrix, extent, requested);
}

/// \brief Schedule preserving right singular vectors through an explicit selector.
template <KernelBackendSelector BackendSelector, uni20::RankedTensorView<2> MatrixTensor>
[[nodiscard]] auto svd_right(BackendSelector selector, async::Async<MatrixTensor> const& matrix,
                             SvdVectorExtent extent = SvdVectorExtent::Reduced, std::optional<Precision> requested = {})
{
  return detail::schedule_preserving_svd_right(std::move(selector), matrix, extent, requested);
}

/// \brief Schedule preserving right singular vectors using the static Tensor selector.
template <uni20::RankedTensorView<2> MatrixTensor>
[[nodiscard]] auto svd_right(async::Async<MatrixTensor> const& matrix,
                             SvdVectorExtent extent = SvdVectorExtent::Reduced, std::optional<Precision> requested = {})
{
  using result_type = detail::preserving_svd_right_result_t<MatrixTensor>;
  auto selector =
      detail::select_svd_right_backend<typename result_type::right_singular_vector_adjoint_tensor_type>(extent);
  return detail::schedule_preserving_svd_right(std::move(selector), matrix, extent, requested);
}

/// \brief Schedule consuming right singular vectors through an explicit selector.
template <KernelBackendSelector BackendSelector, class MatrixTensor>
  requires uni20::OwningTensor<MatrixTensor> && uni20::MutableRankedTensorView<MatrixTensor, 2>
[[nodiscard]] auto svd_right(BackendSelector selector, async::Async<MatrixTensor>&& matrix,
                             SvdVectorExtent extent = SvdVectorExtent::Reduced, std::optional<Precision> requested = {})
{
  return detail::schedule_consuming_svd_right(std::move(selector), matrix, extent, requested);
}

/// \brief Schedule consuming right singular vectors using the static Tensor selector.
template <class MatrixTensor>
  requires uni20::OwningTensor<MatrixTensor> && uni20::MutableRankedTensorView<MatrixTensor, 2>
[[nodiscard]] auto svd_right(async::Async<MatrixTensor>&& matrix, SvdVectorExtent extent = SvdVectorExtent::Reduced,
                             std::optional<Precision> requested = {})
{
  using result_type = detail::consuming_svd_right_result_t<MatrixTensor>;
  auto selector = detail::select_async_consuming_svd_right_backend<result_type, MatrixTensor>(extent);
  return detail::schedule_consuming_svd_right(std::move(selector), matrix, extent, requested);
}

/// \brief Schedule a preserving exact SVD through an explicit selector.
/// \details The returned `U`, `s`, and `Vh` handles have independent output
///          epochs and may be passed directly to subsequent async operations.
///          All three receive any unhandled task failure.
template <KernelBackendSelector BackendSelector, uni20::RankedTensorView<2> MatrixTensor>
[[nodiscard]] auto svd(BackendSelector selector, async::Async<MatrixTensor> const& matrix, SvdOptions options = {},
                       std::optional<Precision> requested = {})
{
  return detail::schedule_preserving_svd(std::move(selector), matrix, options, requested);
}

/// \brief Schedule a preserving exact SVD using the static Tensor selector.
/// \details Structured binding yields three independent `Async<Tensor>`
///          values: `auto [u, s, vh] = svd(matrix);`.
template <uni20::RankedTensorView<2> MatrixTensor>
[[nodiscard]] auto svd(async::Async<MatrixTensor> const& matrix, SvdOptions options = {},
                       std::optional<Precision> requested = {})
{
  using result_type = detail::preserving_svd_result_t<MatrixTensor>;
  auto selector = detail::select_svd_backend<typename result_type::left_singular_vector_tensor_type>(options);
  return detail::schedule_preserving_svd(std::move(selector), matrix, options, requested);
}

/// \brief Schedule a consuming exact SVD through an explicit selector.
template <KernelBackendSelector BackendSelector, class MatrixTensor>
  requires uni20::OwningTensor<MatrixTensor> && uni20::MutableRankedTensorView<MatrixTensor, 2>
[[nodiscard]] auto svd(BackendSelector selector, async::Async<MatrixTensor>&& matrix, SvdOptions options = {},
                       std::optional<Precision> requested = {})
{
  return detail::schedule_consuming_svd(std::move(selector), matrix, options, requested);
}

/// \brief Schedule a consuming exact SVD using the static Tensor selector.
/// \details The stored owning matrix is taken from its epoch. Compatible
///          reduced factors may adopt that allocation, and the input timeline
///          no longer contains a readable matrix on success.
template <class MatrixTensor>
  requires uni20::OwningTensor<MatrixTensor> && uni20::MutableRankedTensorView<MatrixTensor, 2>
[[nodiscard]] auto svd(async::Async<MatrixTensor>&& matrix, SvdOptions options = {},
                       std::optional<Precision> requested = {})
{
  using result_type = detail::consuming_svd_result_t<MatrixTensor>;
  auto selector = detail::select_async_consuming_svd_backend<result_type, MatrixTensor>(options);
  return detail::schedule_consuming_svd(std::move(selector), matrix, options, requested);
}

/// \brief Compute SVD at explicit working precision with optional output settings.
template <RankedTensorView<2> Matrix>
[[nodiscard]] auto svd(async::Async<Matrix> const& matrix, Precision p, SvdOptions options = {})
{
  return uni20::linalg::svd(matrix, options, std::optional<Precision>{p});
}

/// \brief Compute SVD at explicit working precision with optional output settings.
template <RankedTensorView<2> Matrix>
[[nodiscard]] auto svd(async::Async<Matrix>&& matrix, Precision p, SvdOptions options = {})
{
  return uni20::linalg::svd(std::move(matrix), options, std::optional<Precision>{p});
}

/// \brief Compute SVD at explicit working precision with optional output settings.
template <KernelBackendSelector Selector, RankedTensorView<2> Matrix>
[[nodiscard]] auto svd(Selector&& selector, async::Async<Matrix> const& matrix, Precision p, SvdOptions options = {})
{
  return uni20::linalg::svd(std::forward<Selector>(selector), matrix, options, std::optional<Precision>{p});
}

/// \brief Compute SVD at explicit working precision with optional output settings.
template <KernelBackendSelector Selector, RankedTensorView<2> Matrix>
[[nodiscard]] auto svd(Selector&& selector, async::Async<Matrix>&& matrix, Precision p, SvdOptions options = {})
{
  return uni20::linalg::svd(std::forward<Selector>(selector), std::move(matrix), options, std::optional<Precision>{p});
}

/// \brief Compute left SVD factors at explicit working precision with optional output settings.
template <RankedTensorView<2> Matrix>
[[nodiscard]] auto svd_left(async::Async<Matrix> const& matrix, Precision p,
                            SvdVectorExtent extent = SvdVectorExtent::Reduced)
{
  return uni20::linalg::svd_left(matrix, extent, std::optional<Precision>{p});
}

/// \brief Compute left SVD factors at explicit working precision with optional output settings.
template <RankedTensorView<2> Matrix>
[[nodiscard]] auto svd_left(async::Async<Matrix>&& matrix, Precision p,
                            SvdVectorExtent extent = SvdVectorExtent::Reduced)
{
  return uni20::linalg::svd_left(std::move(matrix), extent, std::optional<Precision>{p});
}

/// \brief Compute left SVD factors at explicit working precision with optional output settings.
template <KernelBackendSelector Selector, RankedTensorView<2> Matrix>
[[nodiscard]] auto svd_left(Selector&& selector, async::Async<Matrix> const& matrix, Precision p,
                            SvdVectorExtent extent = SvdVectorExtent::Reduced)
{
  return uni20::linalg::svd_left(std::forward<Selector>(selector), matrix, extent, std::optional<Precision>{p});
}

/// \brief Compute left SVD factors at explicit working precision with optional output settings.
template <KernelBackendSelector Selector, RankedTensorView<2> Matrix>
[[nodiscard]] auto svd_left(Selector&& selector, async::Async<Matrix>&& matrix, Precision p,
                            SvdVectorExtent extent = SvdVectorExtent::Reduced)
{
  return uni20::linalg::svd_left(std::forward<Selector>(selector), std::move(matrix), extent,
                                 std::optional<Precision>{p});
}

/// \brief Compute right SVD factors at explicit working precision with optional output settings.
template <RankedTensorView<2> Matrix>
[[nodiscard]] auto svd_right(async::Async<Matrix> const& matrix, Precision p,
                             SvdVectorExtent extent = SvdVectorExtent::Reduced)
{
  return uni20::linalg::svd_right(matrix, extent, std::optional<Precision>{p});
}

/// \brief Compute right SVD factors at explicit working precision with optional output settings.
template <RankedTensorView<2> Matrix>
[[nodiscard]] auto svd_right(async::Async<Matrix>&& matrix, Precision p,
                             SvdVectorExtent extent = SvdVectorExtent::Reduced)
{
  return uni20::linalg::svd_right(std::move(matrix), extent, std::optional<Precision>{p});
}

/// \brief Compute right SVD factors at explicit working precision with optional output settings.
template <KernelBackendSelector Selector, RankedTensorView<2> Matrix>
[[nodiscard]] auto svd_right(Selector&& selector, async::Async<Matrix> const& matrix, Precision p,
                             SvdVectorExtent extent = SvdVectorExtent::Reduced)
{
  return uni20::linalg::svd_right(std::forward<Selector>(selector), matrix, extent, std::optional<Precision>{p});
}

/// \brief Compute right SVD factors at explicit working precision with optional output settings.
template <KernelBackendSelector Selector, RankedTensorView<2> Matrix>
[[nodiscard]] auto svd_right(Selector&& selector, async::Async<Matrix>&& matrix, Precision p,
                             SvdVectorExtent extent = SvdVectorExtent::Reduced)
{
  return uni20::linalg::svd_right(std::forward<Selector>(selector), std::move(matrix), extent,
                                  std::optional<Precision>{p});
}

} // namespace uni20::linalg
