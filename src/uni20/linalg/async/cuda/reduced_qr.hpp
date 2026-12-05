#pragma once

#include <uni20/linalg/async/cuda/matrix_work.hpp>
#include <uni20/linalg/decomposition_precision.hpp>

#include <algorithm>

namespace uni20::linalg::detail
{
template <class Factor, class Matrix>
concept CudaQrOperands =
    uni20::detail::StreamAllocatableCudaTensor<Factor> && cuda::BufferMdspec<tensor_mdspec_t<Matrix>>;

// Both factorizations of an m-by-n input return an m-by-k and a k-by-n factor.
template <class Selector, class Op, class First, class Second, class Matrix>
async::AsyncTask co_cuda_reduced_qr(Selector const& selector, Op op, async::shared_storage<First>& first,
                                    async::shared_storage<Second>& second, Matrix& matrix,
                                    std::optional<Precision> requested)
{
  auto const p = decomposition_precision(matrix, requested);
  auto const rows = matrix.extent(0), cols = matrix.extent(1), k = std::min(rows, cols);
  auto& resources = mdspec_of(matrix).data_descriptor().buffer().resources();
  co_await uni20::detail::co_allocate_cuda_output(first, tensor_extents_t<First>{rows, k}, resources);
  co_await uni20::detail::co_allocate_cuda_output(second, tensor_extents_t<Second>{k, cols}, resources);

  auto left = mdspec_of(*first);
  auto right = mdspec_of(*second);
  using Work = uni20::detail::materialized_tensor_t<ColumnMajor, Matrix>;
  // Only the consuming wrapper passes a mutable canonical workspace.
  if constexpr (std::same_as<Matrix, Work>)
  {
    auto input = mdspec_of(matrix);
    co_await co_dispatch_kernel(selector, op, left, right, input);
  }
  else
  {
    auto work = async::make_unconstructed_shared_storage<Work>();
    co_await co_copy_cuda_matrix(work, matrix);
    auto input = mdspec_of(*work);
    co_await co_dispatch_kernel(selector, op, left, right, input);
  }
  uni20::detail::record_output_precision(*first, p);
  uni20::detail::record_output_precision(*second, p);
}
} // namespace uni20::linalg::detail
