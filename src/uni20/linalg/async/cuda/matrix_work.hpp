#pragma once

#include <uni20/linalg/async/detail/cuda_output.hpp>
#include <uni20/linalg/async/dispatch.hpp>
#include <uni20/linalg/backends/cuda/copy_task.hpp>
#include <uni20/tensor/copy.hpp>

namespace uni20::linalg::detail
{
// Provision an independent provider matrix on the input's device, then copy through the tensor's selector.
template <class Work, class Matrix>
async::AsyncTask co_copy_cuda_matrix(async::shared_storage<Work>& work, Matrix const& matrix)
{
  auto input = mdspec_of(matrix);
  auto& resources = input.data_descriptor().buffer().resources();
  auto extents = convert_tensor_extents<tensor_extents_t<Work>>(matrix.extents());
  co_await uni20::detail::co_allocate_cuda_output(work, extents, resources);
  if (!uni20::detail::has_zero_extent(extents))
  {
    auto output = mdspec_of(*work);
    co_await co_dispatch_kernel(select_backend(copy_op{}, *work, matrix), copy_op{}, output, input);
  }
}
} // namespace uni20::linalg::detail
