#pragma once
#include <uni20/linalg/backends/cuda/matrix_set.hpp>
#include <uni20/linalg/backends/cuda/reference_task.hpp>
namespace uni20::linalg
{
template <class M, class S>
auto try_make_kernel_task(CudaReferenceBackend, matrix_set_op const& op, M& m, S diag, S off)
{
  using namespace detail::cuda_reference;
  return reference_task(prepare_matrix_set(m, diag, off, op.region));
}
} // namespace uni20::linalg
