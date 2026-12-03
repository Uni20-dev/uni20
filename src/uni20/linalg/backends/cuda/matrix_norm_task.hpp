#pragma once
#include <uni20/linalg/backends/cuda/matrix_norm.hpp>
#include <uni20/linalg/backends/cuda/reference_task.hpp>
namespace uni20::linalg
{
template <class O, class M> auto try_make_kernel_task(CudaReferenceBackend, matrix_norm_op const& op, O& out, M& m)
{
  using namespace detail::cuda_reference;
  return reference_task(prepare_matrix_norm(out, m, op.kind));
}
} // namespace uni20::linalg
