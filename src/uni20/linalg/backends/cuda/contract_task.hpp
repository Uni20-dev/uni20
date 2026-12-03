#pragma once
#include <uni20/linalg/backends/cuda/contract.hpp>
#include <uni20/linalg/backends/cuda/reference_task.hpp>

namespace uni20::linalg
{
template <std::size_t L, std::size_t R, std::size_t K, class C, class S, class A, class B>
auto try_make_kernel_task(CudaReferenceBackend, contract_op<L, R, K> const& op, C& c, S alpha, A& a, B& b, S beta)
{
  using namespace detail::cuda_reference;
  return reference_task(prepare_contraction(c, alpha, a, b, beta, op.axes));
}
template <class C, class S, class A, class B>
auto try_make_kernel_task(CudaReferenceBackend, gemv_op, C& c, S alpha, A& a, B& b, S beta)
{
  using namespace detail::cuda_reference;
  return reference_task(prepare_contraction(c, alpha, a, b, beta, gemv_axes));
}
} // namespace uni20::linalg
