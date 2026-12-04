#pragma once

#include <uni20/linalg/backends/cuda/matrix_set.hpp>

namespace uni20::linalg
{
/// \brief Complete the singular-vector bases of a CUDA matrix with a zero extent.
template <RankedMdspecLike<1> V, RankedMdspecLike<2> L, RankedMdspecLike<2> R, RankedMdspecLike<2> A>
consteval auto kernel_accepts_types(CudaReferenceBackend, svd_op, V&, L&, R&, A&)
{
  using namespace detail::cuda_reference;
  using S = typename A::value_type;
  if constexpr (supports_elementwise_arithmetic<S> && AffineInput<A, S, 2> && is_raw_mutable_cuda_mdspec<A> &&
                AffineInput<V, make_real_t<S>, 1> && is_raw_mutable_cuda_mdspec<V> && AffineInput<L, S, 2> &&
                is_raw_mutable_cuda_mdspec<L> && AffineInput<R, S, 2> && is_raw_mutable_cuda_mdspec<R>)
    return kernel_types_maybe;
  else
    return kernel_types_no;
}

template <class V, class L, class R, class A>
KernelAttempt try_kernel(CudaReferenceBackend backend, svd_op op, V& s, L& u, R& vh, A& a)
{
  using S = typename A::value_type;
  auto m = a.extent(0), n = a.extent(1);
  if (m && n) return KernelAttempt::unsupported_shape;
  if (op.overwrite != SvdOverwrite::None) return KernelAttempt::unsupported_instance;
  auto left_cols = op.left == SvdVectorExtent::Full ? m : 0;
  auto right_rows = op.right == SvdVectorExtent::Full ? n : 0;
  if (s.extent(0) != 0 || u.extent(0) != m || u.extent(1) != left_cols || vh.extent(0) != right_rows ||
      vh.extent(1) != n)
    return KernelAttempt::unsupported_shape;
  // At most one full basis can be nonempty. Its identity is independent of A.
  if (left_cols) return try_kernel(backend, matrix_set_op{MatrixRegion::All}, u, S{1}, S{});
  if (right_rows) return try_kernel(backend, matrix_set_op{MatrixRegion::All}, vh, S{1}, S{});
  return KernelAttempt::success;
}
} // namespace uni20::linalg
