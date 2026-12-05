#include "coordinate_transform.hpp"
#include "elementwise_kernel.cuh"

namespace uni20::linalg::detail::cuda_reference
{
template <class S, class F, class I, std::size_t N>
void enqueue_coordinate_transform(S* output, std::array<S const*, N> const& inputs, F function,
                                  MatrixCoordinatePlan<I, 1 + N> const& plan, cudaStream_t stream, int device)
{
  static_assert(std::is_trivially_copyable_v<decltype(plan.extents)>);
  static_assert(std::is_trivially_copyable_v<MatrixCoordinatePlan<I, 1 + N>>);
  [&]<std::size_t... K>(std::index_sequence<K...>) {
    launch_elementwise_kernel<false>(plan, function, ElementwiseOperand{output, cuda::CudaPointerAccessor<S>{}}, stream,
                                     device, "launch CUDA coordinate transform",
                                     ElementwiseOperand{inputs[K], cuda::CudaPointerAccessor<S const>{}}...);
  }(std::make_index_sequence<N>{});
}
#define UNI20_COORDINATE_OP(S, F, N, I)                                                                                \
  template void enqueue_coordinate_transform(S*, std::array<S const*, N> const&, F,                                    \
                                             MatrixCoordinatePlan<I, 1 + N> const&, cudaStream_t, int)
#define UNI20_COORDINATE_WIDTHS(S, F, N)                                                                               \
  UNI20_COORDINATE_OP(S, F, N, std::int32_t);                                                                          \
  UNI20_COORDINATE_OP(S, F, N, std::int64_t)
#define UNI20_COORDINATE_SCALARS(F, N)                                                                                 \
  UNI20_COORDINATE_WIDTHS(float, F, N);                                                                                \
  UNI20_COORDINATE_WIDTHS(double, F, N);                                                                               \
  UNI20_COORDINATE_WIDTHS(cfloat, F, N);                                                                               \
  UNI20_COORDINATE_WIDTHS(cdouble, F, N)
UNI20_COORDINATE_SCALARS(negate, 1);
UNI20_COORDINATE_SCALARS(square, 1);
UNI20_COORDINATE_SCALARS(reciprocal, 1);
UNI20_COORDINATE_SCALARS(add, 2);
UNI20_COORDINATE_SCALARS(subtract, 2);
UNI20_COORDINATE_SCALARS(multiply, 2);
UNI20_COORDINATE_SCALARS(divide, 2);
#undef UNI20_COORDINATE_SCALARS
#undef UNI20_COORDINATE_WIDTHS
#undef UNI20_COORDINATE_OP
} // namespace uni20::linalg::detail::cuda_reference
