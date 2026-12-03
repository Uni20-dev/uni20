#include "elementwise_kernel.cuh"
#include "gemm_kernel.hpp"

#include <algorithm>
#include <type_traits>
#include <uni20/core/scalar_traits.hpp>
#include <uni20/storage/cuda_accessor.hpp>

namespace uni20::linalg::detail::cuda_reference
{
namespace
{
template <class S> __device__ auto load_gemm_value(S const* data, std::ptrdiff_t index, bool conjugate)
{
  auto value = cuda::CudaPointerAccessor<S const>{}.access(data, index);
  if constexpr (is_complex_v<S>)
  {
    static_assert(std::is_same_v<decltype(value), ::cuda::std::complex<make_real_t<S>>>);
    if (conjugate) return cuda::CudaConjugate{}(value);
  }
  return value;
}

template <class S, class V>
__global__ void gemm_kernel(GemmLayout g, S* out, V alpha, S const* lhs, S const* rhs, V beta, bool read_output)
{
  ElementwiseOperand output{out, cuda::CudaPointerAccessor<S>{}};
  auto const count = g.rows * g.columns;
  auto const step = static_cast<std::ptrdiff_t>(blockDim.x) * gridDim.x;
  for (std::ptrdiff_t index = blockIdx.x * blockDim.x + threadIdx.x; index < count; index += step)
  {
    auto const i = index % g.rows, j = index / g.rows;
    V sum{};
    for (std::ptrdiff_t k = 0; k < g.inner; ++k)
      sum += load_gemm_value(lhs, g.lhs(i, k), g.conjugate_lhs) * load_gemm_value(rhs, g.rhs(k, j), g.conjugate_rhs);
    auto const offset = g.out(i, j);
    auto value = alpha * sum;
    if (read_output) value += beta * output.load(offset);
    output.access(offset) = value;
  }
}
} // namespace

template <class S>
void enqueue_gemm(GemmLayout layout, S* output, S alpha, S const* lhs, S const* rhs, S beta, cudaStream_t stream,
                  int device)
{
  constexpr unsigned threads = 256;
  auto blocks =
      static_cast<unsigned>(std::min<std::ptrdiff_t>(1 + (layout.rows * layout.columns - 1) / threads, 65535));
  gemm_kernel<<<blocks, threads, 0, stream>>>(layout, output, to_cuda_execution_value(alpha), lhs, rhs,
                                              to_cuda_execution_value(beta), beta != S{});
  cuda::check(cudaGetLastError(), "launch CUDA reference GEMM", device);
}

#define UNI20_INSTANTIATE_GEMM(S)                                                                                      \
  template void enqueue_gemm(GemmLayout, S*, S, S const*, S const*, S, cudaStream_t, int)
UNI20_INSTANTIATE_GEMM(float);
UNI20_INSTANTIATE_GEMM(double);
UNI20_INSTANTIATE_GEMM(cfloat);
UNI20_INSTANTIATE_GEMM(cdouble);
#undef UNI20_INSTANTIATE_GEMM
} // namespace uni20::linalg::detail::cuda_reference
