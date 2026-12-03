#include "gemm_batch_pointers.hpp"
#include <cuComplex.h>
#include <uni20/backend/cuda/cuda_error.hpp>

namespace uni20::cublas::detail
{
template <class T>
__global__ void batch_pointers(T const** lhs, T const** rhs, T** output, T const* a, std::size_t stride_a, T const* b,
                               std::size_t stride_b, T* c, std::size_t stride_c, int count)
{
  std::size_t const i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < static_cast<std::size_t>(count))
  {
    lhs[i] = a + i * stride_a;
    rhs[i] = b + i * stride_b;
    output[i] = c + i * stride_c;
  }
}

template <class T>
void fill_batch_pointers(T const** lhs, T const** rhs, T** output, T const* a, std::size_t stride_a, T const* b,
                         std::size_t stride_b, T* c, std::size_t stride_c, int count, cudaStream_t stream, int device)
{
  constexpr unsigned threads = 64;
  batch_pointers<<<(static_cast<unsigned>(count) + threads - 1) / threads, threads, 0, stream>>>(
      lhs, rhs, output, a, stride_a, b, stride_b, c, stride_c, count);
  cuda::check(cudaGetLastError(), "fill cuBLAS batch pointers", device);
}

#define INSTANTIATE(T)                                                                                                 \
  template void fill_batch_pointers(T const**, T const**, T**, T const*, std::size_t, T const*, std::size_t, T*,       \
                                    std::size_t, int, cudaStream_t, int)
INSTANTIATE(float);
INSTANTIATE(double);
INSTANTIATE(cuComplex);
INSTANTIATE(cuDoubleComplex);
#undef INSTANTIATE
} // namespace uni20::cublas::detail
