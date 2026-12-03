#include "elementwise_kernel.cuh"
#include "matrix_kernels.hpp"
#include <bit>

namespace uni20::linalg::detail::cuda_reference
{
namespace
{
template <std::size_t N> struct Bytes
{
    unsigned char data[N];
};
template <std::size_t N>
__global__ void set_kernel(MatrixLayout m, unsigned char* out, Bytes<N> diagonal, Bytes<N> off, MatrixRegion region)
{
  auto step = static_cast<std::ptrdiff_t>(gridDim.x) * blockDim.x;
  for (std::ptrdiff_t i = blockIdx.x * blockDim.x + threadIdx.x; i < m.rows * m.columns; i += step)
  {
    auto row = i % m.rows, col = i / m.rows;
    if ((region == MatrixRegion::Upper && row > col) || (region == MatrixRegion::Lower && row < col)) continue;
    auto const& value = row == col ? diagonal : off;
    auto* dest = out + m.strides(row, col) * N;
    for (std::size_t byte = 0; byte < N; ++byte)
      dest[byte] = value.data[byte];
  }
}
template <class S, class F>
__global__ void columns_kernel(MatrixLayout m, S* out, F const* factors, std::ptrdiff_t origin, std::ptrdiff_t stride)
{
  ElementwiseOperand dest{out, cuda::CudaPointerAccessor<S>{}};
  auto step = static_cast<std::ptrdiff_t>(gridDim.x) * blockDim.x;
  for (std::ptrdiff_t i = blockIdx.x * blockDim.x + threadIdx.x; i < m.rows * m.columns; i += step)
  {
    auto col = i / m.rows, off = m.strides(i % m.rows, col);
    auto factor = cuda::CudaPointerAccessor<F const>{}.access(factors, origin + col * stride);
    dest.access(off) = dest.load(off) * factor;
  }
}
unsigned matrix_blocks(MatrixLayout m)
{
  return static_cast<unsigned>(std::min<std::ptrdiff_t>(1 + (m.rows * m.columns - 1) / 256, 65535));
}
} // namespace
template <class S>
void enqueue_matrix_set(MatrixLayout m, S* out, S diagonal, S off, MatrixRegion region, cudaStream_t stream, int device)
{
  using B = Bytes<sizeof(S)>;
  set_kernel<<<matrix_blocks(m), 256, 0, stream>>>(m, reinterpret_cast<unsigned char*>(out), std::bit_cast<B>(diagonal),
                                                   std::bit_cast<B>(off), region);
  cuda::check(cudaGetLastError(), "launch CUDA matrix set", device);
}
template <class S, class F>
void enqueue_scale_columns(MatrixLayout m, S* out, F const* factors, std::ptrdiff_t origin, std::ptrdiff_t stride,
                           cudaStream_t stream, int device)
{
  columns_kernel<<<matrix_blocks(m), 256, 0, stream>>>(m, out, factors, origin, stride);
  cuda::check(cudaGetLastError(), "launch CUDA column scaling", device);
}
#define UNI20_MATRIX(S)                                                                                                \
  template void enqueue_matrix_set(MatrixLayout, S*, S, S, MatrixRegion, cudaStream_t, int);                           \
  template void enqueue_scale_columns(MatrixLayout, S*, S const*, std::ptrdiff_t, std::ptrdiff_t, cudaStream_t, int)
UNI20_MATRIX(float);
UNI20_MATRIX(double);
UNI20_MATRIX(cfloat);
UNI20_MATRIX(cdouble);
#undef UNI20_MATRIX
template void enqueue_scale_columns(MatrixLayout, cfloat*, float const*, std::ptrdiff_t, std::ptrdiff_t, cudaStream_t,
                                    int);
template void enqueue_scale_columns(MatrixLayout, cdouble*, double const*, std::ptrdiff_t, std::ptrdiff_t, cudaStream_t,
                                    int);
} // namespace uni20::linalg::detail::cuda_reference
