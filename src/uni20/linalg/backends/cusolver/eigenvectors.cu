#include "eigenvectors.hpp"
#include <cstddef>
#include <uni20/backend/cuda/cuda_error.hpp>

namespace uni20::linalg::detail::cusolver_backend
{
// Xgeev packs the real and imaginary vector components in adjacent columns.
// Rescaling the eigenvalues can leave +0 and -0 as the only evidence of the pair.
template <class R> __device__ bool is_packed_pair(R const* w)
{
  return !signbit(w[1]) && signbit(w[3]) && w[0] == w[2] && w[1] == -w[3];
}

template <class R> __global__ void unpack_columns(R* out, int ld, R const* packed, R const* values, int n)
{
  std::size_t const j = blockIdx.x;
  auto const* w = values + 2 * j;
  bool const conjugated = j > 0 && is_packed_pair(w - 2);
  bool const paired = conjugated || (j + 1 < static_cast<std::size_t>(n) && is_packed_pair(w));
  auto const re_col = conjugated ? j - 1 : j;
  for (std::size_t i = threadIdx.x; i < static_cast<std::size_t>(n); i += blockDim.x)
  {
    auto const k = 2 * (j * ld + i);
    out[k] = packed[re_col * n + i];
    R const im = paired ? packed[(re_col + 1) * n + i] : R{};
    out[k + 1] = conjugated ? -im : im;
  }
}

template <class R>
void unpack_real_eigenvectors(R* vectors, int ld, R const* packed, R const* values, int n, cudaStream_t stream,
                              int device)
{
  unpack_columns<<<n, 128, 0, stream>>>(vectors, ld, packed, values, n);
  cuda::check(cudaGetLastError(), "unpack cuSOLVER real eigenvectors", device);
}
template void unpack_real_eigenvectors(float*, int, float const*, float const*, int, cudaStream_t, int);
template void unpack_real_eigenvectors(double*, int, double const*, double const*, int, cudaStream_t, int);
} // namespace uni20::linalg::detail::cusolver_backend
