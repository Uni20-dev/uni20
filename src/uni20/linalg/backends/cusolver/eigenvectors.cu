#include "eigenvectors.hpp"
#include <cstddef>
#include <uni20/backend/cuda/cuda_error.hpp>

namespace uni20::linalg::detail::cusolver_backend
{
template <class R> __global__ void unpack_columns(R* out, int ld, R const* packed, R const* values, int n)
{
  std::size_t const j = blockIdx.x;
  auto const im = values[2 * j + 1];
  auto const re_col = im < 0 ? j - 1 : j;
  for (std::size_t i = threadIdx.x; i < static_cast<std::size_t>(n); i += blockDim.x)
  {
    auto const k = 2 * (j * ld + i);
    out[k] = packed[re_col * n + i];
    out[k + 1] = im == 0 ? R{} : (im < 0 ? -packed[(re_col + 1) * n + i] : packed[(re_col + 1) * n + i]);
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
