#include "qr_upper.hpp"
#include <cstddef>
#include <uni20/backend/cuda/cuda_error.hpp>

namespace uni20::linalg::detail::cusolver_backend
{
template <int Components, class R>
__global__ void extract_factor(R* out, int ldout, R const* in, int ldin, int rows, FactorCopy mode)
{
  std::size_t const col = blockIdx.x;
  for (std::size_t row = threadIdx.x; row < static_cast<std::size_t>(rows); row += blockDim.x)
  {
    bool const transpose = mode != FactorCopy::upper;
    auto const i = transpose ? col : row, j = transpose ? row : col;
    for (int c = 0; c < Components; ++c)
      out[Components * (col * ldout + row) + c] =
          mode == FactorCopy::transpose || i <= j ? in[Components * (j * ldin + i) + c] : R{};
  }
}

template <int Components, class R>
void copy_qr_factor(R* out, int ldout, R const* in, int ldin, int rows, int cols, FactorCopy mode, cudaStream_t stream,
                    int device)
{
  extract_factor<Components><<<cols, 128, 0, stream>>>(out, ldout, in, ldin, rows, mode);
  cuda::check(cudaGetLastError(), "copy cuSOLVER factor", device);
}

template void copy_qr_factor<1>(float*, int, float const*, int, int, int, FactorCopy, cudaStream_t, int);
template void copy_qr_factor<1>(double*, int, double const*, int, int, int, FactorCopy, cudaStream_t, int);
template void copy_qr_factor<2>(float*, int, float const*, int, int, int, FactorCopy, cudaStream_t, int);
template void copy_qr_factor<2>(double*, int, double const*, int, int, int, FactorCopy, cudaStream_t, int);
} // namespace uni20::linalg::detail::cusolver_backend
