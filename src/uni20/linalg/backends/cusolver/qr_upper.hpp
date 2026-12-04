#pragma once
#include <cuda_runtime_api.h>

namespace uni20::linalg::detail::cusolver_backend
{
enum class FactorCopy
{
  upper,
  transpose,
  transpose_upper
};

template <int Components, class Real>
void copy_qr_factor(Real* out, int ldout, Real const* in, int ldin, int rows, int cols, FactorCopy mode,
                    cudaStream_t stream, int device);
} // namespace uni20::linalg::detail::cusolver_backend
