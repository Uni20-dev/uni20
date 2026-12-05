#pragma once
#include <cuda_runtime_api.h>
namespace uni20::linalg::detail::cusolver_backend
{
template <class R>
void unpack_real_eigenvectors(R* vectors, int ld, R const* packed, R const* values, int n, cudaStream_t stream,
                              int device);
}
