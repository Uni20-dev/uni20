#pragma once

#include <cstddef>
#include <cuda_runtime_api.h>

namespace uni20::cublas::detail
{
template <class T>
void fill_batch_pointers(T const** lhs, T const** rhs, T** output, T const* a, std::size_t stride_a, T const* b,
                         std::size_t stride_b, T* c, std::size_t stride_c, int count, cudaStream_t stream, int device);
}
