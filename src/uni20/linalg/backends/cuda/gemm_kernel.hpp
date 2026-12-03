#pragma once

#include <uni20/core/compiler_attributes.hpp>
#include <uni20/core/types.hpp>

#include <cstddef>
#include <cuda_runtime_api.h>

namespace uni20::linalg::detail::cuda_reference
{
// Offsets count storage elements from the buffer view's handle. A reversed
// matrix has a nonzero logical origin inside its storage span.
struct GemmStrides
{
    std::ptrdiff_t origin, row, column;
    UNI20_HOST_DEVICE constexpr std::ptrdiff_t operator()(std::ptrdiff_t i, std::ptrdiff_t j) const
    {
      return origin + i * row + j * column;
    }
};

struct GemmLayout
{
    std::ptrdiff_t rows, columns, inner;
    GemmStrides out, lhs, rhs;
    bool conjugate_lhs, conjugate_rhs;
};

template <class S>
void enqueue_gemm(GemmLayout layout, S* output, S alpha, S const* lhs, S const* rhs, S beta, cudaStream_t stream,
                  int device);
} // namespace uni20::linalg::detail::cuda_reference
