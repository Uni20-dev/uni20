#pragma once

#include <cstddef>
#include <uni20/backend/cublas/gemm.hpp>

namespace uni20::cublas::detail
{
// A strided call requires nonzero, representable strides. The pointer-array
// route requires stream-ordered allocation support on the leased device.
template <CublasScalar S>
void gemm_batch_call(ExecutionLease& execution, bool strided, cublasOperation_t ta, cublasOperation_t tb, int m, int n,
                     int k, S alpha, S const* a, int lda, std::size_t stride_a, S const* b, int ldb,
                     std::size_t stride_b, S beta, S* c, int ldc, std::size_t stride_c, int count);
} // namespace uni20::cublas::detail
