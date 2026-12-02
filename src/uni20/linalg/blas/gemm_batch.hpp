#pragma once

/**
 * \file gemm_batch.hpp
 * \ingroup linalg
 * \brief Pointer traversal for uniformly strided batches of prepared matrices.
 */

#include <uni20/linalg/operation_tags.hpp>

namespace uni20::linalg::blas::detail
{
// Matrix transforms and leading dimensions are uniform. Empty input matrices
// have zero effective stride, including when their base pointer is null.
template <class S, class Submit>
void for_each_gemm(gemm_batch_op batch, S* output, S const* lhs, S const* rhs, Submit submit)
{
  for (std::size_t i = 0; i < batch.count; ++i)
    submit(output + i * batch.output_stride, lhs + i * batch.lhs_stride, rhs + i * batch.rhs_stride);
}
} // namespace uni20::linalg::blas::detail
