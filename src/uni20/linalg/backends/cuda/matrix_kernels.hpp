#pragma once
#include <uni20/linalg/backends/cuda/gemm_kernel.hpp>
#include <uni20/linalg/matrix_kinds.hpp>
namespace uni20::linalg::detail::cuda_reference
{
struct MatrixLayout
{
    std::ptrdiff_t rows, columns;
    GemmStrides strides;
};
template <class S> void enqueue_matrix_set(MatrixLayout, S*, S diagonal, S off, MatrixRegion, cudaStream_t, int);
template <class S, class F>
void enqueue_scale_columns(MatrixLayout, S*, F const*, std::ptrdiff_t origin, std::ptrdiff_t stride, cudaStream_t, int);
template <class R, std::size_t Components>
void enqueue_matrix_norm(MatrixLayout, R const*, R*, MatrixNorm, cudaStream_t, int);
} // namespace uni20::linalg::detail::cuda_reference
