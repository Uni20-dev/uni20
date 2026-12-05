#pragma once

#include <cuda_runtime_api.h>
#include <uni20/core/scalar_traits.hpp>

namespace uni20::linalg::detail::cusolver_backend
{
// The largest finite magnitude is scale * unit. Keeping the factors separate also
// represents a finite complex entry whose mathematical magnitude exceeds max().
template <class R> struct MatrixRange
{
    R scale;
    R unit;
    int nonfinite;
};

inline constexpr int max_range_blocks = 256;

// out has room for max_range_blocks partials. The reduced result is placed in out[0].
template <class S>
void inspect_matrix(S const* a, int rows, int columns, int ld, MatrixRange<make_real_t<S>>* out, cudaStream_t stream,
                    int device);

template <class S>
void inspect_pivots(S const* a, int n, int ld, MatrixRange<make_real_t<S>> scale, make_real_t<S> tolerance,
                    bool reject_overflow, int* first_small, cudaStream_t stream, int device);
template <class S>
void inspect_qr_diagonal(S const* a, int n, int ld, make_real_t<S> scale, make_real_t<S> tolerance, int* first,
                         cudaStream_t stream, int device);
} // namespace uni20::linalg::detail::cusolver_backend
