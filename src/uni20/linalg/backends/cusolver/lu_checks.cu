#include "lu_checks.hpp"

#include <algorithm>

#include <uni20/backend/cuda/cuda_error.hpp>
#include <uni20/storage/cuda_accessor.hpp>

namespace uni20::linalg::detail::cusolver_backend
{
namespace
{
constexpr int threads = 256;

template <class S> __device__ auto entry_range(S const* p, std::size_t index)
{
  using R = make_real_t<S>;
  auto value = cuda::CudaPointerAccessor<S const>{}.access(p, index);
  if constexpr (is_complex_v<S>)
  {
    R a = ::fabs(value.real()), b = ::fabs(value.imag());
    if (!::isfinite(a) || !::isfinite(b)) return MatrixRange<R>{0, 1, 1};
    auto scale = ::fmax(a, b);
    auto ratio = scale == 0 ? R{} : ::fmin(a, b) / scale;
    return MatrixRange<R>{scale, ::sqrt(R{1} + ratio * ratio), 0};
  }
  else
    return MatrixRange<R>{::isfinite(value) ? ::fabs(value) : R{}, 1, !::isfinite(value)};
}

template <class R> __device__ MatrixRange<R> combine(MatrixRange<R> a, MatrixRange<R> b)
{
  bool const less = b.scale != 0 && (a.scale <= b.scale ? (a.scale / b.scale) * a.unit < b.unit
                                                        : a.unit < (b.scale / a.scale) * b.unit);
  auto range = less ? b : a;
  range.nonfinite = a.nonfinite || b.nonfinite;
  return range;
}

template <class R> __device__ void reduce_range(MatrixRange<R> local, MatrixRange<R>* out)
{
  __shared__ MatrixRange<R> partial[threads];
  partial[threadIdx.x] = local;
  __syncthreads();
  for (int width = threads / 2; width > 0; width /= 2)
  {
    if (threadIdx.x < width) partial[threadIdx.x] = combine(partial[threadIdx.x], partial[threadIdx.x + width]);
    __syncthreads();
  }
  if (threadIdx.x == 0) *out = partial[0];
}

template <class S>
__global__ void range_kernel(S const* a, int rows, int columns, int ld, MatrixRange<make_real_t<S>>* out)
{
  MatrixRange<make_real_t<S>> local{0, 1, 0};
  auto size = static_cast<std::size_t>(rows) * columns;
  for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < size; i += gridDim.x * blockDim.x)
    local = combine(local, entry_range(a, (i / rows) * ld + i % rows));
  reduce_range(local, out + blockIdx.x);
}

template <class R> __global__ void finish_range(MatrixRange<R>* partials, int count)
{
  static_assert(max_range_blocks <= threads);
  auto local = threadIdx.x < static_cast<unsigned>(count) ? partials[threadIdx.x] : MatrixRange<R>{0, 1, 0};
  reduce_range(local, partials);
}

template <class S>
__global__ void pivot_kernel(S const* a, int n, int ld, MatrixRange<make_real_t<S>> scale, make_real_t<S> tolerance,
                             bool reject_overflow, int* out)
{
  __shared__ int first;
  if (threadIdx.x == 0) first = n;
  __syncthreads();
  for (std::size_t i = threadIdx.x; i < static_cast<std::size_t>(n); i += blockDim.x)
  {
    auto v = entry_range(a, i * ld + i);
    if (reject_overflow && !::isfinite(v.scale * v.unit)) atomicMin(&first, -1);
    if (tolerance == 0) continue;
    bool small = v.scale <= scale.scale
                     ? (v.scale / scale.scale) * (v.unit / scale.unit) <= tolerance
                     : make_real_t<S>{1} / tolerance <= (scale.scale / v.scale) * (scale.unit / v.unit);
    if (small) atomicMin(&first, static_cast<int>(i));
  }
  __syncthreads();
  if (threadIdx.x == 0) *out = first;
}
// Return the first rejected QR diagonal. Its scalar value distinguishes zero,
// a small magnitude and magnitude overflow on the exceptional path.
template <class S>
__global__ void qr_diagonal_kernel(S const* a, int n, int ld, make_real_t<S> scale, make_real_t<S> tolerance, int* out)
{
  __shared__ int first;
  if (threadIdx.x == 0) first = n;
  __syncthreads();
  for (std::size_t i = threadIdx.x; i < static_cast<std::size_t>(n); i += blockDim.x)
  {
    auto v = entry_range(a, i * ld + i);
    auto magnitude = v.scale * v.unit;
    if (!::isfinite(magnitude) || magnitude == 0 || (tolerance != 0 && magnitude / scale <= tolerance))
      atomicMin(&first, static_cast<int>(i));
  }
  __syncthreads();
  if (threadIdx.x == 0) *out = first;
}
} // namespace

template <class S>
void inspect_matrix(S const* a, int rows, int columns, int ld, MatrixRange<make_real_t<S>>* out, cudaStream_t stream,
                    int device)
{
  auto const size = static_cast<std::size_t>(rows) * columns;
  int blocks = static_cast<int>(std::min<std::size_t>((size + threads - 1) / threads, max_range_blocks));
  range_kernel<<<blocks, threads, 0, stream>>>(a, rows, columns, ld, out);
  if (blocks > 1) finish_range<<<1, threads, 0, stream>>>(out, blocks);
  cuda::check(cudaGetLastError(), "inspect cuSOLVER matrix", device);
}

template <class S>
void inspect_pivots(S const* a, int n, int ld, MatrixRange<make_real_t<S>> scale, make_real_t<S> tolerance,
                    bool reject_overflow, int* first_small, cudaStream_t stream, int device)
{
  pivot_kernel<<<1, threads, 0, stream>>>(a, n, ld, scale, tolerance, reject_overflow, first_small);
  cuda::check(cudaGetLastError(), "inspect cuSOLVER pivots", device);
}

template <class S>
void inspect_qr_diagonal(S const* a, int n, int ld, make_real_t<S> scale, make_real_t<S> tolerance, int* first,
                         cudaStream_t stream, int device)
{
  qr_diagonal_kernel<<<1, threads, 0, stream>>>(a, n, ld, scale, tolerance, first);
  cuda::check(cudaGetLastError(), "inspect cuSOLVER QR diagonal", device);
}

#define UNI20_LU_CHECKS(S, R)                                                                                          \
  template void inspect_qr_diagonal(S const*, int, int, R, R, int*, cudaStream_t, int);                                \
  template void inspect_matrix(S const*, int, int, int, MatrixRange<R>*, cudaStream_t, int);                           \
  template void inspect_pivots(S const*, int, int, MatrixRange<R>, R, bool, int*, cudaStream_t, int)
UNI20_LU_CHECKS(float, float);
UNI20_LU_CHECKS(double, double);
UNI20_LU_CHECKS(cfloat, float);
UNI20_LU_CHECKS(cdouble, double);
#undef UNI20_LU_CHECKS
} // namespace uni20::linalg::detail::cusolver_backend
