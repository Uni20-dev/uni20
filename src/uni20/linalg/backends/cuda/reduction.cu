#include "matrix_kernels.hpp"
#include "reduction_kernels.hpp"

#include <uni20/backend/cuda/cuda_error.hpp>

#include <cuda/std/complex>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <cstddef>

namespace uni20::linalg::detail::cuda_reference
{
namespace
{

#ifndef NDEBUG
template <class Real>
__global__ void check_padding_kernel(Real const* data, PaddingRanges ranges, unsigned int* invalid)
{
  auto const gap = ranges.gaps[blockIdx.x];
  for (auto i = gap.begin + threadIdx.x; i < gap.end; i += blockDim.x)
  {
    // Ignore only the sign bit. Even a subnormal must fail with flush-to-zero enabled.
    bool nonzero;
    if constexpr (std::is_same_v<Real, float>)
      nonzero = (__float_as_uint(data[i]) & 0x7fffffffU) != 0;
    else
      nonzero = (__double_as_longlong(data[i]) & 0x7fffffffffffffffULL) != 0;
    if (nonzero) atomicExch(invalid, 1U);
  }
}
#endif

// Plan offsets count scalar elements. Native complex arrays expose their
// interleaved real and imaginary components through a pointer to the real type.
template <std::size_t Components, class Real, class Offset>
__device__ Real const* element_components(Real const* data, Offset offset)
{
  return data + static_cast<std::size_t>(offset) * Components;
}

template <class Partial> __device__ Partial initial_partial()
{
  if constexpr (std::is_same_v<Partial, MaximumPartial>)
    return MaximumPartial{-CUDART_INF};
  else
    return Partial{};
}

// Neumaier addition. A nonfinite sum already carries the IEEE result.
// Computing its rounding error could turn a single infinity into a NaN.
__device__ void accumulate_sum(SumComponent& partial, double value)
{
  double const next = partial.sum + value;
  if (isfinite(next))
    partial.correction +=
        fabs(partial.sum) >= fabs(value) ? (partial.sum - next) + value : (value - next) + partial.sum;
  else
    partial.correction = 0;
  partial.sum = next;
}

template <std::size_t Components>
__device__ SumPartial<Components> combine(SumPartial<Components> lhs, SumPartial<Components> const& rhs)
{
  for (std::size_t i = 0; i < Components; ++i)
  {
    auto& component = lhs.components[i];
    accumulate_sum(component, rhs.components[i].sum);
    if (isfinite(component.sum)) component.correction += rhs.components[i].correction;
  }
  return lhs;
}

/// \brief Reduce one value per thread to `shared[0]` with a fixed pairing.
template <class Partial> __device__ void reduce_block(Partial* shared, Partial value)
{
  shared[threadIdx.x] = value;
  __syncthreads();
  for (unsigned int width = reduction_threads / 2; width > 0; width /= 2)
  {
    if (threadIdx.x < width) shared[threadIdx.x] = combine(shared[threadIdx.x], shared[threadIdx.x + width]);
    __syncthreads();
  }
}

template <class Real, std::size_t Components, class Plan>
__global__ void __launch_bounds__(reduction_threads)
    norm_partials_kernel(Real const* input, Plan plan, NormPartial* partials)
{
  using index_type = typename Plan::logical_index_type;
  __shared__ NormPartial shared[reduction_threads];
  NormPartial local{};
  auto index = static_cast<index_type>(blockIdx.x) * static_cast<index_type>(reduction_threads) +
               static_cast<index_type>(threadIdx.x);
  auto const stride = static_cast<index_type>(gridDim.x) * static_cast<index_type>(reduction_threads);
  for (; index < plan.element_count; index += stride)
  {
    auto const* element = element_components<Components>(input, plan.offsets(index)[0]);
    for (std::size_t component = 0; component < Components; ++component)
      accumulate_norm(local, fabs(static_cast<double>(element[component])));
  }
  reduce_block(shared, local);
  if (threadIdx.x == 0) partials[blockIdx.x] = shared[0];
}

template <class Real, std::size_t Components, class Plan>
__global__ void __launch_bounds__(reduction_threads)
    inner_product_partials_kernel(Real const* lhs, Real const* rhs, Plan plan, InnerProductPartial* partials)
{
  using index_type = typename Plan::logical_index_type;
  __shared__ InnerProductPartial shared[reduction_threads];
  InnerProductPartial local{};
  auto index = static_cast<index_type>(blockIdx.x) * static_cast<index_type>(reduction_threads) +
               static_cast<index_type>(threadIdx.x);
  auto const stride = static_cast<index_type>(gridDim.x) * static_cast<index_type>(reduction_threads);
  for (; index < plan.element_count; index += stride)
  {
    auto const offsets = plan.offsets(index);
    auto const* left = element_components<Components>(lhs, offsets[0]);
    auto const* right = element_components<Components>(rhs, offsets[1]);
    if constexpr (Components == 1)
    {
      local.real += static_cast<double>(left[0]) * static_cast<double>(right[0]);
    }
    else
    {
      // Keep the promoted product and libcu++'s complex infinity recovery.
      ::cuda::std::complex<double> const a{left[0], left[1]}, b{right[0], right[1]};
      auto const product = ::cuda::std::conj(a) * b;
      local.real += product.real();
      local.imag += product.imag();
    }
  }
  reduce_block(shared, local);
  if (threadIdx.x == 0) partials[blockIdx.x] = shared[0];
}

template <class Partial, class Real, std::size_t Components, class Plan>
__global__ void __launch_bounds__(reduction_threads)
    unary_partials_kernel(Real const* input, Plan plan, Partial* partials)
{
  using index_type = typename Plan::logical_index_type;
  __shared__ Partial shared[reduction_threads];
  auto local = initial_partial<Partial>();
  auto index = static_cast<index_type>(blockIdx.x) * static_cast<index_type>(reduction_threads) +
               static_cast<index_type>(threadIdx.x);
  auto const stride = static_cast<index_type>(gridDim.x) * static_cast<index_type>(reduction_threads);
  for (; index < plan.element_count; index += stride)
  {
    auto const* element = element_components<Components>(input, plan.offsets(index)[0]);
    if constexpr (std::is_same_v<Partial, SumPartial<Components>>)
    {
      for (std::size_t i = 0; i < Components; ++i)
        accumulate_sum(local.components[i], static_cast<double>(element[i]));
    }
    else
    {
      local = combine(local, MaximumPartial{static_cast<double>(element[0])});
    }
  }
  reduce_block(shared, local);
  if (threadIdx.x == 0) partials[blockIdx.x] = shared[0];
}

// A block owns a complete output slice. Grid-stride iteration over slices
// bounds the grid without making the sum depend on block completion order.
template <class R, std::size_t Components, std::size_t Capacity>
__global__ void __launch_bounds__(reduction_threads)
    partial_sum_kernel(PartialSumPlan<Capacity> plan, R const* input, R* output)
{
  __shared__ SumPartial<Components> shared[reduction_threads];
  for (std::uint64_t slice = blockIdx.x; slice < plan.surviving.element_count; slice += gridDim.x)
  {
    auto const offsets = plan.surviving.offsets(slice);
    SumPartial<Components> local{};
    for (std::uint64_t i = threadIdx.x; i < plan.reduced.element_count; i += reduction_threads)
    {
      auto const* value = element_components<Components>(input, offsets[1] + plan.reduced.offsets(i)[0]);
      for (std::size_t c = 0; c < Components; ++c)
        accumulate_sum(local.components[c], value[c]);
    }
    reduce_block(shared, local);
    if (threadIdx.x == 0)
      for (std::size_t c = 0; c < Components; ++c)
        output[Components * offsets[0] + c] = static_cast<R>(shared[0].components[c].value());
    __syncthreads();
  }
}

template <std::size_t Components = 1, class Partial, class Result>
__global__ void __launch_bounds__(reduction_threads)
    combine_partials_kernel(Partial const* partials, std::size_t count, Result* result)
{
  __shared__ Partial shared[reduction_threads];
  auto local = initial_partial<Partial>();
  for (std::size_t index = threadIdx.x; index < count; index += reduction_threads)
    local = combine(local, partials[index]);
  reduce_block(shared, local);
  if (threadIdx.x != 0) return;
  if constexpr (std::is_same_v<Result, Partial>)
    *result = shared[0];
  else if constexpr (std::is_same_v<Partial, NormPartial>)
    *result = static_cast<Result>(finish_norm(shared[0]));
  else if constexpr (std::is_same_v<Partial, InnerProductPartial>)
  {
    result[0] = static_cast<Result>(shared[0].real);
    if constexpr (Components == 2) result[1] = static_cast<Result>(shared[0].imag);
  }
  else
    for (std::size_t i = 0; i < Components; ++i)
      result[i] = static_cast<Result>(shared[0].components[i].value());
}

template <class Partial>
void launch_combine(Partial const* partials, std::size_t count, Partial* result, cudaStream_t stream, int device,
                    char const* operation_name)
{
  combine_partials_kernel<<<1, reduction_threads, 0, stream>>>(partials, count, result);
  uni20::cuda::check(cudaGetLastError(), operation_name, device);
}

template <class Partial, class Real, std::size_t Components, class Plan>
void launch_unary(Real const* input, Plan const& plan, Partial* partials, cudaStream_t stream, int device,
                  char const* operation_name)
{
  unary_partials_kernel<Partial, Real, Components>
      <<<reduction_block_count(plan.element_count), reduction_threads, 0, stream>>>(input, plan, partials);
  uni20::cuda::check(cudaGetLastError(), operation_name, device);
}

// A single block finishes the reference reduction directly in device output.
// Each row or column sum has one owner, so its order is independent of scheduling.
template <class R, std::size_t Components>
__global__ void matrix_norm_kernel(MatrixLayout m, R const* input, R* out, MatrixNorm kind)
{
  auto element = [&](std::ptrdiff_t i, std::ptrdiff_t j) {
    return element_components<Components>(input, m.strides(i, j));
  };
  if (kind == MatrixNorm::Frobenius)
  {
    __shared__ NormPartial shared[reduction_threads];
    NormPartial local{};
    for (std::ptrdiff_t n = threadIdx.x; n < m.rows * m.columns; n += blockDim.x)
    {
      auto p = element(n % m.rows, n / m.rows);
      for (std::size_t c = 0; c < Components; ++c)
        accumulate_norm(local, fabs(static_cast<double>(p[c])));
    }
    reduce_block(shared, local);
    if (threadIdx.x == 0) *out = static_cast<R>(finish_norm(shared[0]));
    return;
  }
  auto magnitude = [&](std::ptrdiff_t i, std::ptrdiff_t j) {
    auto p = element(i, j);
    if constexpr (Components == 1)
      return fabs(static_cast<double>(p[0]));
    else
      return ::hypot(static_cast<double>(p[0]), static_cast<double>(p[1]));
  };
  __shared__ MaximumPartial shared[reduction_threads];
  MaximumPartial local{};
  if (kind == MatrixNorm::MaxAbs)
  {
    for (std::ptrdiff_t n = threadIdx.x; n < m.rows * m.columns; n += blockDim.x)
      local = combine(local, MaximumPartial{magnitude(n % m.rows, n / m.rows)});
  }
  else
  {
    bool by_column = kind == MatrixNorm::One;
    auto lines = by_column ? m.columns : m.rows, length = by_column ? m.rows : m.columns;
    for (std::ptrdiff_t i = threadIdx.x; i < lines; i += blockDim.x)
    {
      SumComponent sum{};
      for (std::ptrdiff_t j = 0; j < length; ++j)
        accumulate_sum(sum, by_column ? magnitude(j, i) : magnitude(i, j));
      local = combine(local, MaximumPartial{sum.sum + sum.correction});
    }
  }
  reduce_block(shared, local);
  if (threadIdx.x == 0) *out = static_cast<R>(shared[0].value);
}
} // namespace

#ifndef NDEBUG
template <class Real>
void enqueue_padding_check(Real const* data, PaddingRanges const& ranges, unsigned int count, unsigned int* invalid,
                           cudaStream_t stream, int device)
{
  check_padding_kernel<<<count, 32, 0, stream>>>(data, ranges, invalid);
  cuda::check(cudaGetLastError(), "check packed CUDA padding", device);
}

template void enqueue_padding_check(float const*, PaddingRanges const&, unsigned int, unsigned int*, cudaStream_t, int);
template void enqueue_padding_check(double const*, PaddingRanges const&, unsigned int, unsigned int*, cudaStream_t,
                                    int);
#endif

template <class R, std::size_t Components, std::size_t Capacity>
void enqueue_partial_sum(PartialSumPlan<Capacity> const& plan, R const* input, R* output, cudaStream_t stream,
                         int device)
{
  auto blocks =
      static_cast<unsigned int>(std::min<std::uint64_t>(plan.surviving.element_count, reduction_maximum_blocks));
  partial_sum_kernel<R, Components><<<blocks, reduction_threads, 0, stream>>>(plan, input, output);
  cuda::check(cudaGetLastError(), "launch CUDA reference partial sum", device);
}

template <class R, std::size_t Components>
void enqueue_matrix_norm(MatrixLayout layout, R const* input, R* out, MatrixNorm kind, cudaStream_t stream, int device)
{
  matrix_norm_kernel<R, Components><<<1, reduction_threads, 0, stream>>>(layout, input, out, kind);
  cuda::check(cudaGetLastError(), "launch CUDA reference matrix norm", device);
}
#define UNI20_MATRIX_NORM(R, N)                                                                                        \
  template void enqueue_matrix_norm<R, N>(MatrixLayout, R const*, R*, MatrixNorm, cudaStream_t, int)
UNI20_MATRIX_NORM(float, 1);
UNI20_MATRIX_NORM(float, 2);
UNI20_MATRIX_NORM(double, 1);
UNI20_MATRIX_NORM(double, 2);
#undef UNI20_MATRIX_NORM

template <class Real, std::size_t Components, class Plan>
void enqueue_norm_partials(Real const* input, Plan const& plan, NormPartial* partials, cudaStream_t stream, int device)
{
  norm_partials_kernel<Real, Components>
      <<<reduction_block_count(plan.element_count), reduction_threads, 0, stream>>>(input, plan, partials);
  uni20::cuda::check(cudaGetLastError(), "launch CUDA reference norm", device);
}

void enqueue_norm_combine(NormPartial const* partials, std::size_t count, NormPartial* result, cudaStream_t stream,
                          int device)
{
  launch_combine(partials, count, result, stream, device, "launch CUDA reference norm combine");
}

template <class Real, std::size_t Components, class Plan>
void enqueue_inner_product_partials(Real const* lhs, Real const* rhs, Plan const& plan, InnerProductPartial* partials,
                                    cudaStream_t stream, int device)
{
  inner_product_partials_kernel<Real, Components>
      <<<reduction_block_count(plan.element_count), reduction_threads, 0, stream>>>(lhs, rhs, plan, partials);
  uni20::cuda::check(cudaGetLastError(), "launch CUDA reference inner product", device);
}

template <class Real, std::size_t Components, class Plan>
void enqueue_sum_partials(Real const* input, Plan const& plan, SumPartial<Components>* partials, cudaStream_t stream,
                          int device)
{
  launch_unary<SumPartial<Components>, Real, Components>(input, plan, partials, stream, device,
                                                         "launch CUDA reference sum");
}

template <class Real, class Plan>
void enqueue_maximum_partials(Real const* input, Plan const& plan, MaximumPartial* partials, cudaStream_t stream,
                              int device)
{
  launch_unary<MaximumPartial, Real, 1>(input, plan, partials, stream, device, "launch CUDA reference maximum");
}

template <class Partial>
void enqueue_sum_combine(Partial const* partials, std::size_t count, Partial* result, cudaStream_t stream, int device)
{
  launch_combine(partials, count, result, stream, device, "launch CUDA reference sum combine");
}

void enqueue_maximum_combine(MaximumPartial const* partials, std::size_t count, MaximumPartial* result,
                             cudaStream_t stream, int device)
{
  launch_combine(partials, count, result, stream, device, "launch CUDA reference maximum combine");
}

template void enqueue_sum_combine(SumPartial<1> const*, std::size_t, SumPartial<1>*, cudaStream_t, int);
template void enqueue_sum_combine(SumPartial<2> const*, std::size_t, SumPartial<2>*, cudaStream_t, int);
template void enqueue_sum_combine(InnerProductPartial const*, std::size_t, InnerProductPartial*, cudaStream_t, int);

#define UNI20_CUDA_REFERENCE_REDUCTIONS(Real, Components)                                                              \
  template void enqueue_partial_sum<Real, Components>(PartialSumPlan<reduction_maximum_rank> const&, Real const*,      \
                                                      Real*, cudaStream_t, int);                                       \
  template void enqueue_partial_sum<Real, Components>(PartialSumPlan<partial_sum_maximum_rank> const&, Real const*,    \
                                                      Real*, cudaStream_t, int);                                       \
  template void enqueue_sum_partials<Real, Components, ReductionPlan32<1>>(                                            \
      Real const*, ReductionPlan32<1> const&, SumPartial<Components>*, cudaStream_t, int);                             \
  template void enqueue_sum_partials<Real, Components, ReductionPlan64<1>>(                                            \
      Real const*, ReductionPlan64<1> const&, SumPartial<Components>*, cudaStream_t, int);                             \
  template void enqueue_norm_partials<Real, Components, ReductionPlan32<1>>(Real const*, ReductionPlan32<1> const&,    \
                                                                            NormPartial*, cudaStream_t, int);          \
  template void enqueue_norm_partials<Real, Components, ReductionPlan64<1>>(Real const*, ReductionPlan64<1> const&,    \
                                                                            NormPartial*, cudaStream_t, int);          \
  template void enqueue_inner_product_partials<Real, Components, ReductionPlan32<2>>(                                  \
      Real const*, Real const*, ReductionPlan32<2> const&, InnerProductPartial*, cudaStream_t, int);                   \
  template void enqueue_inner_product_partials<Real, Components, ReductionPlan64<2>>(                                  \
      Real const*, Real const*, ReductionPlan64<2> const&, InnerProductPartial*, cudaStream_t, int);

UNI20_CUDA_REFERENCE_REDUCTIONS(float, 1)
UNI20_CUDA_REFERENCE_REDUCTIONS(float, 2)
UNI20_CUDA_REFERENCE_REDUCTIONS(double, 1)
UNI20_CUDA_REFERENCE_REDUCTIONS(double, 2)

template void enqueue_maximum_partials<float, ReductionPlan32<1>>(float const*, ReductionPlan32<1> const&,
                                                                  MaximumPartial*, cudaStream_t, int);
template void enqueue_maximum_partials<float, ReductionPlan64<1>>(float const*, ReductionPlan64<1> const&,
                                                                  MaximumPartial*, cudaStream_t, int);
template void enqueue_maximum_partials<double, ReductionPlan32<1>>(double const*, ReductionPlan32<1> const&,
                                                                   MaximumPartial*, cudaStream_t, int);
template void enqueue_maximum_partials<double, ReductionPlan64<1>>(double const*, ReductionPlan64<1> const&,
                                                                   MaximumPartial*, cudaStream_t, int);

#undef UNI20_CUDA_REFERENCE_REDUCTIONS

template <class Partial, class R, std::size_t Components>
void enqueue_device_reduction(Partial const* data, std::size_t count, R* out, cudaStream_t stream, int device)
{
  combine_partials_kernel<Components><<<1, reduction_threads, 0, stream>>>(data, count, out);
  uni20::cuda::check(cudaGetLastError(), "finish CUDA tensor reduction", device);
}
#define UNI20_DEVICE_REDUCTION(R)                                                                                      \
  template void enqueue_device_reduction<NormPartial, R, 1>(NormPartial const*, std::size_t, R*, cudaStream_t, int);   \
  template void enqueue_device_reduction<InnerProductPartial, R, 1>(InnerProductPartial const*, std::size_t, R*,       \
                                                                    cudaStream_t, int);                                \
  template void enqueue_device_reduction<InnerProductPartial, R, 2>(InnerProductPartial const*, std::size_t, R*,       \
                                                                    cudaStream_t, int);                                \
  template void enqueue_device_reduction<SumPartial<1>, R, 1>(SumPartial<1> const*, std::size_t, R*, cudaStream_t,     \
                                                              int);                                                    \
  template void enqueue_device_reduction<SumPartial<2>, R, 2>(SumPartial<2> const*, std::size_t, R*, cudaStream_t, int)
UNI20_DEVICE_REDUCTION(float);
UNI20_DEVICE_REDUCTION(double);
#undef UNI20_DEVICE_REDUCTION
} // namespace uni20::linalg::detail::cuda_reference
