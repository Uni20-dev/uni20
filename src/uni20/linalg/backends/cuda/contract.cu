#include "contract_kernel.hpp"
#include "elementwise_kernel.cuh"
#include <uni20/core/scalar_traits.hpp>

namespace uni20::linalg::detail::cuda_reference
{
namespace
{
template <class S> __device__ auto load(S const* ptr, std::int64_t offset, bool conjugate)
{
  auto v = cuda::CudaPointerAccessor<S const>{}.access(ptr, offset);
  if constexpr (is_complex_v<S>)
    if (conjugate) return cuda::CudaConjugate{}(v);
  return v;
}

template <class S, class V>
__global__ void contraction_kernel(DeviceContraction plan, S* out, V alpha, S const* a, S const* b, V beta,
                                   bool read_output)
{
  ElementwiseOperand dest{out, cuda::CudaPointerAccessor<S>{}};
  auto step = static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
  for (std::uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < plan.free.element_count; i += step)
  {
    auto const offsets = plan.free.offsets(i);
    V sum{};
    for (std::uint64_t k = 0; k < plan.contracted.element_count; ++k)
    {
      auto const p = plan.contracted.offsets(k);
      sum += load(a, offsets[1] + p[0], plan.conj_lhs) * load(b, offsets[2] + p[1], plan.conj_rhs);
    }
    auto value = alpha * sum;
    if (read_output) value = beta * dest.load(offsets[0]) + value;
    dest.access(offsets[0]) = value;
  }
}

template <class S, class F, class V>
__global__ void diagonal_contraction_kernel(DeviceDiagonalContraction plan, S* out, V alpha, S const* dense,
                                            F const* diagonal, V beta, bool read_output)
{
  ElementwiseOperand dest{out, cuda::CudaPointerAccessor<S>{}};
  auto step = static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
  for (std::uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < plan.free.element_count; i += step)
  {
    auto const offsets = plan.free.offsets(i);
    auto const k = offsets[2];
    V value{};
    if (k < plan.diagonal_size && (!plan.both_diagonal || offsets[1] == k))
      value = alpha *
              (load(dense, offsets[1] + k * plan.dense_stride, plan.conj_dense) * load(diagonal, k, plan.conj_factor));
    if (read_output) value += beta * dest.load(offsets[0]);
    dest.access(offsets[0]) = value;
  }
}
} // namespace

template <class S>
void enqueue_contraction(DeviceContraction const& plan, S* out, S alpha, S const* a, S const* b, S beta,
                         cudaStream_t stream, int device)
{
  constexpr unsigned threads = 256;
  auto blocks = static_cast<unsigned>(std::min<std::uint64_t>(1 + (plan.free.element_count - 1) / threads, 65535));
  contraction_kernel<<<blocks, threads, 0, stream>>>(plan, out, to_cuda_execution_value(alpha), a, b,
                                                     to_cuda_execution_value(beta), beta != S{});
  cuda::check(cudaGetLastError(), "launch CUDA reference contraction", device);
}
#define UNI20_CONTRACT(S)                                                                                              \
  template void enqueue_contraction(DeviceContraction const&, S*, S, S const*, S const*, S, cudaStream_t, int)
UNI20_CONTRACT(float);
UNI20_CONTRACT(double);
UNI20_CONTRACT(cfloat);
UNI20_CONTRACT(cdouble);
#undef UNI20_CONTRACT

template <class S, class F>
void enqueue_contraction(DeviceDiagonalContraction const& plan, S* out, S alpha, S const* dense, F const* diagonal,
                         S beta, cudaStream_t stream, int device)
{
  constexpr unsigned threads = 256;
  auto blocks = static_cast<unsigned>(std::min<std::uint64_t>(1 + (plan.free.element_count - 1) / threads, 65535));
  diagonal_contraction_kernel<<<blocks, threads, 0, stream>>>(plan, out, to_cuda_execution_value(alpha), dense,
                                                              diagonal, to_cuda_execution_value(beta), beta != S{});
  cuda::check(cudaGetLastError(), "launch CUDA diagonal contraction", device);
}
#define UNI20_DIAGONAL_CONTRACT(S, F)                                                                                  \
  template void enqueue_contraction(DeviceDiagonalContraction const&, S*, S, S const*, F const*, S, cudaStream_t, int)
UNI20_DIAGONAL_CONTRACT(float, float);
UNI20_DIAGONAL_CONTRACT(double, double);
UNI20_DIAGONAL_CONTRACT(cfloat, float);
UNI20_DIAGONAL_CONTRACT(cdouble, double);
UNI20_DIAGONAL_CONTRACT(cfloat, cfloat);
UNI20_DIAGONAL_CONTRACT(cdouble, cdouble);
#undef UNI20_DIAGONAL_CONTRACT
} // namespace uni20::linalg::detail::cuda_reference
