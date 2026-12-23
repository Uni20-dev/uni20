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

template <class S, class F, class V, class Offsets>
__device__ V product(DeviceContraction const& plan, S const* a, F const* b, Offsets const& offsets, V alpha)
{
  V sum{};
  for (std::uint64_t k = 0; k < plan.contracted.element_count; ++k)
  {
    auto const p = plan.contracted.offsets(k);
    sum += load(a, offsets[1] + p[0], plan.conj_lhs) * load(b, offsets[2] + p[1], plan.conj_rhs);
  }
  return alpha * sum;
}

template <class S, class F, class V, class Offsets>
__device__ V product(DeviceDiagonalContraction const& plan, S const* dense, F const* diagonal, Offsets const& offsets,
                     V alpha)
{
  auto const k = offsets[2];
  if (k >= plan.diagonal_size || (plan.both_diagonal && offsets[1] != k)) return V{};
  return alpha * (load(dense, offsets[1] + k * plan.dense_stride, plan.conj_lhs) * load(diagonal, k, plan.conj_rhs));
}

template <class S, class F, class V, class Offsets>
__device__ V product(DeviceDiagonalOuterProduct const& plan, S const* a, F const* b, Offsets const& offsets, V alpha)
{
  if (!plan.product || offsets[3] != 0 || offsets[4] != 0) return V{};
  return alpha * (load(a, offsets[1], plan.conj_lhs) * load(b, offsets[2], plan.conj_rhs));
}

template <class Plan, class S, class F, class V>
__global__ void contraction_kernel(Plan plan, S* out, V alpha, S const* a, F const* b, V beta, bool read_output)
{
  ElementwiseOperand dest{out, cuda::CudaPointerAccessor<S>{}};
  auto step = static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
  for (std::uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < plan.free.element_count; i += step)
  {
    auto const offsets = plan.free.offsets(i);
    auto value = product(plan, a, b, offsets, alpha);
    if (read_output) value = beta * dest.load(offsets[0]) + value;
    dest.access(offsets[0]) = value;
  }
}
} // namespace

template <class Plan, class S, class F>
void enqueue_contraction(Plan const& plan, S* out, S alpha, S const* a, F const* b, S beta, cudaStream_t stream,
                         int device)
{
  constexpr unsigned threads = 256;
  auto blocks = static_cast<unsigned>(std::min<std::uint64_t>(1 + (plan.free.element_count - 1) / threads, 65535));
  contraction_kernel<<<blocks, threads, 0, stream>>>(plan, out, to_cuda_execution_value(alpha), a, b,
                                                     to_cuda_execution_value(beta), beta != S{});
  cuda::check(cudaGetLastError(), "launch CUDA reference contraction", device);
}

#define UNI20_CONTRACT(Plan, S, F)                                                                                     \
  template void enqueue_contraction(Plan const&, S*, S, S const*, F const*, S, cudaStream_t, int)
#define UNI20_CONTRACTIONS(S, F)                                                                                       \
  UNI20_CONTRACT(DeviceContraction, S, F);                                                                             \
  UNI20_CONTRACT(DeviceDiagonalContraction, S, F);                                                                     \
  UNI20_CONTRACT(DeviceDiagonalOuterProduct, S, F)
UNI20_CONTRACTIONS(float, float);
UNI20_CONTRACTIONS(double, double);
UNI20_CONTRACTIONS(cfloat, float);
UNI20_CONTRACTIONS(cdouble, double);
UNI20_CONTRACTIONS(cfloat, cfloat);
UNI20_CONTRACTIONS(cdouble, cdouble);
#undef UNI20_CONTRACTIONS
#undef UNI20_CONTRACT
} // namespace uni20::linalg::detail::cuda_reference
