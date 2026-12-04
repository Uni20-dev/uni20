#include <algorithm>
#include <cstddef>
#include <uni20/backend/cuda/cuda_error.hpp>
#include <uni20/linalg/detail/condition_probe_kind.hpp>

namespace uni20::linalg::condition_detail
{
template <class R, int C> __device__ R magnitude(R const* x)
{
  if constexpr (C == 2)
    return ::hypot(x[0], x[1]);
  else
    return ::fabs(x[0]);
}
template <class R, int C> __global__ void set_vector(R* x, std::size_t n, Probe kind, R scale, std::size_t index)
{
  for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
  {
    auto p = x + i * C;
    R v = scale;
    switch (kind)
    {
      case Probe::phase:
      {
        auto a = magnitude<R, C>(p);
        if (a != 0)
        {
          for (int k = 0; k < C; ++k)
            p[k] = (p[k] / a) * scale;
          continue;
        }
        break;
      }
      case Probe::uniform:
        v /= R(n);
        break;
      case Probe::basis:
        if (i != index) v = 0;
        break;
      case Probe::alternating:
        v *= (i % 2 ? R(-1) : R(1)) * (R(1) + R(i) / R(n - 1));
        break;
    }
    p[0] = v;
    if constexpr (C == 2) p[1] = 0;
  }
}
template <class R, int C> __global__ void largest_entry(R const* x, std::size_t n, std::size_t* out)
{
  __shared__ R values[256];
  __shared__ std::size_t indices[256];
  auto t = threadIdx.x;
  R best = -1;
  std::size_t index = n;
  for (std::size_t i = t; i < n; i += blockDim.x)
  {
    R v = magnitude<R, C>(x + C * i);
    if (v > best)
    {
      best = v;
      index = i;
    }
  }
  values[t] = best;
  indices[t] = index;
  __syncthreads();
  for (unsigned width = blockDim.x / 2; width; width /= 2)
  {
    if (t < width &&
        (values[t + width] > values[t] || (values[t + width] == values[t] && indices[t + width] < indices[t])))
    {
      values[t] = values[t + width];
      indices[t] = indices[t + width];
    }
    __syncthreads();
  }
  if (t == 0) *out = indices[0];
}
template <class R, int C>
void launch_probe(R* x, std::size_t n, Probe kind, R scale, std::size_t index, cudaStream_t stream, int device)
{
  auto blocks = unsigned(std::min<std::size_t>(1 + (n - 1) / 256, 4096));
  set_vector<R, C><<<blocks, 256, 0, stream>>>(x, n, kind, scale, index);
  cuda::check(cudaGetLastError(), "initialize LU condition probe", device);
}
template <class R, int C>
void launch_max_entry(R const* x, std::size_t n, std::size_t* out, cudaStream_t stream, int device)
{
  largest_entry<R, C><<<1, 256, 0, stream>>>(x, n, out);
  cuda::check(cudaGetLastError(), "locate LU estimator maximum", device);
}
#define UNI20_CONDITION_PROBE(R, C)                                                                                    \
  template void launch_probe<R, C>(R*, std::size_t, Probe, R, std::size_t, cudaStream_t, int);                         \
  template void launch_max_entry<R, C>(R const*, std::size_t, std::size_t*, cudaStream_t, int)
UNI20_CONDITION_PROBE(float, 1);
UNI20_CONDITION_PROBE(float, 2);
UNI20_CONDITION_PROBE(double, 1);
UNI20_CONDITION_PROBE(double, 2);
#undef UNI20_CONDITION_PROBE
} // namespace uni20::linalg::condition_detail
