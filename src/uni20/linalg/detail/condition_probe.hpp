#pragma once
#include "condition_probe_kind.hpp"
#include <algorithm>
#include <bit>
#include <uni20/core/math.hpp>
#include <uni20/core/runtime_precision.hpp>
#include <uni20/tensor/tensor.hpp>
#include <utility>
#if UNI20_BACKEND_CUDA
#include <uni20/backend/cuda/stream_allocation.hpp>
#endif

namespace uni20::linalg::condition_detail
{

template <class S> void set_probe(DenseMatrix<S>& x, Probe kind, make_real_t<S> const& scale, std::size_t index)
{
  using R = make_real_t<S>;
  auto const n = std::size_t(x.size());
  auto p = precision_of(x);
  switch (kind)
  {
    case Probe::uniform:
    {
      auto value = scalar_at_precision<S>(scale / scalar_at_precision<R>(n, p), p);
      std::fill_n(x.storage().data(), n, value);
      break;
    }
    case Probe::basis:
      std::fill_n(x.storage().data(), n, scalar_at_precision<S>(0, p));
      x[index, 0] = scalar_at_precision<S>(scale, p);
      break;
    case Probe::alternating:
    {
      auto one = scalar_at_precision<R>(1, p), position = scalar_at_precision<R>(0, p);
      auto denominator = scalar_at_precision<R>(n - 1, p);
      // Adding one is exact while every index fits the significand. At very
      // low precision, round each integer independently to avoid a stalled counter.
      bool const consecutive = std::cmp_less_equal(std::bit_width(n - 1), p.bit_count());
      for (std::size_t i = 0; i < n; ++i)
      {
        if (!consecutive) position = scalar_at_precision<R>(i, p);
        R value = scale * (one + position / denominator);
        x[i, 0] = scalar_at_precision<S>(i % 2 ? -value : value, p);
        if (consecutive) position += one;
      }
      break;
    }
    case Probe::phase:
    {
      auto positive = scalar_at_precision<S>(scale, p);
      for (std::size_t i = 0; i < n; ++i)
      {
        S const& value = x[i, 0];
        R mag = math::abs(value);
        x[i, 0] = mag == 0 ? positive : S((value / mag) * scale);
      }
      break;
    }
  }
}

template <class S> std::size_t max_entry(DenseMatrix<S> const& x)
{
  std::size_t best = 0;
  auto largest = math::abs(x[0, 0]);
  for (std::size_t i = 1; i < std::size_t(x.size()); ++i)
  {
    auto v = math::abs(x[i, 0]);
    if (v > largest)
    {
      best = i;
      largest = v;
    }
  }
  return best;
}

#if UNI20_BACKEND_CUDA
template <class R, int Components> void launch_probe(R*, std::size_t, Probe, R, std::size_t, cudaStream_t, int);
template <class R, int Components> void launch_max_entry(R const*, std::size_t, std::size_t*, cudaStream_t, int);

template <class S> void set_probe(CudaMatrix<S>& x, Probe kind, make_real_t<S> scale, std::size_t index)
{
  auto& buf = x.storage();
  auto stream = buf.resources().streams().acquire();
  cuda::ScopedDevice guard(stream.device());
  auto access = buf.write_synchronized_with(stream);
  launch_probe<make_real_t<S>, Complex<S> ? 2 : 1>(reinterpret_cast<make_real_t<S>*>(access.data()), x.size(), kind,
                                                   scale, index, stream.native_handle(), stream.device());
}

template <class S> std::size_t max_entry(CudaMatrix<S> const& x)
{
  auto& buf = x.storage();
  auto stream = buf.resources().streams().acquire();
  cuda::ScopedDevice guard(stream.device());
  auto access = buf.read_synchronized_with(stream);
  cuda::StreamAllocation<std::size_t> result(stream, 1, buf.device().capabilities().memory_pools_supported);
  launch_max_entry<make_real_t<S>, Complex<S> ? 2 : 1>(reinterpret_cast<make_real_t<S> const*>(access.data()), x.size(),
                                                       result.data(), stream.native_handle(), stream.device());
  std::size_t index;
  cuda::check(cudaMemcpyAsync(&index, result.data(), sizeof(index), cudaMemcpyDeviceToHost, stream.native_handle()),
              "read LU estimator index", stream.device());
  stream.synchronize();
  access.release_after_synchronization();
  return index;
}
#endif
} // namespace uni20::linalg::condition_detail
