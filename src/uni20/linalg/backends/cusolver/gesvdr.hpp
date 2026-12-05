#pragma once

#include "host_memory.hpp"
#include <uni20/linalg/backends/cusolver/workspace.hpp>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

namespace uni20::linalg
{
/// \brief Requested Xgesvdr rank, sketch settings and singular vectors.
struct CudaGesvdrOptions
{
    index_type rank;
    index_type oversampling = 8;
    index_type power_iterations = 2;
    bool left_vectors = true;
    bool right_vectors = true;
};

namespace detail::cusolver_backend
{
// The provider documents square backing arrays for requested vectors even in its reduced mode.
template <class R> std::size_t gesvdr_vector_workspace(std::size_t n, bool wanted)
{
  if (!wanted) return 0;
  if (n > (std::numeric_limits<std::size_t>::max() / sizeof(R)) / n)
    throw std::length_error("Xgesvdr vector storage exceeds the addressable size");
  return n * n;
}

template <CusolverScalar S>
void execute_gesvdr(std::int64_t m, std::int64_t n, CudaGesvdrOptions opts, cuda::CudaBuffer<S>& work,
                    cuda::CudaBuffer<make_real_t<S>>& values, cuda::CudaBuffer<S>& left, cuda::CudaBuffer<S>& right)
{
  using R = make_real_t<S>;
  auto& resources = work.resources();
  auto const device = resources.device().ordinal();
  cuda::ScopedDevice guard(device);
  auto lease = cusolver::execution_pool(resources).acquire();
  auto const& stream = lease.stream();
  auto handle = lease.handle().native_handle();
  cusolverDnParams_t raw = nullptr;
  cusolver::check(cusolverDnCreateParams(&raw), "create Xgesvdr parameters", device);
  std::unique_ptr<std::remove_pointer_t<cusolverDnParams_t>, decltype(&cusolverDnDestroyParams)> params(
      raw, cusolverDnDestroyParams);

  bool const pools = resources.device().capabilities().memory_pools_supported;
  StreamAllocation<R> s(stream, std::min(m, n), pools);
  StreamAllocation<S> u(stream, gesvdr_vector_workspace<S>(m, opts.left_vectors), pools);
  StreamAllocation<S> v(stream, gesvdr_vector_workspace<S>(n, opts.right_vectors), pools);
  auto a = work.write_synchronized_with(stream);
  constexpr auto dtype = select_by_scalar<S, CUDA_R_32F, CUDA_R_64F, CUDA_C_32F, CUDA_C_64F>;
  constexpr auto real_type = std::same_as<R, float> ? CUDA_R_32F : CUDA_R_64F;
  auto invoke = [&](auto fn, auto... workspace) {
    return fn(handle, params.get(), opts.left_vectors ? 'S' : 'N', opts.right_vectors ? 'S' : 'N', m, n, opts.rank,
              opts.oversampling, opts.power_iterations, dtype, a.data(), m, real_type, s.data(), dtype, u.data(), m,
              dtype, v.data(), n, dtype, workspace...);
  };
  std::size_t device_bytes{}, host_bytes{};
  cusolver::check(invoke(cusolverDnXgesvdr_bufferSize, &device_bytes, &host_bytes), "Xgesvdr_bufferSize", device);
  StreamAllocation<std::byte> scratch(stream, device_bytes, pools);
  StreamAllocation<int> info(stream, 1, pools);
  std::vector<std::byte> host(host_bytes);
  auto sw = values.write_synchronized_with(stream);
  std::optional<cuda::WriteAccess<S>> uw, vw;
  if (opts.left_vectors) uw.emplace(left.write_synchronized_with(stream));
  if (opts.right_vectors) vw.emplace(right.write_synchronized_with(stream));
  auto compact = [&]<class T>(cuda::WriteAccess<T> const& output, T const* source) {
    cuda::check(
        cudaMemcpyAsync(output.data(), source, output.size_bytes(), cudaMemcpyDeviceToDevice, stream.native_handle()),
        "copy compact Xgesvdr factors", device);
  };
  int status{};
  submit_with_host_memory(stream, [&] {
    cusolver::check(invoke(cusolverDnXgesvdr, scratch.data(), device_bytes, host.data(), host_bytes, info.data()),
                    "Xgesvdr", device);
    compact(sw, s.data());
    if (uw) compact(*uw, u.data());
    if (vw) compact(*vw, v.data());
    cuda::check(cudaMemcpyAsync(&status, info.data(), sizeof(status), cudaMemcpyDeviceToHost, stream.native_handle()),
                "read Xgesvdr status", device);
  });
  a.release_after_synchronization();
  sw.release_after_synchronization();
  if (uw) uw->release_after_synchronization();
  if (vw) vw->release_after_synchronization();
  ERROR_IF(status != 0, "cuSOLVER Xgesvdr failed", status);
}
} // namespace detail::cusolver_backend
} // namespace uni20::linalg
