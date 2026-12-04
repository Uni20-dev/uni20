#pragma once
#include "generic.hpp"
#include <span>
#include <uni20/linalg/dispatch.hpp>
#include <uni20/linalg/operation_tags.hpp>
#include <vector>

namespace uni20::linalg
{
template <>
inline constexpr std::string_view kernel_api_version_requirement<CusolverBackend, symmetric_tridiagonal_eigen_op> =
    "cusolverDnXstedc requires CUDA 13.2 Update 1 or newer";

template <detail::cusolver_backend::CusolverRealScalar R, class V>
  requires detail::cusolver_backend::RawWritableCudaMdspec<V, R, 2>
consteval auto kernel_accepts_types(CusolverBackend, symmetric_tridiagonal_eigen_op, std::span<R>, std::span<R>, V&)
{
  return kernel_types_maybe;
}

template <class R, class V>
KernelAttempt try_kernel(CusolverBackend, symmetric_tridiagonal_eigen_op op, std::span<R> diagonal, std::span<R> off,
                         V& vectors)
{
  using namespace detail::cusolver_backend;
  auto n = diagonal.size();
  CHECK_EQUAL(off.size(), n ? n - 1 : 0);
  if (op.compute_vectors)
  {
    CHECK_EQUAL(std::size_t(vectors.extent(0)), n);
    CHECK_EQUAL(std::size_t(vectors.extent(1)), n);
  }
  if (!n) return KernelAttempt::success;
#if UNI20_CUSOLVER_HAS_XSTEDC
  auto vd = op.compute_vectors ? try_matrix_descriptor(vectors) : std::nullopt;
  if (op.compute_vectors && !vd) return KernelAttempt::unsupported_layout;
  if (vd) require_descriptor_range(vd->data, required_elements(*vd));
  auto vdata = vectors.data_descriptor();
  auto& resources = vdata ? vdata.buffer().resources() : cuda::device_resources();
  int device = resources.device().ordinal();
  cuda::ScopedDevice guard(device);
  auto execution = cusolver::execution_pool(resources).acquire();
  auto const& stream = execution.stream();
  auto handle = execution.handle().native_handle();
  bool pools = resources.device().capabilities().memory_pools_supported;
  auto params = make_parameters(device);
  StreamAllocation<R> d(stream, n, pools), e(stream, std::max<std::size_t>(1, off.size()), pools);
  std::optional<cuda::WriteAccess<R>> vw;
  R* z = nullptr;
  if (vd)
  {
    vw.emplace(vd->data.buffer().write_synchronized_with(stream));
    z = vw->data() + vd->data.element_offset();
  }
  auto comp = vd ? CUSOLVER_EIG_COMP_I : CUSOLVER_EIG_COMP_N;
  bool const stage_z = vd && !vd->has_full_columns();
  StreamAllocation<R> compact(stream, stage_z ? n * n : 0, pools);
  auto* provider_z = stage_z ? compact.data() : z;
  int ld = vd ? (stage_z ? vd->rows : vd->leading_dimension) : 1;
  auto type = data_type<R>();
  std::size_t db{}, hb{};
  cusolver::check(cusolverDnXstedc_bufferSize(handle, params.get(), comp, n, type, d.data(), e.data(), type, provider_z,
                                              ld, type, &db, &hb),
                  "Xstedc_bufferSize", device);
  StreamAllocation<std::byte> scratch(stream, db, pools);
  StreamAllocation<int> info(stream, 1, pools);
  std::vector<std::byte> host(hb);
  int code{};
  // CUDA may still be reading pinned caller storage if a later upload or provider call throws.
  // Keep the spans, host workspace and diagnostic alive until this stream has drained.
  try
  {
    cuda::check(cudaMemcpyAsync(d.data(), diagonal.data(), diagonal.size_bytes(), cudaMemcpyHostToDevice,
                                stream.native_handle()),
                "upload tridiagonal diagonal", device);
    if (!off.empty())
      cuda::check(
          cudaMemcpyAsync(e.data(), off.data(), off.size_bytes(), cudaMemcpyHostToDevice, stream.native_handle()),
          "upload tridiagonal subdiagonal", device);
    cusolver::check(cusolverDnXstedc(handle, params.get(), comp, n, type, d.data(), e.data(), type, provider_z, ld,
                                     type, scratch.data(), db, host.data(), hb, info.data()),
                    "Xstedc", device);
    cuda::check(cudaMemcpyAsync(&code, info.data(), sizeof(code), cudaMemcpyDeviceToHost, stream.native_handle()),
                "read cuSOLVER diagnostic", device);
    stream.synchronize();
    ERROR_IF(code < 0, "cuSOLVER Xstedc reported an invalid argument", code);
    ERROR_IF(code > 0, "cuSOLVER Xstedc failed to converge", code);
    if (stage_z) copy_square(z, vd->leading_dimension, provider_z, ld, n, stream);
    cuda::check(cudaMemcpyAsync(diagonal.data(), d.data(), diagonal.size_bytes(), cudaMemcpyDeviceToHost,
                                stream.native_handle()),
                "copy tridiagonal eigenvalues", device);
    stream.synchronize();
  }
  catch (...)
  {
    cuda::detail::check_cuda_cleanup(cudaStreamSynchronize(stream.native_handle()), "drain Xstedc host memory", device);
    throw;
  }
  if (vw) vw->release_after_synchronization();
  return KernelAttempt::success;
#else
  return KernelAttempt::api_version_too_old;
#endif
}
} // namespace uni20::linalg
