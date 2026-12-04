#pragma once

#include "eigenvectors.hpp"
#include "generic.hpp"
#include <span>
#include <uni20/linalg/dispatch.hpp>
#include <uni20/linalg/operation_tags.hpp>
#include <vector>

namespace uni20::linalg
{
template <class A, class C, class V>
  requires detail::cusolver_backend::DenseScalar<typename A::value_type> &&
           detail::cusolver_backend::RawWritableCudaMdspec<A, typename A::value_type, 2> &&
           std::same_as<C, complex<make_real_t<typename A::value_type>>> &&
           detail::cusolver_backend::RawWritableCudaMdspec<V, C, 2>
consteval auto kernel_accepts_types(CusolverBackend, nonsymmetric_eigen_op, A&, std::span<C>, V&)
{
  return kernel_types_maybe;
}

template <class A, class C, class V>
KernelAttempt try_kernel(CusolverBackend, nonsymmetric_eigen_op op, A& a, std::span<C> values, V& vectors)
{
  using namespace detail::cusolver_backend;
  CHECK_EQUAL(a.extent(0), a.extent(1));
  CHECK_EQUAL(std::size_t(a.extent(0)), values.size());
  if (op.compute_right_vectors)
  {
    CHECK_EQUAL(vectors.extent(0), a.extent(0));
    CHECK_EQUAL(vectors.extent(1), a.extent(0));
  }
  if (values.empty()) return KernelAttempt::success;
#if UNI20_CUSOLVER_HAS_XGEEV
  using S = typename A::value_type;
  using R = make_real_t<S>;
  auto ad = try_matrix_descriptor(a);
  auto vd = op.compute_right_vectors ? try_matrix_descriptor(vectors) : std::nullopt;
  if (!ad || (op.compute_right_vectors && !vd)) return KernelAttempt::unsupported_layout;
  auto& ab = ad->data.buffer();
  if (vd && ab.device() != vd->data.buffer().device()) return KernelAttempt::incompatible_devices;
  // Xgeev accepts 64-bit dimensions but requires n * ld < 2^31 for its matrices.
  auto const max_span = std::numeric_limits<int>::max();
  if (ad->leading_dimension > max_span / ad->rows || (Complex<S> && vd && vd->leading_dimension > max_span / ad->rows))
    return KernelAttempt::unsupported_shape;
  require_descriptor_range(ad->data, required_elements(*ad));
  if (vd) require_descriptor_range(vd->data, required_elements(*vd));
  auto device = ab.device().ordinal();
  cuda::ScopedDevice guard(device);
  auto execution = cusolver::execution_pool(ab.resources()).acquire();
  auto const& stream = execution.stream();
  auto handle = execution.handle().native_handle();
  auto params = make_parameters(device);
  bool pools = ab.device().capabilities().memory_pools_supported;
  int n = ad->rows;
  auto aw = ab.write_synchronized_with(stream);
  auto ap = aw.data() + ad->data.element_offset();
  std::optional<cuda::WriteAccess<C>> vw;
  C* vp = nullptr;
  if (vd)
  {
    if constexpr (std::same_as<S, C>)
      if (&ab == &vd->data.buffer()) vp = aw.data() + vd->data.element_offset();
    if (!vp)
    {
      vw.emplace(vd->data.buffer().write_synchronized_with(stream));
      vp = vw->data() + vd->data.element_offset();
    }
  }
  StreamAllocation<R> packed(stream, vd && !Complex<S> ? std::size_t(n) * n : 0, pools);
  void* vr = Complex<S> ? static_cast<void*>(vp) : static_cast<void*>(packed.data());
  int ldvr = vd ? (Complex<S> ? vd->leading_dimension : n) : 1;
  StreamAllocation<C> w(stream, n, pools);
  StreamAllocation<int> info(stream, 1, pools);
  auto job = vd ? CUSOLVER_EIG_MODE_VECTOR : CUSOLVER_EIG_MODE_NOVECTOR;
  constexpr auto type = data_type<S>(), wt = data_type<C>();
  std::size_t db{}, hb{};
  cusolver::check(cusolverDnXgeev_bufferSize(handle, params.get(), CUSOLVER_EIG_MODE_NOVECTOR, job, n, type, ap,
                                             ad->leading_dimension, wt, w.data(), type, nullptr, 1, type, vr, ldvr,
                                             type, &db, &hb),
                  "Xgeev_bufferSize", device);
  StreamAllocation<std::byte> scratch(stream, db, pools);
  std::vector<std::byte> host(hb);
  cusolver::check(cusolverDnXgeev(handle, params.get(), CUSOLVER_EIG_MODE_NOVECTOR, job, n, type, ap,
                                  ad->leading_dimension, wt, w.data(), type, nullptr, 1, type, vr, ldvr, type,
                                  scratch.data(), db, host.data(), hb, info.data()),
                  "Xgeev", device);
  int code = read_scalar(info.data(), stream);
  ERROR_IF(code < 0, "cuSOLVER Xgeev reported an invalid argument", code);
  ERROR_IF(code > 0, "cuSOLVER Xgeev failed to converge", code);
  if constexpr (!Complex<S>)
    if (vd)
      unpack_real_eigenvectors(reinterpret_cast<R*>(vp), vd->leading_dimension, packed.data(),
                               reinterpret_cast<R const*>(w.data()), n, stream.native_handle(), device);
  cuda::check(
      cudaMemcpyAsync(values.data(), w.data(), values.size_bytes(), cudaMemcpyDeviceToHost, stream.native_handle()),
      "copy cuSOLVER eigenvalues", device);
  stream.synchronize();
  aw.release_after_synchronization();
  if (vw) vw->release_after_synchronization();
  return KernelAttempt::success;
#else
  // Xgeev first shipped in CUDA 12.6.
  return KernelAttempt::unsupported_instance;
#endif
}
} // namespace uni20::linalg
