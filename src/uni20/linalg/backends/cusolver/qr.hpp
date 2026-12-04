#pragma once

#include "qr_upper.hpp"
#include <algorithm>
#include <array>
#include <cuComplex.h>
#include <uni20/core/scalar_traits.hpp>
#include <uni20/linalg/backends/cusolver/workspace.hpp>
#include <uni20/linalg/dispatch.hpp>
#include <uni20/linalg/operation_tags.hpp>

namespace uni20::linalg::detail::cusolver_backend
{
template <class S>
concept QrScalar = CusolverRealScalar<S> || std::same_as<S, complex<float>> || std::same_as<S, complex<double>>;

template <QrScalar S, auto F, auto D, auto C, auto Z>
inline constexpr auto qr_routine = [] {
  if constexpr (std::same_as<S, float>)
    return F;
  else if constexpr (std::same_as<S, double>)
    return D;
  else if constexpr (std::same_as<S, complex<float>>)
    return C;
  else
    return Z;
}();

template <QrScalar S> auto* qr_native(S* p)
{
  if constexpr (std::same_as<S, complex<float>>)
    return reinterpret_cast<cuComplex*>(p);
  else if constexpr (std::same_as<S, complex<double>>)
    return reinterpret_cast<cuDoubleComplex*>(p);
  else
    return p;
}

// Full QR saves the upper trapezoid before orgqr overwrites it. Q-only needs neither output copy.
template <QrScalar R, class SaveR, class SaveQ>
void form_q(MatrixDescriptor<R> const& a, cusolver::ExecutionLease& execution, R* matrix, SaveR save_r, SaveQ save_q)
{
  auto& resources = a.data.buffer().resources();
  int const device = resources.device().ordinal();
  cuda::ScopedDevice guard(device);
  auto const& stream = execution.stream();
  auto handle = execution.handle().native_handle();
  auto const m = a.rows, n = a.columns, k = std::min(m, n), ld = a.leading_dimension;
  bool const pools = resources.device().capabilities().memory_pools_supported;
  StreamAllocation<R> tau(stream, k, pools);
  constexpr auto geqrf_size = qr_routine<R, cusolverDnSgeqrf_bufferSize, cusolverDnDgeqrf_bufferSize,
                                         cusolverDnCgeqrf_bufferSize, cusolverDnZgeqrf_bufferSize>;
  constexpr auto orgqr_size = qr_routine<R, cusolverDnSorgqr_bufferSize, cusolverDnDorgqr_bufferSize,
                                         cusolverDnCungqr_bufferSize, cusolverDnZungqr_bufferSize>;
  constexpr auto geqrf = qr_routine<R, cusolverDnSgeqrf, cusolverDnDgeqrf, cusolverDnCgeqrf, cusolverDnZgeqrf>;
  constexpr auto orgqr = qr_routine<R, cusolverDnSorgqr, cusolverDnDorgqr, cusolverDnCungqr, cusolverDnZungqr>;
  int first{}, second{};
  cusolver::check(geqrf_size(handle, m, n, qr_native(matrix), ld, &first), "geqrf_bufferSize", device);
  cusolver::check(orgqr_size(handle, m, k, k, qr_native(matrix), ld, qr_native(tau.data()), &second),
                  "orgqr_bufferSize", device);
  StreamAllocation<R> work(stream, std::max(first, second), pools);
  StreamAllocation<int> info(stream, 2, pools);
  cusolver::check(
      geqrf(handle, m, n, qr_native(matrix), ld, qr_native(tau.data()), qr_native(work.data()), first, info.data()),
      "geqrf", device);
  save_r(matrix);
  cusolver::check(orgqr(handle, m, k, k, qr_native(matrix), ld, qr_native(tau.data()), qr_native(work.data()), second,
                        info.data() + 1),
                  "orgqr", device);
  save_q(matrix);
  int status[2]{};
  cuda::check(cudaMemcpyAsync(status, info.data(), sizeof(status), cudaMemcpyDeviceToHost, stream.native_handle()),
              "copy QR status", device);
  stream.synchronize();
  ERROR_IF(status[0] || status[1], "cuSOLVER QR failed", status[0], status[1]);
}
} // namespace uni20::linalg::detail::cusolver_backend

namespace uni20::linalg
{
template <class A>
concept CusolverQrMatrix =
    MutableRankedStridedMdspecLike<A, 2> && detail::cusolver_backend::QrScalar<typename A::element_type> &&
    detail::cusolver_backend::RawWritableCudaMdspec<A, typename A::element_type, 2>;

template <CusolverQrMatrix A> consteval auto kernel_accepts_types(CusolverBackend, orthonormal_basis_op, A&)
{
  return kernel_types_maybe;
}

template <class A> KernelAttempt try_kernel(CusolverBackend, orthonormal_basis_op, A& work)
{
  using namespace detail::cusolver_backend;
  if (work.extent(0) < work.extent(1)) return KernelAttempt::unsupported_shape;
  if (work.extent(1) == 0) return KernelAttempt::success;
  auto a = try_matrix_descriptor(work);
  if (!a) return KernelAttempt::unsupported_layout;
  require_descriptor_range(a->data, required_elements(*a));
  auto execution = cusolver::execution_pool(a->data.buffer().resources()).acquire();
  auto access = a->data.buffer().write_synchronized_with(execution.stream());
  form_q(*a, execution, offset_pointer(access.data(), a->data.element_offset()), [](auto*) {}, [](auto*) {});
  access.release_after_synchronization();
  return KernelAttempt::success;
}

template <class Q, class R, class A>
concept CusolverQrOperands =
    CusolverQrMatrix<A> && detail::cusolver_backend::RawWritableCudaMdspec<Q, typename A::element_type, 2> &&
    detail::cusolver_backend::RawWritableCudaMdspec<R, typename A::element_type, 2>;

template <class Q, class R, class A>
  requires CusolverQrOperands<Q, R, A>
consteval auto kernel_accepts_types(CusolverBackend, qr_op, Q&, R&, A&)
{
  return kernel_types_maybe;
}

template <class L, class Q, class A>
  requires CusolverQrOperands<Q, L, A>
consteval auto kernel_accepts_types(CusolverBackend, lq_op, L&, Q&, A&)
{
  return kernel_types_maybe;
}

namespace detail::cusolver_backend
{
template <bool Transpose, class Q, class R, class A> KernelAttempt reduced_qr(Q& q, R& r, A& work)
{

  using S = typename A::value_type;
  auto const k = std::min(work.extent(0), work.extent(1));
  constexpr int row = Transpose ? 1 : 0, col = 1 - row;
  CHECK_EQUAL(q.extent(row), work.extent(row));
  CHECK_EQUAL(q.extent(col), k);
  CHECK_EQUAL(r.extent(row), k);
  CHECK_EQUAL(r.extent(col), work.extent(col));
  if (k == 0) return KernelAttempt::success;
  auto a = try_matrix_descriptor(work);
  auto qd = try_matrix_descriptor(q);
  auto rd = try_matrix_descriptor(r);
  if (!a || !qd || !rd) return KernelAttempt::unsupported_layout;
  auto& ab = a->data.buffer();
  auto& qb = qd->data.buffer();
  auto& rb = rd->data.buffer();
  if (qb.device() != ab.device() || rb.device() != ab.device()) return KernelAttempt::incompatible_devices;
  for (auto const* desc : {&*a, &*qd, &*rd})
    require_descriptor_range(desc->data, required_elements(*desc));

  auto const device = ab.device().ordinal();
  cuda::ScopedDevice guard(device);
  auto execution = cusolver::execution_pool(ab.resources()).acquire();
  auto const& stream = execution.stream();
  // Disjoint views may share a buffer. Acquire each completion ledger just once.
  std::array<std::optional<cuda::WriteAccess<S>>, 3> writes;
  auto acquire = [&](auto const& desc) -> S* {
    auto& buffer = desc.data.buffer();
    for (auto& write : writes)
    {
      if (!write) write.emplace(buffer.write_synchronized_with(stream));
      if (&write->storage() == &buffer) return offset_pointer(write->data(), desc.data.element_offset());
    }
    throw std::logic_error("QR has at most three buffers");
  };
  S* matrix = acquire(*a);
  S* qp = acquire(*qd);
  S* rp = acquire(*rd);
  auto copy_factor = [&](S* out, MatrixDescriptor<S> const& dest, S const* in, int ld, FactorCopy mode) {
    using Real = make_real_t<S>;
    copy_qr_factor<Complex<S> ? 2 : 1>(reinterpret_cast<Real*>(out), dest.leading_dimension,
                                       reinterpret_cast<Real const*>(in), ld, dest.rows, dest.columns, mode,
                                       stream.native_handle(), device);
  };
  if constexpr (Transpose)
  {
    // A^T = Q_t R_t gives A = R_t^T Q_t^T, including for complex A.
    MatrixDescriptor<S> at{a->data, a->columns, a->rows, a->columns};
    StreamAllocation<S> scratch(stream, required_elements(at), ab.device().capabilities().memory_pools_supported);
    copy_factor(scratch.data(), at, matrix, a->leading_dimension, FactorCopy::transpose);
    form_q(
        at, execution, scratch.data(),
        [&](S const* packed) { copy_factor(rp, *rd, packed, at.leading_dimension, FactorCopy::transpose_upper); },
        [&](S const* basis) { copy_factor(qp, *qd, basis, at.leading_dimension, FactorCopy::transpose); });
  }
  else
  {
    form_q(
        *a, execution, matrix,
        [&](S const* packed) { copy_factor(rp, *rd, packed, a->leading_dimension, FactorCopy::upper); },
        [&](S const* basis) {
          cuda::check(cudaMemcpy2DAsync(qp, sizeof(S) * qd->leading_dimension, basis, sizeof(S) * a->leading_dimension,
                                        sizeof(S) * qd->rows, qd->columns, cudaMemcpyDeviceToDevice,
                                        stream.native_handle()),
                      "copy reduced QR basis", device);
        });
  }
  for (auto& write : writes)
    if (write) write->release_after_synchronization();
  return KernelAttempt::success;
}
} // namespace detail::cusolver_backend

template <class Q, class R, class A> KernelAttempt try_kernel(CusolverBackend, qr_op, Q& q, R& r, A& work)
{
  return detail::cusolver_backend::reduced_qr<false>(q, r, work);
}

template <class L, class Q, class A> KernelAttempt try_kernel(CusolverBackend, lq_op, L& l, Q& q, A& work)
{
  return detail::cusolver_backend::reduced_qr<true>(q, l, work);
}
} // namespace uni20::linalg
