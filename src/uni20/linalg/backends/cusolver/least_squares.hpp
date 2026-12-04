#pragma once

#include "generic.hpp"
#include "lu_checks.hpp"
#include "qr_routines.hpp"
#include <uni20/backend/cublas/gemm.hpp>
#include <uni20/linalg/backends/cuda/matrix_kernels.hpp>
#include <uni20/linalg/backends/least_squares_common.hpp>

namespace uni20::linalg::detail::cusolver_backend
{
template <class A, class S>
concept ReadableLeastSquaresMatrix =
    RankedStridedMdspecLike<A, 2> && cuda::BufferMdspec<A> && std::same_as<typename A::element_type, S const> &&
    std::same_as<typename A::accessor_type, cuda::CudaPointerAccessor<S const>>;

template <class S>
void copy_columns(S* dest, int ldd, S const* src, int lds, int rows, int cols, cuda::Stream const& stream)
{
  cuda::check(cudaMemcpy2DAsync(dest, sizeof(S) * ldd, src, sizeof(S) * lds, sizeof(S) * rows, cols,
                                cudaMemcpyDeviceToDevice, stream.native_handle()),
              "copy least-squares workspace", stream.device());
}

// Overwrite A with its compact QR and B with Q^H B. Both columns have pitch m.
template <QrScalar S>
void project_rhs(cusolver::ExecutionLease& execution, int m, int n, int nrhs, S* a, S* b, bool pools)
{
  auto const& stream = execution.stream();
  auto device = stream.device();
  auto handle = execution.handle().native_handle();
  constexpr auto geqrf_size = qr_routine<S, cusolverDnSgeqrf_bufferSize, cusolverDnDgeqrf_bufferSize,
                                         cusolverDnCgeqrf_bufferSize, cusolverDnZgeqrf_bufferSize>;
  constexpr auto geqrf = qr_routine<S, cusolverDnSgeqrf, cusolverDnDgeqrf, cusolverDnCgeqrf, cusolverDnZgeqrf>;
  constexpr auto mqr_size = qr_routine<S, cusolverDnSormqr_bufferSize, cusolverDnDormqr_bufferSize,
                                       cusolverDnCunmqr_bufferSize, cusolverDnZunmqr_bufferSize>;
  constexpr auto mqr = qr_routine<S, cusolverDnSormqr, cusolverDnDormqr, cusolverDnCunmqr, cusolverDnZunmqr>;
  constexpr auto trans = Complex<S> ? CUBLAS_OP_C : CUBLAS_OP_T;
  StreamAllocation<S> tau(stream, n, pools);
  auto ap = qr_native(a), bp = qr_native(b), tp = qr_native(tau.data());
  int first{}, second{};
  cusolver::check(geqrf_size(handle, m, n, ap, m, &first), "geqrf_bufferSize", device);
  cusolver::check(mqr_size(handle, CUBLAS_SIDE_LEFT, trans, m, nrhs, n, ap, m, tp, bp, m, &second),
                  "ormqr/unmqr_bufferSize", device);
  StreamAllocation<S> scratch(stream, std::max(first, second), pools);
  StreamAllocation<int> info(stream, 1, pools);
  auto wp = qr_native(scratch.data());
  cusolver::check(geqrf(handle, m, n, ap, m, tp, wp, first, info.data()), "geqrf", device);
  int code = read_scalar(info.data(), stream);
  ERROR_IF(code != 0, "cuSOLVER geqrf failed", code);
  cusolver::check(mqr(handle, CUBLAS_SIDE_LEFT, trans, m, nrhs, n, ap, m, tp, bp, m, wp, second, info.data()),
                  "ormqr/unmqr", device);
  code = read_scalar(info.data(), stream);
  ERROR_IF(code != 0, "cuSOLVER ormqr/unmqr failed", code);
}

template <QrScalar S>
LeastSquaresInfo solve_least_squares(cusolver::ExecutionLease& execution, bool pools,
                                     MatrixDescriptor<S const> const* a, S const* ap,
                                     MatrixDescriptor<S const> const& b, S const* bp, S* solution,
                                     std::span<make_real_t<S>> residuals, make_real_t<S> tolerance)
{
  using R = make_real_t<S>;
  auto const& stream = execution.stream();
  int device = stream.device(), m = b.rows, nrhs = b.columns, n = a ? a->columns : 0;
  StreamAllocation<MatrixRange<R>> range(stream, max_range_blocks, pools);
  auto inspect = [&](S const* input, int rows, int cols, int ld) {
    inspect_matrix(input, rows, cols, ld, range.data(), stream.native_handle(), device);
    return read_scalar(range.data(), stream);
  };
  if (inspect(bp, m, nrhs, b.leading_dimension).nonfinite) return {.status = LeastSquaresStatus::nonfinite_input};

  // A zero-column coefficient matrix has a unique empty solution and residual -B.
  S const* residual = bp;
  int ldr = b.leading_dimension;
  StreamAllocation<S> error(stream, n ? std::size_t(m) * nrhs : 0, pools);
  if (n)
  {
    auto initial = inspect(ap, m, n, a->leading_dimension);
    if (initial.nonfinite) return {.status = LeastSquaresStatus::nonfinite_input};
    R scale = initial.scale * initial.unit;
    if (!uni20::isfinite(scale)) return {.status = LeastSquaresStatus::nonfinite_result};
    StreamAllocation<S> qr(stream, std::size_t(m) * n, pools);
    copy_columns(qr.data(), m, ap, a->leading_dimension, m, n, stream);
    copy_columns(solution, m, bp, b.leading_dimension, m, nrhs, stream);
    project_rhs(execution, m, n, nrhs, qr.data(), solution, pools);
    if (inspect(qr.data(), m, n, m).nonfinite || inspect(solution, m, nrhs, m).nonfinite)
      return {.status = LeastSquaresStatus::nonfinite_result};
    StreamAllocation<int> first(stream, 1, pools);
    inspect_qr_diagonal(qr.data(), n, m, scale, tolerance, first.data(), stream.native_handle(), device);
    int k = read_scalar(first.data(), stream);
    if (k < n)
    {
      auto diagonal = read_scalar(qr.data() + std::size_t(k) * m + k, stream);
      if (!uni20::isfinite(math::abs(diagonal))) return {.status = LeastSquaresStatus::nonfinite_result};
      return {.status = diagonal == S{} ? LeastSquaresStatus::zero_diagonal : LeastSquaresStatus::small_diagonal,
              .column = std::size_t(k)};
    }
    auto blas = execution.handle().blas_handle(stream);
    S one{1};
    constexpr auto trsm = qr_routine<S, cublasStrsm, cublasDtrsm, cublasCtrsm, cublasZtrsm>;
    uni20::cublas::check(trsm(blas, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n,
                              nrhs, qr_native(&one), qr_native(qr.data()), m, qr_native(solution), m),
                         "trsm", device);
    if (inspect(solution, n, nrhs, m).nonfinite) return {.status = LeastSquaresStatus::nonfinite_result};

    copy_columns(error.data(), m, bp, b.leading_dimension, m, nrhs, stream);
    int lda = a->leading_dimension;
    if (!a->has_full_columns())
    {
      // TRSM consumed the QR factors. Reuse that storage for the original matrix in A*X-B.
      copy_columns(qr.data(), m, ap, lda, m, n, stream);
      ap = qr.data();
      lda = m;
    }
    uni20::cublas::detail::gemm_call(blas, CUBLAS_OP_N, CUBLAS_OP_N, m, nrhs, n, one, ap, lda, solution, m, S{-1},
                                     error.data(), m, device);
    residual = error.data();
    ldr = m;
  }
  StreamAllocation<R> norms(stream, nrhs, pools);
  for (int j = 0; j < nrhs; ++j)
    detail::cuda_reference::enqueue_matrix_norm<R, Complex<S> ? 2 : 1>(
        {m, 1, {0, 1, ldr}}, reinterpret_cast<R const*>(residual + std::size_t(j) * ldr), norms.data() + j,
        MatrixNorm::Frobenius, stream.native_handle(), device);
  std::vector<R> host(nrhs);
  cuda::check(cudaMemcpyAsync(host.data(), norms.data(), host.size() * sizeof(R), cudaMemcpyDeviceToHost,
                              stream.native_handle()),
              "read least-squares residuals", device);
  stream.synchronize();
  for (R v : host)
    if (!uni20::isfinite(v)) return {.status = LeastSquaresStatus::nonfinite_result};
  std::copy(host.begin(), host.end(), residuals.begin());
  return {};
}
} // namespace uni20::linalg::detail::cusolver_backend

namespace uni20::linalg
{
template <class X, class A, class B>
  requires detail::cusolver_backend::DenseScalar<typename X::value_type> &&
           detail::cusolver_backend::RawWritableCudaMdspec<X, typename X::value_type, 2> &&
           detail::cusolver_backend::ReadableLeastSquaresMatrix<A, typename X::value_type> &&
           detail::cusolver_backend::ReadableLeastSquaresMatrix<B, typename X::value_type>
consteval auto kernel_accepts_types(CusolverBackend, least_squares_op, X&, A&, B&,
                                    std::span<make_real_t<typename X::value_type>>, LeastSquaresInfo&,
                                    LeastSquaresOptions<make_real_t<typename X::value_type>> const&)
{
  return kernel_types_maybe;
}

template <class X, class A, class B>
KernelAttempt try_kernel(CusolverBackend, least_squares_op, X& x, A& a, B& b,
                         std::span<make_real_t<typename X::value_type>> residuals, LeastSquaresInfo& info,
                         LeastSquaresOptions<make_real_t<typename X::value_type>> const& options)
{
  using namespace detail::cusolver_backend;
  using S = typename X::value_type;
  least_squares_detail::require_options(options);
  CHECK(a.extent(0) >= a.extent(1));
  CHECK_EQUAL(a.extent(0), b.extent(0));
  CHECK_EQUAL(x.extent(0), a.extent(1));
  CHECK_EQUAL(x.extent(1), b.extent(1));
  CHECK_EQUAL(residuals.size(), std::size_t(b.extent(1)));
  if (!b.extent(0) || !b.extent(1))
  {
    std::ranges::fill(residuals, make_real_t<S>{});
    info = {};
    return KernelAttempt::success;
  }
  auto bd = try_matrix_descriptor(b);
  bool nonempty = a.extent(1) != 0;
  std::optional<MatrixDescriptor<S const>> ad;
  std::optional<MatrixDescriptor<S>> xd;
  if (nonempty)
  {
    ad = try_matrix_descriptor(a);
    xd = try_matrix_descriptor(x);
  }
  if (!bd || (nonempty && (!ad || !xd))) return KernelAttempt::unsupported_layout;
  auto& bb = bd->data.buffer();
  if (nonempty && (ad->data.buffer().device() != bb.device() || xd->data.buffer().device() != bb.device()))
    return KernelAttempt::incompatible_devices;
  require_descriptor_range(bd->data, required_elements(*bd));
  if (nonempty)
  {
    require_descriptor_range(ad->data, required_elements(*ad));
    require_descriptor_range(xd->data, required_elements(*xd));
  }
  cuda::ScopedDevice guard(bb.device().ordinal());
  auto execution = cusolver::execution_pool(bb.resources()).acquire();
  auto const& stream = execution.stream();
  bool pools = bb.device().capabilities().memory_pools_supported;
  StreamAllocation<S> solution(stream, nonempty ? std::size_t(bd->rows) * bd->columns : 0, pools);
  {
    auto br = bb.read_synchronized_with(stream);
    std::optional<cuda::ReadAccess<S>> ar;
    S const* ap = nullptr;
    if (ad)
    {
      if (&bb != &ad->data.buffer()) ar.emplace(ad->data.buffer().read_synchronized_with(stream));
      ap = (ar ? ar->data() : br.data()) + ad->data.element_offset();
    }
    info = solve_least_squares(execution, pools, ad ? &*ad : nullptr, ap, *bd, br.data() + bd->data.element_offset(),
                               solution.data(), residuals, options.relative_diagonal_tolerance);
    br.release_after_synchronization();
    if (ar) ar->release_after_synchronization();
  }
  if (xd && info.succeeded())
  {
    auto output = xd->data.buffer().write_synchronized_with(stream);
    copy_columns(output.data() + xd->data.element_offset(), xd->leading_dimension, solution.data(), bd->rows, xd->rows,
                 xd->columns, stream);
    stream.synchronize();
    output.release_after_synchronization();
  }
  return KernelAttempt::success;
}
} // namespace uni20::linalg
