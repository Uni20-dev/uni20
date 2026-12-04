#pragma once

#include "lu_checks.hpp"
#include "workspace.hpp"
#include <uni20/linalg/backends/linear_solve_common.hpp>
#include <uni20/linalg/dispatch.hpp>
#include <uni20/linalg/operation_tags.hpp>

#include <memory>
#include <vector>

namespace uni20::linalg::detail::cusolver_backend
{
template <class S>
concept DenseScalar =
    std::same_as<S, float> || std::same_as<S, double> || std::same_as<S, cfloat> || std::same_as<S, cdouble>;

template <DenseScalar S> constexpr cudaDataType data_type()
{
  if constexpr (std::same_as<S, float>) return CUDA_R_32F;
  if constexpr (std::same_as<S, double>) return CUDA_R_64F;
  if constexpr (std::same_as<S, cfloat>) return CUDA_C_32F;
  return CUDA_C_64F;
}

inline auto make_parameters(int device)
{
  cusolverDnParams_t raw = nullptr;
  cusolver::check(cusolverDnCreateParams(&raw), "cusolverDnCreateParams", device);
  return std::unique_ptr<std::remove_pointer_t<cusolverDnParams_t>, decltype(&cusolverDnDestroyParams)>(
      raw, cusolverDnDestroyParams);
}

template <class T> T read_scalar(T const* src, cuda::Stream const& stream)
{
  T result;
  cuda::check(cudaMemcpyAsync(&result, src, sizeof(T), cudaMemcpyDeviceToHost, stream.native_handle()),
              "read cuSOLVER diagnostic", stream.device());
  stream.synchronize();
  return result;
}

template <DenseScalar S> class LuExecution {
    using R = make_real_t<S>;

  public:
    explicit LuExecution(cuda::DeviceResources& resources)
        : lease_(cusolver::execution_pool(resources).acquire()), params_(make_parameters(this->stream().device())),
          pools_(resources.device().capabilities().memory_pools_supported), info_(this->stream(), 1, pools_),
          range_(this->stream(), max_range_blocks, pools_)
    {}

    cuda::Stream const& stream() const { return lease_.stream(); }
    bool pools() const { return pools_; }

    MatrixRange<R> inspect(S const* a, int rows, int cols, int ld)
    {
      auto const& s = this->stream();
      inspect_matrix(a, rows, cols, ld, range_.data(), s.native_handle(), s.device());
      return read_scalar(range_.data(), s);
    }

    // Positive GETRF info is the singular pivot in the recoverable solve API.
    SolveInfo factor(S* a, int n, int ld, std::int64_t* pivots, MatrixRange<R> scale, R tolerance,
                     bool reject_magnitude_overflow)
    {
      auto const& s = this->stream();
      auto h = lease_.handle().native_handle();
      constexpr auto type = data_type<S>();
      std::size_t device_bytes{}, host_bytes{};
      cusolver::check(
          cusolverDnXgetrf_bufferSize(h, params_.get(), n, n, type, a, ld, type, &device_bytes, &host_bytes),
          "Xgetrf_bufferSize", s.device());
      StreamAllocation<std::byte> workspace(s, device_bytes, pools_);
      std::vector<std::byte> host(host_bytes);
      cusolver::check(cusolverDnXgetrf(h, params_.get(), n, n, type, a, ld, pivots, type, workspace.data(),
                                       device_bytes, host.data(), host_bytes, info_.data()),
                      "Xgetrf", s.device());
      int code = read_scalar(info_.data(), s);
      ERROR_IF(code < 0, "cuSOLVER Xgetrf reported an invalid argument", code);
      if (this->inspect(a, n, n, ld).nonfinite) return {.status = SolveStatus::nonfinite_result};
      if (code > 0) return {.status = SolveStatus::singular, .pivot = std::size_t(code - 1)};
      if (tolerance > 0 || (Complex<S> && reject_magnitude_overflow))
      {
        inspect_pivots(a, n, ld, scale, tolerance, reject_magnitude_overflow, info_.data(), s.native_handle(),
                       s.device());
        int column = read_scalar(info_.data(), s);
        if (column < 0) return {.status = SolveStatus::nonfinite_result};
        if (column < n) return {.status = SolveStatus::small_pivot, .pivot = std::size_t(column)};
      }
      return {};
    }

    SolveInfo solve(S const* a, int n, int ld, std::int64_t const* pivots, S* b, int cols, int ldb,
                    bool adjoint = false)
    {
      auto const& s = this->stream();
      constexpr auto type = data_type<S>();
      cusolver::check(cusolverDnXgetrs(lease_.handle().native_handle(), params_.get(),
                                       adjoint ? (Complex<S> ? CUBLAS_OP_C : CUBLAS_OP_T) : CUBLAS_OP_N, n, cols, type,
                                       a, ld, pivots, type, b, ldb, info_.data()),
                      "Xgetrs", s.device());
      auto code = read_scalar(info_.data(), s);
      ERROR_IF(code != 0, "cuSOLVER Xgetrs failed", code);
      if (this->inspect(b, n, cols, ldb).nonfinite) return {.status = SolveStatus::nonfinite_result};
      return {};
    }

  private:
    cusolver::ExecutionLease lease_;
    decltype(make_parameters(0)) params_;
    bool pools_;
    StreamAllocation<int> info_;
    StreamAllocation<MatrixRange<R>> range_;
};

template <class A>
concept WritableSolveMatrix =
    DenseScalar<typename A::value_type> && RawWritableCudaMdspec<A, typename A::value_type, 2>;
} // namespace uni20::linalg::detail::cusolver_backend

namespace uni20::linalg
{
template <detail::cusolver_backend::WritableSolveMatrix A, detail::cusolver_backend::WritableSolveMatrix B>
  requires std::same_as<typename A::value_type, typename B::value_type>
consteval auto kernel_accepts_types(CusolverBackend, linear_solve_op, A&, B&, SolveInfo&,
                                    SolveOptions<make_real_t<typename A::value_type>> const&)
{
  return kernel_types_maybe;
}

template <class A, class B>
KernelAttempt try_kernel(CusolverBackend, linear_solve_op, A& a, B& b, SolveInfo& info,
                         SolveOptions<make_real_t<typename A::value_type>> const& options)
{
  using namespace detail::cusolver_backend;
  using S = typename A::value_type;
  detail::require_solve_options(options);
  CHECK_EQUAL(a.extent(0), a.extent(1));
  CHECK_EQUAL(a.extent(0), b.extent(0));
  if (!a.extent(0) || !b.extent(1))
  {
    info = {};
    return KernelAttempt::success;
  }
  auto lhs = try_matrix_descriptor(a), rhs = try_matrix_descriptor(b);
  if (!lhs || !rhs) return KernelAttempt::unsupported_layout;
  auto& ab = lhs->data.buffer();
  auto& bb = rhs->data.buffer();
  if (ab.device() != bb.device()) return KernelAttempt::incompatible_devices;
  cuda::ScopedDevice guard(ab.device().ordinal());
  LuExecution<S> execution(ab.resources());
  auto const& stream = execution.stream();
  auto aw = ab.write_synchronized_with(stream);
  std::optional<cuda::WriteAccess<S>> bw;
  if (&ab != &bb) bw.emplace(bb.write_synchronized_with(stream));
  SolverMatrix factors(*lhs, aw.data() + lhs->data.element_offset(), stream);
  auto* ap = factors.data();
  SolverMatrix solution(*rhs, (bw ? bw->data() : aw.data()) + rhs->data.element_offset(), stream, factors);
  auto* bp = solution.data();
  auto const n = lhs->rows, ld = factors.ld(), cols = rhs->columns, ldb = solution.ld();
  auto initial = execution.inspect(ap, n, n, ld);
  if (initial.nonfinite || execution.inspect(bp, n, cols, ldb).nonfinite)
    info = {.status = SolveStatus::nonfinite_input};
  else if (!uni20::isfinite(initial.scale * initial.unit))
    info = {.status = SolveStatus::nonfinite_result};
  else
  {
    StreamAllocation<std::int64_t> pivots(stream, n, execution.pools());
    info = execution.factor(ap, n, ld, pivots.data(), initial, options.relative_pivot_tolerance, true);
    if (info.succeeded()) info = execution.solve(ap, n, ld, pivots.data(), bp, cols, ldb);
  }
  factors.copy_back();
  solution.copy_back();
  if (factors.staged() || solution.staged()) stream.synchronize();
  aw.release_after_synchronization();
  if (bw) bw->release_after_synchronization();
  return KernelAttempt::success;
}
} // namespace uni20::linalg
