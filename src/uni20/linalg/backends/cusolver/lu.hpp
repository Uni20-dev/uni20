#pragma once

#include "linear_solve.hpp"
#include <uni20/linalg/backends/cuda/matrix_kernels.hpp>
#include <uni20/linalg/lu_info.hpp>

namespace uni20::linalg
{
template <detail::cusolver_backend::WritableSolveMatrix A, class P>
  requires detail::cusolver_backend::RawWritableCudaMdspec<P, std::int64_t, 1>
consteval auto kernel_accepts_types(CusolverBackend, lu_factor_op, A&, P&,
                                    LuNorms<make_real_t<typename A::value_type>>*, SolveInfo&,
                                    SolveOptions<make_real_t<typename A::value_type>> const&)
{
  return kernel_types_maybe;
}

template <class A, class P>
KernelAttempt try_kernel(CusolverBackend, lu_factor_op, A& a, P& pivots,
                         LuNorms<make_real_t<typename A::value_type>>* norms, SolveInfo& info,
                         SolveOptions<make_real_t<typename A::value_type>> const& options)
{
  using namespace detail::cusolver_backend;
  using S = typename A::value_type;
  using R = make_real_t<S>;
  detail::require_solve_options(options);
  CHECK_EQUAL(a.extent(0), a.extent(1));
  CHECK_EQUAL(a.extent(0), pivots.extent(0));
  if (!a.extent(0))
  {
    info = {};
    if (norms) *norms = {};
    return KernelAttempt::success;
  }
  auto matrix = try_matrix_descriptor(a);
  if (!matrix || pivots.stride(0) != 1) return KernelAttempt::unsupported_layout;
  auto pv = pivots.data_descriptor();
  auto& ab = matrix->data.buffer();
  if (ab.device() != pv.buffer().device()) return KernelAttempt::incompatible_devices;
  require_descriptor_range(pv, matrix->rows);
  cuda::ScopedDevice guard(ab.device().ordinal());
  LuExecution<S> execution(ab.resources());
  auto const& stream = execution.stream();
  auto aw = ab.write_synchronized_with(stream);
  auto pw = pv.buffer().write_synchronized_with(stream);
  SolverMatrix factors(*matrix, aw.data() + matrix->data.element_offset(), stream);
  auto* ap = factors.data();
  int n = matrix->rows, ld = factors.ld();
  auto scale = execution.inspect(ap, n, n, ld);
  if (scale.nonfinite)
    info = {.status = SolveStatus::nonfinite_input};
  else
  {
    if (norms)
    {
      StreamAllocation<R> value(stream, 1, execution.pools());
      auto norm = [&](MatrixNorm kind) {
        detail::cuda_reference::enqueue_matrix_norm<R, Complex<S> ? 2 : 1>(
            {n, n, {0, 1, ld}}, reinterpret_cast<R const*>(ap), value.data(), kind, stream.native_handle(),
            stream.device());
        return read_scalar(value.data(), stream);
      };
      *norms = {norm(MatrixNorm::One), norm(MatrixNorm::Infinity)};
    }
    info = execution.factor(ap, n, ld, pw.data() + pv.element_offset(), scale, options.relative_pivot_tolerance, false);
  }
  factors.copy_back();
  if (factors.staged()) stream.synchronize();
  aw.release_after_synchronization();
  pw.release_after_synchronization();
  return KernelAttempt::success;
}

template <RankedStridedMdspecLike<2> A, RankedStridedMdspecLike<1> P, detail::cusolver_backend::WritableSolveMatrix B>
  requires std::same_as<typename A::element_type, typename B::value_type const> &&
           std::same_as<typename P::element_type, std::int64_t const> && cuda::BufferMdspec<A> &&
           cuda::BufferMdspec<P> &&
           std::same_as<typename A::accessor_type, cuda::CudaPointerAccessor<typename A::element_type>> &&
           std::same_as<typename P::accessor_type, cuda::CudaPointerAccessor<std::int64_t const>>
consteval auto kernel_accepts_types(CusolverBackend, lu_solve_op, A&, P&, B&, SolveInfo&)
{
  return kernel_types_maybe;
}

template <class A, class P, class B>
KernelAttempt try_kernel(CusolverBackend, lu_solve_op op, A& a, P& pivots, B& b, SolveInfo& info)
{
  using namespace detail::cusolver_backend;
  using S = typename B::value_type;
  CHECK_EQUAL(a.extent(0), a.extent(1));
  CHECK_EQUAL(a.extent(0), pivots.extent(0));
  CHECK_EQUAL(a.extent(0), b.extent(0));
  if (!a.extent(0) || !b.extent(1))
  {
    info = {};
    return KernelAttempt::success;
  }
  auto lhs = try_matrix_descriptor(a);
  auto rhs = try_matrix_descriptor(b);
  if (!lhs || !rhs || pivots.stride(0) != 1) return KernelAttempt::unsupported_layout;
  auto pv = pivots.data_descriptor();
  auto& ab = lhs->data.buffer();
  auto& bb = rhs->data.buffer();
  if (ab.device() != bb.device() || pv.buffer().device() != bb.device()) return KernelAttempt::incompatible_devices;
  require_descriptor_range(pv, lhs->rows);
  cuda::ScopedDevice guard(bb.device().ordinal());
  LuExecution<S> execution(bb.resources());
  auto const& stream = execution.stream();
  auto bw = bb.write_synchronized_with(stream);
  auto pr = pv.buffer().read_synchronized_with(stream);
  std::optional<cuda::ReadAccess<S>> ar;
  if (&bb != &ab) ar.emplace(ab.read_synchronized_with(stream));
  auto* ap = (ar ? ar->data() : bw.data()) + lhs->data.element_offset();
  SolverMatrix factors(*lhs, ap, stream);
  SolverMatrix solution(*rhs, bw.data() + rhs->data.element_offset(), stream, factors);
  auto* bp = solution.data();
  if (execution.inspect(bp, rhs->rows, rhs->columns, solution.ld()).nonfinite)
    info = {.status = SolveStatus::nonfinite_input};
  else
    info = execution.solve(factors.data(), lhs->rows, factors.ld(), pr.data() + pv.element_offset(), bp, rhs->columns,
                           solution.ld(), op.adjoint);
  solution.copy_back();
  if (solution.staged()) stream.synchronize();
  bw.release_after_synchronization();
  pr.release_after_synchronization();
  if (ar) ar->release_after_synchronization();
  return KernelAttempt::success;
}
} // namespace uni20::linalg
