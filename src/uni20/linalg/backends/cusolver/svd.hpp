#pragma once

/**
 * \file svd.hpp
 * \ingroup linalg
 * \brief Blocking cuSOLVER exact SVD and singular values over CUDA-buffer mdspec operands.
 */

#include <uni20/backend/cublas/cublas_error.hpp>
#include <uni20/core/scalar_traits.hpp>
#include <uni20/linalg/backends/cusolver/jacobi.hpp>
#include <uni20/linalg/backends/cusolver/workspace.hpp>
#include <uni20/linalg/dispatch.hpp>
#include <uni20/linalg/operation_tags.hpp>

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <limits>
#include <memory>
#include <optional>
#include <type_traits>
#include <utility>

namespace uni20::linalg
{
namespace detail::cusolver_backend
{

template <class Values, class Left, class Right, class Matrix>
concept CusolverSvdMdspecs =
    CusolverScalar<typename std::remove_cvref_t<Matrix>::element_type> &&
    RawWritableCudaMdspec<Values, make_real_t<typename std::remove_cvref_t<Matrix>::element_type>, 1> &&
    RawWritableCudaMdspec<Left, typename std::remove_cvref_t<Matrix>::element_type, 2> &&
    RawWritableCudaMdspec<Right, typename std::remove_cvref_t<Matrix>::element_type, 2> &&
    RawWritableCudaMdspec<Matrix, typename std::remove_cvref_t<Matrix>::element_type, 2>;

template <CusolverScalar Scalar> struct SvdPlan
{
    cuda::CudaBufferView<make_real_t<Scalar>> singular_values;
    std::optional<MatrixDescriptor<Scalar>> left{};
    std::optional<MatrixDescriptor<Scalar>> right_adjoint{};
    MatrixDescriptor<Scalar> matrix;
    SvdVectorExtent left_extent = SvdVectorExtent::Reduced;
    SvdVectorExtent right_extent = SvdVectorExtent::Reduced;
    int device = -1;
};

template <CusolverScalar Scalar> int query_workspace(cusolver::ExecutionLease& execution, int rows, int columns)
{
  constexpr auto query = select_by_scalar<Scalar, cusolverDnSgesvd_bufferSize, cusolverDnDgesvd_bufferSize,
                                          cusolverDnCgesvd_bufferSize, cusolverDnZgesvd_bufferSize>;
  int size = 0;
  cusolver::check(query(execution.handle().native_handle(), rows, columns, &size), "gesvd_bufferSize",
                  execution.handle().device());
  CHECK(size >= 0, size);
  return size;
}

template <CusolverScalar S>
void invoke_gesvd(cusolver::ExecutionLease& execution, signed char jobu, signed char jobvt, int rows, int columns,
                  S* matrix, int ld, make_real_t<S>* values, S* left, int ldu, S* right_adjoint, int ldvt, S* work,
                  int size, make_real_t<S>* rwork, int* info)
{
  constexpr auto solve = select_by_scalar<S, cusolverDnSgesvd, cusolverDnDgesvd, cusolverDnCgesvd, cusolverDnZgesvd>;
  cusolver::check(solve(execution.handle().native_handle(), jobu, jobvt, rows, columns, solver_pointer(matrix), ld,
                        values, solver_pointer(left), ldu, solver_pointer(right_adjoint), ldvt, solver_pointer(work),
                        size, rwork, info),
                  "gesvd", execution.handle().device());
}

// JOB='N' leaves the corresponding pointer unreferenced. Only acquire and stage
// a buffer for a requested vector side.
template <CusolverScalar S> class SvdOutput {
  public:
    SvdOutput(std::optional<MatrixDescriptor<S>> const& descriptor, cuda::Stream const& stream)
    {
      if (descriptor)
      {
        auto const& data = descriptor->data;
        access_.emplace(data.buffer().write_synchronized_with(stream));
        matrix_.emplace(*descriptor, offset_pointer(access_->data(), data.element_offset()), stream,
                        MatrixAccess::output);
      }
    }
    [[nodiscard]] S* data() const { return matrix_ ? matrix_->data() : nullptr; }
    [[nodiscard]] int ld() const { return matrix_ ? matrix_->ld() : 1; }
    [[nodiscard]] char job(SvdVectorExtent extent) const
    {
      return matrix_ ? (extent == SvdVectorExtent::Full ? 'A' : 'S') : 'N';
    }
    void copy_back() const
    {
      if (matrix_) matrix_->copy_back();
    }
    void release()
    {
      if (access_) access_->release_after_synchronization();
    }

  private:
    std::optional<cuda::WriteAccess<S>> access_;
    std::optional<SolverMatrix<S>> matrix_;
};

template <CusolverScalar Scalar> KernelAttempt execute_svd(SvdPlan<Scalar> const& plan)
{
  auto& resources = plan.matrix.data.buffer().resources();
  auto execution = cusolver::execution_pool(resources).acquire();
  // cuSOLVER launches into the calling thread's current device, which need not be the operand device.
  cuda::ScopedDevice device_guard(plan.device);
  int const workspace_size = query_workspace<Scalar>(execution, plan.matrix.rows, plan.matrix.columns);
  bool const memory_pools_supported = resources.device().capabilities().memory_pools_supported;
  StreamAllocation<Scalar> workspace(execution.stream(), static_cast<std::size_t>(workspace_size),
                                     memory_pools_supported);
  StreamAllocation<int> device_info(execution.stream(), 1, memory_pools_supported);

  auto values_access = plan.singular_values.buffer().write_synchronized_with(execution.stream());
  SvdOutput left(plan.left, execution.stream()), right(plan.right_adjoint, execution.stream());
  auto matrix_access = plan.matrix.data.buffer().write_synchronized_with(execution.stream());
  auto* values = offset_pointer(values_access.data(), plan.singular_values.element_offset());
  SolverMatrix matrix(plan.matrix, offset_pointer(matrix_access.data(), plan.matrix.data.element_offset()),
                      execution.stream());
  invoke_gesvd(execution, left.job(plan.left_extent), right.job(plan.right_extent), plan.matrix.rows,
               plan.matrix.columns, matrix.data(), matrix.ld(), values, left.data(), left.ld(), right.data(),
               right.ld(), workspace.data(), workspace_size, nullptr, device_info.data());

  left.copy_back();
  right.copy_back();
  matrix.copy_back();
  int info = 0;
  cuda::check(cudaMemcpyAsync(&info, device_info.data(), sizeof(info), cudaMemcpyDeviceToHost,
                              execution.stream().native_handle()),
              "cudaMemcpyAsync cuSOLVER devInfo", plan.device);
  execution.stream().synchronize();
  matrix_access.release_after_synchronization();
  right.release();
  left.release();
  values_access.release_after_synchronization();
  ERROR_IF(info < 0, "cuSOLVER gesvd reported an invalid parameter", -info);
  ERROR_IF(info > 0, "cuSOLVER gesvd failed to converge", info);
  return KernelAttempt::success;
}

/// \brief Whether the exact SVD kernels run `driver` on a tall matrix with this left factor extent.
/// \details `gesvdj` runs in economy mode, so it cannot complete a left basis larger than `rows x columns`.
template <class Index>
[[nodiscard]] constexpr bool runs_svd_driver(SvdDriver driver, SvdVectorExtent left, Index rows, Index columns)
{
  switch (driver)
  {
    case SvdDriver::Default:
      return true;
    case SvdDriver::Jacobi:
      return left == SvdVectorExtent::Reduced || rows <= columns;
    case SvdDriver::DivideAndConquer:
      return false;
  }
  return false;
}

template <CusolverScalar S>
void copy_svd_columns(S* dst, int dst_ld, S const* src, int src_ld, int rows, int columns, cuda::Stream const& stream)
{
  cuda::check(cudaMemcpy2DAsync(dst, sizeof(S) * dst_ld, src, sizeof(S) * src_ld, sizeof(S) * rows, columns,
                                cudaMemcpyDeviceToDevice, stream.native_handle()),
              "copy cuSOLVER Jacobi SVD columns", stream.device());
}

// Write the adjoint of the contiguous n x n matrix v.
template <CusolverScalar S> void write_adjoint(cusolver::ExecutionLease& execution, int n, S* v, S* adjoint, int ld)
{
  constexpr auto geam = select_by_scalar<S, cublasSgeam, cublasDgeam, cublasCgeam, cublasZgeam>;
  constexpr auto transpose = Complex<S> ? CUBLAS_OP_C : CUBLAS_OP_T;
  S one{1}, zero{};
  // With a zero beta the second operand is not read, so the output stands in for it.
  uni20::cublas::check(geam(execution.handle().blas_handle(execution.stream()), transpose, CUBLAS_OP_N, n, n,
                            solver_pointer(&one), solver_pointer(v), n, solver_pointer(&zero), solver_pointer(adjoint),
                            ld, solver_pointer(adjoint), ld),
                       "geam", execution.stream().device());
}

/// \brief Compute the plan's economy-size SVD with cuSOLVER `gesvdj` at its default tolerance and sweep limit.
/// \details The solver works in private buffers on the matrix's device, so the plan's matrix is only read, and its
///          outputs are written only after the solver converged. No matrix or factor element passes through the host.
/// \pre The matrix is tall or square, and a requested left factor has as many columns as the matrix.
/// \throws JacobiNotConvergedError The solver reached its sweep limit. The plan's outputs are unchanged.
template <CusolverScalar Scalar> KernelAttempt execute_jacobi_svd(SvdPlan<Scalar> const& plan)
{
  int const rows = plan.matrix.rows, columns = plan.matrix.columns;
  auto const left_size = static_cast<std::size_t>(rows) * columns;
  auto const right_size = static_cast<std::size_t>(columns) * columns;
  require_descriptor_range(plan.matrix.data, required_elements(plan.matrix));
  auto& resources = plan.matrix.data.buffer().resources();

  auto copy_stream = resources.streams().acquire();
  cuda::CudaBuffer<Scalar> work(resources, left_size, copy_stream);
  cuda::CudaBuffer<make_real_t<Scalar>> values(resources, static_cast<std::size_t>(columns), copy_stream);
  cuda::CudaBuffer<Scalar> left(resources, left_size, copy_stream);
  cuda::CudaBuffer<Scalar> right(resources, right_size, copy_stream);
  {
    cuda::ScopedDevice device_guard(plan.device);
    auto matrix_access = plan.matrix.data.buffer().read_synchronized_with(copy_stream);
    auto work_access = work.write_synchronized_with(copy_stream);
    copy_svd_columns(work_access.data(), rows, offset_pointer(matrix_access.data(), plan.matrix.data.element_offset()),
                     plan.matrix.leading_dimension, rows, columns, copy_stream);
  }
  // The solver leases its own stream. Return this one first, since the pool can hold a single stream.
  copy_stream = {};
  require_jacobi_convergence(execute_gesvdj(rows, columns, CudaJacobiOptions{}, work, values, left, right));

  auto execution = cusolver::execution_pool(resources).acquire();
  auto const& stream = execution.stream();
  cuda::ScopedDevice device_guard(plan.device);
  auto computed_values = values.read_synchronized_with(stream);
  auto computed_left = left.read_synchronized_with(stream);
  auto computed_right = right.write_synchronized_with(stream); // the native pointer types are mutable
  auto values_access = plan.singular_values.buffer().write_synchronized_with(stream);
  SvdOutput left_output(plan.left, stream), right_output(plan.right_adjoint, stream);
  cuda::check(cudaMemcpyAsync(offset_pointer(values_access.data(), plan.singular_values.element_offset()),
                              computed_values.data(), values.size_bytes(), cudaMemcpyDeviceToDevice,
                              stream.native_handle()),
              "copy cuSOLVER Jacobi singular values", plan.device);
  if (plan.left)
    copy_svd_columns(left_output.data(), left_output.ld(), computed_left.data(), rows, rows, columns, stream);
  if (plan.right_adjoint)
    write_adjoint(execution, columns, computed_right.data(), right_output.data(), right_output.ld());
  left_output.copy_back();
  right_output.copy_back();
  stream.synchronize();
  right_output.release();
  left_output.release();
  values_access.release_after_synchronization();
  computed_right.release_after_synchronization();
  computed_left.release_after_synchronization();
  computed_values.release_after_synchronization();
  return KernelAttempt::success;
}

template <class Values, class Left, class Right, class Matrix>
  requires CusolverSvdMdspecs<Values, Left, Right, Matrix>
KernelAttempt try_svd(svd_op const& operation, Values& values, Left& left, Right& right_adjoint, Matrix& matrix)
{
  using scalar_type = typename std::remove_cvref_t<Matrix>::element_type;
  if (!runs_svd_driver(operation.driver, operation.left, matrix.extent(0), matrix.extent(1)))
    return KernelAttempt::unsupported_instance;
  if (operation.overwrite != SvdOverwrite::None) return KernelAttempt::unsupported_instance;
  if (matrix.extent(0) == 0 || matrix.extent(1) == 0) return KernelAttempt::unsupported_shape;
  if (matrix.extent(0) < matrix.extent(1)) return KernelAttempt::unsupported_shape;

  auto matrix_descriptor = try_matrix_descriptor(matrix);
  auto left_descriptor = try_matrix_descriptor(left);
  auto right_descriptor = try_matrix_descriptor(right_adjoint);
  if (!matrix_descriptor || !left_descriptor || !right_descriptor) return KernelAttempt::unsupported_layout;
  if (values.extent(0) > 1 && values.stride(0) != 1) return KernelAttempt::unsupported_layout;

  int const rows = matrix_descriptor->rows;
  int const columns = matrix_descriptor->columns;
  int const rank = std::min(rows, columns);
  int const left_columns = operation.left == SvdVectorExtent::Full ? rows : rank;
  int const right_rows = operation.right == SvdVectorExtent::Full ? columns : rank;
  CHECK_EQUAL(values.extent(0), rank);
  CHECK_EQUAL(left_descriptor->rows, rows);
  CHECK_EQUAL(left_descriptor->columns, left_columns);
  CHECK_EQUAL(right_descriptor->rows, right_rows);
  CHECK_EQUAL(right_descriptor->columns, columns);

  auto values_view = values.data_descriptor();
  int const device = matrix_descriptor->data.buffer().device().ordinal();
  if (values_view.buffer().device().ordinal() != device ||
      left_descriptor->data.buffer().device().ordinal() != device ||
      right_descriptor->data.buffer().device().ordinal() != device)
    return KernelAttempt::incompatible_devices;

  void const* matrix_buffer = std::addressof(matrix_descriptor->data.buffer());
  CHECK(matrix_buffer != std::addressof(values_view.buffer()) &&
            matrix_buffer != std::addressof(left_descriptor->data.buffer()) &&
            matrix_buffer != std::addressof(right_descriptor->data.buffer()),
        "cuSOLVER SVD matrix workspace must not alias an output buffer");
  CHECK(static_cast<void const*>(std::addressof(values_view.buffer())) !=
                std::addressof(left_descriptor->data.buffer()) &&
            static_cast<void const*>(std::addressof(values_view.buffer())) !=
                std::addressof(right_descriptor->data.buffer()) &&
            std::addressof(left_descriptor->data.buffer()) != std::addressof(right_descriptor->data.buffer()),
        "cuSOLVER SVD output buffers must be distinct");

  require_descriptor_range(values_view, static_cast<std::size_t>(rank));

  SvdPlan<scalar_type> const plan{.singular_values = values_view,
                                  .left = *left_descriptor,
                                  .right_adjoint = *right_descriptor,
                                  .matrix = *matrix_descriptor,
                                  .left_extent = operation.left,
                                  .right_extent = operation.right,
                                  .device = device};
  return operation.driver == SvdDriver::Jacobi ? execute_jacobi_svd(plan) : execute_svd(plan);
}

template <class Values, class Matrix>
concept CusolverSingularValueMdspecs =
    CusolverScalar<typename std::remove_cvref_t<Matrix>::element_type> &&
    RawWritableCudaMdspec<Values, uni20::make_real_t<typename std::remove_cvref_t<Matrix>::element_type>, 1> &&
    RawWritableCudaMdspec<Matrix, typename std::remove_cvref_t<Matrix>::element_type, 2>;

/// \brief Provider-shaped column-major destructive matrix for values-only SVD.
/// \details A unit stride on logical axis 1 describes the transpose, which has
///          the same singular values. cuSOLVER `gesvd` requires the provider
///          shape to satisfy `rows >= columns`; the caller checks that.
template <class Mdspec> [[nodiscard]] auto try_provider_matrix_descriptor(Mdspec& span)
{
  using scalar_type = typename std::remove_cvref_t<Mdspec>::element_type;
  auto stage = blas::try_mdspan_matrix_stage(span);
  if (!stage) return std::optional<MatrixDescriptor<scalar_type>>{};
  auto matrix = blas::blas_writable_matrix(*stage);
  if (!std::in_range<int>(matrix.rows) || !std::in_range<int>(matrix.cols) ||
      !std::in_range<int>(matrix.leading_dimension))
    return std::optional<MatrixDescriptor<scalar_type>>{};
  MatrixDescriptor<scalar_type> descriptor{.data = matrix.data,
                                           .rows = static_cast<int>(matrix.rows),
                                           .columns = static_cast<int>(matrix.cols),
                                           .leading_dimension = static_cast<int>(matrix.leading_dimension)};
  return std::optional{descriptor};
}

template <CusolverScalar Scalar> struct SingularValuesPlan
{
    cuda::CudaBufferView<uni20::make_real_t<Scalar>> singular_values;
    MatrixDescriptor<Scalar> matrix;
    int rank = 0;
    int device = -1;
};

template <CusolverScalar Scalar> KernelAttempt execute_singular_values(SingularValuesPlan<Scalar> const& plan)
{
  using real_type = uni20::make_real_t<Scalar>;
  auto& resources = plan.matrix.data.buffer().resources();
  auto execution = cusolver::execution_pool(resources).acquire();
  // cuSOLVER launches into the calling thread's current device, which need not be the operand device.
  cuda::ScopedDevice device_guard(plan.device);
  int const workspace_size = query_workspace<Scalar>(execution, plan.matrix.rows, plan.matrix.columns);
  bool const memory_pools_supported = resources.device().capabilities().memory_pools_supported;
  StreamAllocation<Scalar> workspace(execution.stream(), static_cast<std::size_t>(workspace_size),
                                     memory_pools_supported);
  StreamAllocation<real_type> rwork(execution.stream(), static_cast<std::size_t>(std::max(1, plan.rank - 1)),
                                    memory_pools_supported);
  StreamAllocation<int> device_info(execution.stream(), 1, memory_pools_supported);

  auto values_access = plan.singular_values.buffer().write_synchronized_with(execution.stream());
  auto matrix_access = plan.matrix.data.buffer().write_synchronized_with(execution.stream());

  auto* values = offset_pointer(values_access.data(), plan.singular_values.element_offset());
  SolverMatrix matrix(plan.matrix, offset_pointer(matrix_access.data(), plan.matrix.data.element_offset()),
                      execution.stream());
  invoke_gesvd<Scalar>(execution, 'N', 'N', plan.matrix.rows, plan.matrix.columns, matrix.data(), matrix.ld(), values,
                       nullptr, std::max(1, plan.matrix.rows), nullptr, std::max(1, plan.matrix.columns),
                       workspace.data(), workspace_size, rwork.data(), device_info.data());

  matrix.copy_back();
  int info = 0;
  cuda::check(cudaMemcpyAsync(&info, device_info.data(), sizeof(info), cudaMemcpyDeviceToHost,
                              execution.stream().native_handle()),
              "cudaMemcpyAsync cuSOLVER devInfo", plan.device);
  execution.stream().synchronize();
  matrix_access.release_after_synchronization();
  values_access.release_after_synchronization();
  ERROR_IF(info < 0, "cuSOLVER gesvd reported an invalid parameter", -info);
  ERROR_IF(info > 0, "cuSOLVER gesvd failed to converge", info);
  return KernelAttempt::success;
}

template <class Values, class Matrix>
  requires CusolverSingularValueMdspecs<Values, Matrix>
KernelAttempt try_singular_values(Values& values, Matrix& matrix)
{
  using scalar_type = typename std::remove_cvref_t<Matrix>::element_type;
  auto const rank = std::min(matrix.extent(0), matrix.extent(1));
  CHECK_EQUAL(values.extent(0), rank);
  if (rank == 0) return KernelAttempt::success;

  auto matrix_descriptor = try_provider_matrix_descriptor(matrix);
  if (!matrix_descriptor) return KernelAttempt::unsupported_layout;
  // A wide column-major or tall row-major workspace would need a transpose copy.
  if (matrix_descriptor->rows < matrix_descriptor->columns) return KernelAttempt::unsupported_layout;
  if (values.extent(0) > 1 && values.stride(0) != 1) return KernelAttempt::unsupported_layout;

  auto values_view = values.data_descriptor();
  int const device = matrix_descriptor->data.buffer().device().ordinal();
  if (values_view.buffer().device().ordinal() != device) return KernelAttempt::incompatible_devices;
  // Complex matrices have real value buffers of another type, so compare object addresses.
  CHECK(static_cast<void const*>(std::addressof(matrix_descriptor->data.buffer())) !=
            static_cast<void const*>(std::addressof(values_view.buffer())),
        "cuSOLVER singular-value matrix workspace must not alias the value output buffer");

  require_descriptor_range(values_view, static_cast<std::size_t>(rank));

  return execute_singular_values(SingularValuesPlan<scalar_type>{.singular_values = values_view,
                                                                 .matrix = *matrix_descriptor,
                                                                 .rank = matrix_descriptor->columns,
                                                                 .device = device});
}

template <class Op, class Values, class Factor, class Matrix>
KernelAttempt try_one_sided_svd(Op const& op, Values& values, Factor& factor, Matrix& matrix)
{
  auto left_extent = SvdVectorExtent::Reduced;
  if constexpr (std::same_as<Op, svd_left_op>) left_extent = op.left;
  if (op.overwrite_input || !runs_svd_driver(op.driver, left_extent, matrix.extent(0), matrix.extent(1)))
    return KernelAttempt::unsupported_instance;
  if (!matrix.extent(1) || matrix.extent(0) < matrix.extent(1)) return KernelAttempt::unsupported_shape;
  auto a = try_matrix_descriptor(matrix);
  auto f = try_matrix_descriptor(factor);
  if (!a || !f || (values.extent(0) > 1 && values.stride(0) != 1)) return KernelAttempt::unsupported_layout;
  auto w = values.data_descriptor();
  int const device = a->data.buffer().device().ordinal();
  if (f->data.buffer().device().ordinal() != device || w.buffer().device().ordinal() != device)
    return KernelAttempt::incompatible_devices;
  void const* value_buffer = std::addressof(w.buffer());
  CHECK(value_buffer != std::addressof(a->data.buffer()) && value_buffer != std::addressof(f->data.buffer()) &&
            std::addressof(a->data.buffer()) != std::addressof(f->data.buffer()),
        "cuSOLVER SVD requires separate buffers");
  CHECK_EQUAL(values.extent(0), a->columns);
  require_descriptor_range(w, a->columns);
  SvdPlan<typename Matrix::element_type> plan{.singular_values = w, .matrix = *a, .device = device};
  if constexpr (std::same_as<Op, svd_left_op>)
  {
    CHECK_EQUAL(f->rows, a->rows);
    CHECK_EQUAL(f->columns, op.left == SvdVectorExtent::Full ? a->rows : a->columns);
    plan.left = *f;
    plan.left_extent = op.left;
  }
  else
  {
    CHECK_EQUAL(f->rows, a->columns);
    CHECK_EQUAL(f->columns, a->columns);
    plan.right_adjoint = *f;
    plan.right_extent = op.right;
  }
  return op.driver == SvdDriver::Jacobi ? execute_jacobi_svd(plan) : execute_svd(plan);
}

} // namespace detail::cusolver_backend

/// \brief Report cuSOLVER eligibility for a CUDA-buffer exact SVD.
template <uni20::MutableRankedStridedMdspecLike<1> Values, uni20::MutableRankedStridedMdspecLike<2> Left,
          uni20::MutableRankedStridedMdspecLike<2> Right, uni20::MutableRankedStridedMdspecLike<2> Matrix>
consteval auto kernel_accepts_types(CusolverBackend const&, svd_op const&, Values&, Left&, Right&, Matrix&)
{
  if constexpr (detail::cusolver_backend::CusolverSvdMdspecs<Values, Left, Right, Matrix>)
    return kernel_types_maybe;
  else
    return kernel_types_no;
}

/// \brief Compute one blocking exact SVD through cuSOLVER.
/// \details `SvdDriver::Default` runs `gesvd`. `SvdDriver::Jacobi` runs `gesvdj` at its default tolerance and sweep
///          limit and needs a left factor of the economy size. Another driver, or a larger left factor with
///          `Jacobi`, returns `unsupported_instance`.
/// \throws JacobiNotConvergedError `gesvdj` reached its sweep limit. No later backend is tried.
template <class Values, class Left, class Right, class Matrix>
KernelAttempt try_kernel(CusolverBackend, svd_op const& operation, Values& values, Left& left, Right& right,
                         Matrix& matrix)
{
  return detail::cusolver_backend::try_svd(operation, values, left, right, matrix);
}

template <MutableRankedStridedMdspecLike<1> V, MutableRankedStridedMdspecLike<2> F, MutableRankedStridedMdspecLike<2> A>
consteval auto kernel_accepts_types(CusolverBackend, svd_left_op, V&, F&, A&)
{
  if constexpr (detail::cusolver_backend::CusolverSvdMdspecs<V, F, F, A>)
    return kernel_types_maybe;
  else
    return kernel_types_no;
}

template <class V, class F, class A>
KernelAttempt try_kernel(CusolverBackend, svd_left_op op, V& values, F& factor, A& work)
{
  return detail::cusolver_backend::try_one_sided_svd(op, values, factor, work);
}

template <MutableRankedStridedMdspecLike<1> V, MutableRankedStridedMdspecLike<2> F, MutableRankedStridedMdspecLike<2> A>
consteval auto kernel_accepts_types(CusolverBackend, svd_right_op, V&, F&, A&)
{
  if constexpr (detail::cusolver_backend::CusolverSvdMdspecs<V, F, F, A>)
    return kernel_types_maybe;
  else
    return kernel_types_no;
}

template <class V, class F, class A>
KernelAttempt try_kernel(CusolverBackend, svd_right_op op, V& values, F& factor, A& work)
{
  return detail::cusolver_backend::try_one_sided_svd(op, values, factor, work);
}

/// \brief Report cuSOLVER eligibility for CUDA-buffer exact singular values.
template <uni20::MutableRankedStridedMdspecLike<1> Values, uni20::MutableRankedStridedMdspecLike<2> Matrix>
consteval auto kernel_accepts_types(CusolverBackend const&, singular_values_op const&, Values&, Matrix&)
{
  if constexpr (detail::cusolver_backend::CusolverSingularValueMdspecs<Values, Matrix>)
    return kernel_types_maybe;
  else
    return kernel_types_no;
}

/// \brief Compute blocking exact singular values through cuSOLVER `gesvd` with `jobu = jobvt = 'N'`.
/// \details `matrix` is destructive workspace. Real and complex `float` and
///          `double` are supported. The provider shape must be tall: a tall
///          column-major or a wide row-major workspace. Other layouts decline
///          before resource admission.
template <class Values, class Matrix>
KernelAttempt try_kernel(CusolverBackend, singular_values_op const&, Values& values, Matrix& matrix)
{
  return detail::cusolver_backend::try_singular_values(values, matrix);
}

} // namespace uni20::linalg
