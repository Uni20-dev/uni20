#pragma once

/**
 * \file svd.hpp
 * \ingroup linalg
 * \brief Blocking cuSOLVER exact SVD and singular values over CUDA-buffer mdspec operands.
 */

#include <uni20/core/scalar_traits.hpp>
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

template <CusolverScalar Scalar> void execute_svd(cusolver::ExecutionLease& execution, SvdPlan<Scalar> const& plan)
{
  auto& resources = plan.matrix.data.buffer().resources();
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
}

template <class Admission, CusolverScalar Scalar>
typename Admission::result_type admit_svd_plan(Admission admission, SvdPlan<Scalar> const& plan)
{
  return admission(cusolver::execution_pool(plan.matrix.data.buffer().resources()),
                   [plan](auto& execution) { execute_svd(execution, plan); });
}

template <class Admission, class Values, class Left, class Right, class Matrix>
  requires CusolverSvdMdspecs<Values, Left, Right, Matrix>
typename Admission::result_type admit_svd(Admission admission, svd_op const& operation, Values& values, Left& left,
                                          Right& right_adjoint, Matrix& matrix)
{
  using scalar_type = typename std::remove_cvref_t<Matrix>::element_type;
  if (operation.driver != SvdDriver::Default) return admission.complete(KernelAttempt::unsupported_instance);
  if (operation.overwrite != SvdOverwrite::None) return admission.complete(KernelAttempt::unsupported_instance);
  if (matrix.extent(0) == 0 || matrix.extent(1) == 0) return admission.complete(KernelAttempt::unsupported_shape);
  if (matrix.extent(0) < matrix.extent(1)) return admission.complete(KernelAttempt::unsupported_shape);

  auto matrix_descriptor = try_matrix_descriptor(matrix);
  auto left_descriptor = try_matrix_descriptor(left);
  auto right_descriptor = try_matrix_descriptor(right_adjoint);
  if (!matrix_descriptor || !left_descriptor || !right_descriptor)
    return admission.complete(KernelAttempt::unsupported_layout);
  if (values.extent(0) > 1 && values.stride(0) != 1) return admission.complete(KernelAttempt::unsupported_layout);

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
    return admission.complete(KernelAttempt::incompatible_devices);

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

  auto plan = SvdPlan<scalar_type>{.singular_values = values_view,
                                   .left = *left_descriptor,
                                   .right_adjoint = *right_descriptor,
                                   .matrix = *matrix_descriptor,
                                   .left_extent = operation.left,
                                   .right_extent = operation.right,
                                   .device = device};
  return admit_svd_plan(admission, plan);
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

template <CusolverScalar Scalar>
void execute_singular_values(cusolver::ExecutionLease& execution, SingularValuesPlan<Scalar> const& plan)
{
  using real_type = uni20::make_real_t<Scalar>;
  auto& resources = plan.matrix.data.buffer().resources();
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
}

template <class Admission, class Values, class Matrix>
  requires CusolverSingularValueMdspecs<Values, Matrix>
typename Admission::result_type admit_singular_values(Admission admission, Values& values, Matrix& matrix)
{
  using scalar_type = typename std::remove_cvref_t<Matrix>::element_type;
  auto const rank = std::min(matrix.extent(0), matrix.extent(1));
  CHECK_EQUAL(values.extent(0), rank);
  if (rank == 0) return admission.complete(KernelAttempt::success);

  auto matrix_descriptor = try_provider_matrix_descriptor(matrix);
  if (!matrix_descriptor) return admission.complete(KernelAttempt::unsupported_layout);
  // A wide column-major or tall row-major workspace would need a transpose copy.
  if (matrix_descriptor->rows < matrix_descriptor->columns)
    return admission.complete(KernelAttempt::unsupported_layout);
  if (values.extent(0) > 1 && values.stride(0) != 1) return admission.complete(KernelAttempt::unsupported_layout);

  auto values_view = values.data_descriptor();
  int const device = matrix_descriptor->data.buffer().device().ordinal();
  if (values_view.buffer().device().ordinal() != device) return admission.complete(KernelAttempt::incompatible_devices);
  // Complex matrices have real value buffers of another type, so compare object addresses.
  CHECK(static_cast<void const*>(std::addressof(matrix_descriptor->data.buffer())) !=
            static_cast<void const*>(std::addressof(values_view.buffer())),
        "cuSOLVER singular-value matrix workspace must not alias the value output buffer");

  require_descriptor_range(values_view, static_cast<std::size_t>(rank));

  auto plan = SingularValuesPlan<scalar_type>{.singular_values = values_view,
                                              .matrix = *matrix_descriptor,
                                              .rank = matrix_descriptor->columns,
                                              .device = device};
  return admission(cusolver::execution_pool(matrix_descriptor->data.buffer().resources()),
                   [plan](auto& execution) { execute_singular_values(execution, plan); });
}

template <class Admission, class Op, class Values, class Factor, class Matrix>
typename Admission::result_type admit_one_sided_svd(Admission admission, Op const& op, Values& values, Factor& factor,
                                                   Matrix& matrix)
{
  if (op.overwrite_input) return admission.complete(KernelAttempt::unsupported_instance);
  if (!matrix.extent(1) || matrix.extent(0) < matrix.extent(1))
    return admission.complete(KernelAttempt::unsupported_shape);
  auto a = try_matrix_descriptor(matrix);
  auto f = try_matrix_descriptor(factor);
  if (!a || !f || (values.extent(0) > 1 && values.stride(0) != 1))
    return admission.complete(KernelAttempt::unsupported_layout);
  auto w = values.data_descriptor();
  int const device = a->data.buffer().device().ordinal();
  if (f->data.buffer().device().ordinal() != device || w.buffer().device().ordinal() != device)
    return admission.complete(KernelAttempt::incompatible_devices);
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
  return admit_svd_plan(admission, plan);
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

/// \brief Compute one blocking exact SVD through cuSOLVER `gesvd`.
template <class Admission, class Values, class Left, class Right, class Matrix>
typename Admission::result_type prepare_kernel(Admission admission, CusolverBackend, svd_op const& operation,
                                               Values& values, Left& left, Right& right, Matrix& matrix)
{
  return detail::cusolver_backend::admit_svd(admission, operation, values, left, right, matrix);
}

template <MutableRankedStridedMdspecLike<1> V, MutableRankedStridedMdspecLike<2> F, MutableRankedStridedMdspecLike<2> A>
consteval auto kernel_accepts_types(CusolverBackend, svd_left_op, V&, F&, A&)
{
  if constexpr (detail::cusolver_backend::CusolverSvdMdspecs<V, F, F, A>)
    return kernel_types_maybe;
  else
    return kernel_types_no;
}

template <class Admission, class V, class F, class A>
typename Admission::result_type prepare_kernel(Admission admission, CusolverBackend, svd_left_op op, V& values, F& factor,
                                               A& work)
{
  return detail::cusolver_backend::admit_one_sided_svd(admission, op, values, factor, work);
}

template <MutableRankedStridedMdspecLike<1> V, MutableRankedStridedMdspecLike<2> F, MutableRankedStridedMdspecLike<2> A>
consteval auto kernel_accepts_types(CusolverBackend, svd_right_op, V&, F&, A&)
{
  if constexpr (detail::cusolver_backend::CusolverSvdMdspecs<V, F, F, A>)
    return kernel_types_maybe;
  else
    return kernel_types_no;
}

template <class Admission, class V, class F, class A>
typename Admission::result_type prepare_kernel(Admission admission, CusolverBackend, svd_right_op op, V& values, F& factor,
                                               A& work)
{
  return detail::cusolver_backend::admit_one_sided_svd(admission, op, values, factor, work);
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
template <class Admission, class Values, class Matrix>
typename Admission::result_type prepare_kernel(Admission admission, CusolverBackend, singular_values_op const&,
                                               Values& values, Matrix& matrix)
{
  return detail::cusolver_backend::admit_singular_values(admission, values, matrix);
}

} // namespace uni20::linalg
