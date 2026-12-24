#pragma once

/**
 * \file svd.hpp
 * \ingroup linalg
 * \brief Destructive and value-producing exact dense singular value decompositions.
 * \details Precision may be inferred from the input matrix or supplied explicitly.
 *          Fixed results require their native precision; runtime decompositions
 *          require finite precision. Owning results record the selected default.
 */

#include <uni20/linalg/backends/lapack/svd.hpp>
#include <uni20/linalg/blas/mdspan_matrix.hpp>
#include <uni20/linalg/decomposition_precision.hpp>
#include <uni20/linalg/detail/decomposition_partition.hpp>
#include <uni20/linalg/dispatch.hpp>
#include <uni20/linalg/operation_tags.hpp>
#include <uni20/linalg/svd_errors.hpp>
#include <uni20/tensor/copy.hpp>
#include <uni20/tensor/output.hpp>
#include <uni20/tensor/reshape.hpp>
#include <uni20/tensor/tensor.hpp>

#if UNI20_BACKEND_CUDA
#include <uni20/linalg/backends/cuda/empty_svd.hpp>
#endif

#if UNI20_BACKEND_CUTENSORNET
#include <uni20/linalg/backends/cutensornet/decomposition.hpp>
#endif

#if UNI20_BACKEND_CUSOLVER
#include <uni20/linalg/backends/cusolver/svd.hpp>
#include <uni20/linalg/ops/matrix_set.hpp>
#include <uni20/tensor/permute.hpp>
#endif

#include <algorithm>
#include <array>
#include <concepts>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace uni20::linalg
{
namespace detail
{
/// \brief Throw `std::invalid_argument` for a driver that no CUDA SVD runs; `Default` and `Jacobi` pass.
inline void validate_cuda_svd_driver(SvdOptions options)
{
  if (options.driver != SvdDriver::Default && options.driver != SvdDriver::Jacobi)
    throw std::invalid_argument("CUDA SVD does not support SvdDriver::" + std::string(svd_driver_name(options.driver)));
}

using svd_value_extents = uni20::dextents<uni20::index_type, 1>;
using svd_matrix_extents = uni20::dextents<uni20::index_type, 2>;

template <uni20::MutableRankedTensorView<1> SingularValueTensor, uni20::MutableRankedTensorView<2> LeftTensor,
          uni20::MutableRankedTensorView<2> RightAdjointTensor, uni20::MutableRankedTensorView<2> MatrixTensor>
[[nodiscard]] svd_op prepare_svd(SingularValueTensor& singular_values, LeftTensor& left_singular_vectors,
                                 RightAdjointTensor& right_singular_vectors_adjoint, MatrixTensor& matrix_work,
                                 SvdOptions options)
{
  std::size_t const rows = static_cast<std::size_t>(matrix_work.extent(0));
  std::size_t const cols = static_cast<std::size_t>(matrix_work.extent(1));
  std::size_t const rank = std::min(rows, cols);
  std::size_t const left_cols = options.left == SvdVectorExtent::Full ? rows : rank;
  std::size_t const right_rows = options.right == SvdVectorExtent::Full ? cols : rank;

  uni20::prepare_output(singular_values, svd_value_extents{static_cast<uni20::index_type>(rank)});
  uni20::prepare_output(left_singular_vectors, svd_matrix_extents{static_cast<uni20::index_type>(rows),
                                                                  static_cast<uni20::index_type>(left_cols)});
  uni20::prepare_output(right_singular_vectors_adjoint, svd_matrix_extents{static_cast<uni20::index_type>(right_rows),
                                                                           static_cast<uni20::index_type>(cols)});
  return {.left = options.left, .right = options.right, .driver = options.driver};
}

/// \brief `dispatch_at_precision` for an SVD operation, naming a requested non-`Default` driver when it fails.
/// \details Every dispatch failure of a call that requested a non-`Default` driver is raised as
///          `SvdDriverDispatchError`, whatever the backends reported. A failure with the `Default` driver is raised
///          unchanged.
template <class S, class Selector, class Operation, class... Args>
  requires requires(Selector&& selector, Operation const& op, Precision p, Args&&... args) {
    { op.driver } -> std::convertible_to<SvdDriver>;
    dispatch_at_precision<S>(std::forward<Selector>(selector), op, p, std::forward<Args>(args)...);
  }
void dispatch_svd_at_precision(Selector&& selector, Operation const& operation, Precision p, Args&&... args)
{
  if (operation.driver == SvdDriver::Default)
  {
    dispatch_at_precision<S>(std::forward<Selector>(selector), operation, p, std::forward<Args>(args)...);
    return;
  }
  if (auto error = dispatch_at_precision_or_error<S>(std::forward<Selector>(selector), operation, p,
                                                     std::forward<Args>(args)...))
    tracer::raise(SvdDriverDispatchError(operation.driver, *error));
}

template <KernelBackendSelector BackendSelector, uni20::MutableRankedTensorView<1> SingularValueTensor,
          uni20::MutableRankedTensorView<2> LeftTensor, uni20::MutableRankedTensorView<2> RightAdjointTensor,
          uni20::MutableRankedTensorView<2> MatrixTensor>
void dispatch_svd(BackendSelector&& selector, svd_op operation, SingularValueTensor& singular_values,
                  LeftTensor& left_singular_vectors, RightAdjointTensor& right_singular_vectors_adjoint,
                  MatrixTensor& matrix_work, Precision p)
{
  auto value_descriptor = uni20::mdspec_of(singular_values);
  auto left_descriptor = uni20::mdspec_of(left_singular_vectors);
  auto right_descriptor = uni20::mdspec_of(right_singular_vectors_adjoint);
  auto matrix_descriptor = uni20::mdspec_of(matrix_work);
  uni20::detail::declare_output_precision(singular_values, p, uni20::OutputValues::Overwritten);
  uni20::detail::declare_output_precision(left_singular_vectors, p, uni20::OutputValues::Overwritten);
  uni20::detail::declare_output_precision(right_singular_vectors_adjoint, p, uni20::OutputValues::Overwritten);
  uni20::detail::declare_output_precision(matrix_work, p, uni20::OutputValues::Read);
  detail::dispatch_svd_at_precision<uni20::tensor_element_t<MatrixTensor>>(
      std::forward<BackendSelector>(selector), operation, p, value_descriptor, left_descriptor, right_descriptor,
      matrix_descriptor);
}

template <KernelBackendSelector BackendSelector, uni20::MutableRankedTensorView<1> SingularValueTensor,
          uni20::MutableRankedTensorView<2> MatrixTensor>
void dispatch_singular_values(BackendSelector&& selector, SingularValueTensor& singular_values,
                              MatrixTensor& matrix_work, Precision p)
{
  auto value_descriptor = uni20::mdspec_of(singular_values);
  auto matrix_descriptor = uni20::mdspec_of(matrix_work);
  uni20::detail::declare_output_precision(singular_values, p, uni20::OutputValues::Overwritten);
  uni20::detail::declare_output_precision(matrix_work, p, uni20::OutputValues::Read);
  detail::dispatch_at_precision<uni20::tensor_element_t<MatrixTensor>>(
      std::forward<BackendSelector>(selector), singular_values_op{}, p, value_descriptor, matrix_descriptor);
}

template <KernelBackendSelector BackendSelector, uni20::MutableRankedTensorView<1> SingularValueTensor,
          uni20::MutableRankedTensorView<2> LeftTensor, uni20::MutableRankedTensorView<2> MatrixTensor>
void dispatch_svd_left(BackendSelector&& selector, svd_left_op operation, SingularValueTensor& singular_values,
                       LeftTensor& left_singular_vectors, MatrixTensor& matrix_work, Precision p)
{
  auto value_descriptor = uni20::mdspec_of(singular_values);
  auto left_descriptor = uni20::mdspec_of(left_singular_vectors);
  auto matrix_descriptor = uni20::mdspec_of(matrix_work);
  uni20::detail::declare_output_precision(singular_values, p, uni20::OutputValues::Overwritten);
  uni20::detail::declare_output_precision(left_singular_vectors, p, uni20::OutputValues::Overwritten);
  uni20::detail::declare_output_precision(matrix_work, p, uni20::OutputValues::Read);
  detail::dispatch_svd_at_precision<uni20::tensor_element_t<MatrixTensor>>(
      std::forward<BackendSelector>(selector), operation, p, value_descriptor, left_descriptor, matrix_descriptor);
}

template <KernelBackendSelector BackendSelector, uni20::MutableRankedTensorView<1> SingularValueTensor,
          uni20::MutableRankedTensorView<2> RightAdjointTensor, uni20::MutableRankedTensorView<2> MatrixTensor>
void dispatch_svd_right(BackendSelector&& selector, svd_right_op operation, SingularValueTensor& singular_values,
                        RightAdjointTensor& right_singular_vectors_adjoint, MatrixTensor& matrix_work, Precision p)
{
  auto value_descriptor = uni20::mdspec_of(singular_values);
  auto right_descriptor = uni20::mdspec_of(right_singular_vectors_adjoint);
  auto matrix_descriptor = uni20::mdspec_of(matrix_work);
  uni20::detail::declare_output_precision(singular_values, p, uni20::OutputValues::Overwritten);
  uni20::detail::declare_output_precision(right_singular_vectors_adjoint, p, uni20::OutputValues::Overwritten);
  uni20::detail::declare_output_precision(matrix_work, p, uni20::OutputValues::Read);
  detail::dispatch_svd_at_precision<uni20::tensor_element_t<MatrixTensor>>(
      std::forward<BackendSelector>(selector), operation, p, value_descriptor, right_descriptor, matrix_descriptor);
}
} // namespace detail

/// \brief Compute a destructive exact SVD through an explicit selector.
/// \details `matrix_work` is overwritten. Singular values are returned in
///          descending order. The right factor is `Vh`, the transpose for real
///          inputs and conjugate transpose for complex inputs. The workspace
///          and outputs must satisfy the selected backend: native LAPACK requires
///          column-major operands; MPFR/MPC packs logical host elements.
/// \pre Output storage and matrix workspace do not overlap.
template <KernelBackendSelector BackendSelector, uni20::MutableRankedTensorView<1> SingularValueTensor,
          uni20::MutableRankedTensorView<2> LeftTensor, uni20::MutableRankedTensorView<2> RightAdjointTensor,
          uni20::MutableRankedTensorView<2> MatrixTensor>
void singular_value_decomposition(BackendSelector&& selector, SingularValueTensor&& singular_values,
                                  LeftTensor&& left_singular_vectors,
                                  RightAdjointTensor&& right_singular_vectors_adjoint, MatrixTensor&& matrix_work,
                                  SvdOptions options = {}, std::optional<Precision> requested = {})
{
  auto const p = detail::decomposition_precision(matrix_work, requested);
  auto operation =
      detail::prepare_svd(singular_values, left_singular_vectors, right_singular_vectors_adjoint, matrix_work, options);
  detail::dispatch_svd(std::forward<BackendSelector>(selector), operation, singular_values, left_singular_vectors,
                       right_singular_vectors_adjoint, matrix_work, p);
}

/// \brief Compute a destructive exact SVD using tensor storage policy.
/// \details Native LAPACK requires writable column-major operands; MPFR/MPC
///          packs logical host elements.
template <uni20::MutableRankedTensorView<1> SingularValueTensor, uni20::MutableRankedTensorView<2> LeftTensor,
          uni20::MutableRankedTensorView<2> RightAdjointTensor, uni20::MutableRankedTensorView<2> MatrixTensor>
void singular_value_decomposition(SingularValueTensor&& singular_values, LeftTensor&& left_singular_vectors,
                                  RightAdjointTensor&& right_singular_vectors_adjoint, MatrixTensor&& matrix_work,
                                  SvdOptions options = {}, std::optional<Precision> requested = {})
{
  auto const p = detail::decomposition_precision(matrix_work, requested);
  auto operation =
      detail::prepare_svd(singular_values, left_singular_vectors, right_singular_vectors_adjoint, matrix_work, options);
  auto selector =
      select_backend(operation, singular_values, left_singular_vectors, right_singular_vectors_adjoint, matrix_work);
  detail::dispatch_svd(selector, operation, singular_values, left_singular_vectors, right_singular_vectors_adjoint,
                       matrix_work, p);
}

/// \brief Owning left singular vectors and singular values returned by `svd_left`.
/// \details Aggregate member order supports `auto [u, s] = svd_left(matrix)`.
template <class LeftTensor, class SingularValueTensor> struct SvdLeftResult
{
    using left_singular_vector_tensor_type = LeftTensor;
    using singular_value_tensor_type = SingularValueTensor;

    LeftTensor left_singular_vectors;
    SingularValueTensor singular_values;
};

/// \brief Owning singular values and right singular vectors returned by `svd_right`.
/// \details Aggregate member order supports `auto [s, vh] = svd_right(matrix)`.
template <class SingularValueTensor, class RightAdjointTensor> struct SvdRightResult
{
    using singular_value_tensor_type = SingularValueTensor;
    using right_singular_vector_adjoint_tensor_type = RightAdjointTensor;

    SingularValueTensor singular_values;
    RightAdjointTensor right_singular_vectors_adjoint;
};

/// \brief Owning factors returned by `svd`.
/// \details Aggregate member order supports `auto [u, s, vh] = svd(matrix)`.
template <class LeftTensor, class SingularValueTensor, class RightAdjointTensor> struct SvdResult
{
    using left_singular_vector_tensor_type = LeftTensor;
    using singular_value_tensor_type = SingularValueTensor;
    using right_singular_vector_adjoint_tensor_type = RightAdjointTensor;

    LeftTensor left_singular_vectors;
    SingularValueTensor singular_values;
    RightAdjointTensor right_singular_vectors_adjoint;
};

namespace detail
{
template <class MatrixTensor> using svd_scalar_t = uni20::tensor_element_t<MatrixTensor>;
template <class MatrixTensor> using svd_real_t = uni20::make_real_t<svd_scalar_t<MatrixTensor>>;
template <class MatrixTensor> using svd_value_tensor_t = uni20::Tensor<svd_real_t<MatrixTensor>, 1>;
template <class MatrixTensor> using svd_matrix_tensor_t = uni20::Tensor<svd_scalar_t<MatrixTensor>, 2>;

template <class MatrixTensor>
using svd_reuse_factor_t =
    typename std::remove_cvref_t<MatrixTensor>::template rebind_layout_type<uni20::layout_stride>;

template <class MatrixTensor> consteval bool can_transfer_svd_storage()
{
  using matrix_type = std::remove_cvref_t<MatrixTensor>;
  if constexpr (!uni20::MutableRankedImmediateTensorView<matrix_type, 2>)
  {
    return false;
  }
  else if constexpr (requires {
                       typename matrix_type::storage_policy;
                       typename matrix_type::layout_type;
                       typename matrix_type::accessor_factory_type;
                       typename matrix_type::storage_type;
                       typename matrix_type::extents_type;
                       typename matrix_type::template rebind_layout_type<uni20::layout_stride>;
                     })
  {
    using factor_type = svd_reuse_factor_t<matrix_type>;
    return matrix_type::extents_type::rank_dynamic() == 2 &&
           std::same_as<typename matrix_type::storage_policy, uni20::HostStorage> &&
           std::same_as<typename matrix_type::accessor_factory_type, uni20::DefaultAccessorFactory> &&
           uni20::DefaultAccessorMdspanLike<uni20::mutable_immediate_tensor_mdspan_t<matrix_type>> &&
           requires(matrix_type& matrix, typename factor_type::mapping_type mapping,
                    typename factor_type::storage_type storage,
                    typename factor_type::accessor_factory_type accessor_factory) {
             { std::move(matrix).release_storage() } -> std::same_as<typename factor_type::storage_type>;
             {
               std::move(matrix).release_accessor_factory()
             } -> std::same_as<typename factor_type::accessor_factory_type>;
             {
               factor_type::adopt_storage(std::move(mapping), std::move(storage), std::move(accessor_factory))
             } -> std::same_as<factor_type>;
           };
  }
  else
  {
    return false;
  }
}

template <class FactorTensor> [[nodiscard]] FactorTensor make_svd_factor(std::size_t rows, std::size_t cols)
{
  using index_type = typename FactorTensor::index_type;
  using extents_type = typename FactorTensor::extents_type;
  return FactorTensor(uni20::uninitialized, extents_type{static_cast<index_type>(rows), static_cast<index_type>(cols)},
                      uni20::layout::LayoutLeft{});
}

template <class FactorTensor>
[[nodiscard]] auto svd_reuse_mapping(std::size_t rows, std::size_t cols, uni20::blas_int leading_dimension) ->
    typename FactorTensor::mapping_type
{
  using index_type = typename FactorTensor::index_type;
  using extents_type = typename FactorTensor::extents_type;
  extents_type extents{static_cast<index_type>(rows), static_cast<index_type>(cols)};
  return typename FactorTensor::mapping_type(
      extents, std::array<index_type, 2>{index_type{1}, static_cast<index_type>(leading_dimension)});
}

template <class FactorTensor, class MatrixTensor>
[[nodiscard]] FactorTensor adopt_svd_factor(MatrixTensor&& matrix, std::size_t rows, std::size_t cols,
                                            uni20::blas_int leading_dimension)
{
  auto mapping = svd_reuse_mapping<FactorTensor>(rows, cols, leading_dimension);
  auto accessor_factory = std::move(matrix).release_accessor_factory();
  auto storage = std::move(matrix).release_storage();
  return FactorTensor::adopt_storage(std::move(mapping), std::move(storage), std::move(accessor_factory));
}

template <class MatrixTensor> [[nodiscard]] auto direct_column_major_svd_stage(MatrixTensor& matrix)
{
  auto stage = uni20::linalg::blas::try_mdspan_matrix_stage(matrix.mdspan());
  if (!stage || stage->unit_stride_axis != 0 || stage->needs_conjugation)
  {
    return decltype(stage){};
  }
  return stage;
}

template <KernelBackendSelector BackendSelector, uni20::OwningTensor MatrixTensor>
  requires uni20::MutableRankedImmediateTensorView<MatrixTensor, 2>
[[nodiscard]] auto singular_values_from_work_matrix(BackendSelector&& selector, MatrixTensor matrix_work, Precision p)
{
  svd_value_tensor_t<MatrixTensor> values(
      uni20::uninitialized,
      svd_value_extents{static_cast<uni20::index_type>(std::min(matrix_work.extent(0), matrix_work.extent(1)))});
  dispatch_singular_values(std::forward<BackendSelector>(selector), values, matrix_work, p);
  return values;
}

template <KernelBackendSelector BackendSelector, uni20::OwningTensor MatrixTensor>
  requires uni20::MutableRankedImmediateTensorView<MatrixTensor, 2>
[[nodiscard]] auto svd_left_from_work_matrix(BackendSelector&& selector, MatrixTensor matrix_work,
                                             SvdVectorExtent extent, SvdDriver driver, Precision p)
{
  std::size_t const rows = static_cast<std::size_t>(matrix_work.extent(0));
  std::size_t const cols = static_cast<std::size_t>(matrix_work.extent(1));
  std::size_t const rank = std::min(rows, cols);
  std::size_t const left_cols = extent == SvdVectorExtent::Full ? rows : rank;
  svd_matrix_tensor_t<MatrixTensor> left(uni20::uninitialized, rows, left_cols);
  svd_value_tensor_t<MatrixTensor> values(uni20::uninitialized, rank);
  dispatch_svd_left(std::forward<BackendSelector>(selector), svd_left_op{.left = extent, .driver = driver}, values,
                    left, matrix_work, p);
  return SvdLeftResult<decltype(left), decltype(values)>{.left_singular_vectors = std::move(left),
                                                         .singular_values = std::move(values)};
}

template <KernelBackendSelector BackendSelector, uni20::OwningTensor MatrixTensor>
  requires uni20::MutableRankedImmediateTensorView<MatrixTensor, 2>
[[nodiscard]] auto svd_right_from_work_matrix(BackendSelector&& selector, MatrixTensor matrix_work,
                                              SvdVectorExtent extent, SvdDriver driver, Precision p)
{
  std::size_t const rows = static_cast<std::size_t>(matrix_work.extent(0));
  std::size_t const cols = static_cast<std::size_t>(matrix_work.extent(1));
  std::size_t const rank = std::min(rows, cols);
  std::size_t const right_rows = extent == SvdVectorExtent::Full ? cols : rank;
  svd_value_tensor_t<MatrixTensor> values(uni20::uninitialized, rank);
  svd_matrix_tensor_t<MatrixTensor> right(uni20::uninitialized, right_rows, cols);
  dispatch_svd_right(std::forward<BackendSelector>(selector), svd_right_op{.right = extent, .driver = driver}, values,
                     right, matrix_work, p);
  return SvdRightResult<decltype(values), decltype(right)>{.singular_values = std::move(values),
                                                           .right_singular_vectors_adjoint = std::move(right)};
}

template <KernelBackendSelector BackendSelector, uni20::OwningTensor MatrixTensor>
  requires uni20::MutableRankedImmediateTensorView<MatrixTensor, 2>
[[nodiscard]] auto svd_from_work_matrix(BackendSelector&& selector, MatrixTensor matrix_work, SvdOptions options,
                                        Precision p)
{
  using scalar_type = uni20::tensor_element_t<MatrixTensor>;
  using real_type = uni20::make_real_t<scalar_type>;
  uni20::Tensor<scalar_type, 2> left_singular_vectors;
  uni20::Tensor<real_type, 1> singular_values;
  uni20::Tensor<scalar_type, 2> right_singular_vectors_adjoint;
  singular_value_decomposition(std::forward<BackendSelector>(selector), singular_values, left_singular_vectors,
                               right_singular_vectors_adjoint, matrix_work, options, p);
  return SvdResult<decltype(left_singular_vectors), decltype(singular_values),
                   decltype(right_singular_vectors_adjoint)>{.left_singular_vectors = std::move(left_singular_vectors),
                                                             .singular_values = std::move(singular_values),
                                                             .right_singular_vectors_adjoint =
                                                                 std::move(right_singular_vectors_adjoint)};
}

template <class MatrixTensor> [[nodiscard]] constexpr auto select_singular_values_backend()
{
  return select_backend_for<svd_value_tensor_t<MatrixTensor>, std::remove_cvref_t<MatrixTensor>>(singular_values_op{});
}

/// \brief Report whether singular values of a matrix stay resident on its CUDA device.
/// \details True for CUDA-buffer matrices of cuSOLVER-supported scalars when
///          the cuSOLVER backend is built. Other inputs use host work storage.
template <class MatrixTensor> consteval bool cuda_resident_singular_values()
{
#if UNI20_BACKEND_CUSOLVER
  using matrix_type = std::remove_cvref_t<MatrixTensor>;
  if constexpr (std::same_as<uni20::tensor_storage_policy_t<matrix_type>, uni20::CudaStorage>)
    return uni20::cuda::BufferMdspec<uni20::tensor_mdspec_t<matrix_type>> &&
           cusolver_backend::CusolverScalar<svd_scalar_t<matrix_type>>;
  else
    return false;
#else
  return false;
#endif
}

/// \brief Select the backend for preserving singular values of `MatrixTensor`.
template <class MatrixTensor> [[nodiscard]] constexpr auto select_preserving_singular_values_backend()
{
#if UNI20_BACKEND_CUSOLVER
  if constexpr (cuda_resident_singular_values<MatrixTensor>())
    return uni20::linalg::select_backend_for_storage<uni20::CudaStorage>(singular_values_op{});
  else
#endif
    return select_singular_values_backend<svd_matrix_tensor_t<MatrixTensor>>();
}

#if UNI20_BACKEND_CUSOLVER
template <class MatrixTensor> using cuda_svd_value_tensor_t = uni20::CudaTensor<svd_real_t<MatrixTensor>, 1>;

template <class MatrixTensor> [[nodiscard]] cuda::DeviceResources& cuda_matrix_resources(MatrixTensor const& matrix)
{
  return uni20::mdspec_of(matrix).data_descriptor().buffer().resources();
}

/// \brief Copy a CUDA matrix to destructive work on its device and return its singular values there.
/// \details Tall matrices use column-major work and wide matrices use
///          row-major work, so the provider always receives a tall
///          column-major matrix or its transpose. The device copy performs any
///          layout change; no data passes through the host.
template <KernelBackendSelector BackendSelector, class MatrixTensor>
[[nodiscard]] auto cuda_singular_values_from_copy(BackendSelector&& selector, MatrixTensor const& matrix, Precision p)
{
  using scalar_type = svd_scalar_t<MatrixTensor>;
  auto& resources = cuda_matrix_resources(matrix);
  auto const rows = matrix.extent(0);
  auto const cols = matrix.extent(1);
  cuda_svd_value_tensor_t<MatrixTensor> values(uni20::uninitialized, resources, std::min(rows, cols));
  if (rows == 0 || cols == 0)
  {
    uni20::detail::declare_output_precision(values, p, uni20::OutputValues::Read);
    return values;
  }

  if (rows >= cols)
  {
    uni20::CudaMatrix<scalar_type, uni20::ColumnMajor> matrix_work(uni20::uninitialized, resources, rows, cols);
    uni20::copy(matrix_work, matrix);
    dispatch_singular_values(selector, values, matrix_work, p);
  }
  else
  {
    uni20::CudaMatrix<scalar_type, uni20::RowMajor> matrix_work(uni20::uninitialized, resources, rows, cols);
    uni20::copy(matrix_work, matrix);
    dispatch_singular_values(selector, values, matrix_work, p);
  }
  return values;
}

/// \brief Return singular values of a consumed CUDA matrix, using it as workspace when cuSOLVER can.
/// \details A tall column-major or wide row-major raw CUDA allocation is
///          destroyed in place. Other layouts are copied to device work first.
template <KernelBackendSelector BackendSelector, class MatrixTensor>
[[nodiscard]] auto cuda_singular_values_from_consumed(BackendSelector&& selector, MatrixTensor&& matrix, Precision p)
{
  using matrix_type = std::remove_cvref_t<MatrixTensor>;
  using values_type = cuda_svd_value_tensor_t<matrix_type>;
  using matrix_spec_type = decltype(uni20::mdspec_of(std::declval<matrix_type&>()));
  using values_spec_type = decltype(uni20::mdspec_of(std::declval<values_type&>()));
  if constexpr (cusolver_backend::CusolverSingularValueMdspecs<values_spec_type, matrix_spec_type>)
  {
    auto matrix_spec = uni20::mdspec_of(matrix);
    auto descriptor = cusolver_backend::try_provider_matrix_descriptor(matrix_spec);
    if (descriptor && descriptor->columns > 0 && descriptor->rows >= descriptor->columns)
    {
      values_type values(uni20::uninitialized, cuda_matrix_resources(matrix), descriptor->columns);
      dispatch_singular_values(selector, values, matrix, p);
      return values;
    }
  }
  return cuda_singular_values_from_copy(selector, std::as_const(matrix), p);
}
#endif

/// \brief Select the backend for consuming singular values of an owning `MatrixTensor`.
template <class MatrixTensor> [[nodiscard]] constexpr auto select_consuming_singular_values_backend()
{
#if UNI20_BACKEND_CUSOLVER
  if constexpr (cuda_resident_singular_values<MatrixTensor>())
    return uni20::linalg::select_backend_for_storage<uni20::CudaStorage>(singular_values_op{});
  else
#endif
  {
    using work_type = std::conditional_t<can_transfer_svd_storage<MatrixTensor>(), std::remove_cvref_t<MatrixTensor>,
                                         svd_matrix_tensor_t<MatrixTensor>>;
    return select_singular_values_backend<work_type>();
  }
}

template <class MatrixTensor>
[[nodiscard]] constexpr auto select_svd_left_backend(SvdVectorExtent extent, SvdDriver driver)
{
  return select_backend_for<MatrixTensor>(svd_left_op{.left = extent, .driver = driver});
}

template <class MatrixTensor>
[[nodiscard]] constexpr auto select_svd_right_backend(SvdVectorExtent extent, SvdDriver driver)
{
  return select_backend_for<MatrixTensor>(svd_right_op{.right = extent, .driver = driver});
}

template <class MatrixTensor> [[nodiscard]] constexpr auto select_svd_backend(SvdOptions options)
{
  return select_backend_for<MatrixTensor>(
      svd_op{.left = options.left, .right = options.right, .driver = options.driver});
}

template <KernelBackendSelector BackendSelector, class MatrixTensor>
  requires uni20::OwningTensor<MatrixTensor> && uni20::MutableRankedImmediateTensorView<MatrixTensor, 2>
[[nodiscard]] auto singular_values_from_consumed_matrix(BackendSelector&& selector, MatrixTensor&& matrix, Precision p)
{
  if constexpr (can_transfer_svd_storage<MatrixTensor>())
  {
    if (direct_column_major_svd_stage(matrix))
    {
      svd_value_tensor_t<MatrixTensor> values(uni20::uninitialized, std::min(matrix.extent(0), matrix.extent(1)));
      dispatch_singular_values(std::forward<BackendSelector>(selector), values, matrix, p);
      return values;
    }
  }
  auto matrix_work = uni20::detail::make_host_work_tensor<uni20::ColumnMajor>(matrix);
  return singular_values_from_work_matrix(std::forward<BackendSelector>(selector), std::move(matrix_work), p);
}

template <KernelBackendSelector BackendSelector, class MatrixTensor>
  requires uni20::OwningTensor<MatrixTensor> && uni20::MutableRankedImmediateTensorView<MatrixTensor, 2> &&
           (can_transfer_svd_storage<MatrixTensor>())
[[nodiscard]] auto svd_left_from_transferable_matrix(BackendSelector&& selector, MatrixTensor&& matrix,
                                                     SvdVectorExtent extent, SvdDriver driver, Precision p)
{
  // The consumed matrix is written in place and may become a factor, so it takes the operation
  // precision before the backend runs.
  uni20::detail::declare_output_precision(matrix, p, uni20::OutputValues::Read);
  using factor_type = svd_reuse_factor_t<MatrixTensor>;
  using value_type = svd_value_tensor_t<MatrixTensor>;
  std::size_t const rows = static_cast<std::size_t>(matrix.extent(0));
  std::size_t const cols = static_cast<std::size_t>(matrix.extent(1));
  std::size_t const rank = std::min(rows, cols);
  std::size_t const left_cols = extent == SvdVectorExtent::Full ? rows : rank;
  value_type values(uni20::uninitialized, rank);

  auto stage = direct_column_major_svd_stage(matrix);
  if (stage)
  {
    if (extent == SvdVectorExtent::Reduced && driver == SvdDriver::Default)
    {
      auto values_span = values.mdspan();
      auto matrix_span = matrix.mdspan();
      auto operation = svd_left_op{.left = extent, .overwrite_input = true};
      if constexpr (requires {
                      detail::dispatch_svd_at_precision<uni20::tensor_element_t<MatrixTensor>>(
                          selector, operation, p, values_span, matrix_span);
                    })
      {
        detail::dispatch_svd_at_precision<uni20::tensor_element_t<MatrixTensor>>(
            std::forward<BackendSelector>(selector), operation, p, values_span, matrix_span);
        auto left =
            adopt_svd_factor<factor_type>(std::forward<MatrixTensor>(matrix), rows, rank, stage->nonunit_stride);
        uni20::detail::declare_output_precision(left, p, uni20::OutputValues::Read);
        uni20::detail::declare_output_precision(values, p, uni20::OutputValues::Read);
        return SvdLeftResult<factor_type, value_type>{.left_singular_vectors = std::move(left),
                                                      .singular_values = std::move(values)};
      }
    }

    auto left = make_svd_factor<factor_type>(rows, left_cols);
    dispatch_svd_left(std::forward<BackendSelector>(selector), svd_left_op{.left = extent, .driver = driver}, values,
                      left, matrix, p);
    uni20::detail::declare_output_precision(left, p, uni20::OutputValues::Read);
    uni20::detail::declare_output_precision(values, p, uni20::OutputValues::Read);
    return SvdLeftResult<factor_type, value_type>{.left_singular_vectors = std::move(left),
                                                  .singular_values = std::move(values)};
  }

  auto matrix_work = uni20::detail::make_host_work_tensor<uni20::ColumnMajor>(matrix);
  auto left = make_svd_factor<factor_type>(rows, left_cols);
  dispatch_svd_left(std::forward<BackendSelector>(selector), svd_left_op{.left = extent, .driver = driver}, values,
                    left, matrix_work, p);
  uni20::detail::declare_output_precision(left, p, uni20::OutputValues::Read);
  uni20::detail::declare_output_precision(values, p, uni20::OutputValues::Read);
  return SvdLeftResult<factor_type, value_type>{.left_singular_vectors = std::move(left),
                                                .singular_values = std::move(values)};
}

template <KernelBackendSelector BackendSelector, class MatrixTensor>
  requires uni20::OwningTensor<MatrixTensor> && uni20::MutableRankedImmediateTensorView<MatrixTensor, 2> &&
           (can_transfer_svd_storage<MatrixTensor>())
[[nodiscard]] auto svd_right_from_transferable_matrix(BackendSelector&& selector, MatrixTensor&& matrix,
                                                      SvdVectorExtent extent, SvdDriver driver, Precision p)
{
  // The consumed matrix is written in place and may become a factor, so it takes the operation
  // precision before the backend runs.
  uni20::detail::declare_output_precision(matrix, p, uni20::OutputValues::Read);
  using factor_type = svd_reuse_factor_t<MatrixTensor>;
  using value_type = svd_value_tensor_t<MatrixTensor>;
  std::size_t const rows = static_cast<std::size_t>(matrix.extent(0));
  std::size_t const cols = static_cast<std::size_t>(matrix.extent(1));
  std::size_t const rank = std::min(rows, cols);
  std::size_t const right_rows = extent == SvdVectorExtent::Full ? cols : rank;
  value_type values(uni20::uninitialized, rank);

  auto stage = direct_column_major_svd_stage(matrix);
  if (stage)
  {
    if (extent == SvdVectorExtent::Reduced && driver == SvdDriver::Default)
    {
      auto values_span = values.mdspan();
      auto matrix_span = matrix.mdspan();
      auto operation = svd_right_op{.right = extent, .overwrite_input = true};
      if constexpr (requires {
                      detail::dispatch_svd_at_precision<uni20::tensor_element_t<MatrixTensor>>(
                          selector, operation, p, values_span, matrix_span);
                    })
      {
        detail::dispatch_svd_at_precision<uni20::tensor_element_t<MatrixTensor>>(
            std::forward<BackendSelector>(selector), operation, p, values_span, matrix_span);
        auto right =
            adopt_svd_factor<factor_type>(std::forward<MatrixTensor>(matrix), rank, cols, stage->nonunit_stride);
        uni20::detail::declare_output_precision(right, p, uni20::OutputValues::Read);
        uni20::detail::declare_output_precision(values, p, uni20::OutputValues::Read);
        return SvdRightResult<value_type, factor_type>{.singular_values = std::move(values),
                                                       .right_singular_vectors_adjoint = std::move(right)};
      }
    }

    auto right = make_svd_factor<factor_type>(right_rows, cols);
    dispatch_svd_right(std::forward<BackendSelector>(selector), svd_right_op{.right = extent, .driver = driver}, values,
                       right, matrix, p);
    uni20::detail::declare_output_precision(right, p, uni20::OutputValues::Read);
    uni20::detail::declare_output_precision(values, p, uni20::OutputValues::Read);
    return SvdRightResult<value_type, factor_type>{.singular_values = std::move(values),
                                                   .right_singular_vectors_adjoint = std::move(right)};
  }

  auto matrix_work = uni20::detail::make_host_work_tensor<uni20::ColumnMajor>(matrix);
  auto right = make_svd_factor<factor_type>(right_rows, cols);
  dispatch_svd_right(std::forward<BackendSelector>(selector), svd_right_op{.right = extent, .driver = driver}, values,
                     right, matrix_work, p);
  uni20::detail::declare_output_precision(right, p, uni20::OutputValues::Read);
  uni20::detail::declare_output_precision(values, p, uni20::OutputValues::Read);
  return SvdRightResult<value_type, factor_type>{.singular_values = std::move(values),
                                                 .right_singular_vectors_adjoint = std::move(right)};
}

template <KernelBackendSelector BackendSelector, class MatrixTensor>
  requires uni20::OwningTensor<MatrixTensor> && uni20::MutableRankedImmediateTensorView<MatrixTensor, 2> &&
           (can_transfer_svd_storage<MatrixTensor>())
[[nodiscard]] auto svd_from_transferable_matrix(BackendSelector&& selector, MatrixTensor&& matrix, SvdOptions options,
                                                Precision p)
{
  // The consumed matrix is written in place and may become a factor, so it takes the operation
  // precision before the backend runs.
  uni20::detail::declare_output_precision(matrix, p, uni20::OutputValues::Read);
  using factor_type = svd_reuse_factor_t<MatrixTensor>;
  using value_type = svd_value_tensor_t<MatrixTensor>;
  std::size_t const rows = static_cast<std::size_t>(matrix.extent(0));
  std::size_t const cols = static_cast<std::size_t>(matrix.extent(1));
  std::size_t const rank = std::min(rows, cols);
  std::size_t const left_cols = options.left == SvdVectorExtent::Full ? rows : rank;
  std::size_t const right_rows = options.right == SvdVectorExtent::Full ? cols : rank;
  value_type values(uni20::uninitialized, rank);
  factor_type left;
  factor_type right;

  auto stage = direct_column_major_svd_stage(matrix);
  if (!stage)
  {
    left = make_svd_factor<factor_type>(rows, left_cols);
    right = make_svd_factor<factor_type>(right_rows, cols);
    auto matrix_work = uni20::detail::make_host_work_tensor<uni20::ColumnMajor>(matrix);
    auto operation = svd_op{.left = options.left, .right = options.right, .driver = options.driver};
    auto values_span = values.mdspan();
    auto left_span = left.mdspan();
    auto right_span = right.mdspan();
    auto matrix_span = matrix_work.mdspan();
    detail::dispatch_svd_at_precision<uni20::tensor_element_t<MatrixTensor>>(
        std::forward<BackendSelector>(selector), operation, p, values_span, left_span, right_span, matrix_span);
  }
  else if (options.driver == SvdDriver::Default && options.left == SvdVectorExtent::Reduced &&
           (options.right == SvdVectorExtent::Full || rows >= cols))
  {
    right = make_svd_factor<factor_type>(right_rows, cols);
    auto operation = svd_op{.left = options.left, .right = options.right, .overwrite = SvdOverwrite::Left};
    auto values_span = values.mdspan();
    auto right_span = right.mdspan();
    auto matrix_span = matrix.mdspan();
    if constexpr (requires {
                    detail::dispatch_at_precision<uni20::tensor_element_t<MatrixTensor>>(
                        selector, operation, p, values_span, right_span, matrix_span);
                  })
    {
      detail::dispatch_at_precision<uni20::tensor_element_t<MatrixTensor>>(
          std::forward<BackendSelector>(selector), operation, p, values_span, right_span, matrix_span);
      left = adopt_svd_factor<factor_type>(std::forward<MatrixTensor>(matrix), rows, rank, stage->nonunit_stride);
    }
    else
    {
      left = make_svd_factor<factor_type>(rows, left_cols);
      auto normal_operation = svd_op{.left = options.left, .right = options.right, .driver = options.driver};
      auto left_span = left.mdspan();
      detail::dispatch_svd_at_precision<uni20::tensor_element_t<MatrixTensor>>(std::forward<BackendSelector>(selector),
                                                                               normal_operation, p, values_span,
                                                                               left_span, right_span, matrix_span);
    }
  }
  else if (options.driver == SvdDriver::Default && options.right == SvdVectorExtent::Reduced)
  {
    left = make_svd_factor<factor_type>(rows, left_cols);
    auto operation = svd_op{.left = options.left, .right = options.right, .overwrite = SvdOverwrite::Right};
    auto values_span = values.mdspan();
    auto left_span = left.mdspan();
    auto matrix_span = matrix.mdspan();
    if constexpr (requires {
                    detail::dispatch_at_precision<uni20::tensor_element_t<MatrixTensor>>(
                        selector, operation, p, values_span, left_span, matrix_span);
                  })
    {
      detail::dispatch_at_precision<uni20::tensor_element_t<MatrixTensor>>(
          std::forward<BackendSelector>(selector), operation, p, values_span, left_span, matrix_span);
      right = adopt_svd_factor<factor_type>(std::forward<MatrixTensor>(matrix), rank, cols, stage->nonunit_stride);
    }
    else
    {
      right = make_svd_factor<factor_type>(right_rows, cols);
      auto normal_operation = svd_op{.left = options.left, .right = options.right, .driver = options.driver};
      auto right_span = right.mdspan();
      detail::dispatch_svd_at_precision<uni20::tensor_element_t<MatrixTensor>>(std::forward<BackendSelector>(selector),
                                                                               normal_operation, p, values_span,
                                                                               left_span, right_span, matrix_span);
    }
  }
  else
  {
    left = make_svd_factor<factor_type>(rows, left_cols);
    right = make_svd_factor<factor_type>(right_rows, cols);
    auto operation = svd_op{.left = options.left, .right = options.right, .driver = options.driver};
    auto values_span = values.mdspan();
    auto left_span = left.mdspan();
    auto right_span = right.mdspan();
    auto matrix_span = matrix.mdspan();
    detail::dispatch_svd_at_precision<uni20::tensor_element_t<MatrixTensor>>(
        std::forward<BackendSelector>(selector), operation, p, values_span, left_span, right_span, matrix_span);
  }

  uni20::detail::declare_output_precision(left, p, uni20::OutputValues::Read);
  uni20::detail::declare_output_precision(values, p, uni20::OutputValues::Read);
  uni20::detail::declare_output_precision(right, p, uni20::OutputValues::Read);
  return SvdResult<factor_type, value_type, factor_type>{.left_singular_vectors = std::move(left),
                                                         .singular_values = std::move(values),
                                                         .right_singular_vectors_adjoint = std::move(right)};
}
} // namespace detail

/// \brief Preserve a matrix and return its exact singular values through an explicit selector.
/// \details Host inputs materialize column-major host work. CUDA-buffer
///          inputs of cuSOLVER scalars, in builds with cuSOLVER, keep their
///          work on the input device and return a `CudaTensor` there. Other
///          CUDA inputs are rejected at compile time, never copied to the host.
template <KernelBackendSelector BackendSelector, uni20::RankedTensorView<2> MatrixTensor>
[[nodiscard]] auto singular_values(BackendSelector&& selector, MatrixTensor const& matrix,
                                   std::optional<Precision> requested = {})
{
  auto const p = detail::decomposition_precision(matrix, requested);
#if UNI20_BACKEND_CUSOLVER
  if constexpr (detail::cuda_resident_singular_values<MatrixTensor>())
    return detail::cuda_singular_values_from_copy(std::forward<BackendSelector>(selector), matrix, p);
  else
#endif
  {
    auto matrix_work = uni20::detail::make_host_work_tensor<uni20::ColumnMajor>(matrix);
    return detail::singular_values_from_work_matrix(std::forward<BackendSelector>(selector), std::move(matrix_work), p);
  }
}

/// \brief Preserve a matrix and return its exact singular values.
/// \details CUDA residency follows the explicit-selector overload.
template <uni20::RankedTensorView<2> MatrixTensor>
[[nodiscard]] auto singular_values(MatrixTensor const& matrix, std::optional<Precision> requested = {})
{
  return singular_values(detail::select_preserving_singular_values_backend<MatrixTensor>(), matrix, requested);
}

/// \brief Consume an owning matrix and return its exact singular values through an explicit selector.
/// \details The input allocation is used directly as destructive workspace
///          when its layout is provider-compatible. For CUDA inputs that
///          means tall column-major or wide row-major storage; otherwise the
///          matrix is copied to work on its device first. CUDA tensors are
///          not immediately host-readable, so they are admitted separately
///          from immediate host tensors.
template <KernelBackendSelector BackendSelector, class MatrixTensor>
  requires uni20::OwningTensor<MatrixTensor> &&
           (uni20::MutableRankedImmediateTensorView<MatrixTensor, 2> ||
            detail::cuda_resident_singular_values<MatrixTensor>()) &&
           (!std::is_lvalue_reference_v<MatrixTensor>) && (!std::is_const_v<std::remove_reference_t<MatrixTensor>>)
[[nodiscard]] auto singular_values(BackendSelector&& selector, MatrixTensor&& matrix,
                                   std::optional<Precision> requested = {})
{
  auto const p = detail::decomposition_precision(matrix, requested);
#if UNI20_BACKEND_CUSOLVER
  if constexpr (detail::cuda_resident_singular_values<MatrixTensor>())
    return detail::cuda_singular_values_from_consumed(std::forward<BackendSelector>(selector),
                                                      std::forward<MatrixTensor>(matrix), p);
  else
#endif
    return detail::singular_values_from_consumed_matrix(std::forward<BackendSelector>(selector),
                                                        std::forward<MatrixTensor>(matrix), p);
}

/// \brief Consume an owning matrix and return its exact singular values.
template <class MatrixTensor>
  requires uni20::OwningTensor<MatrixTensor> &&
           (uni20::MutableRankedImmediateTensorView<MatrixTensor, 2> ||
            detail::cuda_resident_singular_values<MatrixTensor>()) &&
           (!std::is_lvalue_reference_v<MatrixTensor>) && (!std::is_const_v<std::remove_reference_t<MatrixTensor>>)
[[nodiscard]] auto singular_values(MatrixTensor&& matrix, std::optional<Precision> requested = {})
{
  return singular_values(detail::select_consuming_singular_values_backend<MatrixTensor>(),
                         std::forward<MatrixTensor>(matrix), requested);
}

#if UNI20_BACKEND_CUSOLVER
namespace detail
{
template <class Side, KernelBackendSelector Selector, RankedTensorView<2> Matrix>
auto cuda_svd_side(Selector&& selector, Matrix const& matrix, SvdVectorExtent extent, SvdDriver driver, Precision p)
{
  constexpr bool left = std::same_as<Side, svd_left_op>;
  using S = tensor_element_t<Matrix>;
  using Factor = CudaMatrix<S, ColumnMajor>;
  auto& resources = cuda_matrix_resources(matrix);
  auto const m = matrix.extent(0), n = matrix.extent(1), k = std::min(m, n);
  auto const count = extent == SvdVectorExtent::Reduced ? k : (left ? m : n);
  CudaTensor<make_real_t<S>, 1> values(uninitialized, resources, k);
  Factor factor(uninitialized, resources, left ? m : count, left ? count : n);
  if (k == 0)
  {
    if (count) set_matrix(factor, S{1}, S{});
  }
  else if (m >= n)
  {
    Factor work(uninitialized, resources, m, n);
    copy(work, matrix);
    if constexpr (left)
      dispatch_svd_left(selector, svd_left_op{.left = extent, .driver = driver}, values, factor, work, p);
    else
      dispatch_svd_right(selector, svd_right_op{.right = extent, .driver = driver}, values, factor, work, p);
  }
  else
  {
    // A^T = U' S Vh' gives U = Vh'^T and Vh = U'^T, also for complex matrices.
    Factor work(uninitialized, resources, n, m);
    copy(work, permute<1, 0>(matrix));
    Factor transposed(uninitialized, resources, factor.extent(1), factor.extent(0));
    if constexpr (left)
      dispatch_svd_right(selector, svd_right_op{.right = extent, .driver = driver}, values, transposed, work, p);
    else
      dispatch_svd_left(selector, svd_left_op{.left = extent, .driver = driver}, values, transposed, work, p);
    copy(factor, permute<1, 0>(transposed));
  }
  if constexpr (left)
    return SvdLeftResult<Factor, decltype(values)>{std::move(factor), std::move(values)};
  else
    return SvdRightResult<decltype(values), Factor>{std::move(values), std::move(factor)};
}
} // namespace detail
#endif

/// \brief Preserve a matrix and return exact left singular vectors and singular values.
/// \details `driver` selects the provider algorithm. The host refuses a driver that it does not run with
///          `SvdDriverDispatchError` at dispatch. A CUDA matrix refuses `DivideAndConquer` with
///          `std::invalid_argument`. A nonempty CUDA matrix refuses `Jacobi` with `SvdDriverDispatchError` when
///          `extent` asks for more vectors than the reduced factor has. `Jacobi` raises `JacobiNotConvergedError` at
///          its sweep limit.
template <KernelBackendSelector BackendSelector, uni20::RankedTensorView<2> MatrixTensor>
[[nodiscard]] auto svd_left(BackendSelector&& selector, MatrixTensor const& matrix,
                            SvdVectorExtent extent = SvdVectorExtent::Reduced, SvdDriver driver = SvdDriver::Default,
                            std::optional<Precision> requested = {})
{
  if constexpr (detail::cuda_resident_singular_values<MatrixTensor>()) // refused before the precision, as in svd
    detail::validate_cuda_svd_driver(SvdOptions{.driver = driver});
  auto const p = detail::decomposition_precision(matrix, requested);
#if UNI20_BACKEND_CUSOLVER
  if constexpr (detail::cuda_resident_singular_values<MatrixTensor>())
  {
    return detail::cuda_svd_side<svd_left_op>(selector, matrix, extent, driver, p);
  }
  else
#endif
  {
    auto matrix_work = uni20::detail::make_host_work_tensor<uni20::ColumnMajor>(matrix);
    return detail::svd_left_from_work_matrix(std::forward<BackendSelector>(selector), std::move(matrix_work), extent,
                                             driver, p);
  }
}

/// \brief Preserve a matrix and return exact left singular vectors and singular values.
/// \details `driver` selects the provider algorithm. The host refuses a driver that it does not run with
///          `SvdDriverDispatchError` at dispatch. A CUDA matrix refuses `DivideAndConquer` with
///          `std::invalid_argument`. A nonempty CUDA matrix refuses `Jacobi` with `SvdDriverDispatchError` when
///          `extent` asks for more vectors than the reduced factor has. `Jacobi` raises `JacobiNotConvergedError` at
///          its sweep limit.
template <uni20::RankedTensorView<2> MatrixTensor>
[[nodiscard]] auto svd_left(MatrixTensor const& matrix, SvdVectorExtent extent = SvdVectorExtent::Reduced,
                            SvdDriver driver = SvdDriver::Default, std::optional<Precision> requested = {})
{
  if constexpr (detail::cuda_resident_singular_values<MatrixTensor>()) // refused before the precision, as in svd
    detail::validate_cuda_svd_driver(SvdOptions{.driver = driver});
  auto const p = detail::decomposition_precision(matrix, requested);
#if UNI20_BACKEND_CUSOLVER
  if constexpr (detail::cuda_resident_singular_values<MatrixTensor>())
  {
    auto selector = detail::select_svd_left_backend<MatrixTensor>(extent, driver);
    return detail::cuda_svd_side<svd_left_op>(selector, matrix, extent, driver, p);
  }
  else
#endif
  {
    auto matrix_work = uni20::detail::make_host_work_tensor<uni20::ColumnMajor>(matrix);
    auto selector = detail::select_svd_left_backend<decltype(matrix_work)>(extent, driver);
    return detail::svd_left_from_work_matrix(std::move(selector), std::move(matrix_work), extent, driver, p);
  }
}

/// \brief Consume an owning matrix and return exact left singular vectors and singular values.
/// \details With `SvdDriver::Default`, a reduced left factor may adopt the input allocation through
///          LAPACK `JOBU='O'`. A full factor, or any factor of another driver, is allocated separately.
template <KernelBackendSelector BackendSelector, class MatrixTensor>
  requires uni20::OwningTensor<MatrixTensor> && uni20::MutableRankedImmediateTensorView<MatrixTensor, 2> &&
           (!std::is_lvalue_reference_v<MatrixTensor>) && (!std::is_const_v<std::remove_reference_t<MatrixTensor>>)
[[nodiscard]] auto svd_left(BackendSelector&& selector, MatrixTensor&& matrix,
                            SvdVectorExtent extent = SvdVectorExtent::Reduced, SvdDriver driver = SvdDriver::Default,
                            std::optional<Precision> requested = {})
{
  auto const p = detail::decomposition_precision(matrix, requested);
  if constexpr (detail::can_transfer_svd_storage<MatrixTensor>())
  {
    return detail::svd_left_from_transferable_matrix(std::forward<BackendSelector>(selector),
                                                     std::forward<MatrixTensor>(matrix), extent, driver, p);
  }
  else
  {
    auto matrix_work = uni20::detail::make_host_work_tensor<uni20::ColumnMajor>(matrix);
    return detail::svd_left_from_work_matrix(std::forward<BackendSelector>(selector), std::move(matrix_work), extent,
                                             driver, p);
  }
}

/// \brief Consume an owning matrix and return exact left singular vectors and singular values.
template <class MatrixTensor>
  requires uni20::OwningTensor<MatrixTensor> && uni20::MutableRankedImmediateTensorView<MatrixTensor, 2> &&
           (!std::is_lvalue_reference_v<MatrixTensor>) && (!std::is_const_v<std::remove_reference_t<MatrixTensor>>)
[[nodiscard]] auto svd_left(MatrixTensor&& matrix, SvdVectorExtent extent = SvdVectorExtent::Reduced,
                            SvdDriver driver = SvdDriver::Default, std::optional<Precision> requested = {})
{
  auto const p = detail::decomposition_precision(matrix, requested);
  if constexpr (detail::can_transfer_svd_storage<MatrixTensor>())
  {
    using factor_type = detail::svd_reuse_factor_t<MatrixTensor>;
    using value_type = detail::svd_value_tensor_t<MatrixTensor>;
    auto operation = svd_left_op{.left = extent, .driver = driver};
    auto selector = select_backend_for<value_type, factor_type, std::remove_cvref_t<MatrixTensor>>(operation);
    return detail::svd_left_from_transferable_matrix(std::move(selector), std::forward<MatrixTensor>(matrix), extent,
                                                     driver, p);
  }
  else
  {
    auto matrix_work = uni20::detail::make_host_work_tensor<uni20::ColumnMajor>(matrix);
    auto selector = detail::select_svd_left_backend<decltype(matrix_work)>(extent, driver);
    return detail::svd_left_from_work_matrix(std::move(selector), std::move(matrix_work), extent, driver, p);
  }
}

/// \brief Preserve a matrix and return exact singular values and right singular vectors.
/// \details `driver` selects the provider algorithm. The host refuses a driver that it does not run with
///          `SvdDriverDispatchError` at dispatch. A CUDA matrix refuses `DivideAndConquer` with
///          `std::invalid_argument`. A nonempty CUDA matrix refuses `Jacobi` with `SvdDriverDispatchError` when
///          `extent` asks for more vectors than the reduced factor has. `Jacobi` raises `JacobiNotConvergedError` at
///          its sweep limit.
template <KernelBackendSelector BackendSelector, uni20::RankedTensorView<2> MatrixTensor>
[[nodiscard]] auto svd_right(BackendSelector&& selector, MatrixTensor const& matrix,
                             SvdVectorExtent extent = SvdVectorExtent::Reduced, SvdDriver driver = SvdDriver::Default,
                             std::optional<Precision> requested = {})
{
  if constexpr (detail::cuda_resident_singular_values<MatrixTensor>()) // refused before the precision, as in svd
    detail::validate_cuda_svd_driver(SvdOptions{.driver = driver});
  auto const p = detail::decomposition_precision(matrix, requested);
#if UNI20_BACKEND_CUSOLVER
  if constexpr (detail::cuda_resident_singular_values<MatrixTensor>())
  {
    return detail::cuda_svd_side<svd_right_op>(selector, matrix, extent, driver, p);
  }
  else
#endif
  {
    auto matrix_work = uni20::detail::make_host_work_tensor<uni20::ColumnMajor>(matrix);
    return detail::svd_right_from_work_matrix(std::forward<BackendSelector>(selector), std::move(matrix_work), extent,
                                              driver, p);
  }
}

/// \brief Preserve a matrix and return exact singular values and right singular vectors.
/// \details `driver` selects the provider algorithm. The host refuses a driver that it does not run with
///          `SvdDriverDispatchError` at dispatch. A CUDA matrix refuses `DivideAndConquer` with
///          `std::invalid_argument`. A nonempty CUDA matrix refuses `Jacobi` with `SvdDriverDispatchError` when
///          `extent` asks for more vectors than the reduced factor has. `Jacobi` raises `JacobiNotConvergedError` at
///          its sweep limit.
template <uni20::RankedTensorView<2> MatrixTensor>
[[nodiscard]] auto svd_right(MatrixTensor const& matrix, SvdVectorExtent extent = SvdVectorExtent::Reduced,
                             SvdDriver driver = SvdDriver::Default, std::optional<Precision> requested = {})
{
  if constexpr (detail::cuda_resident_singular_values<MatrixTensor>()) // refused before the precision, as in svd
    detail::validate_cuda_svd_driver(SvdOptions{.driver = driver});
  auto const p = detail::decomposition_precision(matrix, requested);
#if UNI20_BACKEND_CUSOLVER
  if constexpr (detail::cuda_resident_singular_values<MatrixTensor>())
  {
    auto selector = detail::select_svd_right_backend<MatrixTensor>(extent, driver);
    return detail::cuda_svd_side<svd_right_op>(selector, matrix, extent, driver, p);
  }
  else
#endif
  {
    auto matrix_work = uni20::detail::make_host_work_tensor<uni20::ColumnMajor>(matrix);
    auto selector = detail::select_svd_right_backend<decltype(matrix_work)>(extent, driver);
    return detail::svd_right_from_work_matrix(std::move(selector), std::move(matrix_work), extent, driver, p);
  }
}

/// \brief Consume an owning matrix and return exact singular values and right singular vectors.
/// \details With `SvdDriver::Default`, a reduced right factor may adopt the input allocation through
///          LAPACK `JOBVT='O'`. A full factor, or any factor of another driver, is allocated separately.
template <KernelBackendSelector BackendSelector, class MatrixTensor>
  requires uni20::OwningTensor<MatrixTensor> && uni20::MutableRankedImmediateTensorView<MatrixTensor, 2> &&
           (!std::is_lvalue_reference_v<MatrixTensor>) && (!std::is_const_v<std::remove_reference_t<MatrixTensor>>)
[[nodiscard]] auto svd_right(BackendSelector&& selector, MatrixTensor&& matrix,
                             SvdVectorExtent extent = SvdVectorExtent::Reduced, SvdDriver driver = SvdDriver::Default,
                             std::optional<Precision> requested = {})
{
  auto const p = detail::decomposition_precision(matrix, requested);
  if constexpr (detail::can_transfer_svd_storage<MatrixTensor>())
  {
    return detail::svd_right_from_transferable_matrix(std::forward<BackendSelector>(selector),
                                                      std::forward<MatrixTensor>(matrix), extent, driver, p);
  }
  else
  {
    auto matrix_work = uni20::detail::make_host_work_tensor<uni20::ColumnMajor>(matrix);
    return detail::svd_right_from_work_matrix(std::forward<BackendSelector>(selector), std::move(matrix_work), extent,
                                              driver, p);
  }
}

/// \brief Consume an owning matrix and return exact singular values and right singular vectors.
template <class MatrixTensor>
  requires uni20::OwningTensor<MatrixTensor> && uni20::MutableRankedImmediateTensorView<MatrixTensor, 2> &&
           (!std::is_lvalue_reference_v<MatrixTensor>) && (!std::is_const_v<std::remove_reference_t<MatrixTensor>>)
[[nodiscard]] auto svd_right(MatrixTensor&& matrix, SvdVectorExtent extent = SvdVectorExtent::Reduced,
                             SvdDriver driver = SvdDriver::Default, std::optional<Precision> requested = {})
{
  auto const p = detail::decomposition_precision(matrix, requested);
  if constexpr (detail::can_transfer_svd_storage<MatrixTensor>())
  {
    using factor_type = detail::svd_reuse_factor_t<MatrixTensor>;
    using value_type = detail::svd_value_tensor_t<MatrixTensor>;
    auto operation = svd_right_op{.right = extent, .driver = driver};
    auto selector = select_backend_for<value_type, factor_type, std::remove_cvref_t<MatrixTensor>>(operation);
    return detail::svd_right_from_transferable_matrix(std::move(selector), std::forward<MatrixTensor>(matrix), extent,
                                                      driver, p);
  }
  else
  {
    auto matrix_work = uni20::detail::make_host_work_tensor<uni20::ColumnMajor>(matrix);
    auto selector = detail::select_svd_right_backend<decltype(matrix_work)>(extent, driver);
    return detail::svd_right_from_work_matrix(std::move(selector), std::move(matrix_work), extent, driver, p);
  }
}

#if UNI20_BACKEND_CUSOLVER
/// \brief Factor a CUDA matrix on its device with independently selectable left and right basis sizes.
/// \details `SvdDriver::Jacobi` runs cuSOLVER `gesvdj` at its default tolerance and sweep limit. Use `svd_jacobi` to
///          choose them or to receive the convergence report.
/// \throws std::invalid_argument The driver is `DivideAndConquer`.
/// \throws SvdDriverDispatchError The driver is `Jacobi`, the matrix is not empty, and a `Full` factor is larger than
///         the reduced one.
/// \throws JacobiNotConvergedError The Jacobi solver reached its sweep limit.
template <KernelBackendSelector Selector, uni20::RankedTensorView<2> Matrix>
  requires(detail::cuda_resident_singular_values<Matrix>())
[[nodiscard]] auto svd(Selector&& selector, Matrix const& matrix, SvdOptions options = {},
                       std::optional<Precision> requested = {})
{
  using S = tensor_element_t<Matrix>;
  using Factor = CudaMatrix<S, ColumnMajor>;
  detail::validate_cuda_svd_driver(options);
  auto const p = detail::decomposition_precision(matrix, requested);
  auto& resources = detail::cuda_matrix_resources(matrix);
  auto const m = matrix.extent(0), n = matrix.extent(1), k = std::min(m, n);
  auto const l = options.left == SvdVectorExtent::Full ? m : k;
  auto const r = options.right == SvdVectorExtent::Full ? n : k;
  CudaTensor<make_real_t<S>, 1> values(uninitialized, resources, k);
  Factor left(uninitialized, resources, m, l), right(uninitialized, resources, r, n);
  if (k == 0)
  {
    if (l) set_matrix(left, S{1}, S{});
    if (r) set_matrix(right, S{1}, S{});
  }
  else if (m >= n)
  {
    Factor work(uninitialized, resources, m, n);
    copy(work, matrix);
    singular_value_decomposition(std::forward<Selector>(selector), values, left, right, work, options, p);
  }
  else
  {
    // Transpose the entire factorization: A^T = U' S Vh' gives A = Vh'^T S U'^T.
    Factor work(uninitialized, resources, n, m);
    copy(work, permute<1, 0>(matrix));
    Factor transposed_left(uninitialized, resources, n, r), transposed_right(uninitialized, resources, l, m);
    std::swap(options.left, options.right);
    singular_value_decomposition(std::forward<Selector>(selector), values, transposed_left, transposed_right, work,
                                 options, p);
    copy(left, permute<1, 0>(transposed_right));
    copy(right, permute<1, 0>(transposed_left));
  }
  return SvdResult<Factor, decltype(values), Factor>{std::move(left), std::move(values), std::move(right)};
}

/// \brief Preserve a CUDA matrix and return the exact factors on its device.
template <uni20::RankedTensorView<2> Matrix>
  requires(detail::cuda_resident_singular_values<Matrix>())
[[nodiscard]] auto svd(Matrix const& matrix, SvdOptions options = {}, std::optional<Precision> requested = {})
{
  auto selector = detail::select_svd_backend<Matrix>(options);
  return svd(std::move(selector), matrix, options, requested);
}
#endif

/// \brief Preserve a matrix and return its exact singular value decomposition through an explicit selector.
/// \details The default reduced decomposition returns `U` with shape `m x k`,
///          `s` with length `k`, and `Vh` with shape `k x n`, where
///          `k = min(m,n)`. Full left and right extents are independently
///          selectable.
template <KernelBackendSelector BackendSelector, uni20::RankedTensorView<2> MatrixTensor>
[[nodiscard]] auto svd(BackendSelector&& selector, MatrixTensor const& matrix, SvdOptions options = {},
                       std::optional<Precision> requested = {})
{
  auto const p = detail::decomposition_precision(matrix, requested);
  auto matrix_work = uni20::detail::make_host_work_tensor<uni20::ColumnMajor>(matrix);
  return detail::svd_from_work_matrix(std::forward<BackendSelector>(selector), std::move(matrix_work), options, p);
}

/// \brief Preserve a matrix and return its exact singular value decomposition.
/// \details Zero inner extent returns empty reduced factors; a requested
///          unconstrained full left or right factor is the identity matrix.
template <uni20::RankedTensorView<2> MatrixTensor>
[[nodiscard]] auto svd(MatrixTensor const& matrix, SvdOptions options = {}, std::optional<Precision> requested = {})
{
  auto const p = detail::decomposition_precision(matrix, requested);
  auto matrix_work = uni20::detail::make_host_work_tensor<uni20::ColumnMajor>(matrix);
  auto selector = detail::select_svd_backend<decltype(matrix_work)>(options);
  return detail::svd_from_work_matrix(std::move(selector), std::move(matrix_work), options, p);
}

/// \brief Consume an owning matrix and return its exact singular value decomposition.
/// \details The supplied selector controls the destructive SVD
///          dispatch. Compatible reduced factors may adopt the input
///          allocation through a LAPACK overwrite job.
template <KernelBackendSelector BackendSelector, class MatrixTensor>
  requires uni20::OwningTensor<MatrixTensor> && uni20::MutableRankedImmediateTensorView<MatrixTensor, 2> &&
           (!std::is_lvalue_reference_v<MatrixTensor>) && (!std::is_const_v<std::remove_reference_t<MatrixTensor>>) &&
           (!detail::cuda_resident_singular_values<MatrixTensor>())
[[nodiscard]] auto svd(BackendSelector&& selector, MatrixTensor&& matrix, SvdOptions options = {},
                       std::optional<Precision> requested = {})
{
  auto const p = detail::decomposition_precision(matrix, requested);
  if constexpr (detail::can_transfer_svd_storage<MatrixTensor>())
  {
    return detail::svd_from_transferable_matrix(std::forward<BackendSelector>(selector),
                                                std::forward<MatrixTensor>(matrix), options, p);
  }
  else
  {
    auto matrix_work = uni20::detail::make_host_work_tensor<uni20::ColumnMajor>(matrix);
    return detail::svd_from_work_matrix(std::forward<BackendSelector>(selector), std::move(matrix_work), options, p);
  }
}

/// \brief Consume an owning matrix and return its exact singular value decomposition.
/// \details A directly addressable column-major input becomes LAPACK work
///          storage. When either requested factor is reduced, LAPACK may write
///          that factor into the input allocation and Uni20 adopts it under a
///          strided owning descriptor that preserves the leading dimension and
///          unused storage tail. Other inputs are materialized. Passing an
///          rvalue grants permission to consume storage but does not guarantee
///          allocation reuse.
/// \warning Existing views into transferred input storage are invalidated by
///          the ordinary C++ moved-from owner rules.
template <class MatrixTensor>
  requires uni20::OwningTensor<MatrixTensor> && uni20::MutableRankedImmediateTensorView<MatrixTensor, 2> &&
           (!std::is_lvalue_reference_v<MatrixTensor>) && (!std::is_const_v<std::remove_reference_t<MatrixTensor>>) &&
           (!detail::cuda_resident_singular_values<MatrixTensor>())
[[nodiscard]] auto svd(MatrixTensor&& matrix, SvdOptions options = {}, std::optional<Precision> requested = {})
{
  auto const p = detail::decomposition_precision(matrix, requested);
  if constexpr (detail::can_transfer_svd_storage<MatrixTensor>())
  {
    using factor_type = detail::svd_reuse_factor_t<MatrixTensor>;
    using value_type = detail::svd_value_tensor_t<MatrixTensor>;
    auto operation = svd_op{.left = options.left, .right = options.right, .driver = options.driver};
    auto selector =
        select_backend_for<value_type, factor_type, factor_type, std::remove_cvref_t<MatrixTensor>>(operation);
    return detail::svd_from_transferable_matrix(std::move(selector), std::forward<MatrixTensor>(matrix), options, p);
  }
  else
  {
    auto matrix_work = uni20::detail::make_host_work_tensor<uni20::ColumnMajor>(matrix);
    auto selector = detail::select_svd_backend<decltype(matrix_work)>(options);
    return detail::svd_from_work_matrix(std::move(selector), std::move(matrix_work), options, p);
  }
}

/// \brief Compute SVD at explicit working precision with optional output settings.
template <RankedTensorView<2> Matrix> [[nodiscard]] auto svd(Matrix&& matrix, Precision p, SvdOptions options = {})
{
  return uni20::linalg::svd(std::forward<Matrix>(matrix), options, std::optional<Precision>{p});
}

/// \brief Compute SVD at explicit working precision with optional output settings.
template <KernelBackendSelector Selector, RankedTensorView<2> Matrix>
[[nodiscard]] auto svd(Selector&& selector, Matrix&& matrix, Precision p, SvdOptions options = {})
{
  return uni20::linalg::svd(std::forward<Selector>(selector), std::forward<Matrix>(matrix), options,
                            std::optional<Precision>{p});
}

/// \brief Compute left SVD factors at explicit working precision with optional output settings.
/// \details `driver` selects the provider algorithm. The host refuses a driver that it does not run with
///          `SvdDriverDispatchError` at dispatch. A CUDA matrix refuses `DivideAndConquer` with
///          `std::invalid_argument`. A nonempty CUDA matrix refuses `Jacobi` with `SvdDriverDispatchError` when
///          `extent` asks for more vectors than the reduced factor has. `Jacobi` raises `JacobiNotConvergedError` at
///          its sweep limit.
template <RankedTensorView<2> Matrix>
[[nodiscard]] auto svd_left(Matrix&& matrix, Precision p, SvdVectorExtent extent = SvdVectorExtent::Reduced,
                            SvdDriver driver = SvdDriver::Default)
{
  return uni20::linalg::svd_left(std::forward<Matrix>(matrix), extent, driver, std::optional<Precision>{p});
}

/// \brief Compute left SVD factors at explicit working precision with optional output settings.
/// \details `driver` selects the provider algorithm. The host refuses a driver that it does not run with
///          `SvdDriverDispatchError` at dispatch. A CUDA matrix refuses `DivideAndConquer` with
///          `std::invalid_argument`. A nonempty CUDA matrix refuses `Jacobi` with `SvdDriverDispatchError` when
///          `extent` asks for more vectors than the reduced factor has. `Jacobi` raises `JacobiNotConvergedError` at
///          its sweep limit.
template <KernelBackendSelector Selector, RankedTensorView<2> Matrix>
[[nodiscard]] auto svd_left(Selector&& selector, Matrix&& matrix, Precision p,
                            SvdVectorExtent extent = SvdVectorExtent::Reduced, SvdDriver driver = SvdDriver::Default)
{
  return uni20::linalg::svd_left(std::forward<Selector>(selector), std::forward<Matrix>(matrix), extent, driver,
                                 std::optional<Precision>{p});
}

/// \brief Compute right SVD factors at explicit working precision with optional output settings.
/// \details `driver` selects the provider algorithm. The host refuses a driver that it does not run with
///          `SvdDriverDispatchError` at dispatch. A CUDA matrix refuses `DivideAndConquer` with
///          `std::invalid_argument`. A nonempty CUDA matrix refuses `Jacobi` with `SvdDriverDispatchError` when
///          `extent` asks for more vectors than the reduced factor has. `Jacobi` raises `JacobiNotConvergedError` at
///          its sweep limit.
template <RankedTensorView<2> Matrix>
[[nodiscard]] auto svd_right(Matrix&& matrix, Precision p, SvdVectorExtent extent = SvdVectorExtent::Reduced,
                             SvdDriver driver = SvdDriver::Default)
{
  return uni20::linalg::svd_right(std::forward<Matrix>(matrix), extent, driver, std::optional<Precision>{p});
}

/// \brief Compute right SVD factors at explicit working precision with optional output settings.
/// \details `driver` selects the provider algorithm. The host refuses a driver that it does not run with
///          `SvdDriverDispatchError` at dispatch. A CUDA matrix refuses `DivideAndConquer` with
///          `std::invalid_argument`. A nonempty CUDA matrix refuses `Jacobi` with `SvdDriverDispatchError` when
///          `extent` asks for more vectors than the reduced factor has. `Jacobi` raises `JacobiNotConvergedError` at
///          its sweep limit.
template <KernelBackendSelector Selector, RankedTensorView<2> Matrix>
[[nodiscard]] auto svd_right(Selector&& selector, Matrix&& matrix, Precision p,
                             SvdVectorExtent extent = SvdVectorExtent::Reduced, SvdDriver driver = SvdDriver::Default)
{
  return uni20::linalg::svd_right(std::forward<Selector>(selector), std::forward<Matrix>(matrix), extent, driver,
                                  std::optional<Precision>{p});
}

/// \brief Compute a destructive decomposition at explicit precision with optional output settings.
template <MutableRankedTensorView<1> V, MutableRankedTensorView<2> L, MutableRankedTensorView<2> R,
          MutableRankedTensorView<2> A>
void singular_value_decomposition(V&& values, L&& left, R&& right, A&& matrix_work, Precision p,
                                  SvdOptions options = {})
{
  uni20::linalg::singular_value_decomposition(std::forward<V>(values), std::forward<L>(left), std::forward<R>(right),
                                              std::forward<A>(matrix_work), options, std::optional<Precision>{p});
}

/// \brief Compute a destructive decomposition at explicit precision with optional output settings.
template <KernelBackendSelector Selector, MutableRankedTensorView<1> V, MutableRankedTensorView<2> L,
          MutableRankedTensorView<2> R, MutableRankedTensorView<2> A>
void singular_value_decomposition(Selector&& selector, V&& values, L&& left, R&& right, A&& matrix_work, Precision p,
                                  SvdOptions options = {})
{
  uni20::linalg::singular_value_decomposition(std::forward<Selector>(selector), std::forward<V>(values),
                                              std::forward<L>(left), std::forward<R>(right),
                                              std::forward<A>(matrix_work), options, std::optional<Precision>{p});
}

namespace detail
{
template <class Factor> auto svd_spectrum_like(Factor const& factor, Precision p, index_type rank)
{
  using R = make_real_t<tensor_element_t<Factor>>;
  using Policy = tensor_storage_policy_t<Factor>;
  if constexpr (uni20::detail::SourceAllocationContext<Policy, Factor>)
    return Tensor<R, 1, Policy>(uninitialized, uni20::detail::source_allocation_context(factor), rank);
  else
    return Tensor<R, 1, Policy>(uninitialized, rank, p);
}

// Describe the compact column-major matrix in the original input indices. This keeps
// accessor evaluation on the input, including for a cut that is not a matrix view.
template <class A, std::size_t L, std::size_t R>
auto pack_svd_matrix(A const& input, DecompositionPartition<L, R> const& part)
{
  auto matrix = make_tensor_like(uninitialized, input, part.rows, part.columns);
  if (part.rank == 0) return matrix;
  auto source = mdspec_of(input);
  auto storage = mdspec_of(matrix);
  using S = decltype(storage);
  using E = typename decltype(source)::extents_type;
  using T = typename S::element_type;
  using Accessor = typename S::accessor_type;
  std::array<index_type, L + R> strides{};
  for (std::size_t i = 0, stride = 1; i < L; ++i)
  {
    strides[part.modes.left[i]] = static_cast<index_type>(stride);
    stride *= part.row_extents[i];
  }
  for (std::size_t i = 0, stride = static_cast<std::size_t>(part.rows); i < R; ++i)
  {
    strides[part.modes.right[i + 1]] = static_cast<index_type>(stride);
    stride *= part.column_extents[i];
  }
  layout_stride::mapping<E> map(source.extents(), strides);
  auto dest = [&] {
    if constexpr (MdspanLike<S>)
      return mdspan<T, E, layout_stride, Accessor>{storage.data_handle(), map, storage.accessor()};
    else
      return mdspec<T, E, layout_stride, Accessor, typename S::data_descriptor_type>{storage.data_descriptor(), map,
                                                                                     storage.accessor()};
  }();
  dispatch_kernel(select_backend(copy_op{}, matrix, input), copy_op{}, dest, source);
  return matrix;
}

template <class Selector, TensorView A, std::size_t L, std::size_t R>
auto grouped_svd(Selector selector, A const& input, DecompositionPartition<L, R> const& part, SvdOptions options)
{
  using U = decltype(part.left_tensor(input, part.rank));
  using Vh = decltype(part.right_tensor(input, part.rank));
  using Values = decltype(svd_spectrum_like(std::declval<U const&>(), precision_of(input), part.rank));
  using S = decltype(mdspec_of(std::declval<Values&>()));
  using Left = decltype(mdspec_of(std::declval<U&>()));
  using Right = decltype(mdspec_of(std::declval<Vh&>()));
  using Source = decltype(mdspec_of(input));
  if constexpr (probe_dispatch_kernel_types<Selector, tensor_svd_op<L, R>, S&, Left&, Right&, Source&>() !=
                KernelTypeAcceptance::no)
  {
    if (options.left != SvdVectorExtent::Reduced || options.right != SvdVectorExtent::Reduced ||
        options.driver != SvdDriver::Default)
      throw std::invalid_argument("tensor SVD backend requires reduced vectors and the default driver");
    auto u = part.left_tensor(input, part.rank);
    auto vh = part.right_tensor(input, part.rank);
    auto s = svd_spectrum_like(u, precision_of(input), part.rank);
    if (part.rank)
    {
      auto a = mdspec_of(input);
      auto sd = mdspec_of(s);
      auto ud = mdspec_of(u);
      auto vd = mdspec_of(vh);
      dispatch_kernel(std::move(selector), tensor_svd_op<L, R>{part.modes}, sd, ud, vd, a);
    }
    return SvdResult{std::move(u), std::move(s), std::move(vh)};
  }
  else
  {
    auto matrix = pack_svd_matrix(input, part);
    auto [left, s, right] = [&] {
      if constexpr (ImmediateTensorView<decltype(matrix)>)
        return svd_from_work_matrix(std::move(selector), std::move(matrix), options, precision_of(input));
      else
        return svd(std::move(selector), std::as_const(matrix), options);
    }();
    auto const l = left.extent(1), r = right.extent(0);
    auto u = std::apply([&](auto... n) { return reshape(std::move(left), n..., l); }, part.row_extents);
    auto vh = std::apply([&](auto... n) { return reshape(std::move(right), r, n...); }, part.column_extents);
    return SvdResult{std::move(u), std::move(s), std::move(vh)};
  }
}

template <class A> constexpr auto svd_input_backend(SvdOptions options)
{
  using Matrix = decltype(make_tensor_like(uninitialized, std::declval<A const&>(), index_type{}, index_type{}));
  return select_svd_backend<Matrix>(options);
}
} // namespace detail

/// \brief Factor a tensor across an ordered partition through an explicit backend.
/// \pre The two nonempty lists contain each input axis exactly once.
/// \return Left vectors with the bond last, singular values and right adjoint vectors with the bond first.
template <KernelBackendSelector Selector, TensorView A, std::integral Axis, std::size_t L, std::size_t R>
  requires(L > 0 && R > 0 && tensor_mdspec_t<A>::rank() == L + R)
[[nodiscard]] auto svd(Selector selector, A const& input, std::array<Axis, L> row_axes, std::array<Axis, R> column_axes,
                       SvdOptions options = {})
{
  auto part = detail::decomposition_partition(input, row_axes, column_axes);
  return detail::grouped_svd(std::move(selector), input, part, options);
}

/// \brief Factor a tensor across ordered row and column axes in its storage domain.
template <TensorView A, std::integral Axis, std::size_t L, std::size_t R>
  requires(L > 0 && R > 0 && tensor_mdspec_t<A>::rank() == L + R)
[[nodiscard]] auto svd(A const& input, std::array<Axis, L> row_axes, std::array<Axis, R> column_axes,
                       SvdOptions options = {})
{
  return svd(detail::svd_input_backend<A>(options), input, row_axes, column_axes, options);
}

} // namespace uni20::linalg
