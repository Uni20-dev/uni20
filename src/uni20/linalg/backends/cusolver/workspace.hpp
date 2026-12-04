#pragma once

/**
 * \file workspace.hpp
 * \ingroup linalg
 * \brief Workspace and CUDA operand lowering shared by the cuSOLVER decompositions.
 */

#include <uni20/backend/cuda/buffer.hpp>
#include <uni20/backend/cuda/cuda_error.hpp>
#include <uni20/backend/cuda/stream_allocation.hpp>
#include <uni20/backend/cusolver/cusolver_error.hpp>
#include <uni20/backend/cusolver/execution.hpp>
#include <uni20/linalg/blas/mdspan_matrix.hpp>
#include <uni20/storage/cuda_accessor.hpp>
#include <uni20/storage/cuda_storage.hpp>

#include <concepts>
#include <cstddef>
#include <limits>
#include <optional>
#include <type_traits>
#include <utility>

namespace uni20::linalg::detail::cusolver_backend
{

template <class Scalar>
concept CusolverRealScalar = std::same_as<Scalar, float> || std::same_as<Scalar, double>;

template <class Scalar, auto Single, auto Double>
inline constexpr auto real_routine = [] {
  if constexpr (std::same_as<Scalar, float>)
    return Single;
  else
    return Double;
}();

template <class Mdspec, class Scalar, std::size_t Rank>
concept RawWritableCudaMdspec =
    uni20::MutableRankedStridedMdspecLike<Mdspec, Rank> && uni20::cuda::BufferMdspec<Mdspec> &&
    std::same_as<typename std::remove_cvref_t<Mdspec>::element_type, Scalar> &&
    std::same_as<typename std::remove_cvref_t<Mdspec>::accessor_type, uni20::cuda::CudaPointerAccessor<Scalar>>;

template <class Scalar> struct MatrixDescriptor
{
    cuda::CudaBufferView<Scalar> data;
    int rows = 0;
    int columns = 0;
    int leading_dimension = 0;

    // cuSOLVER matrix arguments include the padding after the last column.
    [[nodiscard]] bool has_full_columns() const
    {
      if (rows == 0 || columns == 0) return true;
      auto const offset = data.element_offset();
      auto const capacity = data.buffer().size();
      return offset <= capacity && std::size_t(leading_dimension) <= (capacity - offset) / std::size_t(columns);
    }
};

template <class Mdspec> [[nodiscard]] auto try_matrix_descriptor(Mdspec& span)
{
  using scalar_type = typename std::remove_cvref_t<Mdspec>::element_type;
  auto stage = blas::try_mdspan_matrix_stage(span);
  if (!stage || stage->needs_conjugation)
    return std::optional<MatrixDescriptor<scalar_type>>{};
  // A contiguous 1-by-n row also has a column-major representation with ld = 1.
  // BLAS staging prefers the non-singleton axis, whereas cuSOLVER requires logical orientation.
  if (stage->unit_stride_axis != 0)
  {
    if (stage->extent0 != 1) return std::optional<MatrixDescriptor<scalar_type>>{};
    stage->unit_stride_axis = 0;
    stage->nonunit_stride = 1;
  }
  auto matrix = blas::blas_writable_matrix(*stage);
  if (!std::in_range<int>(matrix.rows) || !std::in_range<int>(matrix.cols) ||
      !std::in_range<int>(matrix.leading_dimension))
    return std::optional<MatrixDescriptor<scalar_type>>{};
  return std::optional{MatrixDescriptor<scalar_type>{.data = matrix.data,
                                                     .rows = static_cast<int>(matrix.rows),
                                                     .columns = static_cast<int>(matrix.cols),
                                                     .leading_dimension = static_cast<int>(matrix.leading_dimension)}};
}

// Use the ordinary descriptor for logical copies and Uni20 CUDA kernels.
template <class Mdspec> [[nodiscard]] auto try_solver_matrix_descriptor(Mdspec& span)
{
  auto matrix = try_matrix_descriptor(span);
  if (matrix && !matrix->has_full_columns()) matrix.reset();
  return matrix;
}

template <class Scalar> [[nodiscard]] std::size_t required_elements(MatrixDescriptor<Scalar> const& matrix)
{
  if (matrix.rows == 0 || matrix.columns == 0) return 0;
  auto const rows = static_cast<std::size_t>(matrix.rows);
  auto const columns = static_cast<std::size_t>(matrix.columns);
  auto const leading_dimension = static_cast<std::size_t>(matrix.leading_dimension);
  CHECK(columns - 1 <= (std::numeric_limits<std::size_t>::max() - rows) / leading_dimension);
  return (columns - 1) * leading_dimension + rows;
}

template <class View> void require_descriptor_range(View const& view, std::size_t required)
{
  auto const offset = view.element_offset();
  auto const size = view.buffer().size();
  CHECK(offset <= size && required <= size - offset, offset, required, size);
}

template <class Pointer> [[nodiscard]] Pointer offset_pointer(Pointer pointer, std::size_t offset)
{
  if (offset == 0) return pointer;
  CHECK(pointer != nullptr, offset);
  return pointer + offset;
}

using cuda::StreamAllocation;

} // namespace uni20::linalg::detail::cusolver_backend
