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
#include <uni20/core/scalar_traits.hpp>
#include <uni20/linalg/blas/mdspan_matrix.hpp>
#include <uni20/storage/cuda_accessor.hpp>
#include <uni20/storage/cuda_storage.hpp>

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cuComplex.h>
#include <limits>
#include <optional>
#include <type_traits>
#include <utility>

namespace uni20::linalg::detail::cusolver_backend
{

template <class Scalar>
concept CusolverRealScalar = std::same_as<Scalar, float> || std::same_as<Scalar, double>;

template <class S>
concept CusolverScalar = CusolverRealScalar<S> || std::same_as<S, cfloat> || std::same_as<S, cdouble>;

template <CusolverScalar S, auto Single, auto Double, auto ComplexSingle, auto ComplexDouble>
inline constexpr auto select_by_scalar = [] {
  if constexpr (std::same_as<S, float>)
    return Single;
  else if constexpr (std::same_as<S, double>)
    return Double;
  else if constexpr (std::same_as<S, cfloat>)
    return ComplexSingle;
  else
    return ComplexDouble;
}();

template <CusolverScalar S> auto* solver_pointer(S* p)
{
  if constexpr (Complex<S>)
  {
    using Native = std::conditional_t<std::same_as<S, cfloat>, cuComplex, cuDoubleComplex>;
    static_assert(sizeof(S) == sizeof(Native));
    return reinterpret_cast<Native*>(p);
  }
  else
    return p;
}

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

// cuSOLVER sees nonempty column-major operands as ld * columns arrays, including padding.
template <class A, class B>
[[nodiscard]] bool provider_footprints_overlap(MatrixDescriptor<A> const& a, MatrixDescriptor<B> const& b)
{
  if (static_cast<void const*>(&a.data.buffer()) != &b.data.buffer()) return false;
  auto const a_offset = a.data.element_offset();
  auto const b_offset = b.data.element_offset();
  if (a_offset <= b_offset) return b_offset - a_offset < std::uint64_t(a.leading_dimension) * a.columns;
  return a_offset - b_offset < std::uint64_t(b.leading_dimension) * b.columns;
}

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

enum class MatrixAccess { input_output, output };

// Adapts a valid strided view to the full pitched allocation required by cuSOLVER.
// The caller owns the buffer lease and copies results back before releasing it.
template <class S> class SolverMatrix {
  public:
    SolverMatrix(MatrixDescriptor<S> const& matrix, S* origin, cuda::Stream const& stream,
                 MatrixAccess access = MatrixAccess::input_output)
        : SolverMatrix(matrix, origin, stream, access, false)
    {}

    // Prepare an in/out operand that the provider will use alongside an existing operand.
    template <class T>
    SolverMatrix(MatrixDescriptor<S> const& matrix, S* origin, cuda::Stream const& stream, SolverMatrix<T> const& other)
        : SolverMatrix(matrix, origin, stream, MatrixAccess::input_output,
                       !other.staged() && provider_footprints_overlap(matrix, other.matrix_))
    {}

    [[nodiscard]] bool staged() const { return packed_.data() != nullptr; }
    [[nodiscard]] S* data() const { return this->staged() ? packed_.data() : origin_; }
    [[nodiscard]] int ld() const { return this->staged() ? matrix_.rows : matrix_.leading_dimension; }

    void copy_back() const requires (!std::is_const_v<S>)
    {
      if (this->staged()) this->copy(origin_, matrix_.leading_dimension, packed_.data(), matrix_.rows);
    }

  private:
    template <class> friend class SolverMatrix;
    SolverMatrix(MatrixDescriptor<S> const& matrix, S* origin, cuda::Stream const& stream, MatrixAccess access,
                 bool force_staging)
        : matrix_(matrix), origin_(origin), stream_(stream),
          packed_(stream, !force_staging && matrix.has_full_columns() ? 0 : std::size_t(matrix.rows) * matrix.columns,
                  matrix.data.buffer().device().capabilities().memory_pools_supported)
    {
      if (this->staged())
      {
        require_descriptor_range(matrix.data, required_elements(matrix));
        if (access == MatrixAccess::input_output)
          this->copy(packed_.data(), matrix.rows, origin, matrix.leading_dimension);
      }
    }

    using Value = std::remove_const_t<S>;
    void copy(Value* dst, int dst_ld, Value const* src, int src_ld) const
    {
      cuda::check(cudaMemcpy2DAsync(dst, sizeof(Value) * dst_ld, src, sizeof(Value) * src_ld,
                                    sizeof(Value) * matrix_.rows, matrix_.columns, cudaMemcpyDeviceToDevice,
                                    stream_.native_handle()), "copy cuSOLVER matrix columns", stream_.device());
    }

    MatrixDescriptor<S> const& matrix_;
    S* origin_;
    cuda::Stream const& stream_;
    StreamAllocation<Value> packed_;
};

} // namespace uni20::linalg::detail::cusolver_backend
