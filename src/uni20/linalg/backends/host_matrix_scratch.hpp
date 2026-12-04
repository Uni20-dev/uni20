#pragma once

/**
 * \file host_matrix_scratch.hpp
 * \brief Compact column-major scratch for host provider layout repair.
 */

#include <uni20/backend/blas/blas_int.hpp>
#include <uni20/linalg/backends/cpu/copy.hpp>
#include <uni20/mdspan/mdspan.hpp>
#include <uni20/mdspan/mdspec.hpp>
#include <uni20/storage/host_storage.hpp>

#include <cstddef>

namespace uni20::linalg::detail::layout_repair
{
template <class Matrix>
using ScratchExtents =
    dextents<std::conditional_t<std::is_signed_v<typename Matrix::index_type>, std::ptrdiff_t, std::size_t>, 2>;

// Charge a compact allocation without overflowing either the product or the running total.
template <class Matrix> KernelAttempt admit_matrix(Matrix const& matrix, std::size_t& remaining)
{
  if (!matrix.mapping().is_unique()) return KernelAttempt::unsupported_layout;
  if (!::uni20::blas::is_valid_blas_int(::uni20::blas::try_blas_int(matrix.extent(0))) ||
      !::uni20::blas::is_valid_blas_int(::uni20::blas::try_blas_int(matrix.extent(1))))
    return KernelAttempt::unsupported_shape;
  auto const rows = static_cast<std::size_t>(matrix.extent(0));
  auto const cols = static_cast<std::size_t>(matrix.extent(1));
  if (rows && cols > remaining / sizeof(typename Matrix::value_type) / rows)
    return KernelAttempt::insufficient_resources;
  remaining -= rows * cols * sizeof(typename Matrix::value_type);
  return KernelAttempt::success;
}

template <class Matrix> auto compact_mapping(Matrix const& matrix)
{
  return layout_left::mapping<ScratchExtents<Matrix>>(ScratchExtents<Matrix>(matrix.extent(0), matrix.extent(1)));
}

template <class Matrix> auto compact_descriptor(Matrix const& matrix)
{
  using Scalar = typename Matrix::value_type;
  using Probe = mdspec<Scalar, ScratchExtents<Matrix>, layout_left, default_accessor<Scalar>, std::nullptr_t>;
  return Probe(nullptr, compact_mapping(matrix), {});
}

// Scratch is allocated only after the complete operation plan has passed its provider probe and budget.
template <class Matrix> class MatrixScratch {
    using T = typename Matrix::value_type;
    using Extents = ScratchExtents<Matrix>;

  public:
    MatrixScratch(Matrix const& matrix, bool stage)
        : mapping_(stage ? compact_mapping(matrix) : layout_left::mapping<Extents>{}),
          buffer_(mapping_.required_span_size())
    {}

    auto span() { return mdspan<T, Extents, layout_left>(buffer_.data(), mapping_); }

  private:
    layout_left::mapping<Extents> mapping_;
    HostBuffer<T> buffer_;
};
} // namespace uni20::linalg::detail::layout_repair
