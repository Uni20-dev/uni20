#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace uni20::linalg::detail::cuda_reference
{
struct CopyAxis
{
    std::size_t extent;
    std::ptrdiff_t destination_stride;
    std::ptrdiff_t source_stride;
};

/// \brief One bound segment of a strided copy, in element units.
/// \details The pointers already include the buffer descriptor offsets.
///          Axes are innermost first. Each segment can have its own rank.
struct CopySegment
{
    void* destination;
    void const* source;
    std::ptrdiff_t destination_origin;
    std::ptrdiff_t source_origin;
    std::size_t begin;
    std::size_t end;
    std::size_t first_axis;
    std::size_t rank;
    bool conjugate;
};

struct SegmentedCopyTable
{
    std::vector<CopySegment> segments;
    std::vector<CopyAxis> axes;
};

enum class CopyConjugation
{
  none,
  complex_float,
  complex_double,
  extended
};

struct CopyRepresentation
{
    std::size_t word_bytes;
    std::size_t words;
    CopyConjugation conjugation;
    std::size_t imaginary_sign_byte;
};

void launch_segmented_copy(CopySegment const* segments, std::size_t count, CopyAxis const* axes, std::size_t elements,
                           CopyRepresentation representation, cudaStream_t stream, int device);
} // namespace uni20::linalg::detail::cuda_reference
