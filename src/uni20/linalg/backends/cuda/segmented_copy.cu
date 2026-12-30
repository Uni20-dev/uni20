#include "segmented_copy_kernel.hpp"

#include <uni20/backend/cuda/cuda_error.hpp>
#include <uni20/storage/cuda_accessor.hpp>

#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>

namespace uni20::linalg::detail::cuda_reference
{
namespace
{
constexpr unsigned threads = 256;
constexpr unsigned chunk = threads * 4;

// Find the segment containing this element in the concatenated logical index space.
__device__ std::size_t locate(CopySegment const* segments, std::size_t first, std::size_t last, std::size_t index)
{
  while (first < last)
  {
    auto const mid = first + (last - first) / 2;
    if (segments[mid].end <= index)
      first = mid + 1;
    else
      last = mid;
  }
  return first;
}

template <class Real>
__device__ void conjugating_copy(void* destination, void const* source, std::ptrdiff_t dst, std::ptrdiff_t src)
{
  using Scalar = uni20::complex<Real>;
  auto const value = cuda::CudaConjugatingPointerAccessor<Real>{}.access(static_cast<Scalar const*>(source), src);
  cuda::CudaPointerAccessor<Scalar>{}.access(static_cast<Scalar*>(destination), dst) = value;
}

template <class Word>
__device__ void transfer(CopySegment const& segment, std::ptrdiff_t dst, std::ptrdiff_t src, CopyRepresentation rep)
{
  if (segment.conjugate)
  {
    if (rep.conjugation == CopyConjugation::complex_float)
      return conjugating_copy<float>(segment.destination, segment.source, dst, src);
    if (rep.conjugation == CopyConjugation::complex_double)
      return conjugating_copy<double>(segment.destination, segment.source, dst, src);
  }

  auto* out =
      static_cast<unsigned char*>(segment.destination) + dst * static_cast<std::ptrdiff_t>(sizeof(Word) * rep.words);
  auto const* in =
      static_cast<unsigned char const*>(segment.source) + src * static_cast<std::ptrdiff_t>(sizeof(Word) * rep.words);
  // Copy representations, including padding and NaN payloads. The extended
  // complex accessor lowers to a sign flip without device floating-point arithmetic.
  for (std::size_t k = 0; k < rep.words; ++k)
  {
    Word word;
    memcpy(&word, __builtin_assume_aligned(in + k * sizeof(Word), alignof(Word)), sizeof(Word));
    memcpy(__builtin_assume_aligned(out + k * sizeof(Word), alignof(Word)), &word, sizeof(Word));
  }
  if (segment.conjugate && rep.conjugation == CopyConjugation::extended) out[rep.imaginary_sign_byte] ^= 0x80;
}

template <class Index, class Word>
__device__ void copy_element(CopySegment const& segment, CopyAxis const* axes, Index index, CopyRepresentation rep)
{
  auto dst = segment.destination_origin, src = segment.source_origin;
  for (std::size_t i = 0; i < segment.rank; ++i)
  {
    auto const& axis = axes[segment.first_axis + i];
    auto const extent = static_cast<Index>(axis.extent);
    auto const coordinate = static_cast<std::ptrdiff_t>(index % extent);
    index /= extent;
    dst += coordinate * axis.destination_stride;
    src += coordinate * axis.source_stride;
  }
  transfer<Word>(segment, dst, src, rep);
}

// Only pass pointers and nonempty fields through the kernel ABI. In particular
// the accessor objects above are constructed on the device.
template <class Word>
__global__ void copy_segments(CopySegment const* segments, std::size_t count, CopyAxis const* axes,
                              std::size_t elements, CopyRepresentation rep)
{
  auto const chunks = 1 + (elements - 1) / chunk;
  for (std::size_t c = blockIdx.x; c < chunks; c += gridDim.x)
  {
    auto const begin = c * chunk;
    auto const length = elements - begin < chunk ? elements - begin : chunk;
    auto const first = locate(segments, 0, count - 1, begin);
    auto const last =
        segments[first].end >= begin + length ? first : locate(segments, first + 1, count - 1, begin + length - 1);
    for (unsigned j = threadIdx.x; j < length; j += threads)
    {
      auto const index = begin + j;
      auto const& s = segments[locate(segments, first, last, index)];
      auto const local = index - s.begin;
      if (s.end - s.begin <= UINT32_MAX)
        copy_element<std::uint32_t, Word>(s, axes, static_cast<std::uint32_t>(local), rep);
      else
        copy_element<std::size_t, Word>(s, axes, local, rep);
    }
  }
}
} // namespace

void launch_segmented_copy(CopySegment const* segments, std::size_t count, CopyAxis const* axes, std::size_t elements,
                           CopyRepresentation representation, cudaStream_t stream, int device)
{
  auto const grid = static_cast<unsigned>(std::min<std::size_t>(65535, 1 + (elements - 1) / chunk));
  auto launch = [&]<class Word>() {
    copy_segments<Word><<<grid, threads, 0, stream>>>(segments, count, axes, elements, representation);
  };
  switch (representation.word_bytes)
  {
    case 1:
      launch.template operator()<std::uint8_t>();
      break;
    case 2:
      launch.template operator()<std::uint16_t>();
      break;
    case 4:
      launch.template operator()<std::uint32_t>();
      break;
    case 8:
      launch.template operator()<std::uint64_t>();
      break;
  }
  cuda::check(cudaGetLastError(), "launch CUDA segmented copy", device);
}
} // namespace uni20::linalg::detail::cuda_reference
