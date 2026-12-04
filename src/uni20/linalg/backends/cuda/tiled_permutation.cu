#include "elementwise_kernel.cuh"
#include "tiled_permutation_kernel.hpp"

#include <uni20/linalg/elementwise_functions.hpp>

#include <algorithm>
#include <bit>
#include <cstring>

namespace uni20::linalg::detail::cuda_tiling
{
namespace
{
constexpr int edge = 32;
constexpr int block_rows = 8;

template <class R, int Components> struct Packet
{
    R parts[Components];
};

// Every element starts at its scalar alignment. Word copies cap that alignment
// at eight bytes, including for fields of wider trivially copyable elements.
template <class P> __device__ P load_element(unsigned char const* src)
{
  P value;
  memcpy(&value, __builtin_assume_aligned(src, alignof(P)), sizeof(P));
  return value;
}

template <class P> __device__ void store_element(unsigned char* dst, P value)
{
  memcpy(__builtin_assume_aligned(dst, alignof(P)), &value, sizeof(P));
}

struct Copy
{
    template <class T> __device__ void operator()(unsigned char* dest, T value) const { store_element(dest, value); }
};

template <class R, int N> __device__ auto unpack(Packet<R, N> p)
{
  if constexpr (N == 1)
    return p.parts[0];
  else
    return ::cuda::std::complex<R>{p.parts[0], p.parts[1]};
}
template <class R> __device__ auto pack(R x) { return Packet<R, 1>{{x}}; }
template <class R> __device__ auto pack(::cuda::std::complex<R> x) { return Packet<R, 2>{{x.real(), x.imag()}}; }

template <bool ReadsOutput, class Function> struct Arithmetic
{
    Function function;
    template <class P> __device__ void operator()(unsigned char* dest, P input) const
    {
      P result;
      if constexpr (ReadsOutput)
      {
        P previous = load_element<P>(dest);
        result = pack(function(unpack(previous), unpack(input)));
      }
      else
        result = pack(function(unpack(input)));
      store_element(dest, result);
    }
};

// One block covers a source-contiguous column of the tile on load and a
// destination-contiguous row on store. The extra column breaks bank conflicts.
template <class P, class Plan, class Apply>
__global__ void transpose(unsigned char* dst, unsigned char const* src, std::int64_t byte_stride, TileAxes axes,
                          Plan outer, std::uint64_t nx, std::uint64_t ny, std::uint64_t tasks, Apply apply)
{
  __shared__ P tile[edge][edge + 1];
  for (std::uint64_t id = blockIdx.x; id < tasks; id += gridDim.x)
  {
    std::int64_t const x = (id % nx) * edge;
    std::int64_t const y = (id / nx % ny) * edge;
    auto plane = id / nx / ny;
    auto offsets = outer.offsets(plane % outer.element_count);
    auto field = (plane / outer.element_count) * sizeof(P);
    auto const* input = src + field;
    auto* output = dst + field;
    for (int j = threadIdx.y; j < edge; j += block_rows)
      if (x + j < axes.columns && y + threadIdx.x < axes.rows)
      {
        auto offset = offsets[1] + (x + j) * axes.src_col + (y + threadIdx.x) * axes.src_row;
        tile[j][threadIdx.x] = load_element<P>(input + offset * byte_stride);
      }
    __syncthreads();
    for (int i = threadIdx.y; i < edge; i += block_rows)
      if (x + threadIdx.x < axes.columns && y + i < axes.rows)
      {
        auto offset = offsets[0] + (x + threadIdx.x) * axes.dst_col + (y + i) * axes.dst_row;
        apply(output + offset * byte_stride, tile[threadIdx.x][i]);
      }
    __syncthreads();
  }
}

template <class P, class Plan, class Apply>
__global__ void linear(unsigned char* dst, unsigned char const* src, std::int64_t byte_stride, TileAxes axes,
                       Plan outer, std::uint64_t chunks, std::uint64_t planes, unsigned run_shift, std::uint64_t tasks,
                       Apply apply)
{
  unsigned const lanes = 1u << run_shift;
  for (std::uint64_t id = blockIdx.x; id < tasks; id += gridDim.x)
  {
    auto slot = id * (blockDim.x >> run_shift) + (threadIdx.x >> run_shift);
    auto plane = chunks == 1 ? slot : slot / chunks;
    auto const j = static_cast<std::int64_t>((chunks == 1 ? 0 : (slot % chunks) * lanes) + (threadIdx.x & (lanes - 1)));
    if (plane >= planes || j >= axes.columns) continue;
    auto offsets = outer.offsets(plane < outer.element_count ? plane : plane % outer.element_count);
    auto field = plane < outer.element_count ? 0 : (plane / outer.element_count) * sizeof(P);
    P value = load_element<P>(src + (offsets[1] + j * axes.src_col) * byte_stride + field);
    apply(dst + (offsets[0] + j * axes.dst_col) * byte_stride + field, value);
  }
}

template <class P, class Plan, class Apply>
void launch(void* dst, void const* src, std::size_t fields, TileAxes axes, Plan const& outer, cudaStream_t stream,
            int device, Apply apply)
{
  auto* output = static_cast<unsigned char*>(dst);
  auto const* input = static_cast<unsigned char const*>(src);
  auto const byte_stride = static_cast<std::int64_t>(fields * sizeof(P));
  std::uint64_t const planes = fields * static_cast<std::uint64_t>(outer.element_count);
  if (axes.rows == 1)
  {
    constexpr unsigned threads = 256;
    // Pack independent short common-axis runs into one block. Padding to a
    // power of two lets each lane locate its run with a shift and mask.
    auto const lanes = std::bit_ceil(static_cast<unsigned>(std::min<std::int64_t>(axes.columns, threads)));
    auto const runs_per_block = threads / lanes;
    std::uint64_t const chunks = 1 + (axes.columns - 1) / lanes;
    auto const tasks = 1 + (planes * chunks - 1) / runs_per_block;
    linear<P><<<std::min<std::uint64_t>(tasks, 65535), threads, 0, stream>>>(
        output, input, byte_stride, axes, outer, chunks, planes, std::countr_zero(lanes), tasks, apply);
  }
  else
  {
    std::uint64_t const nx = 1 + (axes.columns - 1) / edge;
    std::uint64_t const ny = 1 + (axes.rows - 1) / edge;
    auto const tasks = planes * nx * ny;
    transpose<P><<<std::min<std::uint64_t>(tasks, 65535), dim3(edge, block_rows), 0, stream>>>(
        output, input, byte_stride, axes, outer, nx, ny, tasks, apply);
  }
  cuda::check(cudaGetLastError(), "launch tiled CUDA permutation", device);
}

template <class Word, class Plan>
void copy_words(void* dst, void const* src, std::size_t words, TileAxes axes, Plan const& outer, cudaStream_t stream,
                int device)
{
  if (words == 2)
    launch<Packet<Word, 2>>(dst, src, 1, axes, outer, stream, device, Copy{});
  else
    launch<Word>(dst, src, words, axes, outer, stream, device, Copy{});
}
} // namespace

template <class Plan>
void enqueue_copy(void* dst, void const* src, std::size_t word_bytes, std::size_t words, TileAxes axes,
                  Plan const& outer, cudaStream_t stream, int device)
{
  if (axes.rows == 1 && outer.compact_rank == 0 && axes.dst_col == 1 && axes.src_col == 1)
  {
    auto bytes = word_bytes * words;
    auto* out = static_cast<unsigned char*>(dst) + outer.base_offsets[0] * bytes;
    auto const* in = static_cast<unsigned char const*>(src) + outer.base_offsets[1] * bytes;
    if (out != in)
      cuda::check(cudaMemcpyAsync(out, in, axes.columns * bytes, cudaMemcpyDeviceToDevice, stream),
                  "copy contiguous CUDA permutation", device);
    return;
  }
  switch (word_bytes)
  {
    case 1:
      return copy_words<std::uint8_t>(dst, src, words, axes, outer, stream, device);
    case 2:
      return copy_words<std::uint16_t>(dst, src, words, axes, outer, stream, device);
    case 4:
      return copy_words<std::uint32_t>(dst, src, words, axes, outer, stream, device);
    default:
      return copy_words<std::uint64_t>(dst, src, words, axes, outer, stream, device);
  }
}

template <class S, class F, class Plan>
void enqueue_arithmetic(S* dst, S const* src, F alpha, F beta, TileAxes axes, Plan const& outer, cudaStream_t stream,
                        int device)
{
  using P = Packet<make_real_t<S>, is_complex_v<S> ? 2 : 1>;
  static_assert(sizeof(P) == sizeof(S));
  auto a = cuda_reference::to_cuda_execution_value(alpha);
  auto b = cuda_reference::to_cuda_execution_value(beta);
  if (beta == F{})
    launch<P>(dst, src, 1, axes, outer, stream, device, Arithmetic<false, scale<decltype(a)>>{scale{a}});
  else if (beta == F{1})
    launch<P>(dst, src, 1, axes, outer, stream, device, Arithmetic<true, add_scaled<decltype(a)>>{add_scaled{a}});
  else
    launch<P>(dst, src, 1, axes, outer, stream, device, Arithmetic<true, axpby<decltype(a)>>{axpby{a, b}});
}

#define UNI20_TILE_ARITH(S, F, P)                                                                                      \
  template void enqueue_arithmetic(S*, S const*, F, F, TileAxes, P const&, cudaStream_t, int)
#define UNI20_TILE_PLAN(P)                                                                                             \
  template void enqueue_copy(void*, void const*, std::size_t, std::size_t, TileAxes, P const&, cudaStream_t, int);     \
  UNI20_TILE_ARITH(float, float, P);                                                                                   \
  UNI20_TILE_ARITH(double, double, P);                                                                                 \
  UNI20_TILE_ARITH(cfloat, float, P);                                                                                  \
  UNI20_TILE_ARITH(cdouble, double, P);                                                                                \
  UNI20_TILE_ARITH(cfloat, cfloat, P);                                                                                 \
  UNI20_TILE_ARITH(cdouble, cdouble, P)
UNI20_TILE_PLAN(Outer32);
UNI20_TILE_PLAN(Outer64);
#undef UNI20_TILE_PLAN
#undef UNI20_TILE_ARITH
} // namespace uni20::linalg::detail::cuda_tiling
