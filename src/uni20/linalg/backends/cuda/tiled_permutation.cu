#include "elementwise_arithmetic.hpp"
#include "elementwise_kernel.cuh"
#include "tiled_permutation_kernel.hpp"

#include <uni20/linalg/elementwise_functions.hpp>

#include <algorithm>
#include <bit>
#include <cstring>
#include <type_traits>
#include <utility>

namespace uni20::linalg::detail::cuda_tiling
{
namespace
{
constexpr int edge = 32;
constexpr int block_rows = 8;
constexpr unsigned tile_group = 4;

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
    template <class P, class... Rest> __device__ void operator()(unsigned char* dest, P input, Rest... rest) const
    {
      P result;
      if constexpr (ReadsOutput)
      {
        P previous = load_element<P>(dest);
        result = pack(function(unpack(previous), unpack(input), unpack(rest)...));
      }
      else
        result = pack(function(unpack(input), unpack(rest)...));
      store_element(dest, result);
    }
};

// Full two-dimensional permutations can use the known packed address formulas.
// The outer-plan representation already covers every operand's reachable offset.
template <class P, std::size_t Staged, class Index, class Apply, std::size_t N>
__global__ void packed_transpose(unsigned char* dst, std::array<unsigned char const*, N> src, Index columns, Index rows,
                                 Apply apply)
{
  __shared__ P tile[edge][edge + 1];
  // Consecutive blocks visit neighbouring input and output tiles within a group.
  unsigned x_tile = blockIdx.y, y_tile = blockIdx.z;
  if (gridDim.x > 1)
  {
    x_tile = x_tile * tile_group + blockIdx.x % tile_group;
    y_tile = y_tile * tile_group + blockIdx.x / tile_group;
  }
  Index const x = static_cast<Index>(x_tile * edge);
  Index const y = static_cast<Index>(y_tile * edge);
  constexpr std::int64_t bytes = sizeof(P);
  auto const lane = static_cast<Index>(threadIdx.x);
#pragma unroll
  for (int j = 0; j < edge; j += block_rows)
  {
    Index const offset = (x + Index(threadIdx.y) + j) * rows + y + lane;
    tile[threadIdx.y + j][threadIdx.x] = load_element<P>(src[Staged] + std::int64_t(offset) * bytes);
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < edge; i += block_rows)
  {
    Index const offset = (y + Index(threadIdx.y) + i) * columns + x + lane;
    auto load = [&](auto k) {
      if constexpr (decltype(k)::value == Staged)
        return tile[threadIdx.x][threadIdx.y + i];
      else
        return load_element<P>(src[k] + std::int64_t(offset) * bytes);
    };
    [&]<std::size_t... K>(std::index_sequence<K...>) {
      apply(dst + std::int64_t(offset) * bytes, load(std::integral_constant<std::size_t, K>{})...);
    }(std::make_index_sequence<N>{});
  }
}

template <std::size_t N> bool packed_plane(uni20::detail::ElementwiseTileAxes<N> const& axes)
{
  for (std::size_t k = 0; k < N; ++k)
  {
    bool const transposed = k == axes.input + 1;
    if (axes.column.strides[k] != (transposed ? axes.row.extent : 1) ||
        axes.row.strides[k] != (transposed ? 1 : axes.column.extent))
      return false;
  }
  return true;
}

// One block covers a source-contiguous column of the tile on load and a
// destination-contiguous row on store. The extra column breaks bank conflicts.
template <class P, std::size_t Staged, class Plan, class Apply, std::size_t N>
__global__ void transpose(unsigned char* dst, std::array<unsigned char const*, N> src, std::int64_t byte_stride,
                          uni20::detail::ElementwiseTileAxes<1 + N> axes, Plan outer, std::uint64_t nx,
                          std::uint64_t ny, std::uint64_t plane_count, Apply apply)
{
  __shared__ P tile[edge][edge + 1];
  auto const planes = static_cast<std::uint64_t>(outer.element_count);
  for (std::uint64_t plane = blockIdx.z; plane < plane_count; plane += gridDim.z)
  {
    auto offsets = outer.offsets(plane < planes ? plane : plane % planes);
    auto field = plane < planes ? 0 : (plane / planes) * sizeof(P);
    for (std::uint64_t ty = blockIdx.y; ty < ny; ty += gridDim.y)
      for (std::uint64_t tx = blockIdx.x; tx < nx; tx += gridDim.x)
      {
        auto const x = static_cast<std::int64_t>(tx * edge);
        auto const y = static_cast<std::int64_t>(ty * edge);
        for (int j = threadIdx.y; j < edge; j += block_rows)
          if (x + j < axes.column.extent && y + threadIdx.x < axes.row.extent)
          {
            auto offset = offsets[1 + Staged] + (x + j) * axes.column.strides[1 + Staged] +
                          (y + threadIdx.x) * axes.row.strides[1 + Staged];
            tile[j][threadIdx.x] = load_element<P>(src[Staged] + field + offset * byte_stride);
          }
        __syncthreads();
        for (int i = threadIdx.y; i < edge; i += block_rows)
          if (x + threadIdx.x < axes.column.extent && y + i < axes.row.extent)
          {
            auto offset = [&](std::size_t k) {
              return offsets[k] + (x + threadIdx.x) * axes.column.strides[k] + (y + i) * axes.row.strides[k];
            };
            auto load = [&](std::size_t k) {
              if (k == Staged) return tile[threadIdx.x][i];
              return load_element<P>(src[k] + field + offset(1 + k) * byte_stride);
            };
            [&]<std::size_t... K>(std::index_sequence<K...>) {
              apply(dst + field + offset(0) * byte_stride, load(K)...);
            }(std::make_index_sequence<N>{});
          }
        __syncthreads();
      }
  }
}

template <class P, class Plan, class Apply, std::size_t N>
__global__ void linear(unsigned char* dst, std::array<unsigned char const*, N> src, std::int64_t byte_stride,
                       uni20::detail::ElementwiseTileAxes<1 + N> axes, Plan outer, std::uint64_t chunks,
                       std::uint64_t planes, unsigned run_shift, std::uint64_t tasks, Apply apply)
{
  unsigned const lanes = 1u << run_shift;
  for (std::uint64_t id = blockIdx.x; id < tasks; id += gridDim.x)
  {
    auto slot = id * (blockDim.x >> run_shift) + (threadIdx.x >> run_shift);
    auto plane = chunks == 1 ? slot : slot / chunks;
    auto const j = static_cast<std::int64_t>((chunks == 1 ? 0 : (slot % chunks) * lanes) + (threadIdx.x & (lanes - 1)));
    if (plane >= planes || j >= axes.column.extent) continue;
    auto offsets = outer.offsets(plane < outer.element_count ? plane : plane % outer.element_count);
    auto field = plane < outer.element_count ? 0 : (plane / outer.element_count) * sizeof(P);
    auto offset = [&](std::size_t k) { return (offsets[k] + j * axes.column.strides[k]) * byte_stride; };
    [&]<std::size_t... K>(std::index_sequence<K...>) {
      apply(dst + field + offset(0), load_element<P>(src[K] + field + offset(1 + K))...);
    }(std::make_index_sequence<N>{});
  }
}

template <class P, class Plan, class Apply, std::size_t N>
void launch(void* dst, std::array<unsigned char const*, N> const& inputs, std::size_t fields,
            uni20::detail::ElementwiseTileAxes<1 + N> axes, Plan const& outer, cudaStream_t stream, int device,
            Apply apply)
{
  auto* output = static_cast<unsigned char*>(dst);
  auto const byte_stride = static_cast<std::int64_t>(fields * sizeof(P));
  std::uint64_t const planes = fields * static_cast<std::uint64_t>(outer.element_count);
  if (axes.row.extent == 1)
  {
    constexpr unsigned threads = 256;
    // Pack independent short common-axis runs into one block. Padding to a
    // power of two lets each lane locate its run with a shift and mask.
    auto const lanes = std::bit_ceil(static_cast<unsigned>(std::min<std::int64_t>(axes.column.extent, threads)));
    auto const runs_per_block = threads / lanes;
    std::uint64_t const chunks = 1 + (axes.column.extent - 1) / lanes;
    auto const tasks = 1 + (planes * chunks - 1) / runs_per_block;
    linear<P><<<std::min<std::uint64_t>(tasks, 65535), threads, 0, stream>>>(
        output, inputs, byte_stride, axes, outer, chunks, planes, std::countr_zero(lanes), tasks, apply);
  }
  else
  {
    std::uint64_t const nx = 1 + (axes.column.extent - 1) / edge;
    std::uint64_t const ny = 1 + (axes.row.extent - 1) / edge;
    auto limit = [](std::uint64_t count) { return static_cast<unsigned>(std::min<std::uint64_t>(count, 65535)); };
    dim3 const grid(limit(nx), limit(ny), limit(planes));
    bool const packed = outer.compact_rank == 0 && fields == 1 && nx <= 65535 && ny <= 65535 &&
                        axes.column.extent % edge == 0 && axes.row.extent % edge == 0 && packed_plane(axes);
    // A fixed input index keeps all operand strides and base offsets in registers.
    [&]<std::size_t... K>(std::index_sequence<K...>) {
      auto submit = [&]<std::size_t Input>() {
        if (N != 1 && Input != axes.input) return;
        if (packed)
        {
          using Index = typename Plan::offset_type;
          auto src = inputs;
          for (std::size_t i = 0; i < N; ++i)
            src[i] += std::int64_t(outer.base_offsets[i + 1]) * byte_stride;
          auto const group = (nx % tile_group == 0 && ny % tile_group == 0) ? tile_group : 1u;
          dim3 const packed_grid(group * group, static_cast<unsigned>(nx / group), static_cast<unsigned>(ny / group));
          packed_transpose<P, Input><<<packed_grid, dim3(edge, block_rows), 0, stream>>>(
              output + std::int64_t(outer.base_offsets[0]) * byte_stride, src, static_cast<Index>(axes.column.extent),
              static_cast<Index>(axes.row.extent), apply);
        }
        else
          transpose<P, Input><<<grid, dim3(edge, block_rows), 0, stream>>>(output, inputs, byte_stride, axes, outer, nx,
                                                                           ny, planes, apply);
      };
      (submit.template operator()<K>(), ...);
    }(std::make_index_sequence<N>{});
  }
  cuda::check(cudaGetLastError(), "launch tiled CUDA transform", device);
}

template <class Word, class Plan>
void copy_words(void* dst, void const* src, std::size_t words, TileAxes axes, Plan const& outer, cudaStream_t stream,
                int device)
{
  if (words == 2)
    launch<Packet<Word, 2>>(dst, std::array{reinterpret_cast<unsigned char const*>(src)}, 1, axes, outer, stream,
                            device, Copy{});
  else
    launch<Word>(dst, std::array{static_cast<unsigned char const*>(src)}, words, axes, outer, stream, device, Copy{});
}
} // namespace

template <class Plan>
void enqueue_copy(void* dst, void const* src, std::size_t word_bytes, std::size_t words, TileAxes axes,
                  Plan const& outer, cudaStream_t stream, int device)
{
  if (axes.row.extent == 1 && outer.compact_rank == 0 && axes.column.strides[0] == 1 && axes.column.strides[1] == 1)
  {
    auto bytes = word_bytes * words;
    auto* out = static_cast<unsigned char*>(dst) + outer.base_offsets[0] * bytes;
    auto const* in = static_cast<unsigned char const*>(src) + outer.base_offsets[1] * bytes;
    if (out != in)
      cuda::check(cudaMemcpyAsync(out, in, axes.column.extent * bytes, cudaMemcpyDeviceToDevice, stream),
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
    launch<P>(dst, std::array{reinterpret_cast<unsigned char const*>(src)}, 1, axes, outer, stream, device,
              Arithmetic<false, scale<decltype(a)>>{scale{a}});
  else if (beta == F{1})
    launch<P>(dst, std::array{reinterpret_cast<unsigned char const*>(src)}, 1, axes, outer, stream, device,
              Arithmetic<true, add_scaled<decltype(a)>>{add_scaled{a}});
  else
    launch<P>(dst, std::array{reinterpret_cast<unsigned char const*>(src)}, 1, axes, outer, stream, device,
              Arithmetic<true, axpby<decltype(a)>>{axpby{a, b}});
}

template <class S, std::size_t N, class Op, class Plan>
void enqueue_transform(S* dst, std::array<S const*, N> const& src, Op op,
                       uni20::detail::ElementwiseTileAxes<1 + N> axes, Plan const& outer, cudaStream_t stream,
                       int device)
{
  if (axes.row.extent == 1)
  {
    if constexpr (N == 1)
      cuda_reference::enqueue_elementwise_unary(dst, src[0], op, outer, stream, device);
    else if constexpr (N == 2)
      cuda_reference::enqueue_elementwise_binary(dst, src[0], src[1], op, outer, stream, device);
    else
      cuda_reference::enqueue_elementwise_multiply_add(dst, src[0], src[1], src[2], outer, stream, device);
    return;
  }
  using P = Packet<make_real_t<S>, is_complex_v<S> ? 2 : 1>;
  static_assert(sizeof(P) == sizeof(S));
  std::array<unsigned char const*, N> bytes;
  for (std::size_t k = 0; k < N; ++k)
    bytes[k] = reinterpret_cast<unsigned char const*>(src[k]);
  launch<P>(dst, bytes, 1, axes, outer, stream, device, Arithmetic<false, Op>{op});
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
#define UNI20_TILE_TRANSFORM(S, N, F, W)                                                                               \
  template void enqueue_transform(S*, std::array<S const*, N> const&, F, uni20::detail::ElementwiseTileAxes<1 + N>,    \
                                  cuda_reference::StridedElementwisePlan##W<1 + N, outer_rank> const&, cudaStream_t,   \
                                  int)
#define UNI20_TILE_WIDTHS(S, N, F)                                                                                     \
  UNI20_TILE_TRANSFORM(S, N, F, 32);                                                                                   \
  UNI20_TILE_TRANSFORM(S, N, F, 64)
#define UNI20_TILE_TYPES(N, F)                                                                                         \
  UNI20_TILE_WIDTHS(float, N, F);                                                                                      \
  UNI20_TILE_WIDTHS(double, N, F);                                                                                     \
  UNI20_TILE_WIDTHS(cfloat, N, F);                                                                                     \
  UNI20_TILE_WIDTHS(cdouble, N, F)
UNI20_TILE_TYPES(1, negate);
UNI20_TILE_TYPES(1, square);
UNI20_TILE_TYPES(1, reciprocal);
UNI20_TILE_TYPES(2, add);
UNI20_TILE_TYPES(2, subtract);
UNI20_TILE_TYPES(2, multiply);
UNI20_TILE_TYPES(2, divide);
UNI20_TILE_TYPES(3, multiply_add);
#undef UNI20_TILE_TYPES
#undef UNI20_TILE_WIDTHS
#undef UNI20_TILE_TRANSFORM
} // namespace uni20::linalg::detail::cuda_tiling
