#pragma once

/**
 * \file tiled_permutation.hpp
 * \ingroup linalg
 * \brief Cache-tiled copies and arithmetic permutations of affine host views.
 */

#include <uni20/linalg/dispatch.hpp>
#include <uni20/linalg/elementwise_functions.hpp>
#include <uni20/linalg/operation_tags.hpp>
#include <uni20/mdspan/iteration_plan.hpp>
#include <uni20/mdspan/permutation_axes.hpp>
#include <uni20/tensor/access.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <concepts>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <tuple>
#include <type_traits>

namespace uni20::linalg
{
namespace tiled_detail
{
// Keep the scheduler implementation and its process-wide debug registry out of
// tensor consumers that only include these templates.
void run_isolated_batches(std::size_t count, std::function<void(std::size_t)> const& run);

// Count payload bytes once. A 256 KiB copy supplies about eight batches of
// 64 KiB each including reads and writes. Keep smaller copies on the caller.
inline constexpr std::size_t parallel_copy_threshold = 256 * 1024;

template <class T, class Run> void run_copy_batches(std::size_t elements, std::size_t batches, Run& run)
{
  if (batches > 1 && elements >= 1 + (parallel_copy_threshold - 1) / sizeof(T))
    return run_isolated_batches(batches, std::ref(run));
  for (std::size_t batch = 0; batch < batches; ++batch)
    run(batch);
}

// A class subobject may share its padding or its entire address with a sibling.
// The native complex representation is exactly two adjacent real components.
template <class T>
concept NativeComplex = std::same_as<T, cfloat> || std::same_as<T, cdouble>;
template <class T>
concept BytewiseCopyable = std::is_scalar_v<T> || NativeComplex<T>;
template <class T>
concept NativeArithmetic = std::is_arithmetic_v<T> || NativeComplex<T>;

struct Copy
{
    template <class T> void operator()(T& dst, T const& src) const
    {
      if constexpr (BytewiseCopyable<T>)
        std::memmove(std::addressof(dst), std::addressof(src), sizeof(T));
      else
        dst = src;
    }
};

// Decode the first contiguous run of each batch once. Subsequent runs advance
// by carrying through the outer coordinates, independent of the tile count.
template <class T, std::size_t Rank>
void copy_short_runs(T* dst, T const* src, multi_iteration_plan<2, Rank> const& plan, std::size_t width)
{
  auto const& axes = plan.dimensions;
  auto const runs = plan.element_count / width;
  auto const per_batch = std::max<std::size_t>(1, 65536 / (2 * width * sizeof(T)));
  auto run = [&](std::size_t batch) {
    auto index = batch * per_batch;
    auto const count = std::min(per_batch, runs - index);
    std::array<std::ptrdiff_t, Rank> coords{};
    std::ptrdiff_t d = 0, s = 0;
    for (std::size_t axis = axes.size(); axis-- > 0;)
    {
      auto const [extent, stride] = axes[axis];
      coords[axis] = static_cast<std::ptrdiff_t>(index);
      if (axis != 0)
      {
        coords[axis] = index % extent;
        index /= extent;
      }
      d += coords[axis] * stride[0];
      s += coords[axis] * stride[1];
    }
    for (std::size_t i = 0; i < count; ++i)
    {
      std::memmove(dst + d, src + s, width * sizeof(T));
      if (i + 1 == count) break;
      for (std::size_t axis = axes.size(); axis-- > 0;)
      {
        auto const& [extent, stride] = axes[axis];
        if (coords[axis] + 1 < extent)
        {
          ++coords[axis];
          d += stride[0];
          s += stride[1];
          break;
        }
        d -= coords[axis] * stride[0];
        s -= coords[axis] * stride[1];
        coords[axis] = 0;
      }
    }
  };
  auto const batches = 1 + (runs - 1) / per_batch;
  run_copy_batches<T>(plan.element_count, batches, run);
}

// The shared iteration plan has already removed singleton axes, fused axes that
// are contiguous in both operands, and sorted by decreasing destination stride.
template <class Factor, class T, std::size_t N, class Apply, std::size_t Rank>
void execute(T* dst, std::array<T const*, N> sources, multi_iteration_plan<1 + N, Rank>& plan, Apply apply)
{
  if (plan.empty()) return;
  auto& axes = plan.dimensions;
  std::array<std::size_t, N> widths;
  widths.fill(sizeof(T));
  auto const [col, row, selected] = uni20::detail::take_elementwise_axes(axes, widths);
  auto const columns = static_cast<std::size_t>(col.extent);
  auto const rows = static_cast<std::size_t>(row.extent);
  constexpr bool byte_copy = N == 1 && std::same_as<Apply, Copy> && BytewiseCopyable<T>;
  if constexpr (byte_copy)
  {
    if (rows == 1 && col.strides[0] == 1 && col.strides[1] == 1 && columns <= 256 / sizeof(T))
    {
      copy_short_runs(dst + plan.base_offsets[0], sources[0] + plan.base_offsets[1], plan, columns);
      return;
    }
  }
  // Small planes fit in one tile. Use shorter edges for large transposes.
  constexpr std::size_t small_plane_edge = std::clamp<std::size_t>(256 / sizeof(T), 4, 64);
  constexpr std::size_t cache_edge = std::clamp<std::size_t>(128 / sizeof(T), 4, 64);
  // For byte copies, finish a short contiguous output row in one visit.
  // Splitting it into square tiles revisits the same widely spaced output
  // pages for each column tile. Keep square tiles for power-of-two source
  // byte strides and multiples of 4 KiB, where open runs compete for the
  // same cache sets. Count trailing zeros without forming the byte stride.
  auto const conflicts = [](std::ptrdiff_t stride) {
    auto const step = static_cast<std::size_t>(std::abs(stride));
    return (std::has_single_bit(sizeof(T)) && std::has_single_bit(step)) ||
           (step != 0 && std::countr_zero(sizeof(T)) + std::countr_zero(step) >= 12);
  };
  bool const whole_row = byte_copy && col.strides[0] == 1 && row.strides[1] == 1 && columns > cache_edge &&
                         columns <= 2 * small_plane_edge && rows > small_plane_edge && !conflicts(col.strides[1]);
  auto const edge = whole_row || std::max(columns, rows) <= small_plane_edge ? small_plane_edge : cache_edge;
  constexpr std::size_t grain = std::max<std::size_t>(1, 65536 / ((1 + N) * sizeof(T)));
  auto const width = rows == 1 ? grain : (whole_row ? columns : edge);
  auto const col_tiles = 1 + (columns - 1) / width;
  auto const row_tiles = 1 + (rows - 1) / edge;
  auto const tiles = plan.element_count / columns / rows * row_tiles * col_tiles;
  auto const tile_elements = std::min(edge, rows) * std::min(width, columns);
  auto const tiles_per_batch = std::max<std::size_t>(1, grain / tile_elements);

  auto run = [&](std::size_t batch) {
    auto const first = batch * tiles_per_batch;
    auto const last = first + std::min(tiles_per_batch, tiles - first);
    for (auto tile = first; tile < last; ++tile)
    {
      auto const x = (tile % col_tiles) * width;
      auto const y = ((tile / col_tiles) % row_tiles) * edge;
      auto plane = tile / col_tiles / row_tiles;
      auto offsets = plan.base_offsets;
      for (std::size_t op = 0; op <= N; ++op)
        offsets[op] += std::ptrdiff_t(x) * col.strides[op] + std::ptrdiff_t(y) * row.strides[op];
      for (auto axis = axes.end(); axis != axes.begin();)
      {
        --axis;
        auto const extent = static_cast<std::size_t>(axis->extent);
        auto index = static_cast<std::ptrdiff_t>(plane);
        if (axis != axes.begin())
        {
          index = static_cast<std::ptrdiff_t>(plane % extent);
          plane /= extent;
        }
        for (std::size_t op = 0; op <= N; ++op)
          offsets[op] += index * axis->strides[op];
      }
      auto const n = std::min(width, columns - x);
      for (std::size_t i = 0; i < std::min(edge, rows - y); ++i)
      {
        auto* out = dst + offsets[0];
        [&]<std::size_t... K>(std::index_sequence<K...>) {
          if constexpr (byte_copy)
          {
            if (col.strides[0] == 1 && col.strides[1] == 1)
            {
              std::memmove(out, sources[0] + offsets[1], n * sizeof(T));
              return;
            }
          }
          for (std::ptrdiff_t j = 0; j < static_cast<std::ptrdiff_t>(n); ++j)
            apply(out[j * col.strides[0]], sources[K][offsets[1 + K] + j * col.strides[1 + K]]...);
        }(std::make_index_sequence<N>{});
        if (i + 1 < std::min(edge, rows - y))
          for (std::size_t op = 0; op <= N; ++op)
            offsets[op] += row.strides[op];
      }
    }
  };
  auto const batches = 1 + (tiles - 1) / tiles_per_batch;
  // User-defined assignment and arithmetic can depend on caller-local state,
  // including allocator confinement and the MPFR exponent range.
  constexpr bool native_or_no_factor = std::is_void_v<Factor> || NativeArithmetic<std::remove_cvref_t<Factor>>;
  if constexpr (byte_copy) return run_copy_batches<T>(plan.element_count, batches, run);
  if constexpr (NativeArithmetic<T> && native_or_no_factor)
    if (batches > 1) return run_isolated_batches(batches, std::ref(run));
  for (std::size_t batch = 0; batch < batches; ++batch)
    run(batch);
}

template <class Out, class In>
concept TiledOperands =
    HostWritableMdspec<Out> && HostReadableMdspec<In> && AffineMdspanLike<host_write_mdspan_t<Out>> &&
    AffineMdspanLike<host_read_mdspan_t<In>> && DefaultAccessorMdspanLike<host_write_mdspan_t<Out>> &&
    DefaultAccessorMdspanLike<host_read_mdspan_t<In>> &&
    !std::is_volatile_v<typename host_read_mdspan_t<In>::element_type> &&
    !std::is_volatile_v<typename host_write_mdspan_t<Out>::element_type> &&
    (host_write_mdspan_t<Out>::rank() == host_read_mdspan_t<In>::rank()) &&
    std::same_as<typename host_write_mdspan_t<Out>::value_type, typename host_read_mdspan_t<In>::value_type> &&
    std::is_copy_assignable_v<typename host_write_mdspan_t<Out>::value_type> &&
    requires(host_write_mdspan_t<Out> const& output) {
      { output.mapping().is_unique() } -> std::convertible_to<bool>;
    };

// The reference loop has lower setup cost for small TTGT packs. Test raw
// geometry before taking host access, so a declined candidate has no effects.
template <class Out, class In> bool prefer_reference_pack(Out const& out, In const& in)
{
  using T = typename Out::value_type;
  if constexpr (StridedMdspecLike<Out> && StridedMdspecLike<In> && Out::rank() >= 3 &&
                (std::same_as<T, float> || std::same_as<T, double> || std::same_as<T, cfloat> ||
                 std::same_as<T, cdouble>))
  {
    auto const span = out.mapping().required_span_size();
    if (span == 0 || span > 512 * 1024) return false;
    for (std::size_t axis = 0; axis < Out::rank(); ++axis)
    {
      if (out.extent(axis) <= 1 || out.stride(axis) != 1) continue;
      if (in.stride(axis) == 1)
      {
        if (span > 4096) return false;
        for (std::size_t j = 0; j < In::rank(); ++j)
          if (in.extent(j) > 1 && in.stride(j) != out.stride(j)) return true;
        return false;
      }
      if (out.extent(axis) > 32) return false;
      for (std::size_t j = 0; j < In::rank(); ++j)
        if (in.extent(j) > 1 && in.stride(j) == 1) return in.extent(j) <= 32;
    }
  }
  return false;
}

template <class Factor = void, class Apply, class Out, class... In> KernelAttempt transform(Apply apply, Out& out, In&... in)
{
  auto output_access = acquire_host_write_access_sync(out);
  auto input_accesses = std::tuple{acquire_host_read_access_sync(in)...};
  auto output = output_access.mdspan();
  if (!output.mapping().is_unique()) return KernelAttempt::unsupported_layout;
  return std::apply(
      [&](auto&... access) {
        auto plan = make_multi_iteration_plan(std::tuple{output.mapping(), access.mdspan().mapping()...});
        if (!plan.representable) return KernelAttempt::unsupported_layout;
        using T = typename decltype(output)::value_type;
        execute<Factor>(output.data_handle(), std::array<T const*, sizeof...(In)>{access.mdspan().data_handle()...}, plan,
                apply);
        return KernelAttempt::success;
      },
      input_accesses);
}

template <class Out, class In, class F> KernelAttempt scaled(Out& out, In& in, F const& alpha)
{
  if constexpr (detail::UnitScaleIsCopy<typename In::value_type, F>)
    if (alpha == F{1}) return transform(Copy{}, out, in);
  return transform<F>([&alpha](auto& dst, auto const& src) { dst = alpha * src; }, out, in);
}

template <class Out, class In, class F> KernelAttempt accumulate_scaled(Out& out, In& in, F const& alpha)
{
  return transform<F>([&alpha](auto& dst, auto const& src) { dst += alpha * src; }, out, in);
}
} // namespace tiled_detail

// The named operations can also invoke user-defined arithmetic on the caller.
template <class F, class Out, class... In>
  requires(tiled_detail::TiledOperands<Out, In> && ...) &&
          (((std::same_as<F, negate> || std::same_as<F, square> || std::same_as<F, reciprocal>) &&
            sizeof...(In) == 1) ||
           ((std::same_as<F, add> || std::same_as<F, subtract> || std::same_as<F, multiply> ||
             std::same_as<F, divide>) &&
            sizeof...(In) == 2) ||
           (std::same_as<F, multiply_add> && sizeof...(In) == 3)) &&
          requires(F f, typename host_write_mdspan_t<Out>::value_type& dst,
                   typename host_read_mdspan_t<In>::value_type const&... v) { dst = f(v...); }
consteval auto kernel_accepts_types(CpuTilingBackend, transform_op<F> const&, Out&, In&...)
{
  return kernel_types_maybe;
}

template <class F, class Out, class... In>
KernelAttempt try_kernel(CpuTilingBackend, transform_op<F> const& op, Out& out, In&... in)
{
  return tiled_detail::transform([&](auto& dst, auto const&... v) { dst = op.function(v...); }, out, in...);
}

/// \brief Accept bit-preserving copies between affine host views of the same element type.
template <class Out, class In>
  requires tiled_detail::TiledOperands<Out, In>
consteval auto kernel_accepts_types(CpuTilingBackend, copy_op const&, Out&, In&)
{
  return kernel_types_maybe;
}

template <class Out, class In> KernelAttempt try_kernel(CpuTilingBackend backend, copy_op const&, Out& out, In& in)
{
  if (backend.use_copy_crossover && tiled_detail::prefer_reference_pack(out, in))
    return KernelAttempt::unsupported_instance;
  return tiled_detail::transform(tiled_detail::Copy{}, out, in);
}

/// \brief Accept a scaled permutation when the factor can scale a stored element.
template <class F, class Out, class In>
  requires tiled_detail::TiledOperands<Out, In> &&
           requires(F const& alpha, typename host_write_mdspan_t<Out>::value_type& dst,
                    typename host_read_mdspan_t<In>::value_type const& src) { dst = alpha * src; }
consteval auto kernel_accepts_types(CpuTilingBackend, transform_op<scale<F>> const&, Out&, In&)
{
  return kernel_types_maybe;
}

template <class F, class Out, class In>
KernelAttempt try_kernel(CpuTilingBackend, transform_op<scale<F>> const& op, Out& out, In& in)
{
  return tiled_detail::scaled(out, in, op.function.factor);
}

/// \brief Accept scaled addition to an existing host tensor.
template <class F, class Out, class In>
  requires tiled_detail::TiledOperands<Out, In> &&
           requires(F const& alpha, typename host_write_mdspan_t<Out>::value_type& dst,
                    typename host_read_mdspan_t<In>::value_type const& src) { dst += alpha * src; }
consteval auto kernel_accepts_types(CpuTilingBackend, transform_inplace_op<add_scaled<F>> const&, Out&, In&)
{
  return kernel_types_maybe;
}

template <class F, class Out, class In>
KernelAttempt try_kernel(CpuTilingBackend, transform_inplace_op<add_scaled<F>> const& op, Out& out, In& in)
{
  return tiled_detail::accumulate_scaled(out, in, op.function.factor);
}

/// \brief Accept weighted permutations with a writable affine host destination.
template <class F, class Out, class In>
  requires tiled_detail::TiledOperands<Out, In> &&
           requires(F const& f, typename host_write_mdspan_t<Out>::value_type& dst,
                    typename host_read_mdspan_t<In>::value_type const& src, axpby<F> const& op) {
             { f == F{0} } -> std::convertible_to<bool>;
             { f == F{1} } -> std::convertible_to<bool>;
             dst = f * src;
             dst += f * src;
             dst = op(dst, src);
           }
consteval auto kernel_accepts_types(CpuTilingBackend, transform_inplace_op<axpby<F>> const&, Out&, In&)
{
  return kernel_types_maybe;
}

template <class F, class Out, class In>
KernelAttempt try_kernel(CpuTilingBackend, transform_inplace_op<axpby<F>> const& op, Out& out, In& in)
{
  auto const& [alpha, beta] = op.function;
  if (beta == F{0}) return tiled_detail::scaled(out, in, alpha);
  if (beta == F{1}) return tiled_detail::accumulate_scaled(out, in, alpha);
  return tiled_detail::transform<F>([&](auto& dst, auto const& src) { dst = op.function(dst, src); }, out, in);
}
} // namespace uni20::linalg
