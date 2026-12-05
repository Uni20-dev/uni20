#pragma once

/**
 * \file tiled_permutation.hpp
 * \brief Stream-ordered tiled permutations of affine CUDA buffers.
 */

#include <uni20/linalg/backends/cuda/elementwise_copy.hpp>
#include <uni20/linalg/backends/cuda/elementwise_scale.hpp>
#include <uni20/linalg/backends/cuda/mdspec_traits.hpp>
#include <uni20/linalg/backends/cuda/reference_job.hpp>
#include <uni20/linalg/backends/cuda/tiled_permutation_kernel.hpp>
#include <uni20/linalg/backends/cuda/transform.hpp>
#include <uni20/linalg/dispatch.hpp>
#include <uni20/linalg/elementwise_functions.hpp>
#include <uni20/linalg/operation_tags.hpp>
#include <uni20/mdspan/permutation_axes.hpp>
#include <uni20/tensor/cuda_access.hpp>

#include <algorithm>
#include <bit>
#include <concepts>
#include <cstddef>
#include <tuple>
#include <type_traits>
#include <utility>

namespace uni20::linalg::detail::cuda_tiling
{
template <class M>
concept TileLayout =
    MdspecLike<M> && (AffineMdspecLike<M> || (M::rank() == 0 && std::integral<typename M::offset_type>)) &&
    uni20::detail::StorageSpanMapping<typename M::mapping_type>;

template <class Out, class In>
concept TileOperands =
    TileLayout<Out> && TileLayout<In> && MutableMdspecLike<Out> && cuda_reference::is_raw_mutable_cuda_mdspec<Out> &&
    cuda_reference::is_raw_cuda_mdspec<In> && (Out::rank() == In::rank()) &&
    std::same_as<typename Out::value_type, typename In::value_type> && requires(Out const& out) {
      { out.mapping().is_unique() } -> std::convertible_to<bool>;
    };

template <class Out, class In, class F>
concept WeightedOperands =
    TileOperands<Out, In> && cuda_reference::supports_elementwise_scale<typename Out::value_type, F>;

struct Copy
{
    bool use_crossover = false;
    template <class S, class P>
    void operator()(S* out, S const* in, TileAxes axes, P const& p, cudaStream_t stream, int device) const
    {
      using Words = cuda_reference::ElementwiseCopyWords<S>;
      enqueue_copy(out, in, Words::word_size, Words::count, axes, p, stream, device);
    }
};

template <class F> struct Weighted
{
    F alpha, beta;
    template <class S, class P>
    void operator()(S* out, S const* in, TileAxes axes, P const& p, cudaStream_t stream, int device) const
    {
      if (alpha == F{1} && beta == F{})
        Copy{}(out, in, axes, p, stream, device);
      else
        enqueue_arithmetic(out, in, alpha, beta, axes, p, stream, device);
    }
};

template <class S, class Operation> struct Job : cuda_reference::ReferenceJob
{
    Operation operation;
    TileAxes axes{};
    cuda_reference::LoweredStridedElementwisePlan<2, outer_rank> outer;
    cuda::CudaBuffer<S>* output = nullptr;
    cuda::CudaBuffer<S> const* input = nullptr;
    std::size_t output_offset = 0, input_offset = 0;

    void submit(cuda::Stream const& stream) const
    {
      cuda::ScopedDevice guard(stream.device());
      auto write = output->write_synchronized_with(stream);
      auto run = [&](S const* source) {
        outer.visit([&](auto const& plane) {
          operation(write.data() + output_offset, source + input_offset, axes, plane, stream.native_handle(),
                    stream.device());
        });
      };
      if (output == input)
      {
        run(write.data());
        return;
      }
      auto read = input->read_synchronized_with(stream);
      run(read.data());
      cuda::AccessCompletion done(stream);
      done.release(write);
      done.release(read);
    }
};

template <bool UseLinearKernel = false, std::size_t N, std::size_t Rank>
bool lower_tile_planes(multi_iteration_plan<N, Rank>& compact, std::array<std::size_t, N - 1> widths,
                       uni20::detail::ElementwiseTileAxes<N>& axes,
                       cuda_reference::LoweredStridedElementwisePlan<N, outer_rank>& outer)
{
  if (!compact.representable) return false;
  if (!compact.empty())
  {
    axes = uni20::detail::take_elementwise_axes(compact.dimensions, widths);
    if constexpr (UseLinearKernel)
    {
      if (axes.row.extent == 1)
      {
        if (axes.column.extent > 1) compact.dimensions.push_back(axes.column);
        return cuda_reference::try_lower_strided_elementwise_plan<outer_rank>(compact, outer);
      }
    }
    // Preserve full reachable ranges for index-width selection after removing the two tile axes.
    compact.element_count /= axes.column.extent;
    compact.element_count /= axes.row.extent;
  }
  return cuda_reference::try_lower_strided_elementwise_plan<outer_rank, true>(compact, outer);
}

template <class Out, class In, class Operation> auto prepare(Out& out, In& in, Operation op)
{
  Job<typename Out::value_type, Operation> job{};
  job.operation = op;
  for (std::size_t i = 0; i < Out::rank(); ++i)
    if (out.extent(i) != in.extent(i))
    {
      job.attempt = KernelAttempt::unsupported_shape;
      return job;
    }
  auto compact = make_multi_iteration_plan(std::tuple{out.mapping(), in.mapping()});
  if (compact.empty()) return job;
  if (!compact.representable || !out.mapping().is_unique())
  {
    job.attempt = KernelAttempt::unsupported_layout;
    return job;
  }
  auto dest = out.data_descriptor();
  auto source = in.data_descriptor();
  job.output = &dest.buffer();
  job.input = &source.buffer();
  if (job.output->device() != job.input->device())
  {
    job.attempt = KernelAttempt::incompatible_devices;
    return job;
  }
  job.output_offset = dest.element_offset();
  job.input_offset = source.element_offset();
  uni20::detail::validate_cuda_mapping_range(out.mapping().required_span_size(), job.output_offset, job.output->size());
  uni20::detail::validate_cuda_mapping_range(in.mapping().required_span_size(), job.input_offset, job.input->size());
  if (job.output == job.input && job.output_offset == job.input_offset)
  {
    if constexpr (std::same_as<Operation, Copy>)
    {
      // The raw copy is an identity exactly when all logical coordinates address the same slot.
      if (compact.base_offsets[0] == compact.base_offsets[1] &&
          std::ranges::all_of(compact.dimensions, [](auto const& axis) { return axis.strides[0] == axis.strides[1]; }))
        return job;
    }
    job.attempt = KernelAttempt::unsupported_instance;
    return job;
  }
  auto const rank = compact.rank();
  auto const elements = compact.element_count;
  if (!lower_tile_planes(compact, std::array{sizeof(typename In::value_type)}, job.axes, job.outer))
  {
    job.attempt = KernelAttempt::unsupported_layout;
    return job;
  }
  auto const& col = job.axes.column;
  auto const& row = job.axes.row;
  if constexpr (std::same_as<Operation, Copy> && StridedMdspecLike<Out> && StridedMdspecLike<In>)
  {
    // Packed short runs leave inactive lanes for non-power-of-two widths.
    // Small transposes also underfill the 32 x 32 shared tile.
    bool const short_run = row.extent == 1 && rank > 1 && col.extent <= 32 &&
                           (!std::has_single_bit(static_cast<unsigned>(col.extent)) || elements <= 4096);
    bool const small_tile = row.extent > 1 && std::max(col.extent, row.extent) <= 16;
    if (op.use_crossover && (short_run || small_tile) && rank <= cuda_reference::elementwise_copy_maximum_rank &&
        in.mapping().is_unique())
    {
      job.attempt = KernelAttempt::unsupported_instance;
      return job;
    }
  }
  job.resources = &job.output->resources();
  return job;
}
template <std::size_t N> struct TiledTraversal
{
    uni20::detail::ElementwiseTileAxes<N> axes;
    cuda_reference::LoweredStridedElementwisePlan<N, outer_rank> outer;
    std::size_t element_count() const
    {
      return axes.row.extent == 1 ? outer.element_count()
                                  : outer.element_count() * axes.column.extent * axes.row.extent;
    }
};

template <std::size_t MaximumRank, class Out, class... In>
bool try_make_elementwise_transform_plan(Out const& out, TiledTraversal<1 + sizeof...(In)>& traversal, In const&... in)
{
  auto compact = make_multi_iteration_plan(std::tuple{out.mapping(), in.mapping()...});
  return lower_tile_planes<true>(compact, std::array{sizeof(typename In::value_type)...}, traversal.axes,
                                 traversal.outer);
}

} // namespace uni20::linalg::detail::cuda_tiling

namespace uni20::linalg
{
/// \brief Select the shared CUDA tile traversal for registered affine arithmetic.
template <class F, class Out, class... In>
  requires detail::cuda_reference::RawCudaOverwriteMdspecs<Out, In...> &&
           detail::cuda_reference::supports_elementwise_arithmetic<typename Out::value_type> &&
           ((detail::cuda_reference::RegisteredStatelessUnary<F> && sizeof...(In) == 1) ||
            (detail::cuda_reference::RegisteredStatelessBinary<F> && sizeof...(In) == 2) ||
            (std::same_as<F, multiply_add> && sizeof...(In) == 3))
consteval auto kernel_accepts_types(CudaTilingBackend, transform_op<F> const&, Out&, In&...)
{
  return kernel_types_maybe;
}

template <class Admission, class F, class Out, class... In>
typename Admission::result_type prepare_kernel(Admission admission, CudaTilingBackend, transform_op<F> const& op,
                                               Out& out, In&... in)
{
  using namespace detail::cuda_reference;
  using S = typename Out::value_type;
  using Traversal = detail::cuda_tiling::TiledTraversal<1 + sizeof...(In)>;
  auto plan = prepare_overwrite_transform(
      OverwriteTransformPlan<S, sizeof...(In), elementwise_arithmetic_maximum_rank, Traversal>{}, out, in...);
  return admit_transform(
      admission, std::move(plan), [function = op.function](auto const& prepared, cuda::Stream const& lease) {
        auto const& traversal = prepared.elementwise_plan;
        execute_overwrite_transform(prepared, lease, [&](S* dst, auto const& src, cudaStream_t stream, int device) {
          traversal.outer.visit([&](auto const& outer) {
            detail::cuda_tiling::enqueue_transform(dst, src, function, traversal.axes, outer, stream, device);
          });
        });
      });
}

/// \brief Accept byte-preserving copies between same-type affine CUDA views.
template <class Out, class In>
  requires detail::cuda_tiling::TileOperands<Out, In> &&
           detail::cuda_reference::supports_elementwise_copy<typename Out::value_type>
consteval auto kernel_accepts_types(CudaTilingBackend, copy_op const&, Out&, In&)
{
  return kernel_types_maybe;
}

template <class Admission, class Out, class In>
typename Admission::result_type prepare_kernel(Admission admission, CudaTilingBackend backend, copy_op const&, Out& out,
                                               In& in)
{
  return detail::cuda_reference::admit_reference(
      admission, detail::cuda_tiling::prepare(out, in, detail::cuda_tiling::Copy{backend.use_copy_crossover}));
}

/// \brief Accept scaled overwrites of affine CUDA views.
template <class Out, class In, class F>
  requires detail::cuda_tiling::WeightedOperands<Out, In, F>
consteval auto kernel_accepts_types(CudaTilingBackend, transform_op<scale<F>> const&, Out&, In&)
{
  return kernel_types_maybe;
}

/// \brief Accept scaled input added directly to an existing CUDA destination.
template <class Out, class In, class F>
  requires detail::cuda_tiling::WeightedOperands<Out, In, F>
consteval auto kernel_accepts_types(CudaTilingBackend, transform_inplace_op<add_scaled<F>> const&, Out&, In&)
{
  return kernel_types_maybe;
}

/// \brief Accept a weighted permutation between affine CUDA views.
template <class Out, class In, class F>
  requires detail::cuda_tiling::WeightedOperands<Out, In, F>
consteval auto kernel_accepts_types(CudaTilingBackend, transform_inplace_op<axpby<F>> const&, Out&, In&)
{
  return kernel_types_maybe;
}

template <class Admission, class Out, class In, class F>
typename Admission::result_type prepare_kernel(Admission admission, CudaTilingBackend,
                                               transform_inplace_op<axpby<F>> const& op, Out& out, In& in)
{
  return detail::cuda_reference::admit_reference(
      admission,
      detail::cuda_tiling::prepare(out, in, detail::cuda_tiling::Weighted<F>{op.function.alpha, op.function.beta}));
}
template <class Admission, class Out, class In, class F>
typename Admission::result_type prepare_kernel(Admission admission, CudaTilingBackend backend,
                                               transform_op<scale<F>> const& op, Out& out, In& in)
{
  return prepare_kernel(admission, backend, transform_inplace_op{axpby{op.function.factor, F{}}}, out, in);
}
template <class Admission, class Out, class In, class F>
typename Admission::result_type prepare_kernel(Admission admission, CudaTilingBackend backend,
                                               transform_inplace_op<add_scaled<F>> const& op, Out& out, In& in)
{
  return prepare_kernel(admission, backend, transform_inplace_op{axpby{op.function.factor, F{1}}}, out, in);
}
} // namespace uni20::linalg
