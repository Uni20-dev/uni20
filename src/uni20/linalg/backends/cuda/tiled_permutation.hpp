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
  auto const rank = compact.rank();
  auto [col, row] = uni20::detail::take_permutation_axes(compact.dimensions);
  if constexpr (std::same_as<Operation, Copy> && StridedMdspecLike<Out> && StridedMdspecLike<In>)
  {
    // Packed short runs leave inactive lanes for non-power-of-two widths.
    // Small transposes also underfill the 32 x 32 shared tile.
    bool const short_run = row.extent == 1 && rank > 1 && col.extent <= 32 &&
                           (!std::has_single_bit(static_cast<unsigned>(col.extent)) || compact.element_count <= 4096);
    bool const small_tile = row.extent > 1 && std::max(col.extent, row.extent) <= 16;
    if (op.use_crossover && (short_run || small_tile) && rank <= cuda_reference::elementwise_copy_maximum_rank &&
        in.mapping().is_unique())
    {
      job.attempt = KernelAttempt::unsupported_instance;
      return job;
    }
  }
  job.axes = {col.extent, row.extent, col.strides[0], col.strides[1], row.strides[0], row.strides[1]};
  // Only the outer planes are decoded by the elementwise plan. Preserve the
  // original reachable offsets when selecting its 32- or 64-bit representation.
  compact.element_count /= col.extent;
  compact.element_count /= row.extent;
  if (!cuda_reference::try_lower_strided_elementwise_plan<outer_rank, true>(compact, job.outer))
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
  job.resources = &job.output->resources();
  return job;
}
} // namespace uni20::linalg::detail::cuda_tiling

namespace uni20::linalg
{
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
