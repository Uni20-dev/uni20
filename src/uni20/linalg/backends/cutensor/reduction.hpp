#pragma once

#include <uni20/linalg/backends/cuda/copy.hpp>
#include <uni20/linalg/backends/cuda/transform.hpp>
#include <uni20/linalg/backends/cutensor/layout.hpp>

#include <algorithm>
#include <array>
#include <optional>
#include <utility>

namespace uni20::linalg
{
namespace detail::cutensor_backend
{
template <class Out, class In, std::size_t N, std::size_t K>
concept SumOperands = RawOperand<Out, N - K> && RawOperand<In, N> && cuda_reference::is_raw_mutable_cuda_mdspec<Out> &&
                      MutableMdspecLike<Out> && cutensor::SupportedScalar<typename Out::value_type> &&
                      std::same_as<typename Out::value_type, typename In::value_type>;

// With no reduced axes the sum is a copy. The CUDA copy accepts forward mappings.
template <class Out, class In> auto identity_sum_operands(Out& out, In& in)
{
  if constexpr (In::rank() == 0)
    return std::pair{cuda_reference::forward_scalar_mdspec(out), cuda_reference::forward_scalar_mdspec(in)};
  else
    return std::pair<Out&, In&>{out, in};
}

template <class S> struct SumSubmission
{
    cuda::CudaBufferView<S> output;
    cuda::CudaBufferView<S const> input;
    cutensor::Plan plan{};
    std::optional<cuda_reference::LoweredElementwiseFillPlan> zero_fill{};
    std::optional<cuda_reference::CopyPlan<S>> singleton_copy{};
    [[nodiscard]] bool has_work() const { return plan.plan || zero_fill || (singleton_copy && singleton_copy->has_work); }
};

// cuTENSOR multiplies by alpha. Even (1, 0) mixes an infinite or NaN
// component into the other component. Keep both components as independent real modes.
template <std::size_t N> Layout<N + 1> component_layout(Layout<N> const& source)
{
  Layout<N + 1> result{};
  result.extents[0] = 2;
  result.strides[0] = 1;
  result.modes[0] = -1;
  result.alignment = source.alignment;
  for (std::size_t i = 0; i < N; ++i)
  {
    result.extents[i + 1] = source.extents[i];
    result.strides[i + 1] = 2 * source.strides[i];
    result.modes[i + 1] = source.modes[i];
  }
  return result;
}

template <std::size_t N, std::size_t K, class Out, class In>
KernelAttempt validate_sum(sum_reduction_op<N, K> const& op, Out const& output, In const& input)
{
  if (!reduction_axes_are_valid(op.axes)) return KernelAttempt::unsupported_instance;
  for (std::size_t i = 0; i < op.axes.surviving.size(); ++i)
    if (output.extent(i) != input.extent(op.axes.surviving[i])) return KernelAttempt::unsupported_shape;
  auto const& source = input.data_descriptor();
  auto const& dest = output.data_descriptor();
  if (source && dest && source.buffer().device() != dest.buffer().device()) return KernelAttempt::incompatible_devices;
  return KernelAttempt::success;
}

template <class S, std::size_t N, std::size_t K, class Out, class In>
KernelAttempt prepare(SumSubmission<S>& job, sum_reduction_op<N, K> const& op, Out& output, In& input)
{
  if (has_empty_extent(output)) return KernelAttempt::success;
  auto& resources = job.output.buffer().resources();
  if (has_empty_extent(input))
  {
    auto fill = cuda_reference::prepare_fill<Out, S>(output);
    if (fill.attempt == KernelAttempt::success) job.zero_fill.emplace(std::move(fill.elementwise_plan));
    return fill.attempt;
  }
  Layout<In::rank()> a;
  Layout<Out::rank()> d;
  if (!a.lower(input, job.input) || !d.lower(output, job.output)) return KernelAttempt::unsupported_layout;
  std::iota(a.modes.begin(), a.modes.end(), 0);
  std::ranges::copy(op.axes.surviving, d.modes.begin());
  if (&job.input.buffer() == &job.output.buffer())
  {
    auto src = job.input.element_offset(), dst = job.output.element_offset();
    // cuTENSOR requires the written range to be disjoint from the input.
    auto const output_span = Out::rank() == 0 ? 1 : static_cast<std::size_t>(output.mapping().required_span_size());
    if (src < dst + output_span && dst < src + static_cast<std::size_t>(input.mapping().required_span_size()))
      return KernelAttempt::unsupported_instance;
  }
  if constexpr (K < N)
  {
    // A one-term partial sum only drops singleton axes. Copy the surviving
    // view on device to avoid a misaligned vector read in the cuTENSOR
    // permutation kernel observed with cuTENSOR 2.2 and 2.8 (#425).
    if (std::ranges::all_of(op.axes.reduced, [&](auto axis) { return input.extent(axis) == 1; }))
    {
      // The output index type may be too narrow for the input strides or span.
      using Extents = dextents<typename In::index_type, N - K>;
      using Source = mdspec<typename In::element_type, Extents, layout_stride, typename In::accessor_type,
                            typename In::data_descriptor_type>;
      std::array<typename In::index_type, N - K> shape{}, strides{};
      for (std::size_t i = 0; i < shape.size(); ++i)
      {
        auto const axis = op.axes.surviving[i];
        shape[i] = input.extent(axis);
        strides[i] = a.strides[axis];
      }
      Source source{input.data_descriptor(), layout_stride::mapping<Extents>{Extents{shape}, strides},
                    input.accessor()};
      job.singleton_copy.emplace(cuda_reference::prepare_copy(output, source));
      return job.singleton_copy->attempt;
    }
  }
  if (!has_vector_alignment(a, d)) return KernelAttempt::unsupported_alignment;
  if constexpr (Complex<S>)
    job.plan = cutensor::prepare(resources, cutensor::data_type<make_real_t<S>>(), component_layout(a).layout(),
                                 component_layout(d).layout());
  else
    job.plan = cutensor::prepare(resources, cutensor::data_type<S>(), a.layout(), d.layout());
  return job.plan.plan ? KernelAttempt::success : KernelAttempt::unsupported_instance;
}

template <class S> void submit(SumSubmission<S> const& job, cuda::Stream const& stream)
{
  if (job.singleton_copy)
  {
    cuda_reference::enqueue_device_copy(*job.singleton_copy, stream);
    return;
  }
  cuda::ScopedDevice guard(stream.device());
  auto& buffer = job.output.buffer();
  auto out = buffer.write_synchronized_with(stream);
  auto* dest = out.data() + job.output.element_offset();
  if (job.zero_fill)
  {
    job.zero_fill->visit([&](auto const& plan) {
      cuda_reference::enqueue_elementwise_fill(dest, S{}, plan, stream.native_handle(), stream.device());
    });
    cuda::AccessCompletion(stream).release(out);
    return;
  }
  std::optional<cuda::ReadAccess<S>> read;
  auto const* src = out.data();
  if (&buffer != &job.input.buffer())
  {
    read.emplace(job.input.buffer().read_synchronized_with(stream));
    src = read->data();
  }
  std::optional<cuda::CudaBuffer<std::byte>> workspace;
  std::optional<cuda::WriteAccess<std::byte>> scratch;
  if (job.plan.workspace_bytes)
  {
    workspace.emplace(buffer.resources(), job.plan.workspace_bytes, stream);
    scratch.emplace(workspace->write_synchronized_with(stream));
  }
  make_real_t<S> const one{1}, zero{};
  cutensor::reduce(job.plan, stream, &one, src + job.input.element_offset(), &zero, dest,
                   scratch ? scratch->data() : nullptr);
  cuda::AccessCompletion completion(stream);
  completion.release(out);
  if (read) completion.release(*read);
  if (scratch) completion.release(*scratch);
}

} // namespace detail::cutensor_backend

template <std::size_t N, std::size_t K, class Out, class In>
consteval auto kernel_accepts_types(CutensorBackend, sum_reduction_op<N, K> const&, Out&, In&)
{
  if constexpr (detail::cutensor_backend::SumOperands<Out, In, N, K>)
    return kernel_types_maybe;
  else
    return kernel_types_no;
}
template <std::size_t N, std::size_t K, class Out, class In>
KernelAttempt try_kernel(CutensorBackend, sum_reduction_op<N, K> const& op, Out& out, In& in)
{
  using namespace detail::cutensor_backend;
  auto validation = validate_sum(op, out, in);
  if (validation != KernelAttempt::success) return validation;
  if constexpr (K == 0)
  {
    auto [dest, source] = identity_sum_operands(out, in);
    return try_kernel(CudaReferenceBackend{}, copy_op{}, dest, source);
  }
  else
  {
    SumSubmission<typename Out::value_type> job{out.data_descriptor(), in.data_descriptor()};
    auto result = prepare(job, op, out, in);
    if (result == KernelAttempt::success && job.has_work())
      submit(job, job.output.buffer().resources().streams().acquire());
    return result;
  }
}
} // namespace uni20::linalg
