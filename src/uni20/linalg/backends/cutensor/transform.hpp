#pragma once

#include <uni20/linalg/backends/cuda/transform.hpp>
#include <uni20/linalg/backends/cutensor/layout.hpp>

namespace uni20::linalg
{
namespace detail::cutensor_backend
{
// The permutation plan reads its input with CUTENSOR_OP_IDENTITY and multiplies in the element type.
template <class Out, class In, class F>
concept PermutationOperands =
    cuda_reference::SupportedScaleMdspecs<Out, In, F> && cuda_reference::is_raw_const_cuda_mdspec<In> &&
    (Out::rank() >= 2) && std::same_as<F, typename Out::value_type>;

template <class Out, class In, class F> consteval auto permutation_acceptance()
{
  if constexpr (PermutationOperands<Out, In, F>)
    return kernel_types_maybe;
  else
    return kernel_types_no;
}

// A normalized view carries strides, independent of how the caller produced it.
// Padding and singleton axes alone do not change the storage order.
template <std::size_t N> bool changes_axis_order(Layout<N> const& in, Layout<N> const& out)
{
  for (std::size_t i = 0; i < N; ++i)
    for (std::size_t j = i + 1; j < N; ++j)
      if (in.extents[i] > 1 && in.extents[j] > 1 &&
          (in.strides[i] < in.strides[j]) != (out.strides[i] < out.strides[j]))
        return true;
  return false;
}

template <class Admission, class Out, class In, class F>
  requires PermutationOperands<Out, In, F>
typename Admission::result_type arithmetic_permutation(Admission admission, Out& out, In& in, F alpha, F beta)
{
  // The reference copy preserves every bit at unit scale. A zero alpha still
  // multiplies each input in Uni20, whereas cuTENSOR would skip reading it.
  if ((alpha == F{1} && beta == F{}) || alpha == F{}) return admission.complete(KernelAttempt::unsupported_transform);
  for (std::size_t i = 0; i < Out::rank(); ++i)
    if (out.extent(i) != in.extent(i)) return admission.complete(KernelAttempt::unsupported_shape);
  if (has_empty_extent(out)) return admission.complete(KernelAttempt::unsupported_shape);
  auto const& src = in.data_descriptor();
  auto const& dst = out.data_descriptor();
  if (src.buffer().device() != dst.buffer().device()) return admission.complete(KernelAttempt::incompatible_devices);
  if (&src.buffer() == &dst.buffer()) return admission.complete(KernelAttempt::unsupported_instance);
  Layout<In::rank()> a, d;
  if (!a.lower(in) || !d.lower(out) || !changes_axis_order(a, d))
    return admission.complete(KernelAttempt::unsupported_layout);
  std::iota(a.modes.begin(), a.modes.end(), 0);
  d.modes = a.modes;
  auto mode = beta == F{} ? cutensor::PermutationMode::overwrite : cutensor::PermutationMode::accumulate;
  auto& resources = dst.buffer().resources();
  auto plan = cutensor::prepare_permutation(resources, cutensor::data_type<F>(), a.layout(), d.layout(), mode);
  if (!plan.plan) return admission.complete(KernelAttempt::unsupported_instance);

  return admission(resources.streams(), [src, dst, plan = std::move(plan), mode,
                                         coefficients = Coefficients<F>{alpha, beta}](auto const& stream) {
    cuda::ScopedDevice guard(stream.device());
    auto write = dst.buffer().write_synchronized_with(stream);
    auto read = src.buffer().read_synchronized_with(stream);
    cutensor::permute(plan, stream, &coefficients.alpha, read.data() + src.element_offset(),
                      mode == cutensor::PermutationMode::overwrite ? nullptr : &coefficients.beta,
                      write.data() + dst.element_offset());
    cuda::AccessCompletion completion(stream);
    completion.release(read);
    completion.release(write);
  });
}
} // namespace detail::cutensor_backend

template <class F, class Out, class In>
consteval auto kernel_accepts_types(CutensorBackend, transform_op<scale<F>> const&, Out&, In&)
{
  return detail::cutensor_backend::permutation_acceptance<Out, In, F>();
}

template <class Admission, class F, class Out, class In>
typename Admission::result_type prepare_kernel(Admission admission, CutensorBackend, transform_op<scale<F>> const& op,
                                               Out& out, In& in)
{
  return detail::cutensor_backend::arithmetic_permutation(admission, out, in, op.function.factor, F{});
}

template <class F, class Out, class In>
consteval auto kernel_accepts_types(CutensorBackend, transform_inplace_op<axpby<F>> const&, Out&, In&)
{
  return detail::cutensor_backend::permutation_acceptance<Out, In, F>();
}

template <class Admission, class F, class Out, class In>
typename Admission::result_type prepare_kernel(Admission admission, CutensorBackend,
                                               transform_inplace_op<axpby<F>> const& op, Out& out, In& in)
{
  // Unit beta shares the reference kernel used by add_scaled.
  if (op.function.beta == F{1}) return admission.complete(KernelAttempt::unsupported_instance);
  return detail::cutensor_backend::arithmetic_permutation(admission, out, in, op.function.alpha, op.function.beta);
}
} // namespace uni20::linalg
