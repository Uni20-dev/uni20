#pragma once

#include <uni20/linalg/backends/cuda/transform.hpp>
#include <uni20/linalg/backends/cutensor/layout.hpp>

namespace uni20::linalg
{
namespace detail::cutensor_backend
{
template <class Out, class In, class F>
concept PermutationOperands = cuda_reference::SupportedScaleMdspecs<Out, In, F> && (Out::rank() >= 2);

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

template <class Out, class In, class F> KernelAttempt arithmetic_permutation(Out& out, In& in, F alpha, F beta)
{
  // The reference copy preserves every bit at unit scale. A zero alpha still
  // multiplies each input in Uni20, whereas cuTENSOR would skip reading it.
  if ((alpha == F{1} && beta == F{}) || alpha == F{}) return KernelAttempt::unsupported_instance;
  for (std::size_t i = 0; i < Out::rank(); ++i)
    if (out.extent(i) != in.extent(i)) return KernelAttempt::unsupported_shape;
  if (has_empty_extent(out)) return KernelAttempt::unsupported_instance;
  auto const& src = in.data_descriptor();
  auto const& dst = out.data_descriptor();
  if (src.buffer().device() != dst.buffer().device()) return KernelAttempt::incompatible_devices;
  if (&src.buffer() == &dst.buffer()) return KernelAttempt::unsupported_instance;
  Layout<In::rank()> a, d;
  if (!a.lower(in) || !d.lower(out) || !changes_axis_order(a, d)) return KernelAttempt::unsupported_layout;
  std::iota(a.modes.begin(), a.modes.end(), 0);
  d.modes = a.modes;
  auto mode = beta == F{} ? cutensor::PermutationMode::overwrite : cutensor::PermutationMode::accumulate;
  auto& resources = dst.buffer().resources();
  auto plan = [&] {
    if constexpr (Complex<typename Out::value_type> && !Complex<F>)
      return cutensor::prepare_permutation(resources, cutensor::data_type<F>(), component_layout(a).layout(),
                                           component_layout(d).layout(), mode);
    else
      return cutensor::prepare_permutation(resources, cutensor::data_type<F>(), a.layout(), d.layout(), mode);
  }();
  if (!plan.plan) return KernelAttempt::unsupported_instance;

  auto stream = resources.streams().acquire();
  cuda::ScopedDevice guard(stream.device());
  auto write = dst.buffer().write_synchronized_with(stream);
  auto read = src.buffer().read_synchronized_with(stream);
  cutensor::permute(plan, stream, &alpha, read.data() + src.element_offset(),
                    mode == cutensor::PermutationMode::overwrite ? nullptr : &beta,
                    write.data() + dst.element_offset());
  cuda::AccessCompletion completion(stream);
  completion.release(read);
  completion.release(write);
  return KernelAttempt::success;
}
} // namespace detail::cutensor_backend

template <class F, class Out, class In>
consteval auto kernel_accepts_types(CutensorBackend, transform_op<scale<F>> const&, Out&, In&)
{
  return detail::cutensor_backend::permutation_acceptance<Out, In, F>();
}

template <class F, class Out, class In>
KernelAttempt try_kernel(CutensorBackend, transform_op<scale<F>> const& op, Out& out, In& in)
{
  return detail::cutensor_backend::arithmetic_permutation(out, in, op.function.factor, F{});
}

template <class F, class Out, class In>
consteval auto kernel_accepts_types(CutensorBackend, transform_inplace_op<add_scaled<F>> const&, Out&, In&)
{
  return detail::cutensor_backend::permutation_acceptance<Out, In, F>();
}

template <class F, class Out, class In>
KernelAttempt try_kernel(CutensorBackend, transform_inplace_op<add_scaled<F>> const& op, Out& out, In& in)
{
  return detail::cutensor_backend::arithmetic_permutation(out, in, op.function.factor, F{1});
}

template <class F, class Out, class In>
consteval auto kernel_accepts_types(CutensorBackend, transform_inplace_op<axpby<F>> const&, Out&, In&)
{
  return detail::cutensor_backend::permutation_acceptance<Out, In, F>();
}

template <class F, class Out, class In>
KernelAttempt try_kernel(CutensorBackend, transform_inplace_op<axpby<F>> const& op, Out& out, In& in)
{
  return detail::cutensor_backend::arithmetic_permutation(out, in, op.function.alpha, op.function.beta);
}
} // namespace uni20::linalg
