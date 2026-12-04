#pragma once

/**
 * \file reduction_task.hpp
 * \ingroup linalg
 * \brief Coroutine dispatch for CUDA reductions with host or device results.
 */

#include <uni20/backend/cuda/task_awaiters.hpp>
#include <uni20/linalg/async/kernel_task.hpp>
#include <uni20/linalg/backends/cuda/copy_task.hpp>
#include <uni20/linalg/backends/cuda/reductions.hpp>
#include <uni20/linalg/backends/cuda/reference_task.hpp>

namespace uni20::linalg
{
namespace detail::cuda_reference
{
template <class Op, class Output, class Input>
async::CudaTask co_unary_reduction(Output& output, Input const& input,
                                   LoweredStridedElementwisePlan<1, reduction_maximum_rank> plan)
{
  auto& resources = input.data_descriptor().buffer().resources();
  co_await uni20::cuda::set_device(resources.device());
  auto stream = co_await uni20::cuda::acquire_stream(resources.streams());
  using Scalar = typename Input::value_type;
  if constexpr (std::same_as<Op, norm_op>)
    output = reference_norm_of_plan<Scalar>(plan, input, stream);
  else if constexpr (std::same_as<Op, max_abs_op>)
    output = reference_max_abs_of_plan<Scalar>(plan, input, stream);
  else
    output = reference_sum_of_plan<Scalar>(plan, input, stream);
}

template <class Op, class Output, class Input>
auto make_unary_reduction_task(Output& output, Input& input) -> KernelTaskAttempt<async::CudaTask>
{
  LoweredStridedElementwisePlan<1, reduction_maximum_rank> plan;
  if (!try_lower_unary_reduction<std::same_as<Op, max_abs_op>>(input, plan))
    return KernelTaskAttempt<async::CudaTask>{KernelAttempt::unsupported_layout};
  if (plan.element_count() == 0)
  {
    output = Output{};
    return KernelTaskAttempt<async::CudaTask>{KernelAttempt::success};
  }

  auto task = co_unary_reduction<Op>(output, input, std::move(plan));
  async::cuda_promise(task.handle()).bind_device(input.data_descriptor().buffer().device().ordinal());
  return KernelTaskAttempt<async::CudaTask>{std::move(task)};
}

template <class Scalar, class Lhs, class Rhs>
async::CudaTask co_inner_product_submission(Scalar& output, Lhs const& lhs, Rhs const& rhs,
                                            LoweredStridedElementwisePlan<2, reduction_maximum_rank> plan)
{
  auto& resources = lhs.data_descriptor().buffer().resources();
  co_await uni20::cuda::set_device(resources.device());
  auto stream = co_await uni20::cuda::acquire_stream(resources.streams());
  output = reference_inner_product_of_plan<Scalar>(plan, lhs, rhs, stream);
}
} // namespace detail::cuda_reference

/// \brief Submit a full CUDA sum once a stream becomes available on the input device.
template <class Scalar, detail::cuda_reference::RawCudaReductionMdspec<Scalar> Input, std::size_t Rank>
auto try_make_kernel_task(CudaReferenceBackend, sum_reduction_op<Rank, Rank> const& op, Scalar& output, Input& input)
{
  CHECK(reduction_axes_are_valid(op.axes));
  return detail::cuda_reference::make_unary_reduction_task<sum_reduction_op<Rank, Rank>>(output, input);
}

/// \brief Submit a reference norm once a stream becomes available on the input device.
template <class Input>
  requires detail::cuda_reference::RawCudaReductionMdspec<Input, typename Input::value_type>
auto try_make_kernel_task(CudaReferenceBackend, norm_op const&, uni20::make_real_t<typename Input::value_type>& output,
                          Input& input)
{
  return detail::cuda_reference::make_unary_reduction_task<norm_op>(output, input);
}

/// \brief Submit a maximum modulus once a stream becomes available on the input device.
template <class Input>
  requires detail::cuda_reference::RawCudaReductionMdspec<Input, typename Input::value_type, true>
auto try_make_kernel_task(CudaReferenceBackend, max_abs_op const&,
                          uni20::make_real_t<typename Input::value_type>& output, Input& input)
{
  return detail::cuda_reference::make_unary_reduction_task<max_abs_op>(output, input);
}

/// \brief Submit a reference inner product once a stream becomes available on the input device.
template <class Scalar, detail::cuda_reference::RawCudaReductionMdspec<Scalar> Lhs,
          detail::cuda_reference::RawCudaReductionMdspec<Scalar> Rhs>
auto try_make_kernel_task(CudaReferenceBackend, inner_product_op const&, Scalar& output, Lhs& lhs,
                          Rhs& rhs) -> KernelTaskAttempt<async::CudaTask>
{
  namespace ref = detail::cuda_reference;
  ref::LoweredStridedElementwisePlan<2, ref::reduction_maximum_rank> plan;
  auto const attempt = ref::prepare_inner_product(lhs, rhs, plan);
  if (!kernel_attempt_succeeded(attempt)) return KernelTaskAttempt<async::CudaTask>{attempt};
  if (plan.element_count() == 0)
  {
    output = {};
    return KernelTaskAttempt<async::CudaTask>{KernelAttempt::success};
  }
  auto task = ref::co_inner_product_submission(output, lhs, rhs, std::move(plan));
  async::cuda_promise(task.handle()).bind_device(lhs.data_descriptor().buffer().device().ordinal());
  return KernelTaskAttempt<async::CudaTask>{std::move(task)};
}

// The device-result overloads share the blocking paths' preparation and submission.
template <MutableRankedMdspecLike<0> O, class A, std::size_t N>
auto try_make_kernel_task(CudaReferenceBackend, sum_reduction_op<N, N> const& op, O& out, A& input)
{
  namespace ref = detail::cuda_reference;
  CHECK(reduction_axes_are_valid(op.axes));
  if constexpr (N == 0)
  {
    auto dest = ref::forward_scalar_destination(out);
    return ref::try_make_copy_task(dest, input);
  }
  else
  {
    using Partial = ref::SumPartial<ref::reduction_components<typename A::value_type>>;
    return ref::reference_task(ref::prepare_device_reduction<Partial>(out, input));
  }
}

/// \brief Await a stream for an identity copy or a partial sum over an empty dimension.
template <class O, class A, std::size_t N, std::size_t K>
  requires(K < N)
auto try_make_kernel_task(CudaReferenceBackend backend, sum_reduction_op<N, K> const& op, O& out, A& in)
{
  namespace ref = detail::cuda_reference;
  CHECK(reduction_axes_are_valid(op.axes));
  if constexpr (K == 0)
    return try_make_kernel_task(backend, copy_op{}, out, in);
  else
    return ref::reference_task(ref::prepare_partial_sum_fill(op, out, in));
}

template <MutableRankedMdspecLike<0> O, class A>
auto try_make_kernel_task(CudaReferenceBackend, norm_op const&, O& out, A& input)
{
  namespace ref = detail::cuda_reference;
  return ref::reference_task(ref::prepare_device_reduction<ref::NormPartial>(out, input));
}

template <MutableRankedMdspecLike<0> O, class A>
auto try_make_kernel_task(CudaReferenceBackend, max_abs_op const&, O& out, A& input)
{
  namespace ref = detail::cuda_reference;
  return ref::reference_task(ref::prepare_device_reduction<ref::MaxAbsPartial>(out, input));
}

template <MutableRankedMdspecLike<0> O, class A, class B>
auto try_make_kernel_task(CudaReferenceBackend, inner_product_op const&, O& out, A& lhs, B& rhs)
{
  namespace ref = detail::cuda_reference;
  CHECK(lhs.extents() == rhs.extents(), "inner product requires matching shapes");
  return ref::reference_task(ref::prepare_device_reduction<ref::InnerProductPartial>(out, lhs, rhs));
}
} // namespace uni20::linalg
