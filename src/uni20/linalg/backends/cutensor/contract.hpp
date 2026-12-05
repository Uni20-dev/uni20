#pragma once

#include <uni20/linalg/backends/cuda/transform.hpp>
#include <uni20/linalg/backends/cutensor/layout.hpp>
#include <uni20/linalg/contraction_axes.hpp>

#include <numeric>

namespace uni20::linalg
{
namespace detail::cutensor_backend
{
template <class S> struct Submission
{
    cuda::CudaBufferView<S> output;
    cuda::CudaBufferView<S const> lhs, rhs;
    cutensor::Plan contraction{};
    std::optional<cuda_reference::LoweredElementwiseFillPlan> scale{};
    [[nodiscard]] bool has_work() const { return contraction.plan || scale; }
};

template <class Axes, class Output, class S, class Lhs, class Rhs>
KernelAttempt prepare(Submission<S>& job, Axes const& axes, Output& output, S alpha, Lhs& lhs, Rhs& rhs, S beta)
{
  if (has_empty_extent(output)) return KernelAttempt::success;
  auto& resources = job.output.buffer().resources();
  if (job.lhs.buffer().device() != resources.device() || job.rhs.buffer().device() != resources.device())
    return KernelAttempt::incompatible_devices;

  if (alpha == S{} || has_empty_extent(lhs) || has_empty_extent(rhs))
  {
    if (beta == S{1}) return KernelAttempt::success;
    auto fill = cuda_reference::prepare_fill<Output, S>(output);
    if (fill.attempt == KernelAttempt::success) job.scale.emplace(std::move(fill.elementwise_plan));
    return fill.attempt;
  }

  Layout<Axes::lhs_rank> a;
  Layout<Axes::rhs_rank> b;
  Layout<Axes::output_rank> c;
  if (!a.lower(lhs) || !b.lower(rhs) || !c.lower(output)) return KernelAttempt::unsupported_layout;
  std::iota(a.modes.begin(), a.modes.end(), 0);
  std::iota(b.modes.begin(), b.modes.end(), static_cast<std::int32_t>(Axes::lhs_rank));
  for (std::size_t i = 0; i < Axes::contracted_rank; ++i)
    b.modes[axes.rhs_contracted[i]] = a.modes[axes.lhs_contracted[i]];
  std::size_t i = 0;
  for (auto axis : axes.lhs_surviving)
    c.modes[i++] = a.modes[axis];
  for (auto axis : axes.rhs_surviving)
    c.modes[i++] = b.modes[axis];
  job.contraction = cutensor::prepare(resources, cutensor::data_type<S>(), a.layout(), b.layout(), c.layout());
  return job.contraction.plan ? KernelAttempt::success : KernelAttempt::unsupported_instance;
}

template <class S> void submit(Submission<S> const& job, S alpha, S beta, cuda::Stream const& stream)
{
  auto& buffer = job.output.buffer();
  cuda::ScopedDevice guard(stream.device());
  auto out = buffer.write_synchronized_with(stream);
  auto* c = out.data() + job.output.element_offset();
  if (job.scale)
  {
    job.scale->visit([&](auto const& plan) {
      if (beta == S{})
        cuda_reference::enqueue_elementwise_fill(c, S{}, plan, stream.native_handle(), stream.device());
      else
        cuda_reference::enqueue_elementwise_inplace_scale(c, beta, plan, stream.native_handle(), stream.device());
    });
    cuda::AccessCompletion(stream).release(out);
    return;
  }
  // Disjoint views of the output's logical buffer share its write guard.
  std::optional<cuda::ReadAccess<S>> lhs_access, rhs_access;
  auto read = [&](auto const& view, auto& access) -> S const* {
    if (&view.buffer() == &buffer) return out.data() + view.element_offset();
    access.emplace(view.buffer().read_synchronized_with(stream));
    return access->data() + view.element_offset();
  };
  auto const* a = read(job.lhs, lhs_access);
  auto const* b = read(job.rhs, rhs_access);
  std::optional<cuda::CudaBuffer<std::byte>> workspace;
  std::optional<cuda::WriteAccess<std::byte>> scratch;
  if (job.contraction.workspace_bytes)
  {
    workspace.emplace(buffer.resources(), job.contraction.workspace_bytes, stream);
    scratch.emplace(workspace->write_synchronized_with(stream));
  }
  Coefficients<S> const coefficients{alpha, beta};
  cutensor::execute(job.contraction, stream, &coefficients.alpha, a, b, &coefficients.beta, c,
                    scratch ? scratch->data() : nullptr);
  cuda::AccessCompletion completion(stream);
  completion.release(out);
  if (lhs_access) completion.release(*lhs_access);
  if (rhs_access) completion.release(*rhs_access);
  if (scratch) completion.release(*scratch);
}
} // namespace detail::cutensor_backend

/// \brief Accept raw same-type CUDA buffer descriptors for native real and complex contraction.
template <std::size_t L, std::size_t R, std::size_t K, class C, class S, class A, class B>
consteval auto kernel_accepts_types(CutensorBackend, contract_op<L, R, K> const&, C&, S const&, A&, B&, S const&)
{
  namespace ct = detail::cutensor_backend;
  if constexpr (cutensor::SupportedScalar<S> && ct::RawOperand<C, L + R - 2 * K> && ct::RawOperand<A, L> &&
                ct::RawOperand<B, R> && MutableMdspecLike<C> && requires {
                  requires std::same_as<typename C::data_descriptor_type, cuda::CudaBufferView<S>>;
                  requires std::same_as<typename C::element_type, S>;
                  requires std::same_as<typename A::value_type, S> && std::same_as<typename B::value_type, S>;
                })
    return kernel_types_maybe;
  else
    return kernel_types_no;
}

/// \brief Plan and submit a CUDA contraction in the operands' original layouts.
template <class Admission, std::size_t L, std::size_t R, std::size_t K, class C, class S, class A, class B>
typename Admission::result_type prepare_kernel(Admission admission, CutensorBackend, contract_op<L, R, K> const& op,
                                               C& output, S alpha, A& lhs, B& rhs, S beta)
{
  namespace ct = detail::cutensor_backend;
  ct::Submission<S> job{output.data_descriptor(), lhs.data_descriptor(), rhs.data_descriptor()};
  auto result = ct::prepare(job, op.axes, output, alpha, lhs, rhs, beta);
  if (result != KernelAttempt::success || !job.has_work()) return admission.complete(result);
  auto& streams = job.output.buffer().resources().streams();
  return admission(streams,
                   [job = std::move(job), alpha, beta](auto const& stream) { ct::submit(job, alpha, beta, stream); });
}
} // namespace uni20::linalg
