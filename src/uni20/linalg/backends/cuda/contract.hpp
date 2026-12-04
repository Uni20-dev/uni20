#pragma once
#include <uni20/linalg/backends/cuda/affine_layout.hpp>
#include <uni20/linalg/backends/cuda/contract_kernel.hpp>
#include <uni20/linalg/backends/cuda/elementwise_arithmetic.hpp>
#include <uni20/linalg/backends/cuda/reference_job.hpp>
#include <uni20/linalg/dispatch.hpp>
#include <uni20/linalg/operation_tags.hpp>

namespace uni20::linalg
{
namespace detail::cuda_reference
{
template <class C, class A, class B, class S, std::size_t L, std::size_t R, std::size_t K>
concept ContractionOperands =
    supports_elementwise_arithmetic<S> && AffineInput<C, S, L + R - 2 * K> && is_raw_mutable_cuda_mdspec<C> &&
    MutableMdspecLike<C> && AffineInput<A, S, L> && AffineInput<B, S, R>;

template <class M> std::ptrdiff_t axis_stride(M const& m, std::size_t axis)
{
  if constexpr (M::rank() > 0)
    return m.extent(axis) > 1 ? m.stride(axis) : 0;
  else
    return 0;
}

template <class Plan> void append_axis(Plan& plan, std::uint64_t extent, typename Plan::offsets_type strides)
{
  if (extent <= 1) return;
  CHECK(plan.element_count <= std::numeric_limits<std::int64_t>::max() / extent, "unrepresentable contraction size");
  plan.extents[plan.compact_rank] = extent;
  plan.strides[plan.compact_rank++] = strides;
  plan.element_count *= extent;
}

template <class S> struct ReferenceContraction : ReferenceJob
{
    cuda::CudaBufferView<S> out;
    cuda::CudaBufferView<S const> lhs, rhs;
    S alpha, beta;
    DeviceContraction plan{};

    void submit(cuda::Stream const& stream) const
    {
      cuda::ScopedDevice guard(stream.device());
      auto write = out.buffer().write_synchronized_with(stream);
      std::optional<cuda::ReadAccess<S>> left, right;
      auto read = [&](auto const& view, auto& access) -> S const* {
        if (!plan.contracted.element_count) return nullptr;
        if (&view.buffer() == &out.buffer()) return write.data() + view.element_offset();
        access.emplace(view.buffer().read_synchronized_with(stream));
        return access->data() + view.element_offset();
      };
      auto a = read(lhs, left);
      auto b = read(rhs, right);
      enqueue_contraction(plan, write.data() + out.element_offset(), alpha, a, b, beta, stream.native_handle(),
                          stream.device());
      cuda::AccessCompletion done(stream);
      done.release(write);
      if (left) done.release(*left);
      if (right) done.release(*right);
    }
};
template <class C, class S, class A, class B, std::size_t L, std::size_t R, std::size_t K>
auto prepare_contraction(C& c, S alpha, A& a, B& b, S beta, ContractionAxes<L, R, K> const& axes)
{
  ReferenceContraction<S> job{{}, c.data_descriptor(), a.data_descriptor(), b.data_descriptor(), alpha, beta};
  auto extents = contraction_output_extents(a, b, axes);
  CHECK(c.extents() == extents, "CUDA contraction output shape mismatch");
  if ((job.out && job.lhs && job.out.buffer().device() != job.lhs.buffer().device()) ||
      (job.out && job.rhs && job.out.buffer().device() != job.rhs.buffer().device()) ||
      (job.rhs && job.lhs && job.lhs.buffer().device() != job.rhs.buffer().device()))
  {
    job.attempt = KernelAttempt::incompatible_devices;
    return job;
  }
  for (std::size_t i = 0; i < C::rank(); ++i)
    if (!c.extent(i)) return job;
  if (!c.mapping().is_unique())
  {
    job.attempt = KernelAttempt::unsupported_layout;
    return job;
  }
  uni20::detail::validate_cuda_descriptor_range(c);
  auto& plan = job.plan;
  bool product = alpha != S{};
  for (auto ax : axes.lhs_contracted)
    if (!a.extent(ax)) product = false;
  plan.free.element_count = 1;
  plan.free.base_offsets[0] = uni20::detail::mapping_origin(c.mapping());
  if (product)
  {
    uni20::detail::validate_cuda_descriptor_range(a);
    uni20::detail::validate_cuda_descriptor_range(b);
    plan.free.base_offsets[1] = uni20::detail::mapping_origin(a.mapping());
    plan.free.base_offsets[2] = uni20::detail::mapping_origin(b.mapping());
    plan.conj_lhs = is_conjugated_cuda_mdspan<A>;
    plan.conj_rhs = is_conjugated_cuda_mdspan<B>;
    plan.contracted.element_count = 1;
    // The CPU loop varies the last paired axis fastest.
    for (std::size_t k = K; k > 0; --k)
    {
      auto ai = axes.lhs_contracted[k - 1], bi = axes.rhs_contracted[k - 1];
      append_axis(plan.contracted, a.extent(ai), {axis_stride(a, ai), axis_stride(b, bi)});
    }
  }
  std::size_t i = 0;
  for (auto ai : axes.lhs_surviving)
  {
    append_axis(plan.free, c.extent(i), {axis_stride(c, i), product ? axis_stride(a, ai) : 0, 0});
    ++i;
  }
  for (auto bi : axes.rhs_surviving)
  {
    append_axis(plan.free, c.extent(i), {axis_stride(c, i), 0, product ? axis_stride(b, bi) : 0});
    ++i;
  }
  job.resources = &job.out.buffer().resources();
  return job;
}
inline constexpr ContractionAxes<2, 1, 1> gemv_axes{{1}, {0}, {0}, {}};
} // namespace detail::cuda_reference

template <std::size_t L, std::size_t R, std::size_t K, class C, class S, class A, class B>
consteval auto kernel_accepts_types(CudaReferenceBackend, contract_op<L, R, K> const&, C&, S const&, A&, B&, S const&)
{
  if constexpr (detail::cuda_reference::ContractionOperands<C, A, B, S, L, R, K>)
    return kernel_types_maybe;
  else
    return kernel_types_no;
}
template <class Admission, std::size_t L, std::size_t R, std::size_t K, class C, class S, class A, class B>
typename Admission::result_type prepare_kernel(Admission admission, CudaReferenceBackend,
                                               contract_op<L, R, K> const& op, C& c, S alpha, A& a, B& b, S beta)
{
  return detail::cuda_reference::admit_reference(
      admission, detail::cuda_reference::prepare_contraction(c, alpha, a, b, beta, op.axes));
}

template <class C, class S, class A, class B>
consteval auto kernel_accepts_types(CudaReferenceBackend, gemv_op, C&, S const&, A&, B&, S const&)
{
  if constexpr (detail::cuda_reference::ContractionOperands<C, A, B, S, 2, 1, 1>)
    return kernel_types_maybe;
  else
    return kernel_types_no;
}
template <class Admission, class C, class S, class A, class B>
typename Admission::result_type prepare_kernel(Admission admission, CudaReferenceBackend, gemv_op, C& c, S alpha, A& a,
                                               B& b, S beta)
{
  using namespace detail::cuda_reference;
  return admit_reference(admission, prepare_contraction(c, alpha, a, b, beta, gemv_axes));
}
} // namespace uni20::linalg
