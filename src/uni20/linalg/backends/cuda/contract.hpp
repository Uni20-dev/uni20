#pragma once
#include <uni20/linalg/backends/cuda/affine_layout.hpp>
#include <uni20/linalg/backends/cuda/contract_kernel.hpp>
#include <uni20/linalg/backends/cuda/elementwise_arithmetic.hpp>
#include <uni20/linalg/backends/cuda/elementwise_scale.hpp>
#include <uni20/linalg/backends/cuda/reference_job.hpp>
#include <uni20/linalg/dispatch.hpp>
#include <uni20/linalg/operation_tags.hpp>

#include <algorithm>

namespace uni20::linalg
{
namespace detail::cuda_reference
{
template <class D, class S>
concept DiagonalFactor = RankedMdspecLike<D, 2> && DiagonalMdspecLike<D> && CudaAccessibleMdspec<D> &&
                         supports_elementwise_scale<S, typename D::value_type> && requires(D const& d) {
                           requires is_supported_cuda_mdspan<decltype(diagonal_components(d))>;
                           requires std::same_as<typename decltype(diagonal_components(d))::layout_type, layout_left>;
                         };

template <class C, class A, class B, class S, std::size_t L, std::size_t R, std::size_t K>
concept ContractionOperands = supports_elementwise_arithmetic<S> && AffineInput<C, S, L + R - 2 * K> &&
                              is_raw_mutable_cuda_mdspec<C> && MutableMdspecLike<C> &&
                              ((AffineInput<A, S, L> && AffineInput<B, S, R>) ||
                               (K == 1 && L == 2 && DiagonalFactor<A, S> && AffineInput<B, S, R>) ||
                               (K == 1 && R == 2 && DiagonalFactor<B, S> && AffineInput<A, S, L>) ||
                               (K == 1 && L == 2 && R == 2 && DiagonalFactor<A, S> && DiagonalFactor<B, S> &&
                                (std::same_as<typename A::value_type, S> || std::same_as<typename B::value_type, S>)));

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

template <class S, class F, class Plan> struct ReferenceContraction : ReferenceJob
{
    cuda::CudaBufferView<S> out;
    cuda::CudaBufferView<S const> lhs;
    cuda::CudaBufferView<F const> rhs;
    S alpha, beta;
    Plan plan{};

    void submit(cuda::Stream const& stream) const
    {
      cuda::ScopedDevice guard(stream.device());
      auto write = out.buffer().write_synchronized_with(stream);
      std::optional<cuda::ReadAccess<S>> left;
      std::optional<cuda::ReadAccess<F>> right;
      auto read = [&]<class T>(cuda::CudaBufferView<T const> const& view, auto& access) -> T const* {
        if (!plan.reads_inputs()) return nullptr;
        if constexpr (std::same_as<T, S>)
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

template <class Plan, class C, class S, class A, class B>
auto contraction_job(C& c, S alpha, A const& a, B const& b, S beta)
{
  ReferenceContraction<S, typename B::value_type, Plan> job{
      {}, c.data_descriptor(), a.data_descriptor(), b.data_descriptor(), alpha, beta};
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
  job.plan.free.element_count = 1;
  job.plan.free.base_offsets[0] = uni20::detail::mapping_origin(c.mapping());
  job.resources = &job.out.buffer().resources();
  return job;
}

template <bool Left, class C, class S, class M, class D, class Surviving>
auto prepare_diagonal_contraction(C& c, S alpha, M const& dense, D const& diagonal, S beta, std::size_t contracted,
                                  Surviving const& surviving)
{
  auto factors = diagonal_components(diagonal);
  auto job = contraction_job<DeviceDiagonalContraction>(c, alpha, dense, factors, beta);
  if (!job.resources) return job;
  auto& plan = job.plan;
  if (alpha != S{} && factors.extent(0))
  {
    uni20::detail::validate_cuda_descriptor_range(dense);
    uni20::detail::validate_cuda_descriptor_range(factors);
    plan.free.base_offsets[1] = uni20::detail::mapping_origin(dense.mapping());
    plan.diagonal_size = factors.extent(0);
    plan.dense_stride = axis_stride(dense, contracted);
    plan.conj_dense = is_conjugated_cuda_mdspan<M>;
    plan.conj_factor = is_conjugated_cuda_mdspan<decltype(factors)>;
  }
  // The surviving diagonal axis comes first for D * M and last for M * D.
  // Keep its coordinate separate until the kernel rules out structural zeros.
  std::size_t i = 0;
  if constexpr (Left)
  {
    append_axis(plan.free, c.extent(i), {axis_stride(c, i), 0, 1});
    ++i;
  }
  for (auto axis : surviving)
  {
    append_axis(plan.free, c.extent(i), {axis_stride(c, i), plan.reads_inputs() ? axis_stride(dense, axis) : 0, 0});
    ++i;
  }
  if constexpr (!Left) append_axis(plan.free, c.extent(i), {axis_stride(c, i), 0, 1});
  return job;
}

template <class C, class S, class A, class B>
auto prepare_diagonal_product(C& c, S alpha, A const& lhs, B const& rhs, S beta)
{
  // The first kernel operand has the output scalar type, even for a mixed real/complex pair.
  if constexpr (!std::same_as<typename A::value_type, S>)
    return prepare_diagonal_product(c, alpha, rhs, lhs, beta);
  else
  {
    auto a = diagonal_components(lhs);
    auto b = diagonal_components(rhs);
    auto job = contraction_job<DeviceDiagonalContraction>(c, alpha, a, b, beta);
    if (!job.resources) return job;
    auto& plan = job.plan;
    plan.both_diagonal = true;
    if (alpha != S{} && a.extent(0) && b.extent(0))
    {
      uni20::detail::validate_cuda_descriptor_range(a);
      uni20::detail::validate_cuda_descriptor_range(b);
      plan.diagonal_size = std::min(a.extent(0), b.extent(0));
      plan.conj_dense = is_conjugated_cuda_mdspan<decltype(a)>;
      plan.conj_factor = is_conjugated_cuda_mdspan<decltype(b)>;
    }
    // Only equal output coordinates have a product term. The other entries
    // still need a write, including when the destination was uninitialized.
    append_axis(plan.free, c.extent(0), {axis_stride(c, 0), 1, 0});
    append_axis(plan.free, c.extent(1), {axis_stride(c, 1), 0, 1});
    return job;
  }
}

template <class C, class S, class A, class B, std::size_t L, std::size_t R, std::size_t K>
auto prepare_dense_contraction(C& c, S alpha, A& a, B& b, S beta, ContractionAxes<L, R, K> const& axes)
{
  auto job = contraction_job<DeviceContraction>(c, alpha, a, b, beta);
  if (!job.resources) return job;
  auto& plan = job.plan;
  bool product = alpha != S{};
  for (auto ax : axes.lhs_contracted)
    if (!a.extent(ax)) product = false;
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
  return job;
}

template <class C, class S, class A, class B, std::size_t L, std::size_t R, std::size_t K>
auto prepare_contraction(C& c, S alpha, A& a, B& b, S beta, ContractionAxes<L, R, K> const& axes)
{
  auto extents = contraction_output_extents(a, b, axes);
  CHECK(c.extents() == extents, "CUDA contraction output shape mismatch");
  if constexpr (DiagonalFactor<A, S> && DiagonalFactor<B, S>)
    return prepare_diagonal_product(c, alpha, a, b, beta);
  else if constexpr (DiagonalFactor<A, S>)
    return prepare_diagonal_contraction<true>(c, alpha, b, a, beta, axes.rhs_contracted[0], axes.rhs_surviving);
  else if constexpr (DiagonalFactor<B, S>)
    return prepare_diagonal_contraction<false>(c, alpha, a, b, beta, axes.lhs_contracted[0], axes.lhs_surviving);
  else
    return prepare_dense_contraction(c, alpha, a, b, beta, axes);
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
template <std::size_t L, std::size_t R, std::size_t K, class C, class S, class A, class B>
KernelAttempt try_kernel(CudaReferenceBackend, contract_op<L, R, K> const& op, C& c, S alpha, A& a, B& b, S beta)
{
  return detail::cuda_reference::run_reference(
      detail::cuda_reference::prepare_contraction(c, alpha, a, b, beta, op.axes));
}

template <class C, class S, class A, class B>
consteval auto kernel_accepts_types(CudaReferenceBackend, gemv_op, C&, S const&, A&, B&, S const&)
{
  if constexpr (detail::cuda_reference::ContractionOperands<C, A, B, S, 2, 1, 1>)
    return kernel_types_maybe;
  else
    return kernel_types_no;
}
template <class C, class S, class A, class B>
KernelAttempt try_kernel(CudaReferenceBackend, gemv_op, C& c, S alpha, A& a, B& b, S beta)
{
  using namespace detail::cuda_reference;
  return run_reference(prepare_contraction(c, alpha, a, b, beta, gemv_axes));
}
} // namespace uni20::linalg
