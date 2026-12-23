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
                               (K <= 2 && L == 2 && DiagonalFactor<A, S> && AffineInput<B, S, R>) ||
                               (K <= 2 && R == 2 && DiagonalFactor<B, S> && AffineInput<A, S, L>) ||
                               (K <= 2 && L == 2 && R == 2 && DiagonalFactor<A, S> && DiagonalFactor<B, S> &&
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

template <bool Left, class C, class S, class M, class D, std::size_t K, class Surviving>
auto prepare_diagonal_contraction(C& c, S alpha, M const& other, D const& diagonal, S beta,
                                  std::array<std::size_t, K> const& contracted, Surviving const& surviving)
{
  // The first kernel input has the result scalar type. Left describes the
  // logical position of the second (diagonal) input in the output axis order.
  constexpr bool both = DiagonalMdspecLike<M>;
  auto const& a = [&]() -> decltype(auto) {
    if constexpr (both)
      return diagonal_components(other);
    else
      return (other);
  }();
  auto b = diagonal_components(diagonal);
  using Plan = std::conditional_t<K == 0, DeviceDiagonalOuterProduct,
                                  std::conditional_t<K == 1, DeviceDiagonalContraction, DeviceContraction>>;
  auto job = contraction_job<Plan>(c, alpha, a, b, beta);
  if (!job.resources) return job;
  auto& plan = job.plan;
  auto size = b.extent(0);
  if constexpr (both) size = std::min(size, a.extent(0));
  if (alpha != S{} && size)
  {
    uni20::detail::validate_cuda_descriptor_range(a);
    uni20::detail::validate_cuda_descriptor_range(b);
    plan.free.base_offsets[1] = uni20::detail::mapping_origin(a.mapping());
    plan.conj_lhs = is_conjugated_cuda_mdspan<std::remove_cvref_t<decltype(a)>>;
    plan.conj_rhs = is_conjugated_cuda_mdspan<decltype(b)>;
    if constexpr (K == 0)
      plan.product = true;
    else if constexpr (K == 1)
    {
      plan.diagonal_size = size;
      plan.both_diagonal = both;
      if constexpr (!both) plan.dense_stride = axis_stride(a, contracted[0]);
    }
    else
    {
      // Both paired coordinates must agree. Walk just the diagonal of
      // the affine operand, or the two contiguous component vectors.
      std::ptrdiff_t stride = 1;
      if constexpr (!both) stride = axis_stride(a, contracted[0]) + axis_stride(a, contracted[1]);
      plan.contracted.element_count = 1;
      append_axis(plan.contracted, size, {stride, 1});
    }
  }

  std::size_t i = 0;
  auto append = [&](typename decltype(plan.free)::offsets_type strides) {
    strides[0] = axis_stride(c, i);
    append_axis(plan.free, c.extent(i), strides);
    ++i;
  };
  auto append_diagonal = [&](std::size_t operand) {
    if constexpr (K < 2)
    {
      typename decltype(plan.free)::offsets_type row{};
      row[operand] = 1;
      if constexpr (K == 0)
      {
        // The two output axes select an entry only when their difference is zero.
        row[operand + 2] = 1;
        typename decltype(plan.free)::offsets_type column{};
        column[operand + 2] = -1;
        append(row);
        append(column);
      }
      else
        append(row);
    }
  };
  if constexpr (Left) append_diagonal(2);
  if constexpr (both)
    append_diagonal(1);
  else
    for (auto axis : surviving)
      append({0, plan.reads_inputs() ? axis_stride(a, axis) : 0, 0});
  if constexpr (!Left) append_diagonal(2);
  return job;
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
  if constexpr (DiagonalFactor<A, S> && std::same_as<typename B::value_type, S>)
    return prepare_diagonal_contraction<true>(c, alpha, b, a, beta, axes.rhs_contracted, axes.rhs_surviving);
  else if constexpr (DiagonalFactor<B, S>)
    return prepare_diagonal_contraction<false>(c, alpha, a, b, beta, axes.lhs_contracted, axes.lhs_surviving);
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
