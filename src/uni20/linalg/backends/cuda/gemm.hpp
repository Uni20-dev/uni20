#pragma once

#include <algorithm>
#include <cstdlib>
#include <optional>
#include <uni20/linalg/backends/cuda/elementwise_arithmetic.hpp>
#include <uni20/linalg/backends/cuda/gemm_kernel.hpp>
#include <uni20/linalg/backends/cuda/mdspec_traits.hpp>
#include <uni20/linalg/backends/cuda/product_output.hpp>
#include <uni20/linalg/dispatch.hpp>
#include <uni20/linalg/operation_tags.hpp>
#include <uni20/tensor/cuda_access.hpp>

namespace uni20::linalg
{
namespace detail::cuda_reference
{
template <class M, class S>
concept GemmMatrix =
    RankedMdspecLike<M, 2> && AffineMdspecLike<M> && uni20::detail::StorageSpanMapping<typename M::mapping_type> &&
    is_supported_cuda_mdspan<M> && std::same_as<typename M::value_type, S> &&
    std::convertible_to<typename M::data_descriptor_type, cuda::CudaBufferView<S const>>;

template <class C, class S, class A, class B>
concept GemmOperands =
    supports_elementwise_arithmetic<S> && GemmMatrix<C, S> && is_raw_mutable_cuda_mdspec<C> && MutableMdspecLike<C> &&
    std::same_as<typename C::data_descriptor_type, cuda::CudaBufferView<S>> && GemmMatrix<A, S> && GemmMatrix<B, S>;

template <class M> GemmStrides gemm_strides(M const& matrix)
{
  // A singleton axis never contributes to the physical index.
  return {static_cast<std::ptrdiff_t>(matrix.mapping()(0, 0)),
          matrix.extent(0) > 1 ? static_cast<std::ptrdiff_t>(matrix.stride(0)) : 0,
          matrix.extent(1) > 1 ? static_cast<std::ptrdiff_t>(matrix.stride(1)) : 0};
}

// Return whether a physical offset from the lowest addressed element belongs
// to a strided rectangle. Reversing an axis preserves its set of addresses.
template <class M> bool matrix_contains_offset(M const& m, std::ptrdiff_t offset)
{
  auto const strides = gemm_strides(m);
  auto major = std::abs(strides.row), minor = std::abs(strides.column);
  std::ptrdiff_t rows = m.extent(0), cols = m.extent(1);
  if (major < minor)
  {
    std::swap(major, minor);
    std::swap(rows, cols);
  }
  if (major == 0) return offset == 0;
  if (minor == 0) return offset % major == 0 && offset / major < rows;
  // Typically exactly one row interval contains the offset. Interleaved
  // rows may have several candidates within the minor axis's physical span.
  auto const last_column = (cols - 1) * minor;
  for (auto remaining = std::min(rows - 1, offset / major) + 1; remaining > 0; --remaining)
  {
    auto const row = remaining - 1;
    auto const column_offset = offset - row * major;
    if (column_offset > last_column) break;
    if (column_offset % minor == 0) return true;
  }
  return false;
}

template <class M> auto lowest_matrix_offset(M const& m)
{
  auto g = gemm_strides(m);
  return static_cast<std::ptrdiff_t>(m.data_descriptor().element_offset()) + g.origin +
         std::min<std::ptrdiff_t>(0, (static_cast<std::ptrdiff_t>(m.extent(0)) - 1) * g.row) +
         std::min<std::ptrdiff_t>(0, (static_cast<std::ptrdiff_t>(m.extent(1)) - 1) * g.column);
}

// Only shared ledgers with intersecting storage ranges need an element check.
// Inspect the affine metadata on the host without acquiring either buffer.
template <class C, class M> bool gemm_elements_overlap(C const& c, M const& input)
{
  if (input.extent(0) == 0 || input.extent(1) == 0) return false;
  auto const begin = lowest_matrix_offset(input);
  auto const end =
      static_cast<std::ptrdiff_t>(input.data_descriptor().element_offset() + input.mapping().required_span_size());
  auto const cbegin = lowest_matrix_offset(c);
  if (cbegin == begin) return true;
  if (cbegin >= end ||
      c.data_descriptor().element_offset() + c.mapping().required_span_size() <= static_cast<std::size_t>(begin))
    return false;
  auto const offset = static_cast<std::ptrdiff_t>(c.data_descriptor().element_offset());
  for (index_type i = 0; i < c.extent(0); ++i)
    for (index_type j = 0; j < c.extent(1); ++j)
    {
      auto const pos = offset + static_cast<std::ptrdiff_t>(c.mapping()(i, j));
      if (begin <= pos && pos < end && matrix_contains_offset(input, pos - begin)) return true;
    }
  return false;
}

template <class S> struct ReferenceGemm
{
    cuda::CudaBufferView<S> out;
    cuda::CudaBufferView<S const> lhs, rhs;
    S alpha, beta;
    GemmLayout layout{};
    bool has_work = false;
};

template <class S, class C, class A, class B>
KernelAttempt prepare_reference_gemm(ReferenceGemm<S>& job, C const& c, A const& a, B const& b)
{
  CHECK_EQUAL(a.extent(1), b.extent(0));
  CHECK_EQUAL(c.extent(0), a.extent(0));
  CHECK_EQUAL(c.extent(1), b.extent(1));
  if (c.extent(0) == 0 || c.extent(1) == 0) return KernelAttempt::success;
  if (!c.mapping().is_unique()) return KernelAttempt::unsupported_layout;
  uni20::detail::validate_cuda_descriptor_range(c);
  auto const& dest = job.out.buffer();
  auto check_input = [&](auto const& spec, auto const& view) {
    if (!view)
    {
      CHECK(job.alpha == S{} || a.extent(1) == 0, "CUDA GEMM requires bound input buffers for a nonzero product");
      return;
    }
    CHECK(view.buffer().device() == dest.device(), "CUDA GEMM operands must be on the same device");
    uni20::detail::validate_cuda_descriptor_range(spec);
    if (&view.buffer() == &dest) CHECK(!gemm_elements_overlap(c, spec), "CUDA GEMM output must not overlap an input");
  };
  check_input(a, job.lhs);
  check_input(b, job.rhs);
  auto& g = job.layout;
  g.rows = c.extent(0);
  g.columns = c.extent(1);
  g.out = gemm_strides(c);
  if (job.alpha != S{} && a.extent(1) != 0)
  {
    g.inner = a.extent(1);
    g.lhs = gemm_strides(a);
    g.rhs = gemm_strides(b);
    g.conjugate_lhs = is_conjugated_cuda_mdspan<A>;
    g.conjugate_rhs = is_conjugated_cuda_mdspan<B>;
  }
  job.has_work = g.inner != 0 || job.beta != S{1};
  return KernelAttempt::success;
}

template <class S> void submit_reference_gemm(ReferenceGemm<S> const& job, cuda::Stream const& stream)
{
  cuda::ScopedDevice guard(stream.device());
  auto& dest = job.out.buffer();
  auto write = dest.write_synchronized_with(stream);
  auto* out = write.data() + job.out.element_offset();
  auto const& g = job.layout;
  if (g.inner == 0)
  {
    ElementwiseFillPlan64 plan{};
    plan.element_count = g.rows * g.columns;
    plan.compact_rank = 2;
    plan.extents[0] = g.rows;
    plan.extents[1] = g.columns;
    plan.strides[0][0] = g.out.row;
    plan.strides[1][0] = g.out.column;
    plan.base_offsets[0] = g.out.origin;
    if (job.beta == S{})
      enqueue_elementwise_fill(out, S{}, plan, stream.native_handle(), stream.device());
    else
      enqueue_elementwise_inplace_scale(out, job.beta, plan, stream.native_handle(), stream.device());
    cuda::AccessCompletion(stream).release(write);
    return;
  }
  // Disjoint views in the output buffer are already covered by its exclusive access.
  std::optional<cuda::ReadAccess<S>> left, right;
  auto read = [&](auto const& view, auto& access) -> S const* {
    if (&view.buffer() == &dest) return write.data() + view.element_offset();
    access.emplace(view.buffer().read_synchronized_with(stream));
    return access->data() + view.element_offset();
  };
  auto const* lhs = read(job.lhs, left);
  auto const* rhs = read(job.rhs, right);
  enqueue_gemm(g, out, job.alpha, lhs, rhs, job.beta, stream.native_handle(), stream.device());
  cuda::AccessCompletion completion(stream);
  completion.release(write);
  if (left) completion.release(*left);
  if (right) completion.release(*right);
}
} // namespace detail::cuda_reference

template <class C, class S, class A, class B>
consteval auto kernel_accepts_types(CudaReferenceBackend, gemm_op, C&, S const&, A&, B&, S const&)
{
  if constexpr (detail::cuda_reference::GemmOperands<C, S, A, B>)
    return kernel_types_maybe;
  else
    return kernel_types_no;
}

template <class C, class S, class A, class B>
KernelAttempt try_kernel(CudaReferenceBackend, gemm_op, C& c, S alpha, A& a, B& b, S beta)
{
  using namespace detail::cuda_reference;
  ReferenceGemm<S> job{c.data_descriptor(), a.data_descriptor(), b.data_descriptor(), alpha, beta};
  auto result = prepare_reference_gemm(job, c, a, b);
  if (result == KernelAttempt::success && job.has_work)
    submit_reference_gemm(job, job.out.buffer().resources().streams().acquire());
  return result;
}
template <class Out, class S, class A, class B>
consteval auto kernel_accepts_types(CudaReferenceBackend, assign_product_op, Out&, S const&, A&, B&)
{
  using T = std::remove_pointer_t<decltype(detail::existing_product_output(std::declval<Out&>()))>;
  if constexpr (MutableRankedTensorView<T, 2> && requires {
                  requires detail::cuda_reference::GemmOperands<decltype(mdspec_of(std::declval<T&>())), S, A, B>;
                })
    return kernel_types_maybe;
  else
    return kernel_types_no;
}

template <class Out, class S, class A, class B>
KernelAttempt try_kernel(CudaReferenceBackend backend, assign_product_op, Out& out, S alpha, A& a, B& b)
{
  return detail::with_cuda_product_output(out, a, b,
                                          [&](auto& c) { return try_kernel(backend, gemm_op{}, c, alpha, a, b, S{}); });
}
} // namespace uni20::linalg
