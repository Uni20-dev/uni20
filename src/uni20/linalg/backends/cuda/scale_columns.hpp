#pragma once
#include <uni20/linalg/backends/cuda/affine_layout.hpp>
#include <uni20/linalg/backends/cuda/elementwise_arithmetic.hpp>
#include <uni20/linalg/backends/cuda/elementwise_scale.hpp>
#include <uni20/linalg/backends/cuda/transform.hpp>
#include <uni20/linalg/dispatch.hpp>
#include <uni20/linalg/operation_tags.hpp>
#include <uni20/mdspan/repeat_axis.hpp>

namespace uni20::linalg
{
// Same-type forward mappings already lower through broadcast multiply.
template <MutableRankedMdspecLike<2> M, RankedMdspecLike<1> V>
  requires std::is_const_v<typename V::element_type>
consteval auto kernel_accepts_types(CudaReferenceBackend const&, scale_columns_op, M&, V&)
{
  using namespace detail::cuda_reference;
  if constexpr (AffineInput<M, typename M::value_type, 2> && is_raw_mutable_cuda_mdspec<M> && AffineMdspecLike<V> &&
                is_raw_const_cuda_mdspec<V> && uni20::detail::StorageSpanMapping<typename V::mapping_type> &&
                supports_elementwise_scale<typename M::value_type, typename V::value_type>)
    return kernel_types_maybe;
  else
    return kernel_types_no;
}
template <class Admission, class M, class V>
typename Admission::result_type prepare_kernel(Admission admission, CudaReferenceBackend const& backend,
                                               scale_columns_op, M& m, V& v)
{
  using S = typename M::value_type;
  using F = typename V::value_type;
  CHECK_EQUAL(m.extent(1), v.extent(0));
  auto dst = m.data_descriptor();
  auto src = v.data_descriptor();
  if (dst && src && dst.buffer().device() != src.buffer().device())
    return admission.complete(KernelAttempt::incompatible_devices);
  if (!m.extent(0) || !m.extent(1)) return admission.complete(KernelAttempt::success);
  if constexpr (StridedMdspecLike<M> && StridedMdspecLike<V> && std::same_as<S, F>)
  {
    auto broadcast = uni20::detail::repeat_first_axis(v, m.extents());
    return prepare_kernel(admission, backend, transform_inplace_op{multiply{}}, m, broadcast);
  }
  if (!m.mapping().is_unique()) return admission.complete(KernelAttempt::unsupported_layout);
  uni20::detail::validate_cuda_descriptor_range(m);
  uni20::detail::validate_cuda_descriptor_range(v);
  auto const layout = detail::cuda_reference::matrix_layout(m);
  auto const offset = v.mapping()(0);
  auto const stride = v.extent(0) > 1 ? v.stride(0) : 0;
  return admission(dst.buffer().resources().streams(), [layout, offset, stride, dst, src](auto const& stream) {
    cuda::ScopedDevice guard(stream.device());
    auto write = dst.buffer().write_synchronized_with(stream);
    std::optional<cuda::ReadAccess<F>> read;
    F const* factors = nullptr;
    if constexpr (std::same_as<F, S>)
      if (&src.buffer() == &dst.buffer()) factors = write.data();
    if (!factors)
    {
      read.emplace(src.buffer().read_synchronized_with(stream));
      factors = read->data();
    }
    detail::cuda_reference::enqueue_scale_columns(layout, write.data() + dst.element_offset(),
                                                  factors + src.element_offset(), offset, stride,
                                                  stream.native_handle(), stream.device());
    cuda::AccessCompletion done(stream);
    done.release(write);
    if (read) done.release(*read);
  });
}
} // namespace uni20::linalg
