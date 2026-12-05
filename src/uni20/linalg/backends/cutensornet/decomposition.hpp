#pragma once

#include <uni20/backend/cutensornet/execution.hpp>
#include <uni20/linalg/dispatch.hpp>
#include <uni20/linalg/operation_tags.hpp>
#include <uni20/storage/cuda_storage.hpp>

#include <algorithm>
#include <array>
#include <numeric>
#include <utility>

namespace uni20::linalg
{
/// \brief Select cuTensorNet for exact tensor decompositions on one CUDA device.
struct CutensornetBackend
{
    static constexpr std::string_view name = "cutensornet";
    cutensornet::SvdAlgorithm algorithm = cutensornet::SvdAlgorithm::gesvd;
    friend constexpr bool operator==(CutensornetBackend const&, CutensornetBackend const&) = default;
};

// QR leases the owner-thread handle and stream synchronously.
template <> inline constexpr bool kernel_requires_synchronous_dispatch<CutensornetBackend, qr_op> = true;

namespace detail::cutensornet_backend
{
template <class S>
concept Scalar =
    std::same_as<S, float> || std::same_as<S, double> || std::same_as<S, cfloat> || std::same_as<S, cdouble>;

template <class T>
concept Raw = cuda::BufferMdspec<T> && StridedMdspecLike<T> &&
              std::same_as<typename T::accessor_type, cuda::CudaPointerAccessor<typename T::element_type>> &&
              Scalar<std::remove_const_t<typename T::element_type>>;

template <Scalar S> consteval cudaDataType_t data_type()
{
  if constexpr (std::same_as<S, float>)
    return CUDA_R_32F;
  else if constexpr (std::same_as<S, double>)
    return CUDA_R_64F;
  else if constexpr (std::same_as<S, cfloat>)
    return CUDA_C_32F;
  else
    return CUDA_C_64F;
}

template <Raw T> auto layout(T const& tensor, std::array<std::int32_t, T::rank()> const& modes)
{
  cutensornet::detail::TensorLayout result{.extents = {}, .strides = {}, .modes = {modes.begin(), modes.end()}};
  for (std::size_t axis = 0; axis < T::rank(); ++axis)
  {
    result.extents.push_back(tensor.extent(axis));
    result.strides.push_back(tensor.stride(axis));
  }
  return result;
}

template <class T> void require_range(T const& tensor)
{
  auto d = tensor.data_descriptor();
  auto count = static_cast<std::size_t>(tensor.mapping().required_span_size());
  CHECK(d && d.element_offset() <= d.buffer().size() && count <= d.buffer().size() - d.element_offset(),
        "cuTensorNet operand outside its CUDA buffer");
}

// The handle and stream are acquired on the submitting thread. Every vendor call and the
// workspace allocation then run together on the handle's owner, using that same stream.
template <Raw A, Raw L, Raw R, Raw... V>
KernelAttempt execute(CutensornetBackend backend, A const& a, L& left, R& right,
                      std::array<std::int32_t, A::rank()> const& ma, std::array<std::int32_t, L::rank()> const& ml,
                      std::array<std::int32_t, R::rank()> const& mr, V&... values)
try
{
  using S = std::remove_const_t<typename A::element_type>;
  auto input = a.data_descriptor();
  auto l = left.data_descriptor(), r = right.data_descriptor();
  require_range(a);
  require_range(left);
  require_range(right);
  (require_range(values), ...);
  auto& resources = input.buffer().resources();
  auto const device = resources.device();
  if (l.buffer().device() != device || r.buffer().device() != device ||
      ((values.data_descriptor().buffer().device() != device) || ...))
    return KernelAttempt::incompatible_devices;
  std::array<void const*, 3 + sizeof...(V)> buffers{&input.buffer(), &l.buffer(), &r.buffer(),
                                                    &values.data_descriptor().buffer()...};
  for (auto i = buffers.begin(); i != buffers.end(); ++i)
    if (std::find(i + 1, buffers.end(), *i) != buffers.end()) return KernelAttempt::unsupported_instance;

  cutensornet::detail::DecompositionPlan plan{data_type<S>(), layout(a, ma), layout(left, ml), layout(right, mr), {}};
  if constexpr (sizeof...(V) != 0) plan.svd = backend.algorithm;
  auto lease = cutensornet::handle_pool(resources).acquire();
  auto stream = resources.streams().acquire();
  auto in = input.buffer().read_synchronized_with(stream);
  auto u = l.buffer().write_synchronized_with(stream);
  auto v = r.buffer().write_synchronized_with(stream);
  auto invoke = [&](void* spectrum) {
    lease.get().decompose(plan, resources, stream, in.data() + input.element_offset(), u.data() + l.element_offset(),
                          spectrum, v.data() + r.element_offset());
  };
  if constexpr (sizeof...(V) == 1)
  {
    auto d = (values.data_descriptor(), ...);
    auto s = d.buffer().write_synchronized_with(stream);
    invoke(s.data() + d.element_offset());
    s.release_after_synchronization();
  }
  else
    invoke(nullptr);
  v.release_after_synchronization();
  u.release_after_synchronization();
  in.release_after_synchronization();
  return KernelAttempt::success;
}
catch (cutensornet::detail::UnsupportedPlan const&)
{
  return KernelAttempt::unsupported_instance;
}
} // namespace detail::cutensornet_backend

template <detail::cutensornet_backend::Raw V, detail::cutensornet_backend::Raw L, detail::cutensornet_backend::Raw R,
          detail::cutensornet_backend::Raw A>
  requires(A::rank() == 2 && V::rank() == 1 && L::rank() == 2 && R::rank() == 2 &&
           std::same_as<typename L::element_type, typename A::element_type> &&
           std::same_as<typename R::element_type, typename A::element_type> &&
           std::same_as<typename V::element_type, make_real_t<typename A::element_type>> &&
           !std::is_const_v<typename A::element_type>)
consteval auto kernel_accepts_types(CutensornetBackend, svd_op, V&, L&, R&, A&)
{
  return kernel_types_maybe;
}

template <class V, class L, class R, class A>
KernelAttempt try_kernel(CutensornetBackend backend, svd_op op, V& values, L& left, R& right, A& a)
{
  if (op.driver != SvdDriver::Default || op.overwrite != SvdOverwrite::None || op.left != SvdVectorExtent::Reduced ||
      op.right != SvdVectorExtent::Reduced)
    return KernelAttempt::unsupported_instance;
  auto k = std::min(a.extent(0), a.extent(1));
  if (values.extent(0) != k || left.extent(0) != a.extent(0) || left.extent(1) != k || right.extent(0) != k ||
      right.extent(1) != a.extent(1))
    return KernelAttempt::unsupported_shape;
  if (k == 0) return KernelAttempt::success;
  if (k > 1 && values.stride(0) != 1) return KernelAttempt::unsupported_layout;
  return detail::cutensornet_backend::execute(backend, a, left, right, {0, 1}, {0, 2}, {2, 1}, values);
}

template <detail::cutensornet_backend::Raw Q, detail::cutensornet_backend::Raw R, detail::cutensornet_backend::Raw A>
  requires(A::rank() == 2 && Q::rank() == 2 && R::rank() == 2 && !std::is_const_v<typename A::element_type> &&
           std::same_as<typename Q::element_type, typename A::element_type> &&
           std::same_as<typename R::element_type, typename A::element_type>)
consteval auto kernel_accepts_types(CutensornetBackend, qr_op, Q&, R&, A&)
{
  return kernel_types_maybe;
}

template <class Q, class R, class A> KernelAttempt try_kernel(CutensornetBackend backend, qr_op, Q& q, R& r, A& a)
{
  auto k = std::min(a.extent(0), a.extent(1));
  if (q.extent(0) != a.extent(0) || q.extent(1) != k || r.extent(0) != k || r.extent(1) != a.extent(1))
    return KernelAttempt::unsupported_shape;
  if (k == 0) return KernelAttempt::success;
  return detail::cutensornet_backend::execute(backend, a, q, r, {0, 1}, {0, 2}, {2, 1});
}
template <std::size_t L, std::size_t R, detail::cutensornet_backend::Raw Q, detail::cutensornet_backend::Raw T,
          detail::cutensornet_backend::Raw A>
  requires(A::rank() == L + R && Q::rank() == L + 1 && T::rank() == R + 1 &&
           std::same_as<typename Q::element_type, std::remove_const_t<typename A::element_type>> &&
           std::same_as<typename T::element_type, typename Q::element_type>)
consteval auto kernel_accepts_types(CutensornetBackend, tensor_qr_op<L, R>, Q&, T&, A&)
{
  return kernel_types_maybe;
}

template <std::size_t L, std::size_t R, class Q, class T, class A>
KernelAttempt try_kernel(CutensornetBackend backend, tensor_qr_op<L, R> const& op, Q& q, T& r, A& a)
{
  if (q.extent(L) != r.extent(0)) return KernelAttempt::unsupported_shape;
  if (q.extent(L) == 0) return KernelAttempt::success;
  std::array<std::int32_t, L + R> modes{};
  std::iota(modes.begin(), modes.end(), 0);
  return detail::cutensornet_backend::execute(backend, a, q, r, modes, op.modes.left, op.modes.right);
}
template <std::size_t L, std::size_t R, detail::cutensornet_backend::Raw V, detail::cutensornet_backend::Raw U,
          detail::cutensornet_backend::Raw T, detail::cutensornet_backend::Raw A>
  requires(V::rank() == 1 && A::rank() == L + R && U::rank() == L + 1 && T::rank() == R + 1 &&
           std::same_as<typename U::element_type, std::remove_const_t<typename A::element_type>> &&
           std::same_as<typename T::element_type, typename U::element_type> &&
           std::same_as<typename V::element_type, make_real_t<typename U::element_type>>)
consteval auto kernel_accepts_types(CutensornetBackend, tensor_svd_op<L, R>, V&, U&, T&, A&)
{
  return kernel_types_maybe;
}

template <std::size_t L, std::size_t R, class V, class U, class T, class A>
KernelAttempt try_kernel(CutensornetBackend backend, tensor_svd_op<L, R> const& op, V& s, U& u, T& vh, A& a)
{
  if (s.extent(0) != u.extent(L) || s.extent(0) != vh.extent(0)) return KernelAttempt::unsupported_shape;
  if (s.extent(0) == 0) return KernelAttempt::success;
  if (s.extent(0) > 1 && s.stride(0) != 1) return KernelAttempt::unsupported_layout;
  std::array<std::int32_t, L + R> modes{};
  std::iota(modes.begin(), modes.end(), 0);
  return detail::cutensornet_backend::execute(backend, a, u, vh, modes, op.modes.left, op.modes.right, s);
}
} // namespace uni20::linalg
