#pragma once

#include <uni20/linalg/backends/cuda/copy.hpp>
#include <uni20/linalg/backends/cuda/elementwise_scale.hpp>
#include <uni20/tensor/tensor.hpp>
#include <uni20/tensor/transform.hpp>

namespace uni20::linalg
{
namespace detail::cuda_reference
{
template <class S> CudaMatrix<S> exponential_of_scaled_matrix(CudaMatrix<S> matrix);
}

// The composite Padé algorithm acquires CUDA streams synchronously for its workspaces and kernels.
template <>
inline constexpr bool kernel_requires_synchronous_dispatch<CudaReferenceBackend, matrix_exponential_op> = true;

template <MutableRankedMdspecLike<2> Out, RankedMdspecLike<2> In, class Time>
consteval auto kernel_accepts_types(CudaReferenceBackend, matrix_exponential_op, Out&, In&, Time const&)
{
  using namespace detail::cuda_reference;
  using S = typename In::value_type;
  if constexpr (is_raw_mutable_cuda_mdspec<Out> && is_supported_cuda_mdspan<In> && SupportedCopyMdspans<Out, In> &&
                supports_elementwise_scale<S, S> && std::convertible_to<Time, S>)
    return kernel_types_maybe;
  else
    return kernel_types_no;
}

template <class Out, class In, class Time>
KernelAttempt try_kernel(CudaReferenceBackend backend, matrix_exponential_op, Out& out, In& in, Time time)
{
  using S = typename In::value_type;
  auto n = in.extent(0);
  CHECK_EQUAL(n, in.extent(1));
  CHECK_EQUAL(out.extent(0), n);
  CHECK_EQUAL(out.extent(1), n);
  if (!n) return KernelAttempt::success;
  if (!out.mapping().is_unique()) return KernelAttempt::unsupported_layout;
  auto& resources = in.data_descriptor().buffer().resources();
  if (out.data_descriptor().buffer().device() != in.data_descriptor().buffer().device())
    return KernelAttempt::incompatible_devices;

  CudaMatrix<S> work(uninitialized, resources, n, n);
  auto dst = mdspec_of(work);
  auto attempt = try_kernel(backend, copy_op{}, dst, in);
  if (!kernel_attempt_succeeded(attempt)) return attempt;
  using Factor = std::conditional_t<std::convertible_to<Time, make_real_t<S>>, make_real_t<S>, S>;
  auto factor = static_cast<Factor>(time);
  if (factor != Factor{1}) transform_inplace(work, linalg::scale{factor});
  auto result = detail::cuda_reference::exponential_of_scaled_matrix(std::move(work));
  auto src = mdspec_of(std::as_const(result));
  return try_kernel(backend, copy_op{}, out, src);
}
} // namespace uni20::linalg
