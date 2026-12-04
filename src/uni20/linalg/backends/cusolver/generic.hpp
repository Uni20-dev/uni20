#pragma once

#include "workspace.hpp"
#include <memory>
#include <uni20/core/scalar_traits.hpp>

namespace uni20::linalg::detail::cusolver_backend
{
template <class S>
concept DenseScalar =
    std::same_as<S, float> || std::same_as<S, double> || std::same_as<S, cfloat> || std::same_as<S, cdouble>;

template <DenseScalar S> constexpr cudaDataType data_type()
{
  if constexpr (std::same_as<S, float>) return CUDA_R_32F;
  if constexpr (std::same_as<S, double>) return CUDA_R_64F;
  if constexpr (std::same_as<S, cfloat>) return CUDA_C_32F;
  return CUDA_C_64F;
}

inline auto make_parameters(int device)
{
  cusolverDnParams_t raw = nullptr;
  cusolver::check(cusolverDnCreateParams(&raw), "cusolverDnCreateParams", device);
  return std::unique_ptr<std::remove_pointer_t<cusolverDnParams_t>, decltype(&cusolverDnDestroyParams)>(
      raw, cusolverDnDestroyParams);
}

template <class T>
void copy_square(T* dst, int dst_ld, T const* src, int src_ld, std::size_t n, cuda::Stream const& stream)
{
  cuda::check(cudaMemcpy2DAsync(dst, sizeof(T) * dst_ld, src, sizeof(T) * src_ld, sizeof(T) * n, n,
                                cudaMemcpyDeviceToDevice, stream.native_handle()),
              "copy cuSOLVER square matrix", stream.device());
}

template <class T> T read_scalar(T const* src, cuda::Stream const& stream)
{
  T result;
  cuda::check(cudaMemcpyAsync(&result, src, sizeof(T), cudaMemcpyDeviceToHost, stream.native_handle()),
              "read cuSOLVER diagnostic", stream.device());
  stream.synchronize();
  return result;
}

} // namespace uni20::linalg::detail::cusolver_backend
