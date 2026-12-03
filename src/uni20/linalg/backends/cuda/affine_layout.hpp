#pragma once

#include <uni20/linalg/backends/cuda/matrix_kernels.hpp>
#include <uni20/linalg/backends/cuda/mdspec_traits.hpp>
#include <uni20/tensor/cuda_access.hpp>

namespace uni20::linalg::detail::cuda_reference
{
template <class M, class S, std::size_t N>
concept AffineInput = RankedMdspecLike<M, N> && (N == 0 || AffineMdspecLike<M>) &&
                      uni20::detail::StorageSpanMapping<typename M::mapping_type> && is_supported_cuda_mdspan<M> &&
                      std::same_as<typename M::value_type, S> &&
                      std::convertible_to<typename M::data_descriptor_type, cuda::CudaBufferView<S const>>;
template <class M> GemmStrides gemm_strides(M const& matrix)
{
  // A singleton axis never contributes to the physical index.
  return {static_cast<std::ptrdiff_t>(matrix.mapping()(0, 0)),
          matrix.extent(0) > 1 ? static_cast<std::ptrdiff_t>(matrix.stride(0)) : 0,
          matrix.extent(1) > 1 ? static_cast<std::ptrdiff_t>(matrix.stride(1)) : 0};
}

template <class M> MatrixLayout matrix_layout(M const& m)
{
  return {static_cast<std::ptrdiff_t>(m.extent(0)), static_cast<std::ptrdiff_t>(m.extent(1)), gemm_strides(m)};
}
} // namespace uni20::linalg::detail::cuda_reference
