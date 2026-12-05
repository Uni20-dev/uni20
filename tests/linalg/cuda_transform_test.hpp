#pragma once

#include <uni20/core/types.hpp>
#include <uni20/mdspan/mdspec.hpp>

#include <cuda_runtime_api.h>
#include <gtest/gtest.h>

#include <array>
#include <cstddef>

namespace uni20::test::cuda_transform
{

using extents_type = uni20::dextents<uni20::index_type, 2>;

template <class Tensor>
auto make_strided_mdspec(Tensor& tensor, std::size_t offset, extents_type extents,
                         std::array<uni20::index_type, 2> const& strides)
{
  auto base = tensor.mdspec();
  using base_type = decltype(base);
  using layout_type = uni20::layout_stride;
  using mapping_type = layout_type::mapping<extents_type>;
  using result_type = uni20::mdspec<typename base_type::element_type, extents_type, layout_type,
                                    typename base_type::accessor_type, typename base_type::data_descriptor_type>;
  return result_type{base.data_descriptor().offset_by(offset), mapping_type{extents, strides}, base.accessor()};
}

class CudaTransformTest : public ::testing::Test {
  protected:
    void SetUp() override
    {
      auto status = cudaGetDeviceCount(&device_count_);
      if (status != cudaSuccess)
      {
        cudaGetLastError();
        GTEST_SKIP() << "CUDA runtime unavailable: " << cudaGetErrorString(status);
      }
      if (device_count_ == 0) GTEST_SKIP() << "No CUDA devices available";
    }

    int device_count_ = 0;
};

} // namespace uni20::test::cuda_transform
