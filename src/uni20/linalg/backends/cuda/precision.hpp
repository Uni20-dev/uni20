#pragma once

/**
 * \file precision.hpp
 * \ingroup linalg
 * \brief Same-device precision conversion for dense and partitioned CUDA buffers.
 */

#include <uni20/linalg/backends/cuda/elementwise_arithmetic.hpp>
#include <uni20/linalg/backends/cuda/elementwise_copy.hpp>
#include <uni20/linalg/backends/cuda/mdspec_traits.hpp>
#include <uni20/tensor/cuda_access.hpp>

#include <stdexcept>
#include <tuple>

namespace uni20::linalg::detail::cuda_reference
{
// The output is a fresh allocation. A whole-buffer conversion acquires all
// partitions together and publishes the same completion to both ledgers.
template <class Output, class Input>
void convert_buffers(Output& output, Input const& input, LoweredElementwiseCopyPlan const& plan,
                     ElementwiseCopyTransform transform = ElementwiseCopyTransform::identity,
                     std::size_t output_offset = 0, std::size_t input_offset = 0)
{
  if (plan.element_count() == 0) return;
  CHECK_EQUAL(output.device().ordinal(), input.device().ordinal());
  auto stream = output.resources().streams().acquire();
  auto write = output.write_synchronized_with(stream);
  auto read = input.read_synchronized_with(stream);
  cuda::ScopedDevice guard(stream.device());
  enqueue_elementwise_conversion(write.data() + output_offset, read.data() + input_offset, plan, transform,
                                 stream.native_handle(), stream.device());
  cuda::AccessCompletion completion(stream);
  completion.release(write);
  completion.release(read);
}

template <class Output, class Input>
  requires is_raw_mutable_cuda_mdspec<Output> && is_supported_cuda_mdspan<Input>
void convert_precision(Output const& output, Input const& input)
{
  uni20::detail::validate_cuda_descriptor_range(output);
  uni20::detail::validate_cuda_descriptor_range(input);
  auto const iteration = make_multi_iteration_plan(std::tuple{output.mapping(), input.mapping()});
  LoweredElementwiseCopyPlan plan;
  if (!try_lower_strided_elementwise_plan<elementwise_copy_maximum_rank, true>(iteration, plan))
    throw std::invalid_argument("at_precision: unsupported CUDA strides");
  auto const out = output.data_descriptor();
  auto const in = input.data_descriptor();
  constexpr auto transform =
      is_conjugated_cuda_mdspan<Input> ? ElementwiseCopyTransform::conjugate : ElementwiseCopyTransform::identity;
  convert_buffers(out.buffer(), in.buffer(), plan, transform, out.element_offset(), in.element_offset());
}
} // namespace uni20::linalg::detail::cuda_reference
