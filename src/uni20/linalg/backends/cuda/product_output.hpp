#pragma once

#include <uni20/linalg/kernel_attempt.hpp>
#include <uni20/linalg/matrix_product_shape.hpp>
#include <uni20/storage/cuda_storage.hpp>
#include <uni20/tensor/output.hpp>

namespace uni20::linalg::detail
{
template <class T> T* existing_product_output(T& output) { return &output; }
template <class T> T* existing_product_output(async::shared_storage<T>& storage)
{
  return storage.constructed() ? std::addressof(*storage) : nullptr;
}

template <class Lhs, class Rhs, class Tensor>
cuda::Device product_device(Lhs const& lhs, Rhs const& rhs, Tensor* current)
{
  if (lhs) return lhs.buffer().device();
  if (rhs) return rhs.buffer().device();
  if (current) return mdspec_of(*current).data_descriptor().buffer().device();
  return cuda::device_resources().device();
}

template <class Lhs, class Rhs, class Tensor>
cuda::DeviceResources& product_resources(Lhs const& lhs, Rhs const& rhs, Tensor* current, cuda::Device device)
{
  if (current && current->storage_is_compatible(device)) return current->storage().resources();
  if (lhs) return lhs.buffer().resources();
  if (rhs) return rhs.buffer().resources();
  return cuda::device_resources(device.ordinal());
}

template <class T, class E, class Lhs, class Rhs>
bool needs_product_allocation(T* current, E const& shape, cuda::Device device, Lhs const& lhs, Rhs const& rhs)
{
  if (!current) return true;
  if (tensor_extents_equal(current->extents(), shape) && current->storage_is_compatible(device)) return false;
  if constexpr (requires { &current->storage() == &lhs.buffer(); })
    CHECK((!lhs || &current->storage() != &lhs.buffer()) && (!rhs || &current->storage() != &rhs.buffer()),
          "CUDA matrix product cannot replace an input buffer");
  return true;
}

// Replaceable outputs follow the input placement. Fixed views keep their
// binding. All input-device checks precede provisional output preparation.
template <class Output, class A, class B, class Run> auto with_cuda_product_output(Output& output, A& a, B& b, Run run)
{
  using Tensor = std::remove_pointer_t<decltype(existing_product_output(output))>;
  using Span = decltype(mdspec_of(std::declval<Tensor&>()));
  using Result = decltype(run(std::declval<Span&>()));
  auto const shape = matrix_product_shape(a, b);
  bool const empty = shape.extent(0) == 0 || shape.extent(1) == 0;
  auto lhs = a.data_descriptor();
  auto rhs = b.data_descriptor();
  if (!empty && lhs && rhs && lhs.buffer().device() != rhs.buffer().device())
    return Result{KernelAttempt::incompatible_devices};
  auto* current = existing_product_output(output);
  if constexpr (requires(cuda::Device device) { prepare_output(output, shape, device); })
  {
    auto device = product_device(lhs, rhs, current);
    if (needs_product_allocation(current, shape, device, lhs, rhs))
    {
      auto extents = convert_tensor_extents<tensor_extents_t<Tensor>>(shape);
      if constexpr (requires(CudaStorage::StreamAllocation const& allocation) {
                      current->replace(uninitialized, extents, allocation);
                    })
      {
        auto& resources = product_resources(lhs, rhs, current, device);
        cuda::Stream stream;
        CudaStorage::StreamAllocation allocation{resources, stream};
        if constexpr (requires { output.emplace(uninitialized, allocation, extents); })
        {
          if (!current)
            current = &output.emplace(uninitialized, allocation, extents);
          else
            current->replace(uninitialized, extents, allocation);
        }
        else
          current->replace(uninitialized, extents, allocation);
      }
      else
        current = &prepare_output(output, shape, device);
    }
  }
  else if (!current || !tensor_extents_equal(current->extents(), shape))
    return Result{KernelAttempt::unsupported_shape};
  auto c = mdspec_of(*current);
  if (!empty && lhs && c.data_descriptor().buffer().device() != lhs.buffer().device())
    return Result{KernelAttempt::incompatible_devices};
  return run(c);
}
} // namespace uni20::linalg::detail
